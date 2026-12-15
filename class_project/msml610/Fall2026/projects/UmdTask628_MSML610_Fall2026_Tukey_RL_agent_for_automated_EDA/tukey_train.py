#!/usr/bin/env python

"""
Train the Tukey policy: behaviour cloning (A), decoder RL (B), tool RL (C).

Every phase draws training graphs (training seed range only) from the
configured task distribution, by default the main task, with tool budgets
drawn uniformly between 0 and the matched budget B_match(d). With
`train_task=curriculum` each phase moves through the four curriculum stages
(`curriculum_stage()`), whose first stages draw budgets from a higher minimum.

Progress is measured on validation graphs (never on a test set) at the
matched budget, against the scripted expert at the same budget. Each iteration
writes one JSON line with losses, rewards and timings to
`<dst_dir>/train_log.jsonl`; checkpoints and the final evaluation go to the
same directory.

Random streams (`rng_streams`):
- "legacy", the default and the setting of every stored Milestone 3 run:
  one generator seeded with `seed` draws the training graphs, their budgets
  and the null-control rewards; a run started from a checkpoint
  (`--init_checkpoint`, which loads the weights only) seeds it again, so its
  phases redraw the graphs that the run producing the checkpoint drew, and
  null rewards shift the graphs drawn after them
- "independent": each phase draws from its own stream, keyed by the seed and
  the phases run before it (recorded in every checkpoint), and null rewards
  come from a separate generator
- Neither is a full resume: optimizer state, schedules and iteration counts
  restart

Noise-level study v1 (`configs/noise_v1_plan.json`; independent streams
only): at the start of each phase, one list of training graphs is drawn from
the phase's stream, a quarter at each noise share of `tsets.NOISE_GRID_V1`
(`noise_schedule()`). `noise_v1_progressive` plays it from the lowest to the
highest share (four equal stages, restarting in every phase);
`noise_v1_shuffled` and `noise_v1_mix` play a fixed random permutation of the
same list, so the arms differ only in the order of the same graphs.

# Usage Example

- Integration-spike run (minutes):
> tukey_train.py --preset spike --dst_dir runs_out/spike_seed0 --seed 0

- Null-reward control (decoder RL with uniform-noise rewards from a BC
  checkpoint):
> tukey_train.py --preset spike_null --dst_dir runs_out/null --seed 0 \
    --init_checkpoint runs_out/spike_seed0/policy_after_A.pt

- Check the settings and the inputs of a run and log what it would write,
  without training (only the script's own log file, `tukey_train.py.log`, is
  written):
> tukey_train.py --preset spike --dst_dir runs_out/spike_seed0 --seed 0 \
    --dry_run
"""

import argparse
import copy
import dataclasses
import hashlib
import json
import logging
import os
import resource
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

import helpers.hdbg as hdbg
import helpers.hparser as hparser
import tukey_features as tfeat
import tukey_policy as tpolic
import tukey_rl as trl
import tukey_rollout as troll
import tukey_scripted as tscrip
import tukey_sets as tsets

_LOG = logging.getLogger(__name__)


# #############################################################################
# Configuration
# #############################################################################


@dataclasses.dataclass
class TrainConfig:
    """
    Hyperparameters of one training run.
    """

    seed: int = 0
    hidden: int = 64
    phases: str = "ABC"
    # Processing order of the behaviour-cloning teacher (see `ScriptedExpert`).
    teacher_order: str = "strength"
    # Learning rate within each phase: "constant", or "cosine" decay to 1%.
    lr_schedule: str = "constant"
    # Training graphs: a key of `tsets.TASKS`, "curriculum" for stages 1-4
    # within every phase, or one of `NOISE_MODES` (noise-level study v1).
    train_task: str = "main"
    # Tools the policy may call (key of `ttools.TOOLSETS`).
    toolset: str = "m3"
    # Phase A: behaviour cloning of the budgeted scripted expert.
    bc_iters: int = 60
    bc_graphs: int = 16
    bc_lr: float = 1e-3
    # Phase B: decoder RL with RLOO on states from the BC tool head.
    dec_iters: int = 40
    dec_graphs: int = 32
    dec_samples: int = 8
    dec_eps_random: float = 0.5
    dec_lr: float = 1e-3
    # Phase C: tool RL with the decoder frozen.
    tool_iters: int = 10
    tool_graphs: int = 8
    tool_rollouts: int = 8
    tool_samples: int = 8
    tool_lr: float = 3e-4
    cost: float = 0.001
    shaping: bool = True
    # Entropy bonus decays linearly from `entropy_coef` to `entropy_end`.
    entropy_coef: float = 0.01
    entropy_end: float = 0.01
    # KL to the behaviour-cloned tool head decays linearly from `kl_start` to 0.
    kl_start: float = 0.0
    value_coef: float = 1.0
    # Phase D: decoder refresh on states from the RL-trained tool head.
    refresh_iters: int = 0
    refresh_eps_random: float = 0.1
    # Training reward: structural weight of the combined score (1 = SHD only,
    # 0 = prediction only); evaluation always reports lam = 0.5.
    lam: float = 0.5
    # Training budgets are U[0, budget_frac_max] x B_match(d); evaluation uses
    # eval_budget_frac x B_match(d). Both 0 give the no-tool ablation.
    budget_frac_max: float = 1.0
    eval_budget_frac: float = 1.0
    # Random-tool ablation: uniform random tool calls in decoder training and
    # evaluation.
    random_tools: bool = False
    # Control: replace decoder rewards by uniform noise in [-1, 0] (no signal).
    null_reward: bool = False
    # Random streams: "legacy" or "independent" (see the module docstring).
    rng_streams: str = "legacy"
    # Evaluation on validation graphs at the matched budget (0 graphs skips
    # every evaluation during training).
    eval_set: str = "V_main"
    eval_graphs: int = 100
    eval_every: int = 0
    # Final evaluation on the first `final_eval_graphs` graphs of `eval_set`,
    # saved per graph to `final_eval.json` (0 skips it).
    final_eval_graphs: int = 0
    # Inputs.
    b_match_path: str = "configs/b_match.json"
    manifest_dir: str = "configs/sets"


_M3: Dict[str, Any] = {
    "lr_schedule": "cosine",
    "bc_iters": 1500,
    "dec_iters": 500,
    "tool_iters": 500,
    "refresh_iters": 500,
    "kl_start": 0.05,
    "entropy_coef": 0.01,
    "entropy_end": 0.002,
    "eval_every": 100,
    "final_eval_graphs": 600,
}
PRESETS: Dict[str, Dict[str, Any]] = {
    "spike": {},
    "spike_null": {"phases": "B", "null_reward": True},
    # Milestone 3: behaviour cloning, run once per seed; the variants below
    # start from its checkpoint (`--init_checkpoint`).
    "m3_bc": {**_M3, "phases": "A"},
    # Main recipe after BC: decoder RL, tool RL, decoder refresh.
    "m3_main": {**_M3, "phases": "BCD"},
    "m3_no_shaping": {**_M3, "phases": "BCD", "shaping": False},
    "m3_lam1": {**_M3, "phases": "BCD", "lam": 1.0},
    "m3_lam0": {**_M3, "phases": "BCD", "lam": 0.0},
    # BC tool head with an RL decoder.
    "m3_bc_tools_rl_decoder": {**_M3, "phases": "B"},
    # Random tools with an RL decoder (trained and evaluated on random tools).
    "m3_random_tools": {
        **_M3,
        "phases": "B",
        "random_tools": True,
    },
    # No tools at all: BC and RL of the decoder on the free correlations only.
    "m3_no_tools": {
        **_M3,
        "phases": "AB",
        "budget_frac_max": 0.0,
        "eval_budget_frac": 0.0,
    },
    # RL from a random initialization (no BC).
    "m3_scratch": {**_M3, "phases": "BCD"},
}
# Milestone 4: the same recipe with mutual information in the tool set,
# developed on validation suites. Curriculum and no curriculum get the same
# iterations; the no-curriculum arm trains on the curriculum's last stage.
_M4: Dict[str, Any] = {
    **_M3,
    "toolset": "m4",
    "eval_set": "V_m4_s4",
    "final_eval_graphs": 200,
}
_M4_EQVAR: Dict[str, Any] = {
    **_M4,
    "train_task": "main_eqvar_raw",
    "eval_set": "V_m4_eqvar_raw",
}
PRESETS.update(
    {
        "m4_bc_curriculum": {**_M4, "phases": "A", "train_task": "curriculum"},
        "m4_curriculum": {**_M4, "phases": "BCD", "train_task": "curriculum"},
        "m4_bc_s4": {**_M4, "phases": "A", "train_task": "curriculum_4"},
        "m4_no_curriculum": {
            **_M4,
            "phases": "BCD",
            "train_task": "curriculum_4",
        },
        # Variance shortcut: raw equal-variance data, where the variance order
        # identifies the DAG.
        "m4_bc_eqvar_raw": {**_M4_EQVAR, "phases": "A"},
        "m4_eqvar_raw": {**_M4_EQVAR, "phases": "BCD"},
    }
)
# Noise-level study v1: the Milestone 3 recipe on iSCM graphs with exact noise
# shares and independent streams. Behaviour cloning on the mixture of the four
# levels is shared by both arms (same initialization); the arms then train
# phases B-D on the same graphs in progressive or shuffled order. No
# evaluation runs during training: the development evaluation plays the
# final checkpoints on the four `V_noise_v1_L*` sets afterwards.
_NOISE_V1: Dict[str, Any] = {
    **_M3,
    "rng_streams": "independent",
    "eval_set": "V_noise_v1_L1",
    "eval_graphs": 0,
    "eval_every": 0,
    "final_eval_graphs": 0,
}
PRESETS.update(
    {
        "noise_v1_bc": {
            **_NOISE_V1,
            "phases": "A",
            "train_task": "noise_v1_mix",
        },
        "noise_v1_progressive": {
            **_NOISE_V1,
            "phases": "BCD",
            "train_task": "noise_v1_progressive",
        },
        "noise_v1_shuffled": {
            **_NOISE_V1,
            "phases": "BCD",
            "train_task": "noise_v1_shuffled",
        },
    }
)


# #############################################################################
# Helpers
# #############################################################################


# Curriculum: within every phase, the first 10% of the iterations
# draw stage-1 graphs, the next 15% stage 2, the next 25% stage 3 and the last
# half stage 4, while the lowest training budget fraction drops from 1 to 0.
_CURRICULUM_ENDS = (0.10, 0.25, 0.50, 1.0)
_CURRICULUM_MIN_BUDGET = (1.0, 0.5, 0.0, 0.0)


def curriculum_stage(progress: float) -> int:
    """
    Return the curriculum stage at a point of a training phase.

    :param progress: fraction of the phase's iterations already done
    :return: stage 1 to 4
    """
    stage = len(_CURRICULUM_ENDS)
    for k, end in enumerate(_CURRICULUM_ENDS, start=1):
        if progress < end:
            stage = k
            break
    return stage


def _rss_mb() -> float:
    """
    Return the peak resident memory of this process in MB.
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _make_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig, n_iters: int
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Build the learning-rate schedule of one phase.

    :param optimizer: the phase's optimizer
    :param cfg: run configuration
    :param n_iters: iterations in the phase
    :return: scheduler (`step()` once per iteration)
    """
    if cfg.lr_schedule == "cosine":
        base_lr = optimizer.param_groups[0]["lr"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, n_iters), eta_min=0.01 * base_lr
        )
    else:
        hdbg.dassert_eq(
            cfg.lr_schedule, "constant", "Unknown learning-rate schedule"
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    return scheduler


# Stream tags of the "independent" streams: phases, null-control rewards and
# the fixed permutation of a phase's noise-level schedule.
_PHASE_STREAM = 1
_NULL_STREAM = 2
_SHUFFLE_STREAM = 3
# Training orders of the noise-level study v1 (see the module docstring).
NOISE_MODES = ("noise_v1_mix", "noise_v1_progressive", "noise_v1_shuffled")


def _phase_seed_sequence(seed: int, lineage: str) -> np.random.SeedSequence:
    """
    Return the seed sequence of a phase's own random stream.

    :param seed: run seed
    :param lineage: phases run before and including this one, in order,
        across the checkpoints the run started from (e.g., "AB" for phase B
        after a BC checkpoint; "?" marks a checkpoint that did not record its
        phases)
    :return: seed sequence, distinct for every lineage
    """
    return np.random.SeedSequence(
        [seed, _PHASE_STREAM, *[ord(c) for c in lineage]]
    )


def noise_schedule(
    rng: np.random.Generator,
    shuffle_rng: np.random.Generator,
    n_entries: int,
    budget_frac_max: float,
    mode: str,
) -> List[Tuple[int, int, float]]:
    """
    Draw one phase's training graphs of the noise-level study v1, in order.

    The list is the same for every mode (it depends only on `rng`): entry k
    has a seed, a budget fraction `U[0, 1] x budget_frac_max` and the level
    `1 + 4k // n_entries`, so each level holds exactly a quarter. The
    progressive mode keeps this order; the others permute it with
    `shuffle_rng`.

    :param rng: the phase's task stream
    :param shuffle_rng: the phase's permutation stream
    :param n_entries: graphs in the phase (a multiple of 4)
    :param budget_frac_max: largest budget fraction
    :param mode: one of `NOISE_MODES`
    :return: `(seed, level, budget fraction)` per graph, in playing order
    """
    hdbg.dassert_in(mode, NOISE_MODES, "Unknown noise-level arm")
    hdbg.dassert_eq(n_entries % 4, 0, "Levels need equal quarters")
    entries = []
    for k in range(n_entries):
        seed = int(rng.integers(tsets.TRAIN_SEED_END))
        frac = rng.uniform(0.0, 1.0) * budget_frac_max
        entries.append((seed, 1 + (4 * k) // n_entries, frac))
    if mode != "noise_v1_progressive":
        order = shuffle_rng.permutation(n_entries)
        entries = [entries[k] for k in order]
    return entries


def _null_score_fn(rng: np.random.Generator):
    """
    Return a score function that ignores the graph (uniform noise in [-1, 0]).
    """

    def _score(B: np.ndarray) -> float:
        _ = B
        return float(-rng.uniform())

    return _score


def validate_config(cfg: TrainConfig) -> None:
    """
    Refuse settings the training cannot use.

    - `dec_samples >= 2`: the decoder's RLOO baseline averages the other
      samples of a state
    - `tool_rollouts >= 2`: the tool head's baseline averages the other
      rollouts of a graph
    - `tool_samples >= 1`, positive graph and iteration counts
    - `lr_schedule` is "constant" or "cosine" (checked here, so that a typo
      does not fail only after the first evaluations)

    :param cfg: run configuration
    """
    hdbg.dassert_in(
        cfg.lr_schedule,
        ("constant", "cosine"),
        "Unknown learning-rate schedule",
    )
    hdbg.dassert_lte(2, cfg.dec_samples, "dec_samples must be at least 2")
    hdbg.dassert_lte(2, cfg.tool_rollouts, "tool_rollouts must be at least 2")
    hdbg.dassert_lte(1, cfg.tool_samples, "tool_samples must be at least 1")
    for name in ("bc_graphs", "dec_graphs", "tool_graphs"):
        hdbg.dassert_lte(1, getattr(cfg, name), "%s must be positive", name)
    for name in ("bc_iters", "dec_iters", "tool_iters", "refresh_iters"):
        hdbg.dassert_lte(0, getattr(cfg, name), "%s is negative", name)


class _Trainer:
    """
    Hold the policy, the data sources and the log of one run.
    """

    def __init__(self, cfg: TrainConfig, out_dir: str) -> None:
        validate_config(cfg)
        # The log is opened for appending (below): a second run in the same
        # folder would add its lines to the first run's log.
        hdbg.dassert_path_not_exists(
            os.path.join(out_dir, "train_log.jsonl"),
            "Folder '%s' already holds a training run",
            out_dir,
        )
        self.cfg = cfg
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        torch.manual_seed(cfg.seed)
        hdbg.dassert_in(
            cfg.rng_streams,
            ("legacy", "independent"),
            "Unknown random-stream setting",
        )
        self.rng = np.random.default_rng(cfg.seed)
        self.generator = torch.Generator().manual_seed(cfg.seed)
        # Null-control rewards: the task stream itself in the legacy setting.
        self.null_rng = self.rng
        if cfg.rng_streams == "independent":
            self.null_rng = np.random.default_rng(
                np.random.SeedSequence([cfg.seed, _NULL_STREAM])
            )
        # Phases run so far, including those of the checkpoint started from.
        self.lineage = ""
        hdbg.dassert(
            cfg.train_task == "curriculum"
            or cfg.train_task in NOISE_MODES
            or cfg.train_task in tsets.TASKS,
            "Unknown train_task '%s'",
            cfg.train_task,
        )
        if cfg.train_task in NOISE_MODES:
            hdbg.dassert_eq(
                cfg.rng_streams,
                "independent",
                "The noise-level arms draw from independent random streams",
            )
        # Noise-level study: the current phase's graphs and the next one.
        self.schedule: List[Tuple[int, int, float]] = []
        self.schedule_pos = 0
        # Task distribution of the latest training batch (for the log).
        self.current_task = cfg.train_task
        self.policy = tpolic.TukeyPolicy(hidden=cfg.hidden, toolset=cfg.toolset)
        self.expert = tscrip.ScriptedExpert(order=cfg.teacher_order)
        with open(cfg.b_match_path) as file:
            self.b_match = {
                int(d): v["b_match"] for d, v in json.load(file).items()
            }
        n_graphs = max(cfg.eval_graphs, cfg.final_eval_graphs)
        items = tsets.load_set(cfg.eval_set, cfg.manifest_dir)[:n_graphs]
        all_tasks = []
        for seed, graph_cfg, sha256 in items:
            tsets.sample_checked(seed, graph_cfg, sha256)
            b_match = self.b_match[graph_cfg.n_nodes]
            budget = int(round(cfg.eval_budget_frac * b_match))
            all_tasks.append(troll.Task(graph_cfg, seed, budget))
        self.eval_tasks = all_tasks[: cfg.eval_graphs]
        self.final_tasks = all_tasks[: cfg.final_eval_graphs]
        self._log_file = open(os.path.join(out_dir, "train_log.jsonl"), "a")

    def _phase_graphs(self, phase: str) -> int:
        """
        Return the number of training graphs a phase draws.
        """
        cfg = self.cfg
        sizes = {
            "A": cfg.bc_iters * cfg.bc_graphs,
            "B": cfg.dec_iters * cfg.dec_graphs,
            "C": cfg.tool_iters * cfg.tool_graphs,
            "D": cfg.refresh_iters * cfg.dec_graphs,
        }
        return sizes[phase]

    def start_phase(self, phase: str) -> None:
        """
        Record a phase and, with independent streams, switch to its stream.

        :param phase: phase letter
        """
        self.lineage += phase
        if self.cfg.rng_streams == "independent":
            sequence = _phase_seed_sequence(self.cfg.seed, self.lineage)
            # Separate children for the task stream and the policy's sampling.
            tasks, sampling = sequence.spawn(2)
            self.rng = np.random.default_rng(tasks)
            torch_seed = int(sampling.generate_state(1, dtype=np.uint64)[0])
            self.generator = torch.Generator().manual_seed(torch_seed)
        if self.cfg.train_task in NOISE_MODES:
            shuffle_rng = np.random.default_rng(
                [self.cfg.seed, _SHUFFLE_STREAM, *[ord(c) for c in self.lineage]]
            )
            self.schedule = noise_schedule(
                self.rng,
                shuffle_rng,
                self._phase_graphs(phase),
                self.cfg.budget_frac_max,
                self.cfg.train_task,
            )
            self.schedule_pos = 0

    def log(self, record: Dict[str, Any]) -> None:
        """
        Append one JSON line to the training log.
        """
        record["rss_mb"] = round(_rss_mb(), 1)
        self._log_file.write(json.dumps(record) + "\n")
        self._log_file.flush()
        _LOG.info(record)

    def _noise_tasks(self, n_graphs: int) -> List[troll.Task]:
        """
        Take the next graphs of the phase's noise-level schedule.

        :param n_graphs: number of graphs
        :return: tasks
        """
        end = self.schedule_pos + n_graphs
        hdbg.dassert_lte(end, len(self.schedule), "Schedule exhausted")
        tasks = []
        for seed, level, frac in self.schedule[self.schedule_pos : end]:
            graph_cfg = tsets.TASKS[f"noise_v1_L{level}"](seed)
            budget = int(round(frac * self.b_match[graph_cfg.n_nodes]))
            tasks.append(troll.Task(graph_cfg, seed, budget))
        levels = {entry[1] for entry in self.schedule[self.schedule_pos : end]}
        self.current_task = (
            f"noise_v1_L{levels.pop()}" if len(levels) == 1 else "noise_v1_mixed"
        )
        self.schedule_pos = end
        return tasks

    def training_tasks(self, n_graphs: int, progress: float) -> List[troll.Task]:
        """
        Draw training graphs and their tool budgets from the task stream.

        Budgets are `U[low, 1] x budget_frac_max x B_match(d)`, where `low` is
        0 except in the first two curriculum stages, rounded with Python's
        `round()` (a half goes to the even integer: 12.5 to 12, 37.5 to 38).

        :param n_graphs: number of graphs
        :param progress: fraction of the current phase already done
        :return: tasks
        """
        task_name = self.cfg.train_task
        if task_name in NOISE_MODES:
            return self._noise_tasks(n_graphs)
        min_frac = 0.0
        if task_name == "curriculum":
            stage = curriculum_stage(progress)
            task_name = f"curriculum_{stage}"
            min_frac = _CURRICULUM_MIN_BUDGET[stage - 1]
        self.current_task = task_name
        tasks = []
        for _ in range(n_graphs):
            seed = int(self.rng.integers(tsets.TRAIN_SEED_END))
            graph_cfg = tsets.TASKS[task_name](seed)
            # `uniform(0, 1) * m` equals `uniform(0, m)` bit for bit, so the
            # main task draws exactly what it drew before curricula existed.
            frac = self.rng.uniform(min_frac, 1.0) * self.cfg.budget_frac_max
            budget = int(round(frac * self.b_match[graph_cfg.n_nodes]))
            tasks.append(troll.Task(graph_cfg, seed, budget))
        return tasks

    def evaluate(self, tag: str) -> Dict[str, Any]:
        """
        Score the greedy policy on the validation graphs at the matched budget.
        """
        if not self.eval_tasks:
            return {}
        start = time.time()
        results = troll.evaluate_policy(
            self.policy,
            self.eval_tasks,
            generator=torch.Generator().manual_seed(0),
            random_tools=self.cfg.random_tools,
        )
        summary = {
            "event": "eval",
            "tag": tag,
            "score": float(np.mean([r["score"] for r in results])),
            "shd_target": float(np.mean([r["shd_target"] for r in results])),
            "calls": float(np.mean([r["calls_used"] for r in results])),
            "per_graph_score": [round(r["score"], 6) for r in results],
            "per_graph_shd": [int(r["shd_target"]) for r in results],
            "seconds": round(time.time() - start, 2),
        }
        self.log(summary)
        return summary

    def final_evaluation(self) -> None:
        """
        Score the final greedy policy on `final_eval_graphs` validation graphs.

        Writes `final_eval.json` with per-graph results for the development
        criterion of Milestone 3.
        """
        results = troll.evaluate_policy(
            self.policy,
            self.final_tasks,
            generator=torch.Generator().manual_seed(0),
            random_tools=self.cfg.random_tools,
        )
        final = {
            "eval_set": self.cfg.eval_set,
            "seeds": [task.seed for task in self.final_tasks],
            "budgets": [task.budget for task in self.final_tasks],
            "score": [r["score"] for r in results],
            "shd_target": [int(r["shd_target"]) for r in results],
            "calls": [int(r["calls_used"]) for r in results],
        }
        with open(os.path.join(self.out_dir, "final_eval.json"), "w") as file:
            json.dump(final, file)
            file.write("\n")
        self.log(
            {
                "event": "final_eval",
                "n_graphs": len(results),
                "score": float(np.mean(final["score"])),
                "shd_target": float(np.mean(final["shd_target"])),
                "calls": float(np.mean(final["calls"])),
            }
        )

    def evaluate_bc_accuracy(self, tag: str) -> Dict[str, Any]:
        """
        Measure next-action agreement with the teacher on validation graphs.

        Budgets are U[0, 1] x B_match(d) from a fixed generator, whatever the
        run's `budget_frac_max`, so every evaluation scores the same decisions.
        """
        if not self.eval_tasks:
            return {}
        rng = np.random.default_rng(12345)
        tasks = []
        for task in self.eval_tasks:
            budget = rng.uniform() * self.b_match[task.cfg.n_nodes]
            tasks.append(troll.Task(task.cfg, task.seed, int(round(budget))))
        episodes = troll.run_expert_episodes(self.expert, self.policy, tasks)
        decisions = [d for e in episodes for d in e.decisions]
        summary = {
            "event": "eval_bc",
            "tag": tag,
            "accuracy": round(trl.bc_accuracy(self.policy, decisions), 4),
            "n_decisions": len(decisions),
        }
        self.log(summary)
        return summary

    def evaluate_expert(self, order: str) -> Dict[str, Any]:
        """
        Score a scripted expert on the validation graphs at the same budget.

        :param order: the expert's processing order
        """
        if not self.eval_tasks:
            return {}
        expert = tscrip.ScriptedExpert(order=order)
        results = troll.evaluate_expert(expert, self.policy, self.eval_tasks)
        summary = {
            "event": "eval",
            "tag": f"expert_{order}_matched_budget",
            "score": float(np.mean([r["score"] for r in results])),
            "shd_target": float(np.mean([r["shd_target"] for r in results])),
            "calls": float(np.mean([r["calls_used"] for r in results])),
            "per_graph_score": [round(r["score"], 6) for r in results],
            "per_graph_shd": [int(r["shd_target"]) for r in results],
        }
        self.log(summary)
        return summary

    def save(self, name: str) -> None:
        """
        Save the policy with its configuration and feature schema.
        """
        path = os.path.join(self.out_dir, name)
        torch.save(
            {
                "state_dict": self.policy.state_dict(),
                "config": dataclasses.asdict(self.cfg),
                "feature_schema": tfeat.schema_hash(self.cfg.toolset),
                "phase_lineage": self.lineage,
            },
            path,
        )

    def close(self) -> None:
        """
        Close the training log.
        """
        self._log_file.close()

    # ##########################################################################
    # Phases
    # ##########################################################################

    def phase_a(self) -> None:
        """
        Behaviour cloning of the tool choices and the emitted DAG.
        """
        cfg = self.cfg
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.bc_lr)
        scheduler = _make_scheduler(optimizer, cfg, cfg.bc_iters)
        for it in range(cfg.bc_iters):
            start = time.time()
            episodes = troll.run_expert_episodes(
                self.expert,
                self.policy,
                self.training_tasks(cfg.bc_graphs, it / cfg.bc_iters),
            )
            t_data = time.time() - start
            decisions = [d for e in episodes for d in e.decisions]
            finals = []
            for episode in episodes:
                n_nodes = episode.task.cfg.n_nodes
                B = np.zeros((n_nodes, n_nodes), dtype=int)
                for parent, child in self.expert.emit_graph(
                    episode.final_evidence
                ):
                    B[parent, child] = 1
                finals.append((episode.final_obs, B))
            optimizer.zero_grad()
            tool_loss, accuracy = float("nan"), float("nan")
            if decisions:
                tool_loss, accuracy = trl.accumulate_bc_tool(
                    self.policy, decisions
                )
            dec_loss = trl.accumulate_bc_decoder(self.policy, finals)
            optimizer.step()
            scheduler.step()
            self.log(
                {
                    "event": "train",
                    "phase": "A",
                    "iter": it,
                    "task": self.current_task,
                    "tool_nll": round(tool_loss, 4),
                    "train_accuracy": round(accuracy, 4),
                    "decoder_nll": round(dec_loss, 4),
                    "n_decisions": len(decisions),
                    "t_data": round(t_data, 3),
                    "t_update": round(time.time() - start - t_data, 3),
                }
            )
            if cfg.eval_every and (it + 1) % cfg.eval_every == 0:
                self.evaluate(f"A_{it + 1}")
                self.evaluate_bc_accuracy(f"A_{it + 1}")

    def _decoder_rl(
        self, phase: str, n_iters: int, *, eps_random: float
    ) -> None:
        """
        Train the decoder with RLOO on states from the current tool head.

        :param phase: phase label for the log
        :param n_iters: iterations
        :param eps_random: exploration mass on uniform legal tool calls
        """
        cfg = self.cfg
        params = list(self.policy.decoder_encoder.parameters())
        params += list(self.policy.node_score.parameters())
        params += list(self.policy.edge_score.parameters())
        optimizer = torch.optim.Adam(params, lr=cfg.dec_lr)
        scheduler = _make_scheduler(optimizer, cfg, n_iters)
        for it in range(n_iters):
            start = time.time()
            episodes = troll.run_policy_episodes(
                self.policy,
                self.training_tasks(cfg.dec_graphs, it / n_iters),
                greedy=False,
                generator=self.generator,
                eps_random=eps_random,
                random_tools=cfg.random_tools,
                lam=cfg.lam,
            )
            t_data = time.time() - start
            states = []
            for episode in episodes:
                score_fn = episode.score_fn
                if cfg.null_reward:
                    score_fn = _null_score_fn(self.null_rng)
                states.append((episode.final_obs, score_fn))
            optimizer.zero_grad()
            mean_reward = trl.accumulate_decoder_rloo(
                self.policy,
                states,
                n_samples=cfg.dec_samples,
                generator=self.generator,
            )
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            self.log(
                {
                    "event": "train",
                    "phase": phase,
                    "iter": it,
                    "task": self.current_task,
                    "sampled_score": round(mean_reward, 4),
                    "t_data": round(t_data, 3),
                    "t_update": round(time.time() - start - t_data, 3),
                }
            )
            if cfg.eval_every and (it + 1) % cfg.eval_every == 0:
                self.evaluate(f"{phase}_{it + 1}")

    def phase_b(self) -> None:
        """
        Decoder RL: M sampled graphs per state, exact scores, RLOO.
        """
        cfg = self.cfg
        self._decoder_rl("B", cfg.dec_iters, eps_random=cfg.dec_eps_random)

    def phase_d(self) -> None:
        """
        Decoder refresh: decoder RL on states from the RL-trained tool head.
        """
        cfg = self.cfg
        self._decoder_rl(
            "D", cfg.refresh_iters, eps_random=cfg.refresh_eps_random
        )

    def phase_c(self) -> None:
        """
        Tool RL with the decoder frozen (a copy of the current decoder).
        """
        cfg = self.cfg
        # The decoder is frozen, and the tool head is anchored to its state at
        # the start of the phase (the behaviour-cloned head).
        frozen = copy.deepcopy(self.policy)
        params = list(self.policy.tool_encoder.parameters())
        params += list(self.policy.tool_head.parameters())
        params += list(self.policy.value_head.parameters())
        optimizer = torch.optim.Adam(params, lr=cfg.tool_lr)
        scheduler = _make_scheduler(optimizer, cfg, cfg.tool_iters)
        for it in range(cfg.tool_iters):
            start = time.time()
            groups = []
            for task in self.training_tasks(
                cfg.tool_graphs, it / cfg.tool_iters
            ):
                groups.append([task] * cfg.tool_rollouts)
            flat = [task for group in groups for task in group]
            episodes = troll.run_policy_episodes(
                self.policy,
                flat,
                greedy=False,
                generator=self.generator,
                lam=cfg.lam,
            )
            episode_groups = [
                episodes[k * cfg.tool_rollouts : (k + 1) * cfg.tool_rollouts]
                for k in range(len(groups))
            ]
            t_data = time.time() - start
            optimizer.zero_grad()
            progress = it / max(1, cfg.tool_iters - 1)
            entropy_coef = cfg.entropy_coef + progress * (
                cfg.entropy_end - cfg.entropy_coef
            )
            stats = trl.accumulate_tool_rl(
                self.policy,
                frozen,
                episode_groups,
                cost=cfg.cost,
                shaping=cfg.shaping,
                n_phi_samples=cfg.tool_samples,
                generator=self.generator,
                entropy_coef=entropy_coef,
                value_coef=cfg.value_coef,
                reference_policy=frozen,
                kl_coef=cfg.kl_start * (1 - progress),
            )
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            record = {
                "event": "train",
                "phase": "C",
                "iter": it,
                "task": self.current_task,
            }
            record.update({k: round(v, 5) for k, v in stats.items()})
            record["n_decisions"] = sum(len(e.decisions) for e in episodes)
            record["t_data"] = round(t_data, 3)
            record["t_update"] = round(time.time() - start - t_data, 3)
            self.log(record)
            if cfg.eval_every and (it + 1) % cfg.eval_every == 0:
                self.evaluate(f"C_{it + 1}")


# #############################################################################
# CLI
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    parser.add_argument(
        "--preset", action="store", default="spike", choices=sorted(PRESETS)
    )
    # Not `hselect_input_output.add_dst_dir_arg()`: its `--overwrite` deletes
    # the folder, and a run folder is never overwritten (`_Trainer` refuses one
    # that holds a training log).
    parser.add_argument("--dst_dir", action="store", required=True)
    parser.add_argument("--seed", action="store", type=int, default=0)
    parser.add_argument(
        "--init_checkpoint",
        action="store",
        default="",
        help="Start from a saved policy",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override a config field, e.g. --set bc_iters=200",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Check the settings and log what would be written, without "
        "training",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _make_config(preset: str, seed: int, overrides: List[str]) -> TrainConfig:
    """
    Build a configuration from a preset and `key=value` overrides.
    """
    cfg = TrainConfig(seed=seed, **PRESETS[preset])
    for override in overrides:
        key, value = override.split("=", 1)
        hdbg.dassert(hasattr(cfg, key), "Unknown field '%s'", key)
        hdbg.dassert_ne(key, "seed", "Pass --seed instead of --set seed=...")
        field_type = type(getattr(cfg, key))
        if field_type is bool:
            # A typo such as `shaping=Flase` must not silently mean False.
            hdbg.dassert_in(
                value.lower(),
                ("1", "true", "yes", "0", "false", "no"),
                "Field '%s' is a boolean",
                key,
            )
            parsed: Any = value.lower() in ("1", "true", "yes")
        else:
            parsed = field_type(value)
        setattr(cfg, key, parsed)
    validate_config(cfg)
    return cfg


def load_init_checkpoint(trainer: _Trainer, path: str) -> None:
    """
    Start a run from a saved policy's weights.

    Only the weights are loaded: optimizer state, schedules and iteration
    counts start again. The checkpoint must have the run's feature layout and
    hidden size. The phases the checkpoint records (`"?"` for
    checkpoints saved before checkpoints recorded them) key the run's
    independent random streams; the legacy streams ignore them. The log
    records the checkpoint and its hash.

    :param trainer: trainer of the new run
    :param path: saved policy (`policy_after_<phase>.pt`)
    """
    checkpoint = torch.load(path, weights_only=True)
    hdbg.dassert_eq(
        checkpoint["feature_schema"],
        tfeat.schema_hash(trainer.cfg.toolset),
        "The checkpoint was trained on another feature layout",
    )
    hdbg.dassert_eq(
        checkpoint["config"]["hidden"],
        trainer.cfg.hidden,
        "The checkpoint's policy has another hidden size",
    )
    trainer.policy.load_state_dict(checkpoint["state_dict"])
    trainer.lineage = checkpoint.get("phase_lineage", "?")
    with open(path, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    trainer.log(
        {
            "event": "init",
            "checkpoint": path,
            "sha256": digest,
            "phase_lineage": trainer.lineage,
        }
    )


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    torch.set_num_threads(1)
    cfg = _make_config(args.preset, args.seed, args.set)
    # Check the inputs before anything is written, and before the dry-run
    # guard so that a dry run reports them too.
    hdbg.dassert_file_exists(
        tsets.manifest_path(cfg.manifest_dir, cfg.eval_set),
        "Set '%s' has no manifest here: the Milestone 4 and noise-study sets "
        "arrive with later PRs",
        cfg.eval_set,
    )
    hdbg.dassert_file_exists(cfg.b_match_path, "Missing matched budgets")
    if args.init_checkpoint:
        hdbg.dassert_file_exists(
            args.init_checkpoint, "Missing start checkpoint"
        )
    elif "A" not in cfg.phases:
        _LOG.warning(
            "Phases '%s' hold no behaviour cloning and no --init_checkpoint "
            "is given: training starts from a random policy",
            cfg.phases,
        )
    if args.dry_run:
        _LOG.warning(
            "[DRY_RUN] Would train phases '%s' of preset '%s' with seed %s and "
            "write the log, the config and the checkpoints to '%s'",
            cfg.phases,
            args.preset,
            args.seed,
            args.dst_dir,
        )
        return
    trainer = _Trainer(cfg, args.dst_dir)
    with open(os.path.join(args.dst_dir, "config.json"), "w") as file:
        json.dump(dataclasses.asdict(cfg), file, indent=1)
    if args.init_checkpoint:
        load_init_checkpoint(trainer, args.init_checkpoint)
    trainer.evaluate_expert("index")
    trainer.evaluate_expert("strength")
    trainer.evaluate("start")
    for phase in cfg.phases:
        start = time.time()
        trainer.start_phase(phase)
        getattr(trainer, f"phase_{phase.lower()}")()
        trainer.log(
            {
                "event": "phase_done",
                "phase": phase,
                "seconds": time.time() - start,
            }
        )
        trainer.save(f"policy_after_{phase}.pt")
        trainer.evaluate(f"after_{phase}")
        if phase == "A":
            trainer.evaluate_bc_accuracy("after_A")
    if cfg.final_eval_graphs:
        trainer.final_evaluation()
    trainer.close()


if __name__ == "__main__":
    _main(_parse())
