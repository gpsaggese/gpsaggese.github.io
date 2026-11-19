"""
Test the trainer: schedules, random streams, settings, phases and checkpoints.

Covered: curriculum stages, training-task draws, the random streams and the
noise-level schedule, the refused settings, what each phase trains, saved and
loaded checkpoints, and the evaluation budgets.

Import as:

import test.test_tukey_train as ttetutra
"""

import json
import logging
import os
import unittest.mock as umock
from typing import Dict, List

import numpy as np
import torch

import helpers.hunit_test as hunitest
import tukey_features as tfeat
import tukey_policy as tpolic
import tukey_rl as trl
import tukey_sets as tsets
import tukey_train as ttrain

_LOG = logging.getLogger(__name__)


class Test_curriculum_stage(hunitest.TestCase):
    """
    Check the stage boundaries of a curriculum phase.
    """

    def test1(self) -> None:
        """
        Stages change at 10%, 25% and 50% of a phase.
        """
        # Prepare inputs.
        progress = [0.0, 0.099, 0.1, 0.249, 0.25, 0.499, 0.5, 0.999]
        # Run test.
        stages = [ttrain.curriculum_stage(value) for value in progress]
        # Check outputs.
        self.assertEqual(stages, [1, 1, 2, 2, 3, 3, 4, 4])


def _make_trainer(
    train_task: str, out_dir: str, budget_frac_max: float
) -> ttrain._Trainer:
    """
    Build a trainer with one validation graph.

    :param train_task: training task distribution
    :param out_dir: output directory
    :param budget_frac_max: largest training budget fraction
    :return: trainer
    """
    cfg = ttrain.TrainConfig(
        seed=7,
        train_task=train_task,
        budget_frac_max=budget_frac_max,
        eval_graphs=1,
    )
    trainer = ttrain._Trainer(cfg, out_dir)
    return trainer


class Test_training_tasks(hunitest.TestCase):
    """
    Check the graphs and budgets drawn for training.
    """

    def test1(self) -> None:
        """
        The main task draws exactly what the pre-curriculum code drew.
        """
        # Prepare inputs.
        trainer = _make_trainer("main", self.get_scratch_space(), 0.7)
        # Run test.
        tasks = trainer.training_tasks(20, 0.3)
        trainer.close()
        # Check outputs.
        # The pre-curriculum formula: `rng.uniform(0, budget_frac_max)`.
        rng = np.random.default_rng(7)
        for task in tasks:
            seed = int(rng.integers(tsets.TRAIN_SEED_END))
            cfg = tsets.main_task_config(seed)
            frac = rng.uniform(0.0, 0.7)
            budget = int(round(frac * trainer.b_match[cfg.n_nodes]))
            self.assertEqual(
                (task.seed, task.cfg, task.budget), (seed, cfg, budget)
            )

    def test2(self) -> None:
        """
        A curriculum phase starts on stage 1 at full budget and ends on stage 4.
        """
        # Prepare inputs.
        trainer = _make_trainer("curriculum", self.get_scratch_space(), 1.0)
        # Run test and check outputs.
        for task in trainer.training_tasks(20, 0.05):
            self.assertIn(task.cfg.n_nodes, (4, 5))
            self.assertEqual(task.cfg.family, "linear_exp")
            b_match = trainer.b_match[task.cfg.n_nodes]
            self.assertEqual(task.budget, int(round(b_match)))
        late = trainer.training_tasks(200, 0.9)
        trainer.close()
        self.assertEqual(trainer.current_task, "curriculum_4")
        self.assertTrue(all(6 <= task.cfg.n_nodes <= 10 for task in late))
        self.assertIn("nonlinear", {task.cfg.family for task in late})


def _independent_trainer(out_dir: str, *, null_reward: bool) -> ttrain._Trainer:
    """
    Build a trainer with independent random streams and one validation graph.

    :param out_dir: output directory
    :param null_reward: whether decoder rewards are null-control noise
    :return: trainer
    """
    cfg = ttrain.TrainConfig(
        seed=7,
        eval_graphs=1,
        null_reward=null_reward,
        rng_streams="independent",
    )
    trainer = ttrain._Trainer(cfg, out_dir)
    return trainer


class Test_random_streams(hunitest.TestCase):
    """
    Check the legacy and independent random streams of training.
    """

    def test1(self) -> None:
        """
        Legacy streams draw what the code drew before the option existed.

        The values were printed by the code before the option existed,
        including the shift that two null rewards cause in the graphs drawn
        after them.
        """
        # Prepare inputs.
        trainer = _make_trainer("main", self.get_scratch_space(), 1.0)
        # Run test.
        first = trainer.training_tasks(4, 0.0)
        score_fn = ttrain._null_score_fn(trainer.null_rng)
        null = [round(score_fn(None), 6) for _ in range(2)]
        after = trainer.training_tasks(2, 0.0)
        trainer.close()
        # Check outputs.
        actual = [
            [(t.seed, t.budget, t.cfg.n_nodes) for t in first],
            null,
            [(t.seed, t.budget, t.cfg.n_nodes) for t in after],
        ]
        expected = (
            "[[(944904955, 65, 7), (625095466, 57, 7), (833651021, 30, 8), "
            "(225207189, 44, 6)], [-0.005265, -0.821228], "
            "[(131440720, 34, 7), (797069428, 30, 8)]]"
        )
        self.assert_equal(str(actual), expected)

    def test2(self) -> None:
        """
        Independent streams: null rewards leave the task stream unchanged.

        Only the null-reward arm draws a null reward between its two batches
        of tasks; both arms draw the same tasks.
        """
        # Run test.
        draws = []
        for null_reward in (False, True):
            out_dir = os.path.join(self.get_scratch_space(), str(null_reward))
            trainer = _independent_trainer(out_dir, null_reward=null_reward)
            trainer.lineage = "A"
            trainer.start_phase("B")
            tasks = trainer.training_tasks(3, 0.0)
            if null_reward:
                # A null reward draws from its own generator.
                ttrain._null_score_fn(trainer.null_rng)(None)
            tasks += trainer.training_tasks(3, 0.0)
            trainer.close()
            draws.append([(t.seed, t.budget) for t in tasks])
        # Check outputs.
        self.assertEqual(draws[0], draws[1])

    def test3(self) -> None:
        """
        Independent streams: a phase after a checkpoint does not redraw it.
        """
        # Prepare inputs.
        out_dir = self.get_scratch_space()
        trainer = _independent_trainer(out_dir, null_reward=False)
        # Run test.
        trainer.start_phase("A")
        phase_a = [t.seed for t in trainer.training_tasks(20, 0.0)]
        trainer.close()
        # A new run started from the phase-A checkpoint, in its own folder.
        trainer = _independent_trainer(
            os.path.join(out_dir, "from_a"), null_reward=False
        )
        trainer.lineage = "A"
        trainer.start_phase("B")
        phase_b = [t.seed for t in trainer.training_tasks(20, 0.0)]
        trainer.close()
        # Check outputs.
        self.assertEqual(trainer.lineage, "AB")
        self.assertFalse(set(phase_a) & set(phase_b))

    def test4(self) -> None:
        """
        A checkpoint without recorded phases loads; its lineage is "?".
        """
        # Prepare inputs.
        out_dir = self.get_scratch_space()
        trainer = _independent_trainer(out_dir, null_reward=False)
        path = os.path.join(out_dir, "old.pt")
        torch.save(
            {
                "state_dict": trainer.policy.state_dict(),
                "config": {"hidden": trainer.cfg.hidden},
                "feature_schema": tfeat.schema_hash(trainer.cfg.toolset),
            },
            path,
        )
        # Run test.
        ttrain.load_init_checkpoint(trainer, path)
        trainer.start_phase("B")
        trainer.close()
        # Check outputs.
        self.assertEqual(trainer.lineage, "?B")
        with open(os.path.join(out_dir, "train_log.jsonl")) as file:
            events = [json.loads(line)["event"] for line in file]
        self.assertIn("init", events)


class Test_noise_schedule(hunitest.TestCase):
    """
    The noise-level arms play the same graphs in different orders.
    """

    def _schedules(self, root: str) -> dict:
        """
        Draw phase B's schedule of each mode for one seed and lineage.
        """
        schedules = {}
        for mode in ttrain.NOISE_MODES:
            cfg = ttrain.TrainConfig(
                seed=3,
                train_task=mode,
                rng_streams="independent",
                eval_graphs=0,
                dec_iters=8,
                dec_graphs=4,
            )
            trainer = ttrain._Trainer(cfg, os.path.join(root, mode))
            trainer.lineage = "A"
            trainer.start_phase("B")
            tasks = []
            for _ in range(cfg.dec_iters):
                tasks += trainer.training_tasks(cfg.dec_graphs, 0.0)
            trainer.close()
            schedules[mode] = (list(trainer.schedule), tasks)
        return schedules

    def test1(self) -> None:
        """
        Same multiset in every mode; a quarter per level; progressive order.
        """
        # Run test.
        schedules = self._schedules(self.get_scratch_space())
        # Check outputs.
        progressive, tasks = schedules["noise_v1_progressive"]
        shuffled, _ = schedules["noise_v1_shuffled"]
        mix, _ = schedules["noise_v1_mix"]
        self.assertEqual(sorted(progressive), sorted(shuffled))
        self.assertEqual(shuffled, mix)
        self.assertNotEqual(progressive, shuffled)
        levels = [entry[1] for entry in progressive]
        self.assertEqual(levels, sorted(levels))
        self.assertEqual([levels.count(k) for k in (1, 2, 3, 4)], [8] * 4)
        # The tasks follow the schedule: the first quarter is level 1.
        shares = [task.cfg.noise_share for task in tasks]
        self.assertEqual(shares[:8], [tsets.NOISE_GRID_V1[0]] * 8)
        self.assertEqual(shares[-8:], [tsets.NOISE_GRID_V1[3]] * 8)
        seeds = [entry[0] for entry in progressive]
        self.assertEqual([task.seed for task in tasks], seeds)

    def test2(self) -> None:
        """
        The schedule needs independent streams and is exhausted exactly.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            legacy = ttrain.TrainConfig(
                train_task="noise_v1_shuffled", eval_graphs=0
            )
            ttrain._Trainer(legacy, self.get_scratch_space())
        cfg = ttrain.TrainConfig(
            train_task="noise_v1_shuffled",
            rng_streams="independent",
            eval_graphs=0,
            dec_iters=4,
            dec_graphs=2,
        )
        trainer = ttrain._Trainer(cfg, self.get_scratch_space())
        trainer.start_phase("B")
        for _ in range(4):
            trainer.training_tasks(2, 0.0)
        with self.assertRaises(AssertionError):
            trainer.training_tasks(2, 0.0)
        trainer.close()

    def test3(self) -> None:
        """
        The presets differ only in the order of the training graphs.
        """
        # Run test.
        bc = ttrain.PRESETS["noise_v1_bc"]
        progressive = ttrain.PRESETS["noise_v1_progressive"]
        shuffled = ttrain.PRESETS["noise_v1_shuffled"]
        # Check outputs.
        differ = {k for k in progressive if progressive[k] != shuffled.get(k)}
        self.assertEqual(differ, {"train_task"})
        for preset in (bc, progressive, shuffled):
            self.assertEqual(preset["rng_streams"], "independent")
            self.assertEqual(preset["eval_graphs"], 0)
            self.assertEqual(preset["final_eval_graphs"], 0)
        self.assertEqual(bc["phases"], "A")
        self.assertEqual(progressive["phases"], "BCD")

    def test4(self) -> None:
        """
        Every seed of a schedule is in the training range.
        """
        # Prepare inputs.
        rng = np.random.default_rng(0)
        shuffle_rng = np.random.default_rng(1)
        mode = "noise_v1_shuffled"
        # Run test.
        entries = ttrain.noise_schedule(rng, shuffle_rng, 40, 1.0, mode)
        # Check outputs.
        seeds = [seed for seed, _, _ in entries]
        self.assertLess(max(seeds), tsets.TRAIN_SEED_END)


class Test_validate_config(hunitest.TestCase):
    """
    Settings the RLOO baselines cannot use are refused.
    """

    def test1(self) -> None:
        """
        Every preset is valid; one sample or one rollout is refused.
        """
        # Run test and check outputs.
        for name in ttrain.PRESETS:
            ttrain.validate_config(ttrain.TrainConfig(**ttrain.PRESETS[name]))
        # The overrides of the documented short training command.
        ttrain._make_config(
            "spike", 0, ["bc_iters=5", "dec_iters=2", "tool_iters=1"]
        )
        for override in ("dec_samples=1", "tool_rollouts=1", "dec_graphs=0"):
            with self.assertRaises(AssertionError, msg=override):
                ttrain._make_config("m3_main", 0, [override])
        with self.assertRaises(AssertionError):
            ttrain._Trainer(
                ttrain.TrainConfig(dec_samples=1, eval_graphs=0),
                self.get_scratch_space(),
            )

    def test2(self) -> None:
        """
        The batched RLOO loss refuses a single sample per state.
        """
        # Prepare inputs.
        policy = tpolic.TukeyPolicy(hidden=8)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            trl.accumulate_decoder_rloo(
                policy, [], n_samples=1, generator=torch.Generator()
            )

    def test3(self) -> None:
        """
        An unknown learning-rate schedule is refused.
        """
        # Prepare inputs.
        cfg = ttrain.TrainConfig(lr_schedule="cosin")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            ttrain.validate_config(cfg)


class Test_make_config(hunitest.TestCase):
    """
    Build a run configuration from a preset and `--set` overrides.
    """

    def test1(self) -> None:
        """
        A boolean takes 1/true/yes or 0/false/no; a typo is refused.
        """
        # Prepare inputs.
        preset = "m3_main"
        # Run test and check outputs.
        cfg = ttrain._make_config(preset, 0, ["shaping=No"])
        self.assertFalse(cfg.shaping)
        with self.assertRaises(AssertionError):
            ttrain._make_config(preset, 0, ["shaping=Flase"])

    def test2(self) -> None:
        """
        The seed is refused as an override: it is passed with `--seed`.
        """
        # Prepare inputs.
        overrides = ["seed=3"]
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            ttrain._make_config("spike", 0, overrides)

    def test3(self) -> None:
        """
        `shaping=false` turns shaping off and `shaping=true` turns it on.
        """
        # Prepare inputs.
        # Shaping is on in `m3_main` and off in `m3_no_shaping`.
        off_override = ["shaping=false"]
        on_override = ["shaping=true"]
        # Run test.
        off = ttrain._make_config("m3_main", 0, off_override)
        on = ttrain._make_config("m3_no_shaping", 0, on_override)
        # Check outputs.
        self.assertEqual((off.shaping, on.shaping), (False, True))


def _tiny_trainer(out_dir: str) -> ttrain._Trainer:
    """
    Build the trainer of a tiny run, without evaluation.

    Hidden size 8, 2 graphs per iteration and 1 iteration per phase.

    :param out_dir: output directory
    :return: trainer
    """
    cfg = ttrain.TrainConfig(
        seed=7,
        hidden=8,
        bc_iters=1,
        bc_graphs=2,
        dec_iters=1,
        dec_graphs=2,
        dec_samples=2,
        tool_iters=1,
        tool_graphs=2,
        tool_rollouts=2,
        tool_samples=2,
        refresh_iters=1,
        budget_frac_max=0.2,
        eval_graphs=0,
    )
    trainer = ttrain._Trainer(cfg, out_dir)
    return trainer


def _changed_modules(
    before: Dict[str, torch.Tensor], policy: tpolic.TukeyPolicy
) -> List[str]:
    """
    Name the policy's top-level modules with a parameter that changed.

    :param before: the policy's `state_dict()`, copied before training
    :param policy: the policy after training
    :return: module names, e.g. "value_head", sorted
    """
    changed = {
        key.split(".")[0]
        for key, value in policy.state_dict().items()
        if not torch.equal(value, before[key])
    }
    return sorted(changed)


class Test_Trainer(hunitest.TestCase):
    """
    Check the trainer's run folder, phases, checkpoints and budgets.
    """

    def _changed_by(self, phase: str) -> List[str]:
        """
        Run one phase of a tiny run alone and name the modules it changed.

        :param phase: phase letter
        :return: changed top-level modules, sorted
        """
        trainer = _tiny_trainer(self.get_scratch_space())
        before = {k: v.clone() for k, v in trainer.policy.state_dict().items()}
        trainer.start_phase(phase)
        getattr(trainer, "phase_" + phase.lower())()
        trainer.close()
        changed = _changed_modules(before, trainer.policy)
        return changed

    def test1(self) -> None:
        """
        A folder that already holds a training log is refused.
        """
        # Prepare inputs.
        out_dir = self.get_scratch_space()
        _make_trainer("main", out_dir, 1.0).close()
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            _make_trainer("main", out_dir, 1.0)
        self.assertIn("already holds a training run", str(context.exception))

    def test2(self) -> None:
        """
        Phase B alone trains the decoder and nothing else.
        """
        # Run test and check outputs.
        self.assertEqual(
            self._changed_by("B"),
            ["decoder_encoder", "edge_score", "node_score"],
        )

    def test3(self) -> None:
        """
        Phase C trains the tool tower and the value head, not the decoder.
        """
        # Run test and check outputs.
        self.assertEqual(
            self._changed_by("C"), ["tool_encoder", "tool_head", "value_head"]
        )

    def test4(self) -> None:
        """
        A saved Milestone 4 policy loads with the same weights and tool set.
        """
        # Prepare inputs.
        out_dir = self.get_scratch_space()
        cfg = ttrain.TrainConfig(hidden=8, toolset="m4", eval_graphs=0)
        trainer = ttrain._Trainer(cfg, out_dir)
        # Run test.
        trainer.save("policy.pt")
        trainer.close()
        policy, _ = tpolic.load_checkpoint(os.path.join(out_dir, "policy.pt"))
        # Check outputs.
        self.assertEqual(policy.toolset, "m4")
        saved = trainer.policy.state_dict()
        loaded = policy.state_dict()
        self.assertEqual(sorted(loaded), sorted(saved))
        for key, value in saved.items():
            self.assertTrue(torch.equal(loaded[key], value), msg=key)

    def test5(self) -> None:
        """
        Evaluation budgets are `eval_budget_frac` x B_match(d), rounded.
        """
        # Prepare inputs.
        cfg = ttrain.TrainConfig(eval_graphs=3, eval_budget_frac=0.5)
        # Run test.
        trainer = ttrain._Trainer(cfg, self.get_scratch_space())
        trainer.close()
        # Check outputs.
        # The first 3 `V_main` graphs have 7, 7 and 6 variables; B_match is 73
        # for 7 and 50 for 6; round(36.5) is 36.
        budgets = [task.budget for task in trainer.eval_tasks]
        self.assertEqual(budgets, [36, 36, 25])

    def test6(self) -> None:
        """
        Phase D alone trains the decoder and nothing else.
        """
        # Run test and check outputs.
        self.assertEqual(
            self._changed_by("D"),
            ["decoder_encoder", "edge_score", "node_score"],
        )

    def test7(self) -> None:
        """
        Phase A trains both towers: the tool choices and the decoder.

        The value head has no behaviour-cloning target and is left as it is.
        """
        # Run test and check outputs.
        self.assertEqual(
            self._changed_by("A"),
            [
                "decoder_encoder",
                "edge_score",
                "node_score",
                "tool_encoder",
                "tool_head",
            ],
        )


class Test_load_init_checkpoint(hunitest.TestCase):
    """
    Start a run from a saved policy's weights.
    """

    def test1(self) -> None:
        """
        A checkpoint with another hidden size is refused.
        """
        # Prepare inputs.
        out_dir = self.get_scratch_space()
        trainer = _make_trainer("main", out_dir, 1.0)
        path = os.path.join(out_dir, "small.pt")
        policy = tpolic.TukeyPolicy(hidden=8)
        torch.save(
            {
                "state_dict": policy.state_dict(),
                "config": {"hidden": 8},
                "feature_schema": tfeat.schema_hash(trainer.cfg.toolset),
            },
            path,
        )
        # Run test.
        with self.assertRaises(AssertionError) as context:
            ttrain.load_init_checkpoint(trainer, path)
        trainer.close()
        # Check outputs.
        self.assertIn("another hidden size", str(context.exception))

    def test2(self) -> None:
        """
        A run started from a checkpoint takes over the phases it records.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        cfg = ttrain.TrainConfig(hidden=8, eval_graphs=0)
        first = ttrain._Trainer(cfg, os.path.join(root, "first"))
        first.lineage = "AB"
        first.save("policy_after_B.pt")
        first.close()
        path = os.path.join(root, "first", "policy_after_B.pt")
        trainer = ttrain._Trainer(cfg, os.path.join(root, "second"))
        # Run test.
        ttrain.load_init_checkpoint(trainer, path)
        trainer.close()
        # Check outputs.
        self.assertEqual(trainer.lineage, "AB")


class Test_tukey_train_py(hunitest.TestCase):
    """
    End-to-end tests of the `tukey_train.py` executable.
    """

    def _assert_refused(self, args: List[str], reason: str) -> None:
        """
        Run a dry run of `tukey_train.py` and expect a refusal.

        :param args: command-line arguments, without `--dst_dir`
        :param reason: text the refusal message must contain
        """
        dst_dir = os.path.join(self.get_scratch_space(), "run")
        argv = ["tukey_train.py", "--dst_dir", dst_dir, "--dry_run"] + args
        parser = ttrain._parse()
        with umock.patch("sys.argv", argv):
            with self.assertRaises(AssertionError) as context:
                ttrain._main(parser)
        self.assertIn(reason, str(context.exception))
        self.assertFalse(os.path.exists(dst_dir))

    def test1(self) -> None:
        """
        Test that `--dry_run` checks the settings and creates no output dir.
        """
        # Prepare inputs.
        dst_dir = os.path.join(self.get_scratch_space(), "spike_seed0")
        argv = ["tukey_train.py", "--preset", "spike", "--dst_dir", dst_dir]
        parser = ttrain._parse()
        # Run test.
        with umock.patch("sys.argv", argv + ["--dry_run"]):
            ttrain._main(parser)
        # Check outputs.
        self.assertFalse(os.path.exists(dst_dir))

    def test2(self) -> None:
        """
        Test that a preset whose evaluation set has no manifest is refused.
        """
        # Prepare inputs.
        args = ["--preset", "m4_curriculum"]
        # Run test and check outputs.
        self._assert_refused(args, "arrive with later PRs")

    def test3(self) -> None:
        """
        Test that missing matched budgets are refused.
        """
        # Prepare inputs.
        absent = os.path.join(self.get_scratch_space(), "absent.json")
        args = ["--preset", "spike", "--set", f"b_match_path={absent}"]
        # Run test and check outputs.
        self._assert_refused(args, "Missing matched budgets")

    def test4(self) -> None:
        """
        Test that a missing start checkpoint is refused.
        """
        # Prepare inputs.
        absent = os.path.join(self.get_scratch_space(), "absent.pt")
        args = ["--preset", "spike_null", "--init_checkpoint", absent]
        # Run test and check outputs.
        self._assert_refused(args, "Missing start checkpoint")

    def test5(self) -> None:
        """
        Test that phases without BC and without a start checkpoint warn.
        """
        # Prepare inputs.
        dst_dir = os.path.join(self.get_scratch_space(), "null")
        argv = ["tukey_train.py", "--preset", "spike_null"]
        argv += ["--dst_dir", dst_dir, "--dry_run"]
        parser = ttrain._parse()
        # Run test.
        with umock.patch("sys.argv", argv):
            with self.assertLogs(ttrain._LOG, level="WARNING") as logs:
                ttrain._main(parser)
        # Check outputs.
        self.assertIn("starts from a random policy", "\n".join(logs.output))
