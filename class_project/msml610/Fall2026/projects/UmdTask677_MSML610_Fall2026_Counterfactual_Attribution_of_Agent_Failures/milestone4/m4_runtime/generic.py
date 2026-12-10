"""
Run any board environment through the M1 recording agent.

`caaf_agent`'s four operations are chess-specific in four places: the
environment class, the environment rebuilt from a checkpoint, the step limit
and the referee. A `Family` supplies those four plus its harness record; the
functions here reuse `RecordingAgent`, `Store`, `Tape` and M3's `TransferModel`
unchanged, and edit none of the `caaf_*` modules:
- `run_task`: a new game (root branch) and checkpoint 0
- `fork`: a new branch from a checkpoint (`free`, `replay` or `force`)
- `fork_transfer`: a new branch with an explicit model policy and an arm,
  `keep_original_reply` (the original reply is forced once) or `redecide_reply`
- `run_to_end`: play until the game ends or a limit is hit, then referee it

A board's output must print `caaf_chess.GAME_OVER` when the game ends, since
the recording agent stops on that line.

Import as:

import m4_runtime.generic as m4gene
"""

import copy
import dataclasses
import json
import logging
import os
import pathlib
from typing import Any, Callable, Dict, Optional

import yaml

import m4_runtime.offline as m4offl

# mini-swe-agent loads a `.env` from its global config folder at import; point
# it at an empty, gitignored folder so no credential is ever loaded from there.
_SETTINGS = m4offl.ROOT / ".offline_settings"
_SETTINGS.mkdir(exist_ok=True)
(_SETTINGS / ".env").touch()
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(_SETTINGS)
os.environ["MSWEA_SILENT_STARTUP"] = "1"

import caaf_agent as cagent  # noqa: E402
import caaf_store as cstore  # noqa: E402
import m3_runtime.policies as m3poli  # noqa: E402
import m3_runtime.transfer as m3tran  # noqa: E402

_LOG = logging.getLogger(__name__)

ARMS = ("keep_original_reply", "redecide_reply")


# #############################################################################
# Family
# #############################################################################


@dataclasses.dataclass(frozen=True)
class Family:
    """
    What a task family supplies to the generic operations.

    - `new_env(task)`: a fresh environment for a task
    - `env_from_state(state)`: an environment rebuilt from a saved environment
      state, before `restore()` loads and verifies that state
    - `step_limit(task, config)`: the absolute step limit of a new game
    - `referee(game)`: the outcome fields of a game record; must contain `won`
    - `harness(config)`: the harness record kept in every checkpoint
    - `run_info(task)`: extra fields for the run record (e.g., data hashes)
    """

    name: str
    new_env: Callable[[Dict], Any]
    env_from_state: Callable[[bytes], Any]
    step_limit: Callable[[Dict, Dict], int]
    referee: Callable[[Dict], Dict]
    harness: Callable[[Dict], Dict]
    run_info: Callable[[Dict], Dict]


def load_config(path: pathlib.Path) -> Dict:
    """
    Read an agent configuration file.

    :param path: YAML file
    :return: configuration
    """
    config: Dict = yaml.safe_load(pathlib.Path(path).read_text())
    return config


def policy_model(config: Dict, policy_key: str) -> m3tran.TransferModel:
    """
    Build a model for a pinned policy, with no transport installed.

    The policy's sampling replaces the configuration's: they are never merged.
    Until `guarded_query` is set, every query raises `LiveExecutionDisabled`.

    :param config: agent configuration (its `model` block gives the templates)
    :param policy_key: key in `m3_runtime.policies.POLICIES`
    :return: model
    """
    policy = m3poli.policy_for(policy_key)
    keys = ("observation_template", "format_error_template", "set_cache_control")
    extra = {k: config["model"][k] for k in keys if k in config["model"]}
    model = m3tran.TransferModel(
        model_name=policy.model,
        model_kwargs=policy.sampling(),
        cost_tracking="ignore_errors",
        **extra,
    )
    return model


def _recording_agent(
    model: cagent.CaafModel,
    env: Any,
    store: cstore.Store,
    run_id: str,
    branch_id: str,
    agent_cfg: Dict,
    harness: Dict,
    overrides: Optional[Dict],
) -> cagent.RecordingAgent:
    agent = cagent.RecordingAgent(
        model,
        env,
        store=store,
        run_id=run_id,
        branch_id=branch_id,
        overrides=overrides,
        harness=harness,
        **agent_cfg,
    )
    return agent


def _restored_env(family: Family, store: cstore.Store, snap: Dict) -> Any:
    state = store.get_blob("env", snap["env_hash"])
    env = family.env_from_state(state)
    env.restore(state, snap["env_hash"])
    return env


# #############################################################################
# Operations
# #############################################################################


def run_task(
    store: cstore.Store,
    family: Family,
    task: Dict,
    *,
    config: Dict,
    model: Optional[cagent.CaafModel] = None,
    job_id: str = "",
    label: str = "",
    overrides: Optional[Dict] = None,
) -> cagent.Branch:
    """
    Start a new game (root branch) and take checkpoint 0.

    Call `run_to_end()` to play it.

    :param store: checkpoint store
    :param family: task family
    :param task: the family's task record
    :param config: agent configuration
    :param model: model to use; default `caaf_agent.make_model(config["model"])`
    :param job_id: job identity, recorded on the run and the root branch
    :param label: free-text run label
    :param overrides: call index -> {"content", "source"}, as in M1
    :return: the new branch, before any model call
    """
    harness = family.harness(config)
    run_id = store.new_run(
        {
            "label": label,
            "job_id": job_id,
            "family": family.name,
            "task": task,
            "config": config,
            "harness": harness,
            **family.run_info(task),
        }
    )
    intervention = {"type": "root"}
    if job_id:
        intervention["job_id"] = job_id
    branch_id = store.new_branch(run_id, intervention=intervention)
    env = family.new_env(task)
    board = env.execute({"command": "play show"})["output"]
    agent_cfg = dict(config["agent"])
    agent_cfg["step_limit"] = family.step_limit(task, config)
    if model is None:
        model = cagent.make_model(config["model"])
    agent = _recording_agent(
        model, env, store, run_id, branch_id, agent_cfg, harness, overrides
    )
    snap0 = agent.start(
        task=config["task_template"].strip() + "\n\n" + board.strip()
    )
    branch = cagent.Branch(
        store, agent, env, run_id, branch_id, {"snapshot0": snap0["id"]}
    )
    return branch


def fork(
    store: cstore.Store,
    family: Family,
    snapshot_id: str,
    *,
    config: Dict,
    intervention: Optional[Dict] = None,
) -> cagent.Branch:
    """
    Start a new branch from a checkpoint with the checkpoint's own model.

    Same as `caaf_agent.fork()`, with the environment rebuilt by the family.

    :param store: checkpoint store
    :param family: task family
    :param snapshot_id: checkpoint to start from
    :param config: agent configuration
    :param intervention: `free` (default), `replay` or `force`, as in M1
    :return: the new branch, verified against the checkpoint
    """
    intervention = intervention or {"type": "free"}
    snap = store.snapshot(snapshot_id)
    ctx = json.loads(store.get_blob("context", snap["context_hash"]))
    overrides = {}
    if intervention["type"] == "replay":
        src = intervention["source_branch"]
        calls = {
            e["step"]: e
            for e in store.read_tape(src)
            if e["kind"] == "model_call"
        }
        for k in intervention["steps"]:
            overrides[k] = {
                "content": calls[k]["response"]["content"],
                "source": f"tape:{src}:{k}",
            }
    elif intervention["type"] == "force":
        overrides[intervention["step"]] = {
            "content": intervention["content"],
            "source": "forced",
        }
    elif intervention["type"] != "free":
        raise ValueError(f"Unknown intervention '{intervention['type']}'")
    branch_id = store.new_branch(
        snap["run_id"],
        parent_snapshot_id=snapshot_id,
        fork_step=snap["step"],
        intervention=intervention,
    )
    env = _restored_env(family, store, snap)
    harness = {k: v for k, v in ctx["harness"].items() if k != "mini_swe_agent"}
    model_cfg = {
        **config["model"],
        "model_name": ctx["model"]["name"],
        "model_kwargs": {
            **config["model"]["model_kwargs"],
            **ctx["model"]["sampling"],
        },
    }
    model_cfg.pop("budget", None)
    agent = _recording_agent(
        cagent.make_model(model_cfg),
        env,
        store,
        snap["run_id"],
        branch_id,
        ctx["agent_config"],
        harness,
        overrides,
    )
    agent.restore_context(ctx)
    agent.last_snapshot_id = snapshot_id
    if cstore.sha256(cstore.canonical(agent.context())) != snap["context_hash"]:
        agent.tape.close()
        raise RuntimeError("Restored context does not match the checkpoint")
    info = {
        "parent": snapshot_id,
        "env_verified": True,
        "context_verified": True,
    }
    branch = cagent.Branch(store, agent, env, snap["run_id"], branch_id, info)
    return branch


def fork_transfer(
    store: cstore.Store,
    family: Family,
    snapshot_id: str,
    *,
    config: Dict,
    policy_key: str,
    job_id: str,
    arm: str = "redecide_reply",
    source_branch_id: Optional[str] = None,
) -> cagent.Branch:
    """
    Start a new branch from a checkpoint with an explicit model policy.

    Same checks as `m3_runtime.transfer.fork_transfer()`, with the environment
    rebuilt by the family. No transport is installed: set
    `branch.agent.model.guarded_query` before `run_to_end()`.

    :param store: checkpoint store
    :param family: task family
    :param snapshot_id: checkpoint before the decision
    :param config: agent configuration (templates only; sampling is the
        policy's)
    :param policy_key: key in `m3_runtime.policies.POLICIES`
    :param job_id: job identity, recorded on the branch
    :param arm: `keep_original_reply` or `redecide_reply`
    :param source_branch_id: branch whose recorded reply the keep arm forces
    :return: the new branch, with its first checkpoint taken
    """
    policy = m3poli.policy_for(policy_key)
    if arm not in ARMS or not job_id:
        raise ValueError("An explicit arm and job identity are required")
    snap = store.snapshot(snapshot_id)
    ctx = json.loads(store.get_blob("context", snap["context_hash"]))
    counters = ctx["counters"]
    if (
        ctx["messages"][-1]["role"] == "exit"
        or counters["n_calls"] >= counters["step_limit"]
    ):
        raise ValueError("Cannot fork a terminal or exhausted decision boundary")
    env = _restored_env(family, store, snap)
    if env.game["status"] != "ongoing":
        raise ValueError("Cannot fork a finished game")
    overrides = {}
    forced_sha = None
    if arm == "keep_original_reply":
        if not source_branch_id:
            raise ValueError(
                "The keep arm requires the original recorded branch"
            )
        tape = store.read_tape(source_branch_id)
        if not cstore.verify_tape(tape):
            raise ValueError("Original tape does not verify")
        step = counters["n_calls"] + 1
        matches = [
            e for e in tape if e["kind"] == "model_call" and e["step"] == step
        ]
        if len(matches) != 1 or matches[0]["request"][
            "input_hash"
        ] != m3tran.visible_hash(ctx["messages"]):
            raise ValueError(
                "Original reply is not from this API-visible prefix"
            )
        parents = [
            s for s in store.snapshots(source_branch_id) if s["step"] == step - 1
        ]
        if not parents or parents[0]["env_hash"] != snap["env_hash"]:
            raise ValueError("Original reply is not from this board state")
        text = matches[0]["response"]["content"]
        overrides[step] = {"content": text, "source": "forced"}
        forced_sha = cstore.sha256(text.encode())
    model = policy_model(config, policy_key)
    intervention = {
        "type": "cross_model_policy",
        "schema": "caaf.m4.transfer/1",
        "family": family.name,
        "job_id": job_id,
        "arm": arm,
        "source_model": ctx["model"]["name"],
        "source_sampling": ctx["model"]["sampling"],
        "target_model": policy.model,
        "target_policy": policy.key,
        "target_sampling": policy.sampling(),
        "policy_sha256": policy.fingerprint,
        "parent_context_sha256": snap["context_hash"],
        "parent_env_sha256": snap["env_hash"],
        "visible_prefix_sha256": m3tran.visible_hash(ctx["messages"]),
        "source_branch_id": source_branch_id,
        "forced_reply_sha256": forced_sha,
    }
    branch_id = store.new_branch(
        snap["run_id"],
        parent_snapshot_id=snapshot_id,
        fork_step=snap["step"],
        intervention=intervention,
    )
    harness = {k: v for k, v in ctx["harness"].items() if k != "mini_swe_agent"}
    agent = _recording_agent(
        model,
        env,
        store,
        snap["run_id"],
        branch_id,
        ctx["agent_config"],
        harness,
        overrides,
    )
    agent.restore_context(ctx)
    restored = agent.context()
    for key in set(ctx) | set(restored):
        if key != "model" and cstore.canonical(
            restored.get(key)
        ) != cstore.canonical(ctx.get(key)):
            agent.tape.close()
            raise RuntimeError(f"Non-policy checkpoint field changed: {key}")
    if (
        agent.model.config.model_name != policy.model
        or agent.sampling() != policy.sampling()
    ):
        agent.tape.close()
        raise RuntimeError("Requested target policy did not survive restoration")
    if (
        m3tran.visible_hash(agent.messages)
        != intervention["visible_prefix_sha256"]
        or cstore.sha256(env.state()) != snap["env_hash"]
    ):
        agent.tape.close()
        raise RuntimeError("Transfer changed the saved prefix or board")
    agent.last_snapshot_id = snapshot_id
    initial = agent.take_snapshot()
    info = {
        "parent": snapshot_id,
        "snapshot0": initial["id"],
        "env_verified": True,
        "visible_context_verified": True,
        "model_change_explicit": True,
        "intervention": intervention,
    }
    branch = cagent.Branch(store, agent, env, snap["run_id"], branch_id, info)
    return branch


def run_to_end(
    branch: cagent.Branch,
    family: Family,
    *,
    stop_after_calls: Optional[int] = None,
) -> Dict:
    """
    Play until the game ends or a limit is hit; return the outcome.

    :param branch: branch from `run_task()`, `fork()` or `fork_transfer()`
    :param family: the branch's task family
    :param stop_after_calls: pause after this many calls (replay checks)
    :return: outcome: the agent's counters plus the family referee's fields
    """
    branch.agent.stop_after_calls = stop_after_calls
    exit_info = branch.agent.loop()
    game = copy.deepcopy(branch.env.game)
    ref = family.referee(game)
    outcome = {
        "won": ref["won"],
        "status": game["status"],
        "exit_status": exit_info.get("exit_status"),
        "n_calls": branch.agent.n_calls,
        "cost_usd": round(branch.agent.cost, 6),
        "last_snapshot": branch.agent.last_snapshot_id,
        **{k: v for k, v in ref.items() if k != "won"},
    }
    status = "paused" if stop_after_calls else "finished"
    branch.store.finish_branch(branch.branch_id, status, outcome)
    _LOG.debug("Branch %s: %s", branch.branch_id, outcome["status"])
    return outcome
