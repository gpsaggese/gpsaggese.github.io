"""
Run a frozen M4 stage: whole games and forks, in three modes.

Modes:
- `preflight`: build and verify every job's branch, then close it without a
  model call; zero API calls, no credential read, network blocked
- `dryrun`: play every job to the end through the real transport and ledger
  code (`m3_runtime.transport`, `m3_runtime.budget`) with a mocked provider;
  network blocked; store and ledger in a temporary folder
- `live`: the real provider; needs the frozen design unchanged, an approved cap
  in the manifest, the key in the environment and a clean ledger reconciliation

Job kinds:
- `game`: a new game from a task (`generic.run_task`)
- `fork`: a continuation from a checkpoint, arm `keep_original_reply` or
  `redecide_reply` (`generic.fork_transfer`)

Crash safety (live):
- after every job, results, progress and the interrupted list are written to a
  temporary file, fsynced, renamed, and the folder fsynced
- before any request, `reconcile()` compares the ledger with the records: a job
  with ledger rows but no record, or a reservation never settled, stops the
  run, so a lost record is never paid for twice
- every attempt is logged (fsynced) when it starts and when it ends; a job
  whose last attempt was stopped by another job's failure is rerun from the
  start on resume, and its earlier requests stay in the ledger

Import as:

import m4_runtime.stage as m4stag
"""

import dataclasses
import datetime
import gzip
import functools
import hashlib
import json
import logging
import os
import pathlib
import concurrent.futures
import random
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import m4_runtime.offline as m4offl
import m4_runtime.generic as m4gene  # noqa: I001  (sets mini-swe-agent paths)

# `m2_runtime.compact_store` (read-only use), after the M3 and project paths.
if str(m4offl.M2_DIR) not in sys.path:
    sys.path.append(str(m4offl.M2_DIR))

import caaf_chess as cchess
import caaf_store as cstore
import chess
import chess_scaffold.scaffold as chscaf
import m3_runtime.budget as m3budg
import m3_runtime.policies as m3poli
import m3_runtime.transfer as m3tran
import m3_runtime.transport as m3trsp
import m2_runtime.compact_store as m2cost  # noqa: E402
import m4_runtime.chess_family as m4chfa
import m4_runtime.policies_m4 as m4poli  # noqa: F401  (adds H5_64K)
import m4_runtime.ratelimit_log as m4rlog
import sokoban.board as sboard
import sokoban_lite.capped as sokcap
import sokoban_lite.family as sokfam
import sokoban_lite.plan as sokpla

_LOG = logging.getLogger(__name__)

SCHEMA = "caaf.m4.stage/1"
MODES = ("preflight", "dryrun", "live")
# Manifest fields that change after freezing; all others are the design.
UNFROZEN_FIELDS = ("status", "authorization", "mid_run_amendments")
APPROVER = "Aahan Rembersu (pays for API; agreed with Linu)"
# Code a stage runs on, hashed into its manifest and checked before every run.
SOURCES = {
    "milestone4/m4_runtime/generic.py": m4offl.ROOT / "m4_runtime/generic.py",
    "milestone4/m4_runtime/chess_family.py": m4offl.ROOT
    / "m4_runtime/chess_family.py",
    "milestone4/m4_runtime/stage.py": m4offl.ROOT / "m4_runtime/stage.py",
    "milestone4/m4_runtime/policies_m4.py": m4offl.ROOT
    / "m4_runtime/policies_m4.py",
    "milestone4/m4_runtime/ratelimit_log.py": m4offl.ROOT
    / "m4_runtime/ratelimit_log.py",
    "milestone4/sokoban_lite/family.py": m4offl.ROOT / "sokoban_lite/family.py",
    "milestone4/sokoban_lite/capped.py": m4offl.ROOT / "sokoban_lite/capped.py",
    "milestone4/chess_scaffold/scaffold.py": m4offl.ROOT
    / "chess_scaffold/scaffold.py",
    "milestone4/chess_scaffold/positions.py": m4offl.ROOT
    / "chess_scaffold/positions.py",
    "milestone4/sokoban_lite/plan.py": m4offl.ROOT / "sokoban_lite/plan.py",
    "milestone4/scripts/run_m4_stage.py": m4offl.ROOT
    / "scripts/run_m4_stage.py",
    "milestone4/scripts/launch_m4_stage.sh": m4offl.ROOT
    / "scripts/launch_m4_stage.sh",
    "milestone3/m3_runtime/budget.py": m4offl.M3_DIR / "m3_runtime/budget.py",
    "milestone3/m3_runtime/policies.py": m4offl.M3_DIR
    / "m3_runtime/policies.py",
    "milestone3/m3_runtime/transfer.py": m4offl.M3_DIR
    / "m3_runtime/transfer.py",
    "milestone3/m3_runtime/transport.py": m4offl.M3_DIR
    / "m3_runtime/transport.py",
    "milestone3/sokoban/board.py": m4offl.M3_DIR / "sokoban/board.py",
    "milestone3/sokoban/solver.py": m4offl.M3_DIR / "sokoban/solver.py",
    "milestone3/sokoban/tasks.py": m4offl.M3_DIR / "sokoban/tasks.py",
    "caaf_agent.py": m4offl.PROJECT / "caaf_agent.py",
    "caaf_chess.py": m4offl.PROJECT / "caaf_chess.py",
    "caaf_store.py": m4offl.PROJECT / "caaf_store.py",
}
FAMILIES: Dict[str, Callable[[], m4gene.Family]] = {
    "sokoban": sokfam.family,
    "sokoban_cap5": functools.partial(sokcap.family, 5),
    "chess": m4chfa.family,
    "chess_scaffold": chscaf.family,
}


class StageRefused(RuntimeError):
    """A check before the first job failed: nothing was run."""


# #############################################################################
# Files
# #############################################################################


def save_json(path: pathlib.Path, payload: Any) -> None:
    """
    Write JSON crash-safely: temporary file, fsync, rename, folder fsync.

    :param path: destination
    :param payload: JSON value
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def design_sha256(manifest: Dict) -> str:
    """
    Hash the frozen design: the manifest without `UNFROZEN_FIELDS`.

    :param manifest: stage manifest
    :return: sha256
    """
    design = {k: v for k, v in manifest.items() if k not in UNFROZEN_FIELDS}
    digest = hashlib.sha256(m3poli.canonical(design)).hexdigest()
    return digest


def sources_sha256() -> Dict[str, str]:
    """
    Hash the code a stage runs on.

    :return: repository path -> sha256
    """
    hashes = {
        k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in SOURCES.items()
    }
    return hashes


def file_sha256(path: pathlib.Path) -> str:
    """
    Hash a file.

    :param path: file
    :return: sha256
    """
    digest = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    return digest


def freeze(
    stage_dir: pathlib.Path, manifest: Dict, *, replace_unrun: bool = False
) -> Dict:
    """
    Write a stage's manifest and its freeze record, once.

    :param stage_dir: stage folder
    :param manifest: manifest; `status` must be `FROZEN_AWAITING_CAP`
    :param replace_unrun: replace an earlier frozen manifest that never ran
        live (no ledger, no live results); the old design hash is recorded
    :return: freeze record
    """
    stage_dir = pathlib.Path(stage_dir)
    mpath, fpath = (
        stage_dir / "experiment_manifest.json",
        stage_dir / "freeze.json",
    )
    replaces = None
    if mpath.exists() or fpath.exists():
        ran = [
            p
            for p in ("ledger.sqlite", "results_live.json")
            if (stage_dir / p).exists()
        ]
        if not replace_unrun or ran:
            raise FileExistsError(
                f"Refusing to overwrite a frozen stage (live files: {ran})"
            )
        replaces = json.loads(fpath.read_text())["design_sha256"]
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("status") != "FROZEN_AWAITING_CAP"
    ):
        raise ValueError(
            "A new manifest must have this schema and await its cap"
        )
    auth = manifest["authorization"]
    if auth.get("authorized_usd") or auth.get("approved_by") != APPROVER:
        raise ValueError("A new manifest records the approver and no cap")
    record = {
        "design_sha256": design_sha256(manifest),
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "unfrozen_fields": list(UNFROZEN_FIELDS),
        "replaces_design_sha256": replaces,
    }
    save_json(mpath, manifest)
    save_json(fpath, record)
    return record


def load_stage(stage_dir: pathlib.Path) -> Dict:
    """
    Load a stage manifest and check it against its freeze record and files.

    :param stage_dir: stage folder
    :return: manifest
    :raises StageRefused: if the design, a configuration, the task file or
        the code changed since freezing
    """
    stage_dir = pathlib.Path(stage_dir)
    manifest = json.loads((stage_dir / "experiment_manifest.json").read_text())
    record = json.loads((stage_dir / "freeze.json").read_text())
    problems = []
    if manifest.get("schema") != SCHEMA:
        problems.append("schema")
    if design_sha256(manifest) != record["design_sha256"]:
        problems.append("design changed since freezing")
    for name, cfg in manifest["configs"].items():
        if file_sha256(m4offl.ROOT / cfg["path"]) != cfg["sha256"]:
            problems.append(f"config {name} changed")
    for name, ref in manifest.get("files", {}).items():
        if file_sha256(m4offl.ROOT / ref["path"]) != ref["sha256"]:
            problems.append(f"file {name} changed")
    now = sources_sha256()
    changed = [
        k for k, v in manifest["sources_sha256"].items() if now.get(k) != v
    ]
    if changed:
        problems.append(f"code changed: {changed}")
    if problems:
        raise StageRefused("; ".join(problems))
    return manifest


def live_cap_usd(manifest: Dict) -> float:
    """
    Return the approved cap, or refuse.

    :param manifest: stage manifest
    :return: cap in dollars
    :raises StageRefused: if the cap is missing or the record incomplete
    """
    auth = manifest["authorization"]
    cap = auth.get("authorized_usd")
    if manifest.get("status") != "FROZEN_AUTHORIZED":
        raise StageRefused("Status is not FROZEN_AUTHORIZED")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
        raise StageRefused(
            "authorization.authorized_usd is not set: paid execution refused"
        )
    if auth.get("approved_by") != APPROVER or not auth.get("authorized_on"):
        raise StageRefused("The approval record is incomplete")
    return float(cap)


# #############################################################################
# Ledger reconciliation
# #############################################################################


def ledger_rows(ledger: pathlib.Path) -> List[Dict]:
    """
    Read every request row of a ledger, read-only.

    :param ledger: ledger file
    :return: rows (job id, status, liability), [] if there is no ledger
    """
    if not pathlib.Path(ledger).exists():
        return []
    db = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)
    try:
        rows = [
            {"job_id": r[0], "status": r[1], "liability": r[2]}
            for r in db.execute("select job_id, status, liability from requests")
        ]
    finally:
        db.close()
    return rows


def reconcile(
    ledger: pathlib.Path, recorded: List[str], attempts: Dict[str, List[Dict]]
) -> List[Dict]:
    """
    Compare the ledger with the job records before a live run or resume.

    A job may have ledger rows without a record only if its last attempt ended
    as interrupted; otherwise its record was lost (a crash) and rerunning it
    would pay twice.

    :param ledger: ledger file
    :param recorded: job ids with a final record
    :param attempts: job id -> attempts, each with `ended` (None if the
        attempt never ended)
    :return: problems; empty means the run may start
    """
    rows = ledger_rows(ledger)
    problems = []
    for row in rows:
        if row["status"] == "reserved":
            problems.append(
                {
                    "job_id": row["job_id"],
                    "problem": "reservation never settled (crash during a request)",
                }
            )
    paid = sorted({r["job_id"] for r in rows} - set(recorded))
    for job_id in paid:
        last = (attempts.get(job_id) or [{}])[-1].get("ended")
        if last != "interrupted":
            problems.append(
                {
                    "job_id": job_id,
                    "problem": "ledger rows but no recorded result, and the "
                    "last attempt did not end as interrupted",
                }
            )
    return problems


# #############################################################################
# Stores
# #############################################################################


def _read_blob(root: pathlib.Path, kind: str, key: str) -> bytes:
    plain = root / "blobs" / kind / f"{key}.json"
    data = (
        plain.read_bytes()
        if plain.exists()
        else gzip.decompress(
            (root / "blobs" / kind / f"{key}.json.gz").read_bytes()
        )
    )
    if cstore.sha256(data) != key:
        raise ValueError(f"Blob {kind}/{key} is corrupt")
    return data


def seed_store(
    source: pathlib.Path, target: pathlib.Path, branches: List[str]
) -> Dict:
    """
    Copy root branches with their runs, checkpoints, blobs and tapes.

    The source is opened read-only and immutable; plain or gzipped blobs.

    :param source: store to copy from
    :param target: new store folder
    :param branches: root branch ids
    :return: counts copied
    """
    source, target = pathlib.Path(source), pathlib.Path(target)
    if (target / "manifest.sqlite").exists():
        raise FileExistsError("Refusing to overwrite a working store")
    src = sqlite3.connect(
        f"file:{source / 'manifest.sqlite'}?mode=ro&immutable=1", uri=True
    )
    src.row_factory = sqlite3.Row
    new = m2cost.CompactStore(target)
    counts = {"runs": 0, "branches": 0, "snapshots": 0}
    for bid in sorted(branches):
        branch = dict(
            src.execute(
                "select * from branches where branch_id=?", (bid,)
            ).fetchone()
        )
        if branch["parent_snapshot_id"] is not None:
            raise ValueError(f"{bid} is not a root branch")
        run = dict(
            src.execute(
                "select * from runs where run_id=?", (branch["run_id"],)
            ).fetchone()
        )
        for table, record in (("runs", run), ("branches", branch)):
            keys = list(record)
            new.db.execute(
                f"insert into {table} ({','.join(keys)}) values ({','.join('?' for _ in keys)})",
                [record[k] for k in keys],
            )
            counts[table] += 1
        for snap in src.execute(
            "select * from snapshots where branch_id=? order by seq", (bid,)
        ):
            record = dict(snap)
            for kind, key in (
                ("context", snap["context_hash"]),
                ("env", snap["env_hash"]),
            ):
                assert new.put_blob(kind, _read_blob(source, kind, key)) == key
            keys = list(record)
            new.db.execute(
                f"insert into snapshots ({','.join(keys)}) values ({','.join('?' for _ in keys)})",
                [record[k] for k in keys],
            )
            counts["snapshots"] += 1
        data = (source / "tapes" / f"{bid}.jsonl").read_bytes()
        if not cstore.verify_tape(
            [json.loads(x) for x in data.decode().splitlines()]
        ):
            raise ValueError(f"Tape of {bid} does not verify")
        dest = target / "tapes" / f"{bid}.jsonl"
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
        dest.chmod(0o444)
    if new.db.execute("pragma integrity_check").fetchone()[0] != "ok":
        raise RuntimeError("Seeded store fails its integrity check")
    new.db.close()
    src.close()
    return counts


def open_store(root: pathlib.Path) -> cstore.Store:
    """
    Open a stage store (gzipped blobs, one handle per job).

    :param root: store folder
    :return: store
    """
    store = m2cost.CompactStore(root)
    return store


# #############################################################################
# Mocked provider (dry runs and tests)
# #############################################################################


def mock_response(model: str, content: str) -> Any:
    """
    Build a provider response as litellm returns it, with fixed usage.

    :param model: policy model id
    :param content: reply text
    :return: `litellm.ModelResponse`
    """
    from litellm import ModelResponse

    response = ModelResponse(
        model=model.removeprefix("anthropic/"),
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        usage={
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "total_tokens": 1100,
        },
    )
    return response


def _reply(command: str) -> str:
    return f"THOUGHT: mocked reply.\n\n```mswea_bash_command\n{command}\n```"


def _best_chess_move(board: chess.Board) -> chess.Move:
    """Fastest tablebase win for White (KRvK), else the first legal move."""
    tb = cchess.tablebase()
    scored = []
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            key = (0, 0)
        elif board.is_stalemate() or board.is_insufficient_material():
            key = (2, 0)
        else:
            wdl = tb.probe_wdl(board)
            key = (0 if wdl == -2 else 1, abs(tb.probe_dtz(board)))
        board.pop()
        scored.append((key, move.uci(), move))
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[0][2]


class MockPlayer:
    """
    A deterministic mocked provider that reads the job's board.

    Style, from the job id's hash: `solve` plays well (optimal Sokoban steps,
    the fastest tablebase mate), `wander` plays the first or a random step. One
    job in four sends a malformed first reply (a format error). Under a cap on
    steps per command, `solve` first sends 6 steps (refused by the board), then
    chunks of at most the cap. In the chess scaffold arm, every fifth call
    from the third asks `play replies` about the move it would play.
    """

    def __init__(self, family_name: str, env: Any, job_id: str) -> None:
        self.family_name, self.env = family_name, env
        h = hashlib.sha256(job_id.encode()).digest()
        self.style = "solve" if h[0] % 2 == 0 else "wander"
        self.format_error_first = h[1] % 4 == 0
        self.rng = random.Random(h)
        self.calls = 0
        self.moves_sent = 0

    def _sokoban_command(self) -> str:
        game = self.env.game
        if self.style == "solve":
            plan = sokpla.optimal_plan(game)
            if plan:
                cap = getattr(self.env, "max_steps", None)
                n = 6 if cap is None or self.moves_sent == 0 else cap
                self.moves_sent += 1
                return f"play move {plan[:n]}"
        rows = tuple(game["level"])
        level = sboard.parse_level(rows)
        player, boxes, _ = sboard.position(game)
        free = [d for d in "UDLR" if sboard.step(level, player, boxes, d)]
        return f"play move {self.rng.choice(free)}"

    def _chess_command(self) -> str:
        board = cchess.board_of(self.env.game)
        if self.style == "solve":
            move = _best_chess_move(board)
        else:
            move = sorted(board.legal_moves, key=board.san)[0]
        return f"play move {board.san(move)}"

    def __call__(
        self, *, model: str, messages: List[Dict], **kwargs: Any
    ) -> Any:
        _ = messages, kwargs
        self.calls += 1
        if self.calls == 1 and self.format_error_first:
            content = "THOUGHT: mocked reply with no command block."
        elif self.calls % 5 == 2:
            content = _reply("play show")
        elif self.family_name.startswith("sokoban"):
            content = _reply(self._sokoban_command())
        elif self.family_name == chscaf.NAME and self.calls % 5 == 3:
            move = self._chess_command().replace("play move", "play replies", 1)
            content = _reply(move)
        else:
            content = _reply(self._chess_command())
        return mock_response(model, content)


# #############################################################################
# Jobs
# #############################################################################


@dataclasses.dataclass
class Context:
    """What every job of one run shares."""

    stage_dir: pathlib.Path
    manifest: Dict
    mode: str
    store_root: pathlib.Path
    budget: Optional[m3budg.Budget]
    completion: Optional[Callable[..., Any]]
    stopped: threading.Event
    configs: Dict[str, Dict]
    families: Dict[str, m4gene.Family]
    attempts: Dict[str, List[Dict]]
    attempts_path: pathlib.Path
    lock: threading.Lock

    def log_attempt(self, job_id: str, ended: Optional[str]) -> None:
        """
        Log an attempt's start (`ended=None`) or end, crash-safely.

        :param job_id: job
        :param ended: None at the start; `recorded` or `interrupted` at the end
        """
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        )
        with self.lock:
            if ended is None:
                self.attempts.setdefault(job_id, []).append(
                    {"started_utc": now, "ended": None}
                )
            else:
                last = self.attempts.setdefault(job_id, [{"started_utc": None}])[
                    -1
                ]
                last.update({"ended": ended, "ended_utc": now})
            save_json(self.attempts_path, self.attempts)


def _verify_no_transport(branch: Any) -> bool:
    try:
        branch.agent.model.query(branch.agent.messages)
    except m3tran.LiveExecutionDisabled:
        return True
    return False


def _build_branch(
    ctx: Context, store: cstore.Store, job: Dict, family: m4gene.Family
) -> tuple:
    config = ctx.configs[job["config"]]
    policy = m3poli.policy_for(job["policy"])
    if job["kind"] == "game":
        branch = m4gene.run_task(
            store,
            family,
            job["task"],
            config=config,
            model=m4gene.policy_model(config, job["policy"]),
            job_id=job["job_id"],
            label=ctx.manifest["stage"],
        )
        facts = {
            "step_limit_correct": branch.agent.config.step_limit
            == family.step_limit(job["task"], config),
            "fresh_board": cstore.sha256(branch.env.state())
            == cstore.sha256(family.new_env(job["task"]).state()),
        }
    elif job["kind"] == "fork":
        branch = m4gene.fork_transfer(
            store,
            family,
            job["before_checkpoint"],
            config=config,
            policy_key=job["policy"],
            job_id=job["job_id"],
            arm=job["arm"],
            source_branch_id=job["source_branch_id"],
        )
        parent = store.snapshot(job["before_checkpoint"])
        original = json.loads(store.get_blob("context", parent["context_hash"]))
        facts = {
            "visible_prefix_preserved": m3tran.visible_hash(
                branch.agent.messages
            )
            == m3tran.visible_hash(original["messages"]),
            "step_counter_correct": branch.agent.n_calls
            == original["counters"]["n_calls"],
        }
    else:
        raise ValueError(f"Unknown job kind '{job['kind']}'")
    facts["policy_installed"] = (
        branch.agent.model.config.model_name == policy.model
    )
    facts["sampling_installed"] = branch.agent.sampling() == policy.sampling()
    facts["transport_absent_until_installed"] = _verify_no_transport(branch)
    if not all(facts.values()):
        raise RuntimeError(f"Job verification failed: {facts}")
    return branch, facts


def _tape_checks(store: cstore.Store, branch: Any, job: Dict) -> Dict:
    policy = m3poli.policy_for(job["policy"])
    calls = [
        e for e in store.read_tape(branch.branch_id) if e["kind"] == "model_call"
    ]
    forced = sum(e["response"].get("source") == "forced" for e in calls)
    want = 1 if job.get("arm") == "keep_original_reply" else 0
    if forced != want:
        raise RuntimeError(f"Expected {want} forced replies, found {forced}")
    if not all(e["request"]["model"] == policy.model for e in calls):
        raise RuntimeError("A call used a model other than the pinned policy")
    checks = {
        "model_calls": len(calls),
        "forced_replies": forced,
        "format_errors": sum(
            bool(e["response"].get("format_error")) for e in calls
        ),
    }
    return checks


def _job_base(job: Dict, mode: str) -> Dict:
    keys = (
        "job_id",
        "kind",
        "family",
        "config",
        "policy",
        "arm",
        "replicate",
        "decision_id",
        "labels",
    )
    base = {k: job[k] for k in keys if k in job}
    base["mode"] = mode
    return base


def run_job(ctx: Context, job: Dict) -> Dict:
    """
    Run one job and return its record.

    :param ctx: run context
    :param job: manifest job
    :return: record; `status` is `preflight_ok`, `completed`, `error`,
        `budget_exhausted` or `interrupted`
    """
    base = _job_base(job, ctx.mode)
    if ctx.stopped.is_set():
        return {**base, "status": "interrupted", "attempted": False}
    family = ctx.families[job["family"]]
    ctx.log_attempt(job["job_id"], None)
    store = open_store(ctx.store_root)
    branch = None
    t0 = time.monotonic()
    try:
        branch, facts = _build_branch(ctx, store, job, family)
        if ctx.mode == "preflight":
            branch.agent.tape.close()
            store.finish_branch(
                branch.branch_id, "preflight_only", {"dispatched": False}
            )
            return {
                **base,
                "status": "preflight_ok",
                "branch_id": branch.branch_id,
                "verification": facts,
                "api_calls": 0,
            }
        completion = ctx.completion
        if ctx.mode == "dryrun":
            completion = MockPlayer(job["family"], branch.env, job["job_id"])
        branch.agent.model.guarded_query = m3trsp.make_guarded_query(
            ctx.budget,
            job["policy"],
            job["job_id"],
            ctx.stopped,
            completion=completion,
        )
        outcome = m4gene.run_to_end(branch, family)
        checks = _tape_checks(store, branch, job)
        return {
            **base,
            "status": "completed",
            "branch_id": branch.branch_id,
            "verification": facts,
            "outcome": outcome,
            **checks,
            "seconds": round(time.monotonic() - t0, 1),
        }
    except m3budg.BudgetExhausted:
        ctx.stopped.set()
        _close_failed(store, branch, "budget_exhausted", "BudgetExhausted")
        return {
            **base,
            "status": "budget_exhausted",
            "branch_id": branch.branch_id if branch else None,
        }
    except m3trsp.RunStopped:
        _close_failed(store, branch, "interrupted", "RunStopped")
        return {
            **base,
            "status": "interrupted",
            "branch_id": branch.branch_id if branch else None,
        }
    except BaseException as exc:  # noqa: BLE001  (recorded, never retried)
        ctx.stopped.set()
        _close_failed(store, branch, "failed", type(exc).__name__)
        # Only the type is kept: messages can carry provider internals.
        return {
            **base,
            "status": "error",
            "error_type": type(exc).__name__,
            "branch_id": branch.branch_id if branch else None,
        }
    finally:
        try:
            store.db.close()
        except BaseException:  # noqa: BLE001
            pass


def _close_failed(
    store: cstore.Store, branch: Any, status: str, error: str
) -> None:
    if branch is None:
        return
    try:
        branch.agent.tape.close()
        store.finish_branch(branch.branch_id, status, {"error_type": error})
    except BaseException:  # noqa: BLE001
        _LOG.warning("Could not close branch %s", branch.branch_id)


# #############################################################################
# Stage
# #############################################################################


def _summary(ctx: Context, results: List[Dict], started: float) -> Dict:
    done = [r for r in results if r["status"] == "completed"]
    recorded = {r["job_id"] for r in results}
    interrupted = [
        j
        for j, a in ctx.attempts.items()
        if j not in recorded and a and a[-1].get("ended") == "interrupted"
    ]
    summary = {
        "stage": ctx.manifest["stage"],
        "mode": ctx.mode,
        "design_sha256": design_sha256(ctx.manifest),
        "jobs_total": len(ctx.manifest["jobs"]),
        "jobs_recorded": len(results),
        "preflight_ok": sum(r["status"] == "preflight_ok" for r in results),
        "completed": len(done),
        "won": sum(bool(r["outcome"]["won"]) for r in done),
        "errors": sum(
            r["status"] not in ("completed", "preflight_ok") for r in results
        ),
        "interrupted_pending": len(interrupted),
        "model_calls": sum(r["model_calls"] for r in done),
        "cost_usd": round(sum(r["outcome"]["cost_usd"] for r in done), 6),
        "elapsed_seconds": round(time.monotonic() - started),
        "budget": ctx.budget.summary() if ctx.budget else {"api_calls": 0},
    }
    return summary


def run_stage(
    stage_dir: pathlib.Path,
    mode: str,
    *,
    workers: Optional[int] = None,
    limit: int = 0,
    completion: Optional[Callable[..., Any]] = None,
) -> Dict:
    """
    Run (or resume, live) a frozen stage.

    :param stage_dir: stage folder with `experiment_manifest.json`
    :param mode: `preflight`, `dryrun` or `live`
    :param workers: parallel jobs; default and maximum the manifest's
    :param limit: run only the first N pending jobs (0: all)
    :param completion: the provider transport; required in live mode only
    :return: progress summary
    :raises StageRefused: if a check before the first job fails
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'")
    stage_dir = pathlib.Path(stage_dir)
    manifest = load_stage(stage_dir)
    allowed = int(manifest["budget"]["workers"])
    workers = allowed if workers is None else workers
    if not 1 <= workers <= allowed:
        raise StageRefused(f"Workers must be 1-{allowed}, as frozen")
    configs = {
        name: m4gene.load_config(m4offl.ROOT / c["path"])
        for name, c in manifest["configs"].items()
    }
    results_path = stage_dir / f"results_{mode}.json"
    progress_path = stage_dir / f"progress_{mode}.json"
    attempts_path = stage_dir / f"attempts_{mode}.json"
    tmp = None
    if mode == "live":
        cap = live_cap_usd(manifest)
        if completion is None:
            raise StageRefused("Live mode needs an explicit transport")
        # Records only the provider's rate-limit headers; changes no call.
        completion = m4rlog.RecordingCompletion(
            completion, stage_dir / m4rlog.FILE_NAME
        )
        ledger = stage_dir / "ledger.sqlite"
        done = (
            {r["job_id"]: r for r in json.loads(results_path.read_text())}
            if results_path.exists()
            else {}
        )
        attempts = (
            json.loads(attempts_path.read_text())
            if attempts_path.exists()
            else {}
        )
        problems = reconcile(ledger, list(done), attempts)
        if problems:
            save_json(stage_dir / "reconcile_live.json", problems)
            raise StageRefused(
                f"Ledger and records disagree for {len(problems)} rows: see reconcile_live.json"
            )
        budget = m3budg.Budget(ledger, int(round(cap * m3poli.NANO)))
        store_root = stage_dir / "store"
    else:
        tmp = tempfile.TemporaryDirectory(prefix=f"m4-{mode}-")
        done, attempts = {}, {}
        budget = None
        if mode == "dryrun":
            cap = float(manifest["budget"]["proposed_cap_usd"])
            budget = m3budg.Budget(
                pathlib.Path(tmp.name) / "ledger.sqlite",
                int(round(cap * m3poli.NANO)),
            )
        store_root = pathlib.Path(tmp.name) / "store"
    seed = manifest.get("store_seed")
    if seed and not (store_root / "manifest.sqlite").exists():
        seed_store(m4offl.PROJECT / seed["source"], store_root, seed["branches"])
    families = {
        name: FAMILIES[name]()
        for name in sorted({j["family"] for j in manifest["jobs"]})
    }
    ctx = Context(
        stage_dir,
        manifest,
        mode,
        store_root,
        budget,
        completion,
        threading.Event(),
        configs,
        families,
        attempts,
        attempts_path,
        threading.Lock(),
    )
    pending = [j for j in manifest["jobs"] if j["job_id"] not in done]
    if limit:
        pending = pending[:limit]
    results = list(done.values())
    started = time.monotonic()

    def checkpoint() -> Dict:
        summary = _summary(ctx, results, started)
        save_json(results_path, sorted(results, key=lambda r: r["job_id"]))
        save_json(progress_path, summary)
        return summary

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_job, ctx, j) for j in pending]
            for fut in concurrent.futures.as_completed(futures):
                record = fut.result()
                interrupted = record["status"] == "interrupted"
                if not interrupted:
                    with ctx.lock:
                        results.append(record)
                        checkpoint()
                if record.get("attempted", True):
                    ctx.log_attempt(
                        record["job_id"],
                        "interrupted" if interrupted else "recorded",
                    )
        summary = checkpoint()
    finally:
        if tmp is not None:
            tmp.cleanup()
    return summary
