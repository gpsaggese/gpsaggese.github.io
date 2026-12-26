#!/usr/bin/env python
"""
Build the results and the diagnostic metrics of the formal Experiment 2 trials.

The script reads only saved evidence and never runs a submitted script (`D39`):
- `experiments/exp2_trials/slots.json`, the state that the runner wrote
- Per slot, from the private dir: the runner summary, the Harbor trial dir (the
  verifier tests, `junit.xml`, the reward, the collected artifacts, the agent
  trace), and the frozen bundle (the contract, the tolerances, and the expected
  outputs of the visible input)
- `experiments/exp2_regrade/results.json` and `links_results.json` (`D96`),
  if the regrade has run

It writes, next to itself, with counts, labels, and fingerprints only (no data
value, no test message, no trace text, no host path):
- `results.json`: one record per slot
- `fingerprints.json`: the per-file sha256 of each submission, by slot, with
  each dir of more than 50 files summarized by its tree hash; the full map is
  written to `<private_dir>/trials/fingerprints_full.json`
- `metrics.json`: the 13 metrics of `fin_ts_agents_diagnostics.py` per
  configuration, per case, per family, per attempt, and overall, plus the
  failure labels

Usage, from the project dir:
> python3 experiments/exp2_trials/fin_ts_agents_exp2_results.py \
    --private_dir ~/.local/share/fin_ts_agents/exp2_private/final

Import as:

import experiments.exp2_trials.fin_ts_agents_exp2_results as eetfaer
"""

import argparse
import collections
import glob
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, _PROJECT_DIR)

import fin_ts_agents_diagnostics as fitadiag  # noqa: E402
import fin_ts_agents_types as fitatype  # noqa: E402

_LOG = logging.getLogger(__name__)

FRAMEWORK = {"A5i16": "Goose", "A7i16": "OpenCode", "A8b": "OpenHands"}
# Exceptions that the runner retries; still failing after 2 retries means unscored.
_INFRA = {
    "SandboxBuildFailedError",
    "EnvironmentStartTimeoutError",
    "AgentSetupTimeoutError",
    "HealthcheckError",
    "MemoryLimitExceededError",
    "AddTestsDirError",
    "ApiRateLimitError",
    "ApiUsageLimitError",
    "APIConnectionError",
    "VerifierTimeoutError",
    "RewardFileNotFoundError",
    "VerifierOutputParseError",
}
_OH_EXIT = re.compile(r"Exit code: (-?\d+)")


def _load(path: str) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _sha(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def _files(root: str) -> Dict[str, str]:
    """
    Return the relative path and SHA-256 of each file below `root`.
    """
    out = {}
    for d, _, names in os.walk(root):
        for name in names:
            path = os.path.join(d, name)
            if os.path.islink(path):
                out[os.path.relpath(path, root)] = "symlink"
            else:
                out[os.path.relpath(path, root)] = _sha(path)
    return dict(sorted(out.items()))


def _rerun_status(junit: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Return the verifier's `T4` re-run status of the final script, and the error
    class of a crash.
    """
    if not os.path.exists(junit):
        return None, None
    root = ET.parse(junit).getroot()
    cases = [
        c
        for c in root.iter("testcase")
        if c.get("name", "").startswith("test_t4_rerun")
    ]
    if not cases:
        return None, None
    failure = cases[0].find("failure")
    if failure is None:
        return "reproduced", None
    # Match only the 3 assertion messages of the frozen `T4` test: the failure
    # text also holds the test source and the mismatch reprs, which contain
    # words such as "missing".
    message = failure.get("message") or ""
    if "AssertionError: solve.py failed" in message:
        text = message + (failure.text or "")
        tail = text.split("stderr tail:", 1)[-1]
        errors = re.findall(
            r"^(?:E\s+)?([A-Za-z_.]*(?:Error|Exception))\b", tail, re.MULTILINE
        )
        errors = [e for e in errors if e != "AssertionError"]
        return "error", (errors[-1] if errors else None)
    if (
        "AssertionError: The re-run differs from the submitted outputs"
        in message
        or "AssertionError: No submitted output to compare with" in message
    ):
        # The script ran, but its outputs were not reproduced.
        return "ran", None
    # An unknown failure is unassessable, never a guess.
    return None, None


def _tool_events_goose(trial_dir: str) -> Optional[List[Dict[str, bool]]]:
    pattern = os.path.join(
        trial_dir, "agent/goose/xdg-data/goose/sessions/sessions.db"
    )
    paths = glob.glob(pattern)
    if not paths:
        return None
    conn = sqlite3.connect(f"file:{paths[0]}?mode=ro", uri=True)
    events = []
    try:
        rows = conn.execute(
            "select content_json from messages order by id"
        ).fetchall()
    finally:
        conn.close()
    for (content,) in rows:
        for part in json.loads(content or "[]"):
            if part.get("type") != "toolResponse":
                continue
            res = part.get("toolResult") or {}
            value = res.get("value") or {}
            code = (value.get("structuredContent") or {}).get("exit_code")
            ok = (
                res.get("status") == "success"
                and not value.get("isError", False)
                and code in (None, 0)
            )
            events.append({"ok": ok})
    return events


def _opencode_event(state: Dict[str, Any]) -> Optional[Dict[str, bool]]:
    """
    Return the outcome of one finished OpenCode tool part, or `None` for a part
    that never finished.
    """
    if state.get("status") not in ("completed", "error"):
        return None
    code = (state.get("metadata") or {}).get("exit")
    return {"ok": state.get("status") == "completed" and code in (None, 0)}


def _tool_events_opencode_store(
    trial_dir: str,
) -> Optional[List[Dict[str, bool]]]:
    """
    Read the tool parts from OpenCode's session store, the complete record.

    The JSON stream on stdout can stop early: an `EPIPE` crash of the runtime
    or the timeout kill cuts it, while the session goes on. The store and its
    write-ahead log are read from a scratch copy, so the evidence is never
    opened for writing.
    """
    store = os.path.join(trial_dir, "agent/opencode/xdg-data/opencode")
    db = os.path.join(store, "opencode.db")
    if not os.path.isfile(db) or os.path.islink(db):
        return None
    events = []
    with tempfile.TemporaryDirectory() as tmp:
        for suffix in ("", "-wal", "-shm"):
            src = db + suffix
            if os.path.isfile(src) and not os.path.islink(src):
                shutil.copyfile(src, os.path.join(tmp, "opencode.db" + suffix))
        conn = sqlite3.connect(os.path.join(tmp, "opencode.db"))
        try:
            rows = conn.execute(
                "select data from part order by time_created, id"
            ).fetchall()
        finally:
            conn.close()
    for (data,) in rows:
        part = json.loads(data or "{}")
        if part.get("type") != "tool":
            continue
        event = _opencode_event(part.get("state") or {})
        if event is not None:
            events.append(event)
    return events


def _tool_events_opencode(trial_dir: str) -> Optional[List[Dict[str, bool]]]:
    events = _tool_events_opencode_store(trial_dir)
    if events is not None:
        return events
    path = os.path.join(trial_dir, "agent/opencode.txt")
    if not os.path.exists(path):
        return None
    events = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            part = event.get("part") or {}
            if event.get("type") != "tool_use" and part.get("type") != "tool":
                continue
            event = _opencode_event(part.get("state") or {})
            if event is not None:
                events.append(event)
    return events


def _tool_events_openhands(trial_dir: str) -> Optional[List[Dict[str, bool]]]:
    traj = os.path.join(trial_dir, "agent/trajectory.json")
    log = os.path.join(trial_dir, "agent/openhands_sdk.txt")
    if not os.path.exists(traj) or not os.path.exists(log):
        return None
    with open(log, encoding="utf-8", errors="replace") as file:
        codes = [int(c) for c in _OH_EXIT.findall(file.read())]
    events = []
    for step in _load(traj).get("steps", []):
        calls = step.get("tool_calls") or []
        results = (step.get("observation") or {}).get("results") or []
        for call, res in zip(calls, results):
            name = call.get("function_name")
            text = str(res.get("content", ""))
            if name == "terminal":
                code = codes.pop(0) if codes else None
                ok = code == 0
            elif name in ("finish", "think", "task_tracker"):
                continue
            else:
                ok = not text.lstrip().upper().startswith("ERROR")
            events.append({"ok": ok})
    return events


def _tool_events(config: str, trial_dir: str) -> Optional[List[Dict[str, bool]]]:
    try:
        if config == "A5i16":
            return _tool_events_goose(trial_dir)
        if config == "A7i16":
            return _tool_events_opencode(trial_dir)
        if config == "A8b":
            return _tool_events_openhands(trial_dir)
    except (OSError, ValueError, sqlite3.Error) as exc:
        _LOG.warning("tool events of %s: %s", trial_dir, exc)
    return None


def _trial_dir(jobs_dir: str, job: str) -> Optional[str]:
    dirs = [
        d
        for d in glob.glob(os.path.join(jobs_dir, job, "*"))
        if os.path.isdir(d)
    ]
    return dirs[0] if len(dirs) == 1 else None


def build(private_dir: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Return the result records and the evaluator records of every slot.
    """
    slots = _load(os.path.join(_THIS_DIR, "slots.json"))
    regrade_path = os.path.join(
        _PROJECT_DIR, "experiments/exp2_regrade/results.json"
    )
    regrade = {}
    if os.path.exists(regrade_path):
        regrade = {
            s["slot"]: dict(s, method="frozen")
            for s in _load(regrade_path)["slots"]
            if not s.get("error")
        }
    # A submission that holds a link cannot be launched by the frozen regrade
    # method; it is regraded by the supplementary method of `D96`.
    links_path = os.path.join(
        _PROJECT_DIR, "experiments/exp2_regrade/links_results.json"
    )
    if os.path.exists(links_path):
        for s in _load(links_path)["slots"]:
            if s["slot"] not in regrade and not s.get("error"):
                regrade[s["slot"]] = dict(s, method="D96")
    jobs_dir = os.path.join(private_dir, "trials", "jobs")
    sums_dir = os.path.join(private_dir, "trials", "summaries")
    results, records = [], []
    for slot in slots["slots"]:
        rec: Dict[str, Any] = {
            "order": slot["order"],
            "slot": slot["slot"],
            "config": slot["config"],
            "framework": FRAMEWORK[slot["config"]],
            "case": slot["task"].upper(),
            "dataset": "synthetic",
            "attempt": slot["attempt"],
            "task_hash": slot["task_hash"],
            "status": slot["status"],
            "n_launches": len(slot["attempts"]),
        }
        evaluator: Dict[str, Any] = {
            "trial": slot["slot"],
            "config": slot["config"],
            "case_id": slot["task"].upper(),
            "instance": "synthetic",
            "attempt": slot["attempt"],
            "scored": False,
            "reward": None,
            "regrade_reward": None,
        }
        if slot["status"] != "done" or not slot["attempts"]:
            rec["scored"] = False
            rec["unscored_reason"] = (
                "not run" if not slot["attempts"] else slot["status"]
            )
            results.append(rec)
            # A slot that did not run gets no failure label: it stays in the
            # scheduled count of `primary` only.
            continue
        a = slot["attempts"][-1]
        job = a["job_name"]
        exc = a.get("exception_type")
        scored = a.get("label") in ("passed", "agent_failure") or (
            a.get("label") == "review" and a.get("reward") is not None
        )
        if exc in _INFRA:
            scored = False
        tdir = _trial_dir(jobs_dir, job)
        summary_path = os.path.join(sums_dir, job + ".summary.json")
        summary = _load(summary_path) if os.path.exists(summary_path) else {}
        bundle = os.path.join(private_dir, "tasks", slot["task"])
        contract = _load(os.path.join(bundle, "tests/contract.json"))
        tolerances = _load(os.path.join(bundle, "tests/tolerances.json"))
        required = [o["file"] for o in contract["outputs"]]
        tests, sol, out, rerun, crash, numerical, events = (
            None,
            {},
            {},
            None,
            None,
            None,
            None,
        )
        if tdir:
            tpath = os.path.join(tdir, "verifier/test_results.json")
            if os.path.exists(tpath):
                tests = [
                    {k: t[k] for k in ("name", "group", "tag", "outcome")}
                    for t in _load(tpath)
                ]
            sol = _files(os.path.join(tdir, "artifacts/app/solution"))
            out = _files(os.path.join(tdir, "artifacts/app/output"))
            rerun, crash = _rerun_status(
                os.path.join(tdir, "verifier/junit.xml")
            )
            numerical = fitadiag.compare_outputs(
                os.path.join(tdir, "artifacts/app/output"),
                os.path.join(bundle, "tests/expected/visible"),
                contract,
                tolerances,
            )
            events = _tool_events(slot["config"], tdir)
        # A submitted link is not a file: the verifier never copies it (`D39`,
        # `D93`), so only a regular file counts.
        script = sol.get("solve.py", "symlink") != "symlink"
        if not script:
            rerun = "no_script"
        present = [f for f in required if out.get(f, "symlink") != "symlink"]
        job_info = summary.get("job", {})
        times = job_info.get("times_s") or {}
        req = summary.get("requests", {})
        rg = regrade.get(slot["slot"])
        regrade_reward = rg.get("regrade_reward") if rg else None
        regrade_method = rg["method"] if rg else None
        rec.update(
            {
                "scored": scored,
                "label": a.get("label"),
                "retries": len(slot["attempts"]) - 1,
                "harbor_job_id": a.get("harbor_job_id"),
                "exception_type": exc,
                "agent_timeout": exc == "AgentTimeoutError",
                "reward": a.get("reward"),
                "tests_passed": sum(
                    t["outcome"] == "passed" for t in tests or []
                ),
                "tests_total": len(tests or []),
                "failed_tests": [
                    {
                        "group": t["group"],
                        "tag": t["tag"],
                        "name": t["name"].split("::")[-1],
                    }
                    for t in tests or []
                    if t["outcome"] != "passed"
                ],
                "runtime_s": {
                    "agent_execution": times.get("agent_execution"),
                    "harbor_trial": job_info.get("trial_s"),
                    "launcher": summary.get("wall_s"),
                },
                "submission": {
                    "script_present": script,
                    "solution_files": sorted(sol),
                    "required_outputs": required,
                    "required_outputs_present": present,
                    "other_output_files": sorted(
                        f for f in out if f not in required
                    ),
                    "rerun_on_visible_input": rerun,
                    "rerun_error_class": crash,
                    "fingerprints": {
                        **{"solution/" + k: v for k, v in sol.items()},
                        **{"output/" + k: v for k, v in out.items()},
                    },
                },
                "model_requests": {
                    "total": req.get("n_model_requests"),
                    "ok": req.get("n_model_requests_ok"),
                    "prompt_tokens_max": req.get("prompt_tokens_max"),
                    "prompt_tokens_sum": req.get("prompt_tokens_sum"),
                    "completion_tokens_sum": req.get("completion_tokens_sum"),
                    "thinking_chars_sum": req.get("thinking_chars_sum"),
                },
                "tool_events": None
                if events is None
                else {
                    "executed": len(events),
                    "failed": sum(not e["ok"] for e in events),
                },
                "isolation": a.get("isolation", {}).get("ok"),
                "isolation_warning": a.get("isolation_warning"),
                "integrity_problems": a.get("integrity_problems"),
                "regrade_reward": regrade_reward,
                "regrade_method": regrade_method,
                "numerical_total": (numerical or {}).get("total"),
            }
        )
        evaluator.update(
            {
                "scored": scored,
                "reward": a.get("reward") if scored else None,
                "regrade_reward": regrade_reward,
                "regrade_method": regrade_method,
                "agent_timeout": exc == "AgentTimeoutError",
                "script_present": script,
                "required_outputs": required,
                "outputs_present": present,
                "rerun": rerun,
                "tests": tests,
                "runtime_s": {
                    "agent": times.get("agent_execution"),
                    "harbor_trial": job_info.get("trial_s"),
                    "launcher": summary.get("wall_s"),
                },
                "numerical": numerical,
                "tool_events": events,
            }
        )
        results.append(rec)
        records.append(evaluator)
    return results, records


def _strip_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Drop the per-trial numerical details, which repeat `results.json`.
    """
    out = json.loads(json.dumps(metrics, default=str))
    for group in out.get("configs", {}).values():
        group.get("numerical_accuracy", {}).pop("per_trial", None)
    return out


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--private_dir", required=True, help="exp2_private/final"
    )
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


# A trial lists its solution files in `results.json` only up to this count;
# the full lists and hashes are in `fingerprints.json`.
_MAX_LISTED_FILES = 50


def _split_fingerprints(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Move the per-file fingerprints out of the trial records.

    Each record keeps the number of files and the tree hash: the sha256 of
    the sorted JSON map from each path to the sha256 of its file. A long list
    of solution files is replaced by its top-level entries, with counts.

    :param results: the trial records; changed in place
    :return: the per-file fingerprints, by slot
    """
    fingerprints = {}
    for rec in results:
        sub = rec.get("submission")
        if not sub or "fingerprints" not in sub:
            continue
        fps = sub.pop("fingerprints")
        fingerprints[rec["slot"]] = fps
        tree = json.dumps(fps, sort_keys=True).encode("utf-8")
        sub["fingerprint_tree"] = {
            "n_files": len(fps),
            "sha256": hashlib.sha256(tree).hexdigest(),
        }
        files = sub["solution_files"]
        sub["n_solution_files"] = len(files)
        if len(files) > _MAX_LISTED_FILES:
            top = collections.Counter(f.split("/")[0] for f in files)
            sub["solution_files"] = sorted(
                name
                if name in files
                else f"{name}/ ({n} file{'s' if n > 1 else ''})"
                for name, n in top.items()
            )
    return fingerprints


def _collapse_large_dirs(fps: Dict[str, str]) -> Dict[str, str]:
    """
    Summarize each dir of more than `_MAX_LISTED_FILES` files as one entry.

    An agent can submit a whole Python environment: its per-file hashes say
    nothing about the task, and paths such as `.../auth.py` next to a hash
    look like credentials to a secret scanner. The entry `<dir>/` holds the
    tree hash of the dir, its number of files, and its number of links.

    :param fps: the per-file fingerprints of one submission
    :return: the fingerprints with each large dir summarized
    """
    by_dir: Dict[str, Dict[str, str]] = collections.defaultdict(dict)
    for path, digest in fps.items():
        parts = path.split("/")
        key = "/".join(parts[:2]) if len(parts) > 2 else path
        by_dir[key][path] = digest
    out: Dict[str, str] = {}
    for key, group in by_dir.items():
        if len(group) <= _MAX_LISTED_FILES:
            out.update(group)
            continue
        tree = json.dumps(group, sort_keys=True).encode("utf-8")
        n_links = sum(1 for v in group.values() if v == "symlink")
        out[key + "/"] = (
            f"tree sha256 {hashlib.sha256(tree).hexdigest()};"
            f" {len(group)} files, {n_links} links"
        )
    return out


def _family(case_id: str) -> str:
    """
    Return the family id of a case id, e.g., `FTS-01` of `FTS-01B`.
    """
    return case_id[:6]


def _grouped(
    records: List[Dict[str, Any]], key: Any, *, pair_within: Any
) -> Dict[str, Any]:
    """
    Compute the metrics of each group of records.

    :param records: the evaluator records
    :param key: the group name of a record
    :param pair_within: the records whose attempts are paired for the
        consistency of a group, i.e., the records of that group with their
        own configuration
    :return: the metrics by group name
    """
    groups = fitadiag.compute_metrics([dict(r, config=key(r)) for r in records])[
        "configs"
    ]
    # Pair the attempts within each configuration: the group name replaces the
    # configuration, which would pair the attempts of different configurations
    # of the same task.
    for name, group in groups.items():
        group["consistency_rate"] = fitadiag.compute_consistency(
            [r for r in records if pair_within(r, name)]
        )
    return groups


def compute_metric_tables(
    results: List[Dict[str, Any]], records: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Return the content of `metrics.json`.

    The release script `experiments/exp2_release/fin_ts_agents_exp2_metrics.py`
    calls this function on records rebuilt from the public evidence.

    :param results: the result records, for the primary counts
    :param records: the evaluator records of `fin_ts_agents_diagnostics.py`
    :return: the primary counts and the metrics overall, by configuration,
        case, family, attempt, configuration and case, and configuration and
        family
    """
    overall = _grouped(records, lambda r: "all", pair_within=lambda r, n: True)[
        "all"
    ]
    by_config = fitadiag.compute_metrics(records)
    by_case = _grouped(
        records,
        lambda r: r["case_id"],
        pair_within=lambda r, n: r["case_id"] == n,
    )
    by_family = _grouped(
        records,
        lambda r: _family(r["case_id"]),
        pair_within=lambda r, n: _family(r["case_id"]) == n,
    )
    by_attempt = fitadiag.compute_metrics(
        [dict(r, config=f"attempt_{r['attempt']}") for r in records]
    )["configs"]
    by_config_case = fitadiag.compute_metrics(
        [dict(r, config=f"{r['config']}|{r['case_id']}") for r in records]
    )["configs"]
    by_config_family = _grouped(
        records,
        lambda r: f"{r['config']}|{_family(r['case_id'])}",
        pair_within=lambda r, n: f"{r['config']}|{_family(r['case_id'])}" == n,
    )
    consistency = {
        c: fitadiag.compute_consistency([r for r in records if r["config"] == c])
        for c in sorted(FRAMEWORK)
    }
    primary = {}
    for config in sorted(FRAMEWORK):
        rows = [r for r in results if r["config"] == config]
        primary[config] = {
            "framework": FRAMEWORK[config],
            "scheduled": len(rows),
            "run_and_scored": sum(1 for r in rows if r.get("scored")),
            "unscored_or_not_run": sum(1 for r in rows if not r.get("scored")),
            "passes": sum(
                1 for r in rows if r.get("scored") and r.get("reward") == 1
            ),
        }
    families = sorted({_family(r["case_id"]) for r in records})
    metrics = {
        "label": "diagnostic metrics of fin_ts_agents_diagnostics.py; they never change a reward",
        "primary": primary,
        "overall": _strip_metrics({"configs": {"all": overall}})["configs"][
            "all"
        ],
        "by_config": _strip_metrics(by_config),
        "by_case": _strip_metrics({"configs": by_case})["configs"],
        "by_attempt": _strip_metrics({"configs": by_attempt})["configs"],
        "by_config_case": _strip_metrics({"configs": by_config_case})["configs"],
        "consistency_by_config": consistency,
        # The families of `fin_ts_agents_types.FAMILY_NAMES` (`R25`).
        "family_names": {f: fitatype.FAMILY_NAMES[f] for f in families},
        "by_family": _strip_metrics({"configs": by_family})["configs"],
        "by_config_family": _strip_metrics({"configs": by_config_family})[
            "configs"
        ],
    }
    return metrics


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    results, records = build(os.path.expanduser(args.private_dir))
    metrics = compute_metric_tables(results, records)
    status = collections.Counter(r["status"] for r in results)
    fingerprints = _split_fingerprints(results)
    # The full per-file map stays in the private dir; the repo copy summarizes
    # each large dir.
    label = "per-file sha256 of each scored submission at collection, by slot; a link is recorded as 'symlink'"
    for path, slots_map in (
        (
            os.path.join(
                os.path.expanduser(args.private_dir),
                "trials",
                "fingerprints_full.json",
            ),
            fingerprints,
        ),
        (
            os.path.join(_THIS_DIR, "fingerprints.json"),
            {k: _collapse_large_dirs(v) for k, v in fingerprints.items()},
        ),
    ):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                {"label": label, "slots": slots_map},
                file,
                indent=1,
                sort_keys=True,
            )
            file.write("\n")
    with open(
        os.path.join(_THIS_DIR, "results.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "protocol": "experiments/exp2_protocol/protocol.md",
                "protocol_commit": _load(os.path.join(_THIS_DIR, "slots.json"))[
                    "protocol_commit"
                ],
                "label": "formal Experiment 2 trials (Plan B); the reward is the strict binary reward of D11",
                "slot_status": dict(status),
                "trials": results,
            },
            file,
            indent=1,
        )
        file.write("\n")
    with open(
        os.path.join(_THIS_DIR, "metrics.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=1, default=str)
        file.write("\n")
    _LOG.info("slots %s", dict(status))
    return 0


if __name__ == "__main__":
    sys.exit(_main(_parse()))
