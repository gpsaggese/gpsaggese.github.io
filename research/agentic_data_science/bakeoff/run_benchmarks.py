#!/usr/bin/env python3
"""
Run agents on the benchmark sample and score their answers.

Usage:
> run_benchmarks.py --agents oracle --limit 3
> run_benchmarks.py --agents claude_code,smolagents
> run_benchmarks.py --agents claude_code --retry-errors
> run_benchmarks.py --rescore --summary
> run_benchmarks.py --summary

Every (agent, benchmark, task) run gets a fresh working directory with copies of
the task's data files, and appends one JSON line to `results/benchmark_runs.jsonl`
(answer, score, tokens, cost, time, error). Runs already in that file are
skipped, so an interrupted run resumes where it stopped. `--retry-errors` reruns
the tasks whose latest run failed. A run stops after 5 failures in a row, which
usually means a usage limit, not hard tasks.

`--summary` prints accuracy per agent and benchmark, with a 95% bootstrap
confidence interval, plus tokens and dollars per task, dollars per correct
answer, and time.

Runs on a free model (an OpenRouter id ending in `:free`) cost nothing, so they
are priced at the paid rate of the same model, to compare agents on what they
would cost. `--update-prices` downloads those rates from OpenRouter into
`results/prices.json` (no key needed).
"""

import argparse
import dataclasses
import json
import logging
import os
import random
import re
import shutil
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

import helpers.hdbg as hdbg
import helpers.hparser as hparser

import research.agentic_data_science.bakeoff.benchmarks as radsbben
import research.agentic_data_science.bakeoff.da_agent_port as radsbdaap
import research.agentic_data_science.bakeoff.task_agents as radsbtaag

_LOG = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RUNS_FILE = os.path.join(RESULTS_DIR, "benchmark_runs.jsonl")
# Dollars per token, input and output, by OpenRouter model id (without `:free`).
PRICES_FILE = os.path.join(RESULTS_DIR, "prices.json")
_OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


def make_workdir(task: radsbben.Task, root: str, agent: str) -> str:
    """
    Create a fresh working directory holding copies of the task's files.
    """
    workdir = os.path.join(root, agent, task.benchmark, task.task_id)
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    for src in task.files:
        dst = os.path.join(workdir, os.path.basename(src))
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    return workdir


def latest_runs(path: str) -> List[Dict]:
    """
    Return the last run of each (agent, benchmark, task_id) in the runs file.

    A task that was retried keeps only its latest result.
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    latest = {(r["agent"], r["benchmark"], r["task_id"]): r for r in rows}
    return list(latest.values())


def drop_excluded(rows: List[Dict]) -> List[Dict]:
    """
    Drop the runs of tasks in `EXCLUDED_TASKS`.

    Their rows stay in the runs file but no longer count for any agent.
    """
    excluded = radsbben.EXCLUDED_TASKS
    return [r for r in rows if r["task_id"] not in excluded.get(r["benchmark"], ())]


def rescore(
    runs_file: str = RUNS_FILE, bench_root: str = radsbben.BENCHMARK_DIR
) -> List[Dict]:
    """
    Score the stored answers again with the current parsing and scoring rules.

    No agent runs, so it is free. The old file is kept as `<runs_file>.bak`.

    :return: the runs whose score changed, with the old score in `old_score`
    """
    with open(runs_file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tasks = {
        (name, t.task_id): t
        for name in sorted({r["benchmark"] for r in rows})
        for t in radsbben.load_tasks(name, bench_root)
    }
    changed = []
    for row in rows:
        task = tasks.get((row["benchmark"], row["task_id"]))
        # The oracle's answers are copies of the old answer key.
        if task is None or row["agent"] == "oracle" or row.get("error"):
            continue
        if row["agent"] == "da_agent":
            row["answer"] = radsbdaap.unescape_output(row["answer"])
        score = radsbben.score(task, row["answer"])
        if score != row["score"]:
            changed.append({**row, "old_score": row["score"], "score": score})
            row["score"] = score
    shutil.copy2(runs_file, runs_file + ".bak")
    with open(runs_file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    return changed


def done_runs(path: str, retry_errors: bool = False) -> Set[Tuple[str, str, str]]:
    """
    Return the (agent, benchmark, task_id) triples that need no new run.

    :param retry_errors: if True, a task whose latest run failed is not done
    """
    return {
        (r["agent"], r["benchmark"], r["task_id"])
        for r in latest_runs(path)
        if not (retry_errors and r.get("error"))
    }


class TooManyErrors(RuntimeError):
    """
    Raised when the run must stop: a missing setting, a usage quota, or many
    failures in a row.
    """


def _last_line(text: Optional[str]) -> str:
    """
    Return the last non-empty line of an error, shortened.
    """
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    return lines[-1][:200] if lines else ""


def write_trace(runs_file: str, row: Dict, trace: List[Dict[str, str]]) -> str:
    """
    Write the steps of one run to `traces/<agent>/<benchmark>/<task_id>.json`.

    The traces sit next to the runs file and are kept out of it, so the runs
    file stays small. A rerun of the task overwrites its trace.

    :return: the trace path, relative to the runs file's directory
    """
    task_id = re.sub(r"[^A-Za-z0-9._-]", "_", str(row["task_id"]))
    rel = os.path.join("traces", row["agent"], row["benchmark"], f"{task_id}.json")
    path = os.path.join(os.path.dirname(runs_file), rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=1)
    return rel


def run(
    agents: List[str],
    benchmarks: List[str],
    limit: Optional[int] = None,
    runs_file: str = RUNS_FILE,
    bench_root: str = radsbben.BENCHMARK_DIR,
    retry_errors: bool = False,
    max_consecutive_errors: int = 5,
) -> int:
    """
    Run each agent on each sampled task not yet in `runs_file`.

    :param limit: run at most this many tasks per benchmark
    :param retry_errors: also rerun tasks whose latest run failed
    :param max_consecutive_errors: stop after this many failures in a row, since
        that usually means a usage limit or an outage, not hard tasks
    :return: number of new runs
    """
    os.makedirs(os.path.dirname(runs_file), exist_ok=True)
    work_root = os.path.join(os.path.dirname(runs_file), "work")
    done = done_runs(runs_file, retry_errors)
    # Check every agent's settings before running any task.
    task_agents = {name: radsbtaag.get_task_agent(name) for name in agents}
    problems = [p for p in (a.config_error() for a in task_agents.values()) if p]
    if problems:
        raise TooManyErrors("Cannot run: " + "; ".join(problems))
    n_new = 0
    errors_in_a_row = 0
    for agent_name in agents:
        agent = task_agents[agent_name]
        for bench in benchmarks:
            tasks = radsbben.load_sample(bench, bench_root)[:limit]
            for task in tasks:
                key = (agent_name, bench, task.task_id)
                if key in done:
                    continue
                workdir = make_workdir(task, work_root, agent_name)
                res = agent.timed_answer(task, workdir)
                score = radsbben.score(task, res.answer) if res.error is None else 0.0
                fields = dataclasses.asdict(res)
                trace = fields.pop("trace")
                row = {
                    "agent": agent_name,
                    "benchmark": bench,
                    "task_id": task.task_id,
                    "score": score,
                    **fields,
                }
                if trace:
                    row["trace_file"] = write_trace(runs_file, row, trace)
                with open(runs_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                n_new += 1
                if radsbtaag.is_quota_error(res.error):
                    raise TooManyErrors(
                        f"{agent_name}: usage quota reached ({_last_line(res.error)}). "
                        "Wait for the reset or add credits, then rerun with --retry-errors"
                    )
                errors_in_a_row = errors_in_a_row + 1 if res.error else 0
                if errors_in_a_row >= max_consecutive_errors:
                    raise TooManyErrors(
                        f"{agent_name}: {errors_in_a_row} failures in a row, last: "
                        f"{_last_line(res.error)}. "
                        "Check the account limits, then rerun with --retry-errors"
                    )
                _LOG.info(
                    "%s %s %s score=%s time=%ss%s",
                    agent_name, bench, task.task_id, score, res.runtime_s,
                    " ERROR" if res.error else "",
                )
    return n_new


def bootstrap_ci(
    scores: List[float], n_boot: int = 2000, seed: int = 0
) -> Tuple[float, float]:
    """
    Return the 95% bootstrap confidence interval of the mean.
    """
    if not scores:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(n_boot))
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def _paid_model_id(model: Optional[str]) -> Optional[str]:
    """
    Return the OpenRouter id of the paid variant of a free model, or None.

    E.g. `openrouter/nvidia/nemotron-x:free` -> `nvidia/nemotron-x`.
    """
    if not model or not model.startswith("openrouter/") or not model.endswith(":free"):
        return None
    return model[len("openrouter/"):-len(":free")]


def _openrouter_id(model: Optional[str]) -> Optional[str]:
    """
    Return the OpenRouter id of the paid model behind a run, or None.

    E.g. `openrouter/nvidia/nemotron-x` and `openrouter/nvidia/nemotron-x:free`
    -> `nvidia/nemotron-x`.
    """
    if not model or not model.startswith("openrouter/"):
        return None
    model = model[len("openrouter/"):]
    return model[: -len(":free")] if model.endswith(":free") else model


def _needs_price(row: Dict) -> Optional[str]:
    """
    Return the OpenRouter id to price a run from its tokens, or None.

    Free runs are priced at the paid rate; paid runs only when the agent did not
    record a cost (OpenDsStar does not).
    """
    if _paid_model_id(row.get("model")) is None and row.get("cost_usd") is not None:
        return None
    return _openrouter_id(row.get("model"))


def load_prices(prices_file: str = PRICES_FILE) -> Dict[str, Tuple[float, float]]:
    """
    Load the dollars per input and output token by OpenRouter model id.
    """
    if not os.path.exists(prices_file):
        return {}
    with open(prices_file, encoding="utf-8") as f:
        return {k: (float(v[0]), float(v[1])) for k, v in json.load(f).items()}


def update_prices(
    runs_file: str = RUNS_FILE, prices_file: str = PRICES_FILE
) -> Dict[str, Tuple[float, float]]:
    """
    Download from OpenRouter the paid rates of the models that need them.

    :return: the prices written, by model id
    """
    wanted = {_needs_price(r) for r in latest_runs(runs_file)} - {None}
    with urllib.request.urlopen(_OPENROUTER_MODELS_URL, timeout=30) as resp:
        models = json.load(resp)["data"]
    prices = load_prices(prices_file)
    for m in models:
        if m["id"] in wanted:
            p = m.get("pricing") or {}
            prices[m["id"]] = (float(p.get("prompt", 0)), float(p.get("completion", 0)))
    missing = sorted(wanted - set(prices))
    if missing:
        _LOG.warning("No paid rate on OpenRouter for: %s", ", ".join(missing))
    os.makedirs(os.path.dirname(prices_file), exist_ok=True)
    with open(prices_file, "w", encoding="utf-8") as f:
        json.dump(prices, f, indent=2, sort_keys=True)
    return prices


def run_cost(row: Dict, prices: Dict[str, Tuple[float, float]]) -> Optional[float]:
    """
    Return the dollars a run cost, or would cost at the paid rate of its model.

    :return: None if the cost is unknown
    """
    model_id = _needs_price(row)
    if model_id is None:
        return row.get("cost_usd")
    if model_id not in prices:
        return None
    p_in, p_out = prices[model_id]
    return (row.get("tokens_in") or 0) * p_in + (row.get("tokens_out") or 0) * p_out


def summarize(
    runs_file: str = RUNS_FILE, prices_file: str = PRICES_FILE
) -> List[Dict]:
    """
    Aggregate the runs file into one row per (agent, benchmark).
    """
    prices = load_prices(prices_file)
    rows = drop_excluded(latest_runs(runs_file))
    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for r in rows:
        groups.setdefault((r["agent"], r["benchmark"]), []).append(r)
    out = []
    for (agent, bench), rs in sorted(groups.items()):
        scores = [r["score"] for r in rs]
        lo, hi = bootstrap_ci(scores)
        # Report cost only when every completed run has one, so averages are
        # comparable; a crashed run often has no usage and counts as 0.
        costs = [run_cost(r, prices) for r in rs]
        known = all(c is not None for c, r in zip(costs, rs) if not r.get("error"))
        total = sum(c or 0.0 for c in costs) if known else None
        correct = sum(scores)
        tokens = [(r.get("tokens_in") or 0) + (r.get("tokens_out") or 0) for r in rs]
        out.append(
            {
                "agent": agent,
                "benchmark": bench,
                "n": len(rs),
                "accuracy": sum(scores) / len(scores),
                "ci_low": lo,
                "ci_high": hi,
                "errors": sum(1 for r in rs if r.get("error")),
                "cost_usd": round(total, 4) if total is not None else None,
                "tokens_per_task": round(sum(tokens) / len(rs)),
                "cost_per_task": round(total / len(rs), 4) if total is not None else None,
                "cost_per_correct": (
                    round(total / correct, 4) if total is not None and correct else None
                ),
                "priced": any(_paid_model_id(r.get("model")) for r in rs),
                "mean_time_s": round(sum(r["runtime_s"] or 0 for r in rs) / len(rs), 1),
            }
        )
    return out


def _print_summary(rows: List[Dict]) -> None:
    def money(x: Optional[float]) -> str:
        return f"{x:.4f}" if x is not None else "-"

    print(f"{'agent':12s} {'benchmark':9s} {'n':>3s} {'acc':>6s} {'95% CI':>15s} "
          f"{'err':>4s} {'tok/task':>9s} {'$/task':>8s} {'$/correct':>9s} {'time_s':>7s}")
    for r in rows:
        star = "*" if r["priced"] and r["cost_per_task"] is not None else " "
        print(f"{r['agent']:12s} {r['benchmark']:9s} {r['n']:3d} {r['accuracy']:6.2f} "
              f"  [{r['ci_low']:.2f}, {r['ci_high']:.2f}] {r['errors']:4d} "
              f"{r['tokens_per_task']:9d} {money(r['cost_per_task']):>7s}{star} "
              f"{money(r['cost_per_correct']):>9s} {r['mean_time_s']:7.1f}")
    if any(r["priced"] for r in rows):
        print("* free model, priced at the paid rate of the same model "
              "(`--update-prices` if a cost shows -)")


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agents", help="Comma-separated agent names")
    parser.add_argument(
        "--benchmarks",
        default=",".join(radsbben.LOADERS),
        help="Comma-separated benchmark names (default: all)",
    )
    parser.add_argument("--limit", type=int, help="Max tasks per benchmark")
    parser.add_argument(
        "--retry-errors", action="store_true", help="Rerun tasks whose last run failed"
    )
    parser.add_argument("--runs-file", default=RUNS_FILE, help="Output JSONL")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Score the stored answers again with the current rules (no new runs)",
    )
    parser.add_argument("--summary", action="store_true", help="Print accuracy table")
    parser.add_argument(
        "--update-prices",
        action="store_true",
        help="Download the paid rates of the free models used from OpenRouter",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser, argv: Optional[List[str]] = None) -> None:
    args = parser.parse_args(argv)
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    if args.agents:
        try:
            n = run(
                args.agents.split(","),
                args.benchmarks.split(","),
                args.limit,
                args.runs_file,
                retry_errors=args.retry_errors,
            )
        except TooManyErrors as e:
            raise SystemExit(f"Stopped: {e}")
        print(f"{n} new runs written to {args.runs_file}")
    if args.rescore:
        changed = rescore(args.runs_file)
        for r in changed:
            print(
                f"{r['agent']} {r['benchmark']} {r['task_id']}: "
                f"{r['old_score']:g} -> {r['score']:g}"
            )
        print(f"{len(changed)} scores changed; old file: {args.runs_file}.bak")
    if args.update_prices:
        prices = update_prices(args.runs_file)
        print(f"{len(prices)} model prices in {PRICES_FILE}")
    if args.summary:
        _print_summary(summarize(args.runs_file))
    if not (args.agents or args.summary or args.update_prices or args.rescore):
        parser.print_help()


if __name__ == "__main__":
    _main(_parse())
