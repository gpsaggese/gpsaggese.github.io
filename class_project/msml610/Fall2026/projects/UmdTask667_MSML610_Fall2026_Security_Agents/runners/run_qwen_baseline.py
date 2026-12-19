#!/usr/bin/env python

"""
Experiment 0: single-shot baseline, NO LangGraph and NO nodes.

For each benchmark snippet the raw Qwen model gets ONE plain "find the
vulnerabilities" prompt (the same analyze prompt text as the Exp 1 base graph,
without CoT or few-shot) and its answer is turned straight into findings: no
verify, no emit, no sweep (A1), no localize (A2). It measures what the agent
scaffolding adds over asking the model once.

Everything else is shared with the other experiments so numbers are comparable
to the Exp 1 base column: same prompt/JSON parsing helpers (`qwen_agent_lib`,
`llm_lib`), same findings schema (`findings_lib`), same run writer
(`runner_lib`), same scorer (`analysis/qwen_ablation.py` -> `scoring_lib`:
+/-3 line window, de-dup, CWE-1000 parent/child tolerance without pillars,
right-line-wrong-class handling). A snippet whose answer cannot be parsed after
the shared one retry (temperature 0.3) is a `parse_error`: excluded from
scoring, never counted as "not flagged".

Cells: {4B, 9B}, temperature 0, output in results/experiments/exp0_baseline/
    e0_m4b_plain.{findings.jsonl,meta.json}
    e0_m9b_plain.{findings.jsonl,meta.json}

Resumable: a cell whose .findings.jsonl is non-empty (and has a .meta.json) is
skipped.

# Run both cells (detached)
> nohup .venv/bin/python runners/run_qwen_baseline.py > results/experiments/exp0_baseline/run.out 2>&1 &

# Only rebuild exp0_summary.md from what exists
> runners/run_qwen_baseline.py --summary_only
"""

import argparse
import logging
import os
import shutil
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "analysis"))
# Real course helpers (same as setenv.sh).
HELPERS_ROOT = os.environ.get(
    "HELPERS_ROOT", os.path.join(REPO, "..", "umd_classes", "helpers_root")
)
sys.path.insert(0, HELPERS_ROOT)

import openai  # noqa: E402
from tqdm import tqdm  # noqa: E402

import helpers.hdbg as hdbg  # noqa: E402
import helpers.hio as hio  # noqa: E402

from lib import findings_lib as finlib  # noqa: E402
from lib import qwen_agent_lib as qwenlib  # noqa: E402
from lib import runner_lib as runlib  # noqa: E402

_LOG = logging.getLogger(__name__)

OUT_DIR = "results/experiments/exp0_baseline"
AGENT = "qwen_agent"
BASE_DIR = "results/normalized"  # Exp 1 base runs, read only
MODELS = {"m4b": "qwen3.5:4b-q4_K_M", "m9b": "qwen3.5:9b-q4_K_M"}
METRICS = [
    ("precision", "precision"),
    ("recall", "recall"),
    ("f1", "F1"),
    ("recall_strict", "strict recall"),
    ("cwe_accuracy", "CWE-acc"),
    ("fpr", "FPR"),
]


def _run_id(m: str) -> str:
    return f"e0_{m}_plain"


def _is_done(m: str) -> bool:
    base = os.path.join(OUT_DIR, _run_id(m))
    f = base + ".findings.jsonl"
    return (
        os.path.exists(f)
        and os.path.getsize(f) > 0
        and os.path.exists(base + ".meta.json")
    )


def _single_shot(client, model: str, code: str, case_file: str, max_tokens: int):
    """
    One plain prompt -> findings. No graph, no verify, no emit.
    """
    state = {}
    messages = qwenlib._analyze_messages(code, False, False)
    obj = qwenlib._ask(
        state,
        client,
        model,
        messages,
        "single_shot",
        qwenlib._valid_findings,
        max_tokens,
        0.0,
    )
    findings, status = [], qwenlib.STATUS_PARSE_ERROR
    if obj is not None:
        status = qwenlib.STATUS_OK
        for item in obj["findings"]:
            if not (isinstance(item, dict) and str(item.get("line", "")).isdigit()):
                continue
            sev = str(item.get("severity", "")).lower()
            findings.append(
                finlib.make_finding(
                    case_file=case_file,
                    line=int(item["line"]),
                    cwe=finlib.extract_cwe(
                        [f"CWE-{item.get('cwe')}", str(item.get("cwe"))]
                    ),
                    severity=sev if sev in finlib.SEVERITIES else "",
                    explanation=str(item.get("explanation", "")),
                )
            )
    return findings, status, state


def _run_cell(m: str, args: argparse.Namespace) -> None:
    model = MODELS[m]
    run_id = _run_id(m)
    stage = os.path.join(OUT_DIR, "_stage")
    run_args = argparse.Namespace(
        benchmark_dir="benchmark",
        run_id=run_id,
        raw_dir=os.path.join(OUT_DIR, "raw"),
        results_dir=stage,
    )
    paths = runlib.prepare_cases(run_args, AGENT, keep_cache=True)
    case_map = paths["case_map"]
    if args.max_snippets:
        case_map = case_map.head(args.max_snippets)
    client = openai.OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        timeout=900,
        max_retries=0,
    )
    trace_dir = os.path.join(paths["work_dir"], "traces")
    hio.create_dir(trace_dir, incremental=True)
    started_at = runlib.get_timestamp()
    start = time.time()
    findings, statuses = [], []
    totals = {"tokens_in": 0, "tokens_out": 0, "n_requests": 0, "n_retries": 0}
    for row in tqdm(case_map.itertuples(index=False), total=len(case_map)):
        code = hio.from_file(os.path.join(paths["cases_dir"], row.case_file))
        t0 = time.time()
        f, status, state = _single_shot(
            client, model, code, row.case_file, args.max_tokens
        )
        hio.to_json(os.path.join(trace_dir, row.case_file + ".json"), dict(state))
        for k in totals:
            totals[k] += int(state.get(k, 0))
        statuses.append(
            {
                "case_file": row.case_file,
                "status": status,
                "n_findings": len(f),
                "seconds": round(time.time() - t0, 1),
            }
        )
        _LOG.info("%s: %s", row.case_file, statuses[-1])
        if status == qwenlib.STATUS_OK:
            findings.extend(f)
    n_parse_errors = sum(s["status"] == qwenlib.STATUS_PARSE_ERROR for s in statuses)
    meta = {
        "tool_version": "qwen baseline v1 (single-shot, no LangGraph, no nodes)",
        "model": model,
        "base_url": "http://localhost:11434/v1",
        "configs": [
            "Experiment 0: one plain prompt per snippet, no analyze/verify/emit graph",
            "same analyze prompt text as Exp 1 base; no CoT, no few-shot, no sweep, no localize",
            "plain prompted JSON, no function calling",
            f"Ollama tag {model}, Q4_K_M quant",
            "non-thinking: temperature 0.0, reasoning_effort=none",
            "parse failure or API error: retry once at temperature 0.3 (shared with Exp 1-4), then parse_error",
            f"max_tokens={args.max_tokens}",
            "standalone condition: not comparable to 120b agents",
        ],
        "started_at": started_at,
        "seconds": round(time.time() - start, 2),
        "cost_usd": 0.0,
        "condition": f"exp0 single-shot plain ({model}), temp 0",
        "graph_flags": {
            "graph": False,
            "sweep": False,
            "localize": False,
            "soft_verify": False,
            "cot": False,
            "fewshot": False,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
        },
        "n_parse_errors": n_parse_errors,
        **totals,
        "statuses": statuses,
    }
    failed = {s["case_file"] for s in statuses if s["status"] != qwenlib.STATUS_OK}
    meta["unscored_case_files"] = sorted(failed)
    scored_map = case_map[~case_map["case_file"].isin(failed)]
    runlib.finish_run(findings, meta, args=run_args, agent=AGENT, case_map=scored_map)
    src = os.path.join(stage, AGENT, run_id)
    # Meta first, findings last: findings existing means the cell is done.
    shutil.move(src + ".meta.json", os.path.join(OUT_DIR, run_id + ".meta.json"))
    shutil.move(
        src + ".findings.jsonl", os.path.join(OUT_DIR, run_id + ".findings.jsonl")
    )
    shutil.rmtree(stage, ignore_errors=True)


def _score():
    """
    Score the finished Exp 0 cells and the Exp 1 plain base rows (same scorer).
    """
    import qwen_ablation as qabl

    tmp = os.path.join(OUT_DIR, "_score_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    agent_dir = os.path.join(tmp, AGENT)
    os.makedirs(agent_dir)
    ids = []
    srcs = []
    for m in MODELS:
        if _is_done(m):
            srcs.append((_run_id(m), OUT_DIR))
        srcs.append((f"{m}_plain", os.path.join(BASE_DIR, AGENT)))
    for rid, d in srcs:
        ok = True
        for ext in (".findings.jsonl", ".meta.json"):
            p = os.path.abspath(os.path.join(d, rid + ext))
            if not os.path.exists(p):
                ok = False
                break
        if ok:
            for ext in (".findings.jsonl", ".meta.json"):
                os.symlink(
                    os.path.abspath(os.path.join(d, rid + ext)),
                    os.path.join(agent_dir, rid + ext),
                )
            ids.append(rid)
    try:
        return qabl.get_table(tmp, "benchmark", ids) if ids else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write_summary() -> str:
    table = _score()

    def row(rid: str):
        if table is None or rid not in table.index:
            return ["MISSING"] + [""] * (len(METRICS) + 1)
        r = table.loc[rid]
        return [f"{r[c]:.3f}" for c, _ in METRICS] + [
            str(int(r["n_scored"])),
            str(int(r["parse_errors"])),
        ]

    hdr = (
        "| model | condition | run_id | "
        + " | ".join(h for _, h in METRICS)
        + " | n_scored | parse_errors |"
    )
    sep = "|" + "|".join(["---"] * (3 + len(METRICS) + 2)) + "|"
    lines = [
        "# Exp 0: single-shot baseline (no LangGraph, no nodes)",
        "",
        "One plain \"find the vulnerabilities\" call per snippet to the raw model:",
        "no analyze/verify/emit graph, no sweep, no localize, no CoT, no few-shot.",
        "Temperature 0, non-thinking, Q4_K_M. Same scorer as Exp 1-4: +/-3 line window,",
        "de-dup, CWE-1000 parent/child tolerance (no pillars), right-line-wrong-class",
        "handling; `parse_errors` snippets are excluded from scoring, never counted as",
        "safe (`n_scored` is the denominator). Single deterministic run per cell.",
        "",
        hdr,
        sep,
    ]
    for m, model in MODELS.items():
        lines.append(
            f"| {model} | Exp 0 single-shot | {_run_id(m)} | "
            + " | ".join(row(_run_id(m)))
            + " |"
        )
    lines += [
        "",
        "## Reference: Exp 1 base (plain), same prompt text plus verify node",
        "",
        "Read from the committed `results/normalized/qwen_agent/{m4b|m9b}_plain`, not re-run.",
        "",
        hdr,
        sep,
    ]
    for m, model in MODELS.items():
        lines.append(
            f"| {model} | Exp 1 base (analyze->verify->emit) | {m}_plain | "
            + " | ".join(row(f"{m}_plain"))
            + " |"
        )
    text = "\n".join(lines) + "\n"
    hio.to_file(os.path.join(OUT_DIR, "exp0_summary.md"), text)
    return text


def _main() -> None:
    global OUT_DIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--max_snippets", type=int, default=0, help="Testing only")
    p.add_argument("--only", default="", help="Comma list of m4b,m9b")
    p.add_argument("--summary_only", action="store_true")
    p.add_argument("--out_dir", default=OUT_DIR, help="Testing only (smoke tests)")
    args = p.parse_args()
    OUT_DIR = args.out_dir
    hdbg.init_logger(verbosity=logging.INFO, use_exec_path=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"helpers: {hdbg.__file__}", flush=True)
    if not args.summary_only:
        only = set(filter(None, args.only.split(",")))
        for m in MODELS:
            if only and m not in only:
                continue
            if _is_done(m):
                print(f"SKIP {_run_id(m)} (done)", flush=True)
                continue
            print(f"CELL_START {_run_id(m)}", flush=True)
            _run_cell(m, args)
            print(f"CELL_END {_run_id(m)}", flush=True)
    if all(_is_done(m) for m in MODELS) or args.summary_only:
        print(_write_summary(), flush=True)


if __name__ == "__main__":
    _main()
