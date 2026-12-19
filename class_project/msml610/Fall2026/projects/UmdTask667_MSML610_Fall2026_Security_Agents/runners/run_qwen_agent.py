#!/usr/bin/env python

"""
Run the standalone LangGraph agent (analyze -> verify -> emit) with a local
Ollama model on the benchmark.

Standalone condition: score it on its own row, not against the 120b agents.
A snippet whose answer cannot be parsed after one retry is recorded as
`parse_error` in the run meta, never as "not flagged".

# Smoke test on 2 snippets
> runners/run_qwen_agent.py --run_id smoke --max_snippets 2

# Full run
> runners/run_qwen_agent.py --run_id r1
"""

import argparse
import logging
import os
import time

import openai
from tqdm import tqdm

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hparser as hparser

from lib import qwen_agent_lib as qwenlib
from lib import runner_lib as runlib

_LOG = logging.getLogger(__name__)


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=hparser.CustomHelpFormatter
    )
    runlib.add_runner_args(parser)
    parser.add_argument("--agent", default="qwen_agent")
    parser.add_argument("--model", default="qwen3.5:4b-q4_K_M")
    parser.add_argument("--base_url", default="http://localhost:11434/v1")
    parser.add_argument("--max_snippets", type=int, default=0)
    parser.add_argument("--sweep", action="store_true", help="A1: category sweep node")
    parser.add_argument("--localize", action="store_true", help="A2: line+CWE node")
    parser.add_argument("--soft_verify", action="store_true", help="A3: soft verify")
    parser.add_argument("--cot", action="store_true", help="Chain-of-thought JSON")
    parser.add_argument("--fewshot", action="store_true", help="External few-shot")
    parser.add_argument("--temperature", type=float, default=0.0, help="Main-call temperature (retry is always 0.3)")
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--label", default="", help="Condition description for the meta")
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    paths = runlib.prepare_cases(args, args.agent, keep_cache=True)
    case_map = paths["case_map"]
    if args.max_snippets:
        case_map = case_map.head(args.max_snippets)
    client = openai.OpenAI(
        base_url=args.base_url, api_key="ollama", timeout=900, max_retries=0
    )
    graph = qwenlib.build_graph(
        client,
        args.model,
        sweep=args.sweep,
        localize=args.localize,
        soft_verify=args.soft_verify,
        cot=args.cot,
        fewshot=args.fewshot,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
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
        state = graph.invoke({"code": code, "case_file": row.case_file})
        hio.to_json(os.path.join(trace_dir, row.case_file + ".json"), dict(state))
        for k in totals:
            totals[k] += int(state.get(k, 0))
        statuses.append(
            {
                "case_file": row.case_file,
                "status": state["status"],
                "n_candidates": len(state.get("candidates", [])),
                "n_findings": len(state["findings"]),
                "seconds": round(time.time() - t0, 1),
            }
        )
        _LOG.info("%s: %s", row.case_file, statuses[-1])
        if state["status"] == qwenlib.STATUS_OK:
            findings.extend(state["findings"])
    n_parse_errors = sum(s["status"] == qwenlib.STATUS_PARSE_ERROR for s in statuses)
    if n_parse_errors:
        _LOG.warning(
            "%s parse_error snippets (counted as unreviewed, see meta statuses)",
            n_parse_errors,
        )
    meta = {
        "tool_version": "qwen_agent v1 (langgraph analyze->verify->emit)",
        "model": args.model,
        "base_url": args.base_url,
        "configs": [
            "plain prompted JSON, no function calling",
            f"Ollama tag {args.model}, Q4_K_M quant (see model field; 4B id d8b0f5e9760c, 9B id 56671c2ab938)",
            f"non-thinking: main temperature {args.temperature}, reasoning_effort=none",
            "parse failure or API error (e.g. Ollama repeat-limit 500): retry once at temperature 0.3, then parse_error",
            f"max_tokens={args.max_tokens} per call",
            "standalone condition: not comparable to 120b agents",
        ],
        "started_at": started_at,
        "seconds": round(time.time() - start, 2),
        "cost_usd": 0.0,
        "condition": args.label or "base",
        "graph_flags": {
            "sweep": args.sweep,
            "localize": args.localize,
            "soft_verify": args.soft_verify,
            "cot": args.cot,
            "fewshot": args.fewshot,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        },
        "n_parse_errors": n_parse_errors,
        **totals,
        "statuses": statuses,
    }
    # Never score a parse_error snippet as "not flagged": leave it out of the
    # scored snippets (finish_run stores `snippet_ids` from the case map).
    failed = {s["case_file"] for s in statuses if s["status"] != qwenlib.STATUS_OK}
    meta["unscored_case_files"] = sorted(failed)
    scored_map = case_map[~case_map["case_file"].isin(failed)]
    runlib.finish_run(findings, meta, args=args, agent=args.agent, case_map=scored_map)


if __name__ == "__main__":
    _main(_parse())
