#!/usr/bin/env python

"""
Ask VulnLLM-R-7B, a reasoning model fine-tuned for vulnerability detection, to
review each snippet. The model runs locally in `llama-server` (llama.cpp); see
`results/VULNLLM_R.md` to build it and to start the server.

The model is called alone, with no agent loop and no CWE policy. It reports a
verdict and a CWE but no line, so the `native` prompt is scored at snippet level
only; the `line` prompt adds numbered lines and asks for a location.

Raw answers are cached in `results/raw/<agent>/<run_id>/responses/`, so a run
that is stopped restarts with the same command. A snippet whose answer has no
valid verdict (e.g., it was cut at `--max_tokens`) is left out of the scored
snippets and counted in `n_parse_errors`: it is never counted as safe.

# Smoke test on 2 snippets
> runners/run_vulnllm_r.py --run_id smoke --max_snippets 2

# Full run with the authors' prompt
> runners/run_vulnllm_r.py --run_id r1

# Full run asking for a line
> runners/run_vulnllm_r.py --run_id line_r1 --prompt line
"""

import argparse
import hashlib
import logging
import os
import subprocess
import time
from typing import Any, Dict

import openai

import helpers.hdbg as hdbg
import helpers.hparser as hparser

from lib import runner_lib as runlib
from lib import vulnllm_lib as vulllib

_LOG = logging.getLogger(__name__)

# Weights served by the local server. The repo moved from `UCSB-SURFI`; Hugging
# Face redirects the old name.
_WEIGHTS_REPO = "Virtue-AI-HUB/VulnLLM-R-7B"
_WEIGHTS_REVISION = "8cd13d7a35f13b187102dba166413d4450836a40"

# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    runlib.add_runner_args(parser)
    parser.add_argument(
        "--agent", action="store", default="vulnllm_r", help="Name of the agent"
    )
    parser.add_argument(
        "--model",
        action="store",
        default="VulnLLM-R-7B-Q8_0",
        help="Model name sent to the server, and stored in the run",
    )
    parser.add_argument(
        "--base_url",
        action="store",
        default="http://localhost:8080/v1",
        help="OpenAI-compatible endpoint of `llama-server`",
    )
    parser.add_argument(
        "--prompt",
        action="store",
        default="native",
        choices=vulllib.CONFIGS,
        help="`native` is the authors' prompt; `line` also asks for a line",
    )
    parser.add_argument(
        "--max_tokens",
        action="store",
        type=int,
        default=8192,
        help="Cap on an answer, reasoning included (the authors' eval value)",
    )
    parser.add_argument(
        "--gguf_file",
        action="store",
        default="third_party/models/vulnllm-r-7b-q8_0.gguf",
        help="Model file of the server, hashed into the run metadata",
    )
    parser.add_argument(
        "--llama_cpp_dir",
        action="store",
        default="third_party/llama.cpp",
        help="llama.cpp checkout, whose revision goes into the run metadata",
    )
    parser.add_argument(
        "--snippet_ids",
        action="store",
        default="",
        help="Comma-separated snippet ids to review, e.g., `SEED-001`",
    )
    parser.add_argument(
        "--max_snippets",
        action="store",
        type=int,
        default=0,
        help="Only review the first N snippets (0 = all)",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _get_sha256(path: str) -> str:
    """
    Return the SHA-256 of a file, or `""` if it does not exist.
    """
    sha = ""
    if os.path.exists(path):
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        sha = digest.hexdigest()
    return sha


def _get_git_revision(path: str) -> str:
    """
    Return the HEAD commit of a checkout, or `""` if there is none.
    """
    revision = ""
    if os.path.isdir(path):
        completed = subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        revision = completed.stdout.strip()
    return revision


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    # Keep the cached answers of previous attempts of this run.
    paths = runlib.prepare_cases(args, args.agent, keep_cache=True)
    case_map = paths["case_map"]
    if args.snippet_ids:
        wanted = [sid.strip() for sid in args.snippet_ids.split(",")]
        missing = sorted(set(wanted) - set(case_map["snippet_id"]))
        hdbg.dassert_eq(len(missing), 0, "Unknown snippet ids: %s", missing)
        case_map = case_map[case_map["snippet_id"].isin(wanted)]
    if args.max_snippets:
        case_map = case_map.head(args.max_snippets)
    case_map = case_map.reset_index(drop=True)
    # The local server needs no key; a long answer can take minutes.
    client = openai.OpenAI(
        api_key="none", base_url=args.base_url, max_retries=0, timeout=1800
    )
    started_at = runlib.get_timestamp()
    start = time.time()
    result = vulllib.review_cases(
        client,
        case_map,
        cases_dir=paths["cases_dir"],
        cache_dir=os.path.join(paths["work_dir"], "responses"),
        model=args.model,
        config=args.prompt,
        agent=args.agent,
        max_tokens=args.max_tokens,
    )
    # Score only the snippets with a valid verdict.
    scored = case_map[case_map["case_file"].isin(result["reviewed"])]
    _LOG.info(
        "%s of %s snippets have a valid verdict, %s were cut or malformed",
        len(scored),
        len(case_map),
        len(result["failed"]),
    )
    hdbg.dassert_lt(0, len(scored), "No answer had a valid verdict")
    tokens_per_second = 0.0
    if result["generation_seconds"] > 0:
        tokens_per_second = result["tokens_out"] / result["generation_seconds"]
    meta: Dict[str, Any] = {
        "tool_version": f"prompt-{vulllib.get_prompt_version()}",
        "model": args.model,
        "weights": f"{_WEIGHTS_REPO}@{_WEIGHTS_REVISION}",
        "model_sha256": _get_sha256(args.gguf_file),
        "llama_cpp_revision": _get_git_revision(args.llama_cpp_dir),
        "base_url": args.base_url,
        "configs": [
            f"{args.prompt} prompt, temperature 0, max_tokens "
            f"{args.max_tokens}, no system prompt, no CWE policy"
        ],
        "started_at": started_at,
        "seconds": round(time.time() - start, 2),
        "cost_usd": 0.0,
        "tokens_in": result["tokens_in"],
        "tokens_out": result["tokens_out"],
        "n_requests": result["n_requests"],
        "n_parse_errors": len(result["failed"]),
        "n_truncated": result["n_truncated"],
        "tokens_per_second": round(tokens_per_second, 1),
    }
    runlib.finish_run(
        result["findings"], meta, args=args, agent=args.agent, case_map=scored
    )


if __name__ == "__main__":
    _main(_parse())
