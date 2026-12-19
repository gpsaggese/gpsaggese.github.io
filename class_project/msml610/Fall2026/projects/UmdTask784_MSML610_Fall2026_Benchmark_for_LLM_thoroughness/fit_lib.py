"""
Check that the prompts of a run fit an OpenAI-compatible server (e.g. vLLM)
before paying for the run.

Every planned call of a grid (the same documents and list-mode prompts as
`run_lib`) is counted with the server's own tokenizer through vLLM's
`/tokenize` endpoint, chat template included. The count plus `max_tokens`
must not exceed the server's `max_model_len`, or vLLM rejects the call.

Other tokenizers count the same text differently, so the Anthropic count
of a prompt (`run_lib --dry_run --count_tokens`) says little about how much
of an open model's window it takes.

The output also records how the model was served: the vLLM version, the
served model ids and their context length.

Example, the bare-except cells of A1b against a vLLM server:

> python fit_lib.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --rule bare_except --ns 10 50 --ls 1000 2000 5000 --n_docs 5 \
    --max_tokens 16000 --out results/a1b/fit_qwen3_4b_bare_except.json

The server comes from `THOROUGHNESS_OPENAI_COMPAT_BASE_URL` and its key from
`THOROUGHNESS_OPENAI_COMPAT_API_KEY`, as in `llm_client`.

Import as:

import fit_lib as fitlib
"""

import argparse
import json
import logging
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import inject_lib as injlib
import run_lib as runlib
import score_lib as scolib

_LOG = logging.getLogger(__name__)

# Seconds to wait for one HTTP answer (a 100K-token prompt is counted in
# about a second, the rest is margin).
_HTTP_TIMEOUT_S = 120

# Count one prompt: (prompt) -> (tokens, max_model_len).
Counter = Callable[[str], Tuple[int, int]]


# #############################################################################
# Server
# #############################################################################


def server_root(base_url: str) -> str:
    """
    Return the server root of an OpenAI-compatible base URL.

    `llm_client` takes the base URL with `/v1`, while `/tokenize`, `/health`
    and `/version` live at the root.
    """
    root = base_url.rstrip("/")
    root = root.removesuffix("/v1")
    return root


def _http_json(
    url: str,
    *,
    payload: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    timeout_s: float = _HTTP_TIMEOUT_S,
) -> Any:
    """
    GET `url` (or POST `payload` as JSON) and return the decoded JSON answer.

    :raises urllib.error.HTTPError: on a non-2xx answer
    """
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(
    root: str,
    api_key: Optional[str] = None,
    *,
    timeout_s: float = 1800,
    poll_s: float = 15,
) -> None:
    """
    Wait until the server answers `/health`.

    A server on Modal that has no running container answers 503 while one
    starts (a cold start downloads the weights the first time), so this is
    also the way to wake it up before a run.

    :raises TimeoutError: if the server is not up after `timeout_s`
    """
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            req = urllib.request.Request(f"{root}/health")
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status == 200:
                    return
        except urllib.error.HTTPError as e:
            # 401 / 403 will not fix themselves.
            if e.code in (401, 403):
                raise
            _LOG.info("Server not ready (HTTP %s), waiting", e.code)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            _LOG.info("Server not ready (%s), waiting", e)
        if time.monotonic() > deadline:
            raise TimeoutError(f"{root} not ready after {timeout_s:.0f} s")
        time.sleep(poll_s)


def server_info(root: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Return the vLLM version and the served models with their context length.
    """
    version = _http_json(f"{root}/version", api_key=api_key)
    models = _http_json(f"{root}/v1/models", api_key=api_key)
    return {
        "vllm_version": version.get("version"),
        "models": [
            {
                "id": m.get("id"),
                "root": m.get("root"),
                "max_model_len": m.get("max_model_len"),
            }
            for m in models.get("data", [])
        ],
    }


def vllm_counter(
    root: str, model: str, api_key: Optional[str] = None
) -> Counter:
    """
    Return a counter that tokenizes a prompt on the server.

    The prompt is sent as the only user message, as the `openai_compatible`
    backend of `llm_client` sends it, with the generation prompt added, so
    the count is the input of the real call.
    """

    def count(prompt: str) -> Tuple[int, int]:
        answer = _http_json(
            f"{root}/tokenize",
            payload={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "add_generation_prompt": True,
            },
            api_key=api_key,
        )
        return int(answer["count"]), int(answer["max_model_len"])

    return count


# #############################################################################
# Check
# #############################################################################


def check_grid(
    count: Counter,
    corpus: injlib.Corpus,
    *,
    rule: str,
    ns: Sequence[int],
    ls: Sequence[int],
    n_docs: int,
    max_tokens: int,
) -> List[Dict[str, Any]]:
    """
    Count every planned list-mode prompt of the grid and return one row each.

    Documents come from `run_lib.iter_cell_docs`, so the seeds and skipped
    seeds are the ones the real run uses. A row has the prompt tokens and
    whether `tokens + max_tokens` fits the server's `max_model_len`.
    """
    rows: List[Dict[str, Any]] = []
    for n_lines in ls:
        for n in ns:
            for seed, doc in runlib.iter_cell_docs(
                corpus, n, n_lines, n_docs, rule
            ):
                if doc is None:
                    rows.append(
                        {
                            "status": "skipped",
                            "rule": rule,
                            "n": n,
                            "L": n_lines,
                            "seed": seed,
                        }
                    )
                    continue
                prompt = scolib.build_prompt(doc, "list", rule=rule)
                tokens, max_model_len = count(prompt)
                rows.append(
                    {
                        "status": "counted",
                        "rule": rule,
                        "n": n,
                        "L": n_lines,
                        "seed": seed,
                        "prompt_chars": len(prompt),
                        "prompt_tokens": tokens,
                        "max_tokens": max_tokens,
                        "max_model_len": max_model_len,
                        "fits": tokens + max_tokens <= max_model_len,
                    }
                )
                _LOG.info(
                    "N=%s L=%s seed=%s tokens=%s fits=%s",
                    n,
                    n_lines,
                    seed,
                    tokens,
                    rows[-1]["fits"],
                )
    return rows


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Return the number of calls, the largest prompt, and the calls that do
    not fit.
    """
    counted = [r for r in rows if r["status"] == "counted"]
    largest = max(counted, key=lambda r: r["prompt_tokens"], default=None)
    too_long = [
        {k: r[k] for k in ("rule", "n", "L", "seed", "prompt_tokens")}
        for r in counted
        if not r["fits"]
    ]
    return {
        "calls": len(counted),
        "skipped_seeds": sum(r["status"] == "skipped" for r in rows),
        "largest_prompt_tokens": largest["prompt_tokens"] if largest else None,
        "largest_prompt_cell": (
            {k: largest[k] for k in ("rule", "n", "L", "seed")}
            if largest
            else None
        ),
        "headroom_tokens": (
            largest["max_model_len"]
            - largest["max_tokens"]
            - largest["prompt_tokens"]
            if largest
            else None
        ),
        "too_long": too_long,
        "all_fit": not too_long,
    }


# #############################################################################
# CLI
# #############################################################################


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base_url",
        default=os.environ.get("THOROUGHNESS_OPENAI_COMPAT_BASE_URL"),
        help="server base URL, defaults to THOROUGHNESS_OPENAI_COMPAT_BASE_URL",
    )
    parser.add_argument("--model", required=True, help="served model id")
    parser.add_argument(
        "--rule", default="bare_except", choices=sorted(scolib.RULE_TEXT)
    )
    parser.add_argument("--ns", type=int, nargs="+", required=True)
    parser.add_argument("--ls", type=int, nargs="+", required=True)
    parser.add_argument("--n_docs", type=int, default=10)
    parser.add_argument("--max_tokens", type=int, default=16000)
    parser.add_argument("--out", required=True, help="JSON file to write")
    parser.add_argument(
        "--wait_s",
        type=float,
        default=1800,
        help="how long to wait for a cold server to start",
    )
    return parser.parse_args()


def _main() -> None:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not args.base_url:
        raise ValueError("Set --base_url or THOROUGHNESS_OPENAI_COMPAT_BASE_URL")
    api_key = os.environ.get("THOROUGHNESS_OPENAI_COMPAT_API_KEY")
    root = server_root(args.base_url)
    wait_ready(root, api_key, timeout_s=args.wait_s)
    info = server_info(root, api_key)
    corpus = injlib.load_corpus(rule=args.rule)
    rows = check_grid(
        vllm_counter(root, args.model, api_key),
        corpus,
        rule=args.rule,
        ns=args.ns,
        ls=args.ls,
        n_docs=args.n_docs,
        max_tokens=args.max_tokens,
    )
    summary = summarize(rows)
    record = {
        "server": info,
        "base_url": args.base_url,
        "model": args.model,
        "rule": args.rule,
        "ns": args.ns,
        "ls": args.ls,
        "n_docs": args.n_docs,
        "max_tokens": args.max_tokens,
        "corpus": injlib.corpus_id(),
        "summary": summary,
        "rows": rows,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"server": info, "summary": summary}, indent=1))
    print(f"wrote {out}")
    if not summary["all_fit"]:
        sys.exit(1)


if __name__ == "__main__":
    _main()
