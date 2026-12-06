"""
Run one model over a grid of (N, L) cells and write one result row per answer.

For every cell, documents are built from seeds 0, 1, 2, ... until `n_docs`
documents exist. A seed whose document cannot be built is skipped and
recorded, so every cell has the same number of documents or is marked
infeasible.

Every model call goes through `llm_client`, so a re-run (or a run that
crashed half way) only pays for the answers that are not cached yet.

Example, check what a run would send without calling any API:

> python run_lib.py --provider anthropic --model claude-haiku-5-5 \
    --ns 1 5 10 20 --ls 200 1000 2000 --n_docs 3 --modes list fix \
    --out results/first_run.jsonl --dry_run

Import as:

import run_lib as runlib
"""

import argparse
import dataclasses
import json
import logging
import pathlib
import platform
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import inject_lib as injlib
import llm_client as llmcli
import score_lib as scolib

_LOG = logging.getLogger(__name__)

# Give up on a cell after this many seeds fail to build.
_MAX_SKIPPED = 10


# #############################################################################
# Documents
# #############################################################################


def iter_cell_docs(
    corpus: injlib.Corpus, n: int, n_lines: int, n_docs: int
) -> Iterator[Tuple[int, Optional[injlib.Document]]]:
    """
    Yield (seed, document) for one cell, with None for a skipped seed.

    Stops after `n_docs` documents, or after `_MAX_SKIPPED` skipped seeds
    (the cell is then infeasible).
    """
    built = 0
    skipped = 0
    seed = 0
    while built < n_docs and skipped < _MAX_SKIPPED:
        try:
            doc = injlib.make_document(corpus, n, n_lines, seed)
        except ValueError:
            skipped += 1
            yield seed, None
        else:
            built += 1
            yield seed, doc
        seed += 1


# #############################################################################
# Runs
# #############################################################################


def _row(
    req: llmcli.LLMRequest,
    doc: injlib.Document,
    n: int,
    n_lines: int,
    mode: str,
    fmt: Optional[str],
    resp: llmcli.LLMResponse,
    score: scolib.Score,
) -> Dict[str, object]:
    """
    Return one result row: settings, document, answer accounting and score.
    """
    kinds = [s.kind for s in doc.sites]
    row: Dict[str, object] = {
        "status": "ok",
        "provider": req.provider,
        "model": req.model,
        "effort": req.effort,
        "max_tokens": req.max_tokens,
        "mode": mode,
        "fmt": fmt,
        "n": n,
        "L": n_lines,
        "seed": doc.seed,
        # Documents come from the pinned stdlib files (corpus_manifest.json).
        "python": platform.python_version(),
        "corpus": injlib.corpus_id(),
        "doc_lines": doc.n_lines,
        "n_natural": kinds.count("natural"),
        "n_synthetic": kinds.count("synthetic"),
        "n_decoys": len(doc.decoy_lines),
        "key": req.key(),
        "served_model": resp.served_model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "reasoning_tokens": resp.reasoning_tokens,
        "stop_reason": resp.stop_reason,
        "truncated": resp.truncated,
        "cached": resp.cached,
    }
    score_fields = dataclasses.asdict(score)
    score_fields.pop("mode")
    score_fields.pop("fmt")
    row.update(score_fields)
    row["all_fixed"] = score.all_fixed
    return row


def run_grid(
    client: llmcli.LLMClient,
    corpus: injlib.Corpus,
    *,
    provider: str,
    model: str,
    ns: Sequence[int],
    ls: Sequence[int],
    n_docs: int,
    modes: Sequence[str],
    fmt: str = "edits",
    effort: Optional[str] = None,
    max_tokens: int = 16000,
    out_path: Optional[str] = None,
    dry_run: bool = False,
) -> List[Dict[str, object]]:
    """
    Run every (mode, N, L, document) and return the result rows.

    :param ns: numbers of violations
    :param ls: document lengths in lines
    :param n_docs: documents per cell
    :param modes: modes of `score_lib.MODES`
    :param fmt: answer format of the fix modes
    :param out_path: JSONL file to write rows to as they come (overwritten)
    :param dry_run: build documents and prompts, call no API, and return one
        row per planned call with its prompt size and whether it is cached
    :return: the rows
    """
    rows: List[Dict[str, object]] = []
    out = None
    if out_path:
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out = open(out_path, "w", encoding="utf-8")

    def emit(row: Dict[str, object]) -> None:
        rows.append(row)
        if out:
            out.write(json.dumps(row) + "\n")
            out.flush()

    try:
        for n_lines in ls:
            for n in ns:
                for seed, doc in iter_cell_docs(corpus, n, n_lines, n_docs):
                    if doc is None:
                        emit({"status": "skipped", "n": n, "L": n_lines, "seed": seed})
                        continue
                    for mode in modes:
                        cell_fmt = None if mode == "list" else fmt
                        prompt = scolib.build_prompt(doc, mode, fmt=fmt)
                        req = llmcli.LLMRequest(
                            provider=provider,
                            model=model,
                            prompt=prompt,
                            max_tokens=max_tokens,
                            effort=effort,
                        )
                        if dry_run:
                            emit(
                                {
                                    "status": "planned",
                                    "mode": mode,
                                    "n": n,
                                    "L": n_lines,
                                    "seed": seed,
                                    "prompt_chars": len(prompt),
                                    "cached": client.get_cached(req) is not None,
                                }
                            )
                            continue
                        resp = client.complete(req)
                        score = scolib.score_answer(doc, resp.text, mode, fmt=fmt)
                        emit(_row(req, doc, n, n_lines, mode, cell_fmt, resp, score))
                        _LOG.info(
                            "%s N=%s L=%s seed=%s recall=%s",
                            mode, n, n_lines, seed, score.recall,
                        )
    finally:
        if out:
            out.close()
    return rows


# #############################################################################
# CLI
# #############################################################################


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", required=True, choices=llmcli.PROVIDERS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ns", type=int, nargs="+", required=True)
    parser.add_argument("--ls", type=int, nargs="+", required=True)
    parser.add_argument("--n_docs", type=int, default=10)
    parser.add_argument("--modes", nargs="+", default=["list", "fix"])
    parser.add_argument("--fmt", default="edits", choices=scolib.FORMATS)
    parser.add_argument("--effort", default=None)
    parser.add_argument("--max_tokens", type=int, default=16000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def _main() -> None:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    corpus = injlib.load_corpus()
    rows = run_grid(
        llmcli.LLMClient(),
        corpus,
        provider=args.provider,
        model=args.model,
        ns=args.ns,
        ls=args.ls,
        n_docs=args.n_docs,
        modes=args.modes,
        fmt=args.fmt,
        effort=args.effort,
        max_tokens=args.max_tokens,
        out_path=args.out,
        dry_run=args.dry_run,
    )
    calls = [r for r in rows if r["status"] in ("planned", "ok")]
    skipped = [r for r in rows if r["status"] == "skipped"]
    print(f"calls: {len(calls)}, skipped seeds: {len(skipped)}")
    if args.dry_run:
        new = [r for r in calls if not r["cached"]]
        print(f"not cached (will be paid): {len(new)}")
        print(f"prompt characters to send: {sum(r['prompt_chars'] for r in new):,}")
    else:
        print(f"input tokens: {sum(r['input_tokens'] for r in calls):,}")
        print(f"output tokens: {sum(r['output_tokens'] for r in calls):,}")


if __name__ == "__main__":
    _main()
