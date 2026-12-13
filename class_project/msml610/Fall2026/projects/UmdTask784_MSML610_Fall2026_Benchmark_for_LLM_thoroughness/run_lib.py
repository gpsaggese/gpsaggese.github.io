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
import contextlib
import dataclasses
import hashlib
import json
import logging
import pathlib
import platform
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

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
    corpus: injlib.Corpus,
    n: int,
    n_lines: int,
    n_docs: int,
    rule: str = "bare_except",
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
            doc = injlib.make_document(corpus, n, n_lines, seed, rule=rule)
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
    rule: str = "bare_except",
    self_report: bool = False,
    rotate: Optional[float] = None,
    rotate_cut: Optional[int] = None,
) -> Dict[str, object]:
    """
    Return one result row: settings, document, answer accounting and score.

    With `self_report`, the row also has what the model said about its list
    (`sr_count`, `sr_checked_all`, `sr_confidence`) and the real size of the
    list (`n_listed`), to compare with `sr_count`. With `rotate`, it has the
    moved share and `rotate_cut` (see `inject_lib.rotate_document`).
    """
    kinds = [s.kind for s in doc.sites]
    row: Dict[str, object] = {
        "status": "ok",
        "provider": req.provider,
        "model": req.model,
        "effort": req.effort,
        "max_tokens": req.max_tokens,
        "rule": rule,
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
    if self_report:
        report = scolib.parse_self_report(resp.text)
        row["self_report"] = True
        # Distinct lines the model listed, None when it gave no usable list.
        row["n_listed"] = (
            len(score.hit_lines) + len(score.fp_lines)
            if score.answer_ok
            else None
        )
        row["sr_count"] = report.count
        row["sr_checked_all"] = report.checked_all
        row["sr_confidence"] = report.confidence
    if rotate:
        # Lines in the row are lines of the rotated document.
        row["rotate"] = rotate
        row["rotate_cut"] = rotate_cut
    return row


def _run_chunked(
    client: llmcli.LLMClient,
    doc: injlib.Document,
    *,
    n: int,
    n_lines: int,
    seed: int,
    chunk_lines: int,
    provider: str,
    model: str,
    max_tokens: int,
    effort: Optional[str],
    rule: str,
    dry_run: bool,
    count_tokens: bool,
    rotate: Optional[float],
    rotate_cut: Optional[int],
) -> List[Dict[str, object]]:
    """
    Ask about each piece of `doc` on its own and score the merged answer
    (experiment E4, chunking).

    Each piece is a normal list-mode prompt on a shorter file numbered from
    line 1 (`inject_lib.split_document`). The lines each answer lists are
    moved back to document lines, lines outside their piece are dropped and
    counted, and the union is scored as one answer on the whole document.
    The row adds `chunk_lines`, `n_pieces`, `pieces_unparsed`,
    `piece_out_of_range` and the tokens of each piece (the price step is per
    call). A dry run returns one planned row per piece instead.
    """
    pieces = injlib.split_document(doc, chunk_lines, rule=rule)
    reqs = [
        llmcli.LLMRequest(
            provider=provider,
            model=model,
            prompt=scolib.build_prompt(piece, "list", rule=rule),
            max_tokens=max_tokens,
            effort=effort,
        )
        for _, piece in pieces
    ]
    if dry_run:
        rows: List[Dict[str, object]] = []
        for i, ((_, piece), req) in enumerate(zip(pieces, reqs)):
            row: Dict[str, object] = {
                "status": "planned",
                "rule": rule,
                "mode": "list",
                "n": n,
                "L": n_lines,
                "seed": seed,
                "piece": i + 1,
                "n_pieces": len(pieces),
                "piece_lines": piece.n_lines,
                "prompt_chars": len(req.prompt),
                "cached": client.get_cached(req) is not None,
            }
            if count_tokens and not row["cached"]:
                row["input_tokens"] = client.count_input_tokens(req)
            rows.append(row)
        return rows
    resps = [client.complete(req) for req in reqs]
    listed: Set[int] = set()
    unparsed = 0
    out_of_range = 0
    for (offset, piece), resp in zip(pieces, resps):
        found = scolib.parse_line_list(resp.text)
        if found is None:
            unparsed += 1
            continue
        for line in found:
            if 1 <= line <= piece.n_lines:
                listed.add(offset + line)
            else:
                out_of_range += 1
    answer = f"ANSWER: [{', '.join(str(x) for x in sorted(listed))}]"
    reasoning = [r.reasoning_tokens for r in resps]
    merged = llmcli.LLMResponse(
        text=answer,
        input_tokens=sum(r.input_tokens for r in resps),
        output_tokens=sum(r.output_tokens for r in resps),
        reasoning_tokens=None if None in reasoning else sum(reasoning),
        stop_reason="max_tokens" if any(r.truncated for r in resps) else "end",
        served_model=resps[0].served_model,
        latency_s=sum(r.latency_s for r in resps),
        created_at=resps[0].created_at,
        cached=all(r.cached for r in resps),
    )
    score = scolib.score_answer(doc, answer, "list", rule=rule)
    row = _row(
        reqs[0],
        doc,
        n,
        n_lines,
        "list",
        None,
        merged,
        score,
        rule,
        rotate=rotate,
        rotate_cut=rotate_cut,
    )
    joined = "\n".join(req.key() for req in reqs)
    row["key"] = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    # The merged list always parses, so a piece without a list shows here.
    row["answer_ok"] = unparsed == 0
    row["chunk_lines"] = chunk_lines
    row["n_pieces"] = len(pieces)
    row["pieces_unparsed"] = unparsed
    row["piece_out_of_range"] = out_of_range
    row["piece_input_tokens"] = [r.input_tokens for r in resps]
    row["piece_output_tokens"] = [r.output_tokens for r in resps]
    return [row]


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
    rule: str = "bare_except",
    count_tokens: bool = False,
    self_report: bool = False,
    rotate: Optional[float] = None,
    chunk_lines: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Run every (mode, N, L, document) and return the result rows.

    :param ns: numbers of violations
    :param ls: document lengths in lines
    :param n_docs: documents per cell
    :param rule: the rule (the corpus must be loaded for the same rule)
    :param count_tokens: in a dry run, also count the exact input tokens of
        every call that is not cached (Anthropic only, no model run)
    :param self_report: list mode only, also ask the model for a count,
        whether it checked every line, and its confidence (see
        `score_lib.SELF_REPORT_TEXT`). These prompts differ from the plain
        ones, so they are cached and paid separately
    :param rotate: move about this share of each document from its end to
        its front, whole top-level statements (experiment E2, see
        `inject_lib.rotate_document`). The documents are the same as without
        it, only rotated
    :param chunk_lines: list mode only, ask about pieces of at most this many
        lines one at a time and score the merged answer (experiment E4, see
        `_run_chunked`). One row per document
    :param modes: modes of `score_lib.MODES`
    :param fmt: answer format of the fix modes
    :param out_path: JSONL file to write rows to as they come (overwritten)
    :param dry_run: build documents and prompts, call no API, and return one
        row per planned call with its prompt size and whether it is cached
    :return: the rows
    """
    if self_report and any(mode != "list" for mode in modes):
        raise ValueError(f"self_report needs modes=['list'], got {list(modes)}")
    if chunk_lines and (self_report or any(mode != "list" for mode in modes)):
        raise ValueError("chunk_lines needs modes=['list'] and no self_report")
    rows: List[Dict[str, object]] = []
    # The output file is closed by `stack` when the run ends or fails.
    with contextlib.ExitStack() as stack:
        out = None
        if out_path:
            pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            out = stack.enter_context(open(out_path, "w", encoding="utf-8"))

        def emit(row: Dict[str, object]) -> None:
            rows.append(row)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()

        for n_lines in ls:
            for n in ns:
                for seed, doc in iter_cell_docs(
                    corpus, n, n_lines, n_docs, rule
                ):
                    if doc is None:
                        emit(
                            {
                                "status": "skipped",
                                "n": n,
                                "L": n_lines,
                                "seed": seed,
                            }
                        )
                        continue
                    cut = None
                    if rotate:
                        doc, cut = injlib.rotate_document(doc, rotate, rule=rule)
                    if chunk_lines:
                        for row in _run_chunked(
                            client,
                            doc,
                            n=n,
                            n_lines=n_lines,
                            seed=seed,
                            chunk_lines=chunk_lines,
                            provider=provider,
                            model=model,
                            max_tokens=max_tokens,
                            effort=effort,
                            rule=rule,
                            dry_run=dry_run,
                            count_tokens=count_tokens,
                            rotate=rotate,
                            rotate_cut=cut,
                        ):
                            emit(row)
                        if not dry_run:
                            _LOG.info(
                                "chunked N=%s L=%s seed=%s recall=%s",
                                n,
                                n_lines,
                                seed,
                                rows[-1]["recall"],
                            )
                        continue
                    for mode in modes:
                        cell_fmt = None if mode == "list" else fmt
                        prompt = scolib.build_prompt(
                            doc,
                            mode,
                            fmt=fmt,
                            rule=rule,
                            self_report=self_report,
                        )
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
                                    "rule": rule,
                                    "mode": mode,
                                    "n": n,
                                    "L": n_lines,
                                    "seed": seed,
                                    "prompt_chars": len(prompt),
                                    "cached": client.get_cached(req) is not None,
                                }
                            )
                            if count_tokens and not rows[-1]["cached"]:
                                rows[-1]["input_tokens"] = (
                                    client.count_input_tokens(req)
                                )
                            continue
                        resp = client.complete(req)
                        score = scolib.score_answer(
                            doc, resp.text, mode, fmt=fmt, rule=rule
                        )
                        emit(
                            _row(
                                req,
                                doc,
                                n,
                                n_lines,
                                mode,
                                cell_fmt,
                                resp,
                                score,
                                rule,
                                self_report=self_report,
                                rotate=rotate,
                                rotate_cut=cut,
                            )
                        )
                        _LOG.info(
                            "%s N=%s L=%s seed=%s recall=%s",
                            mode,
                            n,
                            n_lines,
                            seed,
                            score.recall,
                        )
    return rows


# #############################################################################
# CLI
# #############################################################################


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", required=True, choices=llmcli.PROVIDERS)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--rule", default="bare_except", choices=sorted(scolib.RULE_TEXT)
    )
    parser.add_argument("--ns", type=int, nargs="+", required=True)
    parser.add_argument("--ls", type=int, nargs="+", required=True)
    parser.add_argument("--n_docs", type=int, default=10)
    parser.add_argument("--modes", nargs="+", default=["list", "fix"])
    parser.add_argument("--fmt", default="edits", choices=scolib.FORMATS)
    parser.add_argument("--effort", default=None)
    parser.add_argument("--max_tokens", type=int, default=16000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--count_tokens",
        action="store_true",
        help="with --dry_run: exact input tokens of the paid calls (Anthropic)",
    )
    parser.add_argument(
        "--self_report",
        action="store_true",
        help="list mode: also ask for a count, whether every line was checked, "
        "and a confidence from 0 to 100",
    )
    parser.add_argument(
        "--rotate",
        type=float,
        default=None,
        help="move about this share of each document (whole top-level "
        "statements) from the end to the front, e.g. 0.4 (experiment E2)",
    )
    parser.add_argument(
        "--chunk_lines",
        type=int,
        default=None,
        help="list mode: ask about pieces of at most this many lines one at a "
        "time and score the merged answer, e.g. 4000 (experiment E4)",
    )
    return parser.parse_args()


def _main() -> None:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    corpus = injlib.load_corpus(rule=args.rule)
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
        rule=args.rule,
        count_tokens=args.count_tokens,
        self_report=args.self_report,
        rotate=args.rotate,
        chunk_lines=args.chunk_lines,
    )
    calls = [r for r in rows if r["status"] in ("planned", "ok")]
    skipped = [r for r in rows if r["status"] == "skipped"]
    print(f"calls: {len(calls)}, skipped seeds: {len(skipped)}")
    if args.dry_run:
        new = [r for r in calls if not r["cached"]]
        print(f"not cached (will be paid): {len(new)}")
        print(
            f"prompt characters to send: {sum(r['prompt_chars'] for r in new):,}"
        )
        if args.count_tokens:
            tokens = [r["input_tokens"] for r in new]
            print(
                f"input tokens to send: {sum(tokens):,} (largest prompt {max(tokens, default=0):,})"
            )
            print(
                f"output tokens at most: {len(new) * args.max_tokens:,} (max_tokens x calls)"
            )
    else:
        print(f"input tokens: {sum(r['input_tokens'] for r in calls):,}")
        print(f"output tokens: {sum(r['output_tokens'] for r in calls):,}")


if __name__ == "__main__":
    _main()
