"""
Graph expansion: turn retrieved chunks into cited context blocks, with warnings.

Every source added to the context records why it is there, so the UI can explain it.
"""

from dataclasses import dataclass, field

import networkx as nx

from .config import Flags
from .graph import linked_files, references, superseded_by, supersedes
from .index import HybridIndex, n_tokens
from .staleness import warnings_for

LINKED_FILES_TOP = 3
MAX_CHAIN_HOPS = (
    3  # how far a chain of replacements is followed in each direction
)
CONTEXT_MAX_TOKENS = 6000


@dataclass
class Block:
    source_id: str
    kind: str  # record, code or readme
    priority: int  # higher is dropped first when the context is over budget
    date: str | None = None
    parts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    title: str | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(self.notes + self.parts)

    @property
    def header(self) -> str:
        """
        What the model is shown about a record besides its text.

        The verifier checks against it too:
        otherwise a sentence about a title or a date could never be supported.
        """
        return (
            f"Decision record: {self.title} ({self.date})."
            if self.title and self.date
            else ""
        )


class Context:
    def __init__(self):
        self.blocks: dict[str, Block] = {}
        self.titles: dict[str, str] = {}
        self.warnings: list[dict] = []
        self.log: list[
            dict
        ] = []  # why each source is here: {source_id, step, detail}
        self.dropped: list[dict] = []
        self.tokens = {"before": 0, "after": 0, "limit": CONTEXT_MAX_TOKENS}

    def add(
        self,
        source_id: str,
        kind: str,
        text: str,
        priority: int,
        date: str | None = None,
        why: tuple[str, str] | None = None,
    ) -> None:
        block = self.blocks.setdefault(
            source_id,
            Block(
                source_id, kind, priority, date, title=self.titles.get(source_id)
            ),
        )
        block.priority = min(block.priority, priority)
        if text and text not in block.parts:
            block.parts.append(text)
        if why:
            entry = {"source_id": source_id, "step": why[0], "detail": why[1]}
            if entry not in self.log:
                self.log.append(entry)

    def fit(self, max_tokens: int = CONTEXT_MAX_TOKENS) -> None:
        """
        Drop whole low-priority blocks, code first, until the context fits.
        """
        order = sorted(
            self.blocks.values(), key=lambda b: (b.kind != "code", -b.priority)
        )
        total = sum(n_tokens(b.text) for b in self.blocks.values())
        self.tokens = {"before": total, "after": total, "limit": max_tokens}
        for block in order:
            if total <= max_tokens or len(self.blocks) == 1:
                break
            size = n_tokens(block.text)
            total -= size
            self.dropped.append(
                {
                    "source_id": block.source_id,
                    "kind": block.kind,
                    "tokens": size,
                }
            )
            del self.blocks[block.source_id]
        self.tokens["after"] = total

    def render(self) -> str:
        sections = []
        for b in sorted(
            self.blocks.values(),
            key=lambda b: (b.kind != "record", b.date or "", b.source_id),
        ):
            head = f"[{b.source_id}]" + (
                f" (decision record, date {b.date})"
                if b.date
                else f" ({b.kind})"
            )
            sections.append(f"{head}\n{b.text}")
        return "\n\n---\n\n".join(sections)


def _decision_and_rationale(record: dict) -> str:
    return "\n\n".join(
        f"{name.title()}: {record['fields'][name]}"
        for name in ("decision", "rationale")
        if record["fields"][name]
    )


def _add_chunk(
    ctx: Context,
    chunk: dict,
    records: dict,
    store,
    flags: Flags,
    priority: int,
    why: tuple[str, str],
) -> None:
    sid = chunk["source_id"]
    if chunk["source_type"] == "record":
        label = (
            "" if chunk["field"] == "whole" else f"{chunk['field'].title()}: "
        )
        ctx.add(
            sid,
            "record",
            label + chunk["text"],
            priority,
            records[sid]["date"],
            why,
        )
    elif chunk["source_type"] == "code":
        text = chunk["text"]
        if flags.use_links and store is not None and chunk["start_line"]:
            blame = store.blame_latest(
                sid, chunk["start_line"], chunk["end_line"]
            )
            if blame:
                text = f"// last changed by {blame['sha']}: {blame['summary']}\n{text}"
                ctx.log.append(
                    {
                        "source_id": sid,
                        "step": "blame",
                        "detail": f"last changed by {blame['sha']}: {blame['summary']}",
                    }
                )
        ctx.add(sid, "code", text, priority, None, why)
    else:
        ctx.add(sid, "readme", chunk["text"], priority, None, why)


def _top_linked_chunks(
    index: HybridIndex, question: str, files: set[str], skip: set[str]
) -> list[dict]:
    """
    Best code chunk per linked file, by BM25 score against the question, then shortest path.
    """
    candidates = files - skip
    if not candidates:
        return []
    ranked = index.rank_bm25(question, ("code",), top=len(index.chunks["code"]))
    best: dict[str, tuple[int, dict]] = {}
    for rank, chunk_id in enumerate(ranked):
        chunk = index.by_id[chunk_id]
        if chunk["source_id"] in candidates and chunk["source_id"] not in best:
            best[chunk["source_id"]] = (rank, chunk)
    # Linked files that share no word with the question still qualify, ranked after those that do.
    for chunk in index.chunks["code"]:
        if chunk["source_id"] in candidates and chunk["source_id"] not in best:
            best[chunk["source_id"]] = (len(ranked), chunk)
    ordered = sorted(best.items(), key=lambda kv: (kv[1][0], len(kv[0])))
    return [v[1] for _, v in ordered[:LINKED_FILES_TOP]]


def build_context(
    question: str,
    route: str,
    hits: list[tuple[dict, float]],
    flags: Flags,
    graph: nx.MultiDiGraph,
    records: dict,
    scores: dict,
    index: HybridIndex,
    store,
    threshold: float,
) -> Context:
    ctx = Context()
    ctx.titles = {rid: r["title"] for rid, r in records.items()}
    for chunk, _ in hits:
        what = (
            chunk["field"]
            if chunk["source_type"] == "record" and chunk["field"] != "whole"
            else chunk["source_type"]
        )
        _add_chunk(
            ctx, chunk, records, store, flags, 0, ("retrieved", f"{what} chunk")
        )
    if flags.use_links and route == "code":
        for chunk, _ in hits:
            for node in (
                graph.predecessors(chunk["source_id"])
                if chunk["source_id"] in graph
                else ()
            ):
                ctx.add(
                    node,
                    "record",
                    _decision_and_rationale(records[node]),
                    1,
                    records[node]["date"],
                    (
                        "governs",
                        f"governs the retrieved file {chunk['source_id'].rsplit('/', 1)[-1]}",
                    ),
                )
    # Track retrieved records before adding graph-derived context.
    retrieved = [b.source_id for b in ctx.blocks.values() if b.kind == "record"]
    if flags.use_links:
        owners: dict[str, list[str]] = {}
        for rid in retrieved:
            for f in linked_files(graph, rid):
                owners.setdefault(f, []).append(rid)
        for chunk in _top_linked_chunks(
            index, question, set(owners), set(ctx.blocks)
        ):
            _add_chunk(
                ctx,
                chunk,
                records,
                store,
                flags,
                3,
                (
                    "linked_file",
                    "linked from " + ", ".join(owners[chunk["source_id"]]),
                ),
            )
    # Add replacement context only for decision-aware configurations.
    if flags.decision_aware:
        _expand_decisions(ctx, retrieved, graph, records)
        for rid in [
            b.source_id for b in ctx.blocks.values() if b.kind == "record"
        ]:
            ctx.warnings += warnings_for(scores[rid], threshold, records[rid])
    ctx.fit()
    return ctx


def _chain(
    graph: nx.MultiDiGraph, start: str, step
) -> list[tuple[int, str, str, dict]]:
    """
    Follow replacements from `start` by repeating `step` (superseded_by for newer, supersedes for older), up to
    MAX_CHAIN_HOPS.

    Returns (hop, via, node, edge), nearest first. Every edge is kept, but a node is expanded once,
    so a loop (A replaces B, B replaces A) ends instead of repeating.
    """
    expanded, frontier, out = {start}, [start], []
    for hop in range(1, MAX_CHAIN_HOPS + 1):
        nxt = []
        for via in frontier:
            for node, edge in step(graph, via):
                out.append((hop, via, node, edge))
                if node not in expanded:
                    expanded.add(node)
                    nxt.append(node)
        frontier = nxt
    return out


def _expand_decisions(
    ctx: Context, retrieved: list[str], graph: nx.MultiDiGraph, records: dict
) -> None:
    def replacement_note(newer: str, older: str, statement: str | None) -> str:
        replaced = (
            f'this statement in {older}: "{statement}"' if statement else older
        )
        return (
            f"Note: {newer} (dated {records[newer]['date']}) replaces {replaced}"
        )

    # Keep replacement excerpts focused on the recorded decision.
    def decision_only(rid: str) -> str:
        return f"Decision: {records[rid]['fields']['decision']}"

    # Follow replacement records without duplicating retrieved content.
    for rid in retrieved:
        newer_chain = _chain(graph, rid, superseded_by)
        for hop, via, newer, edge in newer_chain:
            # The nearest replacement carries its rationale. Further ones add only the decision, to keep long chains small.
            text = (
                _decision_and_rationale(records[newer])
                if hop == 1
                else decision_only(newer)
            )
            where = f"replaces part of {via}" + (
                "" if hop == 1 else f" (hop {hop} from {rid})"
            )
            ctx.add(
                newer,
                "record",
                text,
                1 if hop == 1 else 2,
                records[newer]["date"],
                ("superseded_by", where),
            )
            _note_supersede(
                ctx,
                replacement_note(newer, via, edge.get("statement")),
                newer,
                via,
                records[newer]["title"],
            )
        if len({n for _, _, n, _ in newer_chain}) >= 2:
            # A real chain: say which record is the latest, so "newer overrules older" holds all the way through.
            for node in {rid} | {n for _, _, n, _ in newer_chain}:
                if not superseded_by(graph, node):
                    note = f"Note: {node} is the newest record in this chain of replacements; no later record replaces it."
                    if note not in ctx.blocks[node].notes:
                        ctx.blocks[node].notes.append(note)
                        ctx.log.append(
                            {
                                "source_id": node,
                                "step": "chain_end",
                                "detail": note.removeprefix("Note: "),
                            }
                        )
        for hop, via, older, edge in _chain(graph, rid, supersedes):
            where = f"partly replaced by {via}" + (
                "" if hop == 1 else f" (hop {hop} from {rid})"
            )
            ctx.add(
                older,
                "record",
                decision_only(older),
                2 if hop == 1 else 3,
                records[older]["date"],
                ("supersedes", where),
            )
            _note_supersede(
                ctx,
                replacement_note(via, older, edge.get("statement")),
                via,
                older,
                records[via]["title"],
            )
        for target in references(graph, rid):
            ctx.add(
                target,
                "record",
                decision_only(target),
                2,
                records[target]["date"],
                ("references", f"referenced by {rid}"),
            )


def _note_supersede(
    ctx: Context, note: str, newer: str, older: str, newer_title: str
) -> None:
    for rid in (newer, older):
        if note not in ctx.blocks[rid].notes:
            ctx.blocks[rid].notes.append(note)
    ctx.log.append(
        {
            "source_id": older,
            "step": "supersede_note",
            "detail": note.removeprefix("Note: "),
        }
    )
    warning = {
        "record_id": older,
        "kind": "superseded_statement",
        "newer": newer,
        "detail": note.removeprefix("Note: "),
        "plain": f"A newer decision, “{newer_title}”, overrules part of this one. Where they differ, trust the newer decision.",
    }
    if warning not in ctx.warnings:
        ctx.warnings.append(warning)
