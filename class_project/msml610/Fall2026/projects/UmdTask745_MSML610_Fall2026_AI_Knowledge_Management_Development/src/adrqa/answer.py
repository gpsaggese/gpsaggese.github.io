"""
The online pipeline: route, retrieve, expand, answer, verify (lane 2 of the workflow).

Every result carries a `trace` that records what each stage did, so the UI can show it.
"""

import json
from dataclasses import asdict, dataclass

import networkx as nx

from .config import CONFIGS, DATA_DIR, Settings, get_settings
from .expand import Context, build_context
from .gitstore import GitStore
from .graph import load_graph
from .graph_lookups import run_lookup
from .index import HybridIndex, n_tokens
from .llm import ChatClient, Embedder
from .plain import plain_summary
from .retrieve import retrieve
from .model_router import plan_route
from .router import find_governed_path
from .staleness import warnings_for
from .verify import ABSTAIN_TOKEN, NliScorer, split_claims, verify_claims

SYSTEM_PROMPT = """You answer questions about the design of a software repository using ONLY the sources below.
Each source starts with its ID in square brackets.

Rules:
- Put the IDs of supporting sources in square brackets at the end of each sentence.
- Each sentence makes one claim.
- If sources conflict, prefer the newer one and say that the older one was replaced.
- If a note says a statement was replaced, do not present that statement as current.
- If the sources do not contain the reason asked about, reply with exactly: NO_RECORDED_RATIONALE
- A source that merely mentions a technology does not explain why it was chosen."""


@dataclass
class Deps:
    settings: Settings
    graph: nx.MultiDiGraph
    records: dict
    scores: dict
    index: HybridIndex
    store: GitStore | None
    chat: object
    scorer: object


def load_deps() -> Deps:
    settings = get_settings()
    read = lambda name: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    return Deps(
        settings=settings,
        graph=load_graph(DATA_DIR / "graph.json"),
        records={r["id"]: r for r in read("records.json")},
        scores={s["record_id"]: s for s in read("staleness.json")},
        index=HybridIndex.load(Embedder(settings)),
        store=GitStore(),
        chat=ChatClient(settings),
        scorer=NliScorer(settings.nli_model),
    )


def _result(
    question,
    config,
    route,
    outcome,
    text,
    claims,
    warnings,
    sources,
    raw=None,
    retrieved=None,
) -> dict:
    return {
        "question": question,
        "config": config,
        "route": route,
        "outcome": outcome,
        "text": text,
        "claims": claims,
        "warnings": warnings,
        "sources_checked": sources,
        "raw_answer": raw,
        "retrieved_sources": retrieved or [],
    }


def _graph_answer(
    question: str, config: str, lookup: str, entities: dict, deps: Deps
) -> dict:
    text, found = run_lookup(lookup, entities, deps)
    warnings = []
    if CONFIGS[config].decision_aware:
        for r in found:
            warnings += warnings_for(
                deps.scores[r],
                deps.settings.stale_warn_threshold,
                deps.records[r],
            )
    return _result(
        question,
        config,
        "graph",
        "answered",
        text,
        [],
        warnings,
        found,
        retrieved=found,
    )


def _abstain(
    question, config, route, ctx: Context, claims, raw, retrieved
) -> dict:
    sources = sorted(ctx.blocks)
    text = "No recorded rationale found.\nSources checked: " + ", ".join(sources)
    return _result(
        question,
        config,
        route,
        "abstained",
        text,
        claims,
        [],
        sources,
        raw,
        retrieved,
    )


def select_warnings(
    warnings: list[dict], cited: set[str], hits: list[tuple[dict, float]]
) -> list[dict]:
    """
    Warnings come from the system, not the LLM.

    Keep those about what the answer relies on, plus the best-matching record if its passages name something now gone: the LLM may have
    answered from the code and said nothing about the record's outdated name. Only the top
    record counts, because every lower-ranked chunk would bring warnings on unrelated decisions.
    """
    records = [c for c, _ in hits if c.get("source_type", "record") == "record"]
    top = (
        [c for c in records if c["source_id"] == records[0]["source_id"]]
        if records
        else []
    )

    # Keep warnings only when they affect the retained evidence.
    def keep(w: dict) -> bool:
        if w["record_id"] in cited or w.get("newer") in cited:
            return True
        return w["kind"] == "dead_identifier" and any(
            c["source_id"] == w["record_id"] and w["identifier"] in c["text"]
            for c in top
        )

    # Apply the same warning filter to every record.
    return [w for w in warnings if keep(w)]


def ask(question: str, config: str, deps: Deps, plain: bool = False) -> dict:
    """
    Plain=True adds a plain-words rewrite of the checked answer (one more LLM call).

    Off for the evaluation,
    so it never changes what the evaluation measures.
    """
    trace: dict = {}
    result = _ask(question, config, deps, trace, plain)
    result["trace"] = trace
    return result


def _ask(
    question: str, config: str, deps: Deps, trace: dict, plain: bool = False
) -> dict:
    flags = CONFIGS[config]
    trace["config"] = {"name": config, **asdict(flags)}
    if flags.use_links:
        route, reason = plan_route(
            question, deps.graph, deps.records, deps.chat, deps.settings.router
        )
    else:
        route, reason = (
            "none",
            {
                "how": "off",
                "rule": "this configuration has no router",
                "matched": [],
            },
        )
    trace["route"] = {"value": route, **reason}
    if route == "graph":
        lookup = reason.get("lookup", "governing_records")
        entities = reason.get("entities") or {
            "path": find_governed_path(question, deps.graph)
        }
        result = _graph_answer(question, config, lookup, entities, deps)
        trace["graph"] = {
            "lookup": lookup,
            "entities": entities,
            "path": entities.get("path"),
            "records": result["sources_checked"],
        }
        return result
    # Record routing calls so the UI can explain the selected path.
    calls: list = []
    hits = retrieve(
        deps.index,
        question,
        route,
        flags,
        detail=calls,
        design_intent=reason.get("design_intent"),
    )
    trace["retrieve"] = {
        "calls": calls,
        "mode": "hybrid" if deps.index.has_vectors else "keyword only",
    }
    retrieved = list(dict.fromkeys(c["source_id"] for c, _ in hits))
    ctx = build_context(
        question,
        route,
        hits,
        flags,
        deps.graph,
        deps.records,
        deps.scores,
        deps.index,
        deps.store,
        deps.settings.stale_warn_threshold,
    )
    trace["expand"] = {
        "log": ctx.log,
        "dropped": ctx.dropped,
        "tokens": ctx.tokens,
        "warnings": ctx.warnings,
        "blocks": [
            {
                "source_id": b.source_id,
                "kind": b.kind,
                "date": b.date,
                "tokens": n_tokens(b.text),
                "notes": b.notes,
            }
            for b in ctx.blocks.values()
        ],
    }
    rendered = ctx.render()
    raw = deps.chat.complete(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Sources:\n\n{rendered}\n\nQuestion: {question}",
            },
        ]
    ).strip()
    trace["answer"] = {
        "model": deps.settings.chat_model,
        "system_prompt": SYSTEM_PROMPT,
        "context": rendered,
        "raw": raw,
    }
    trace["verify"] = {
        "enabled": flags.verify,
        "threshold": deps.settings.nli_threshold,
        "model": deps.settings.nli_model,
    }
    if raw.startswith(ABSTAIN_TOKEN):
        return _abstain(question, config, route, ctx, [], raw, retrieved)
    # Check citations before deriving warnings from the final claims.
    claims = verify_claims(
        split_claims(raw),
        ctx.blocks,
        deps.scorer,
        deps.settings.nli_threshold,
        flags.verify,
    )
    text, kept = raw, claims
    if flags.verify:
        kept = [c for c in claims if c["supported"]]
        if not kept:
            return _abstain(question, config, route, ctx, claims, raw, retrieved)
        text = " ".join(
            (f"{c['lead']} " if c.get("lead") else "")
            + f"{c['text']} "
            + " ".join(f"[{i}]" for i in c["citations"])
            for c in kept
        )
        removed = len(claims) - len(kept)
        if removed:
            text += f"\n\n({removed} unsupported sentence{'s' if removed > 1 else ''} removed.)"
    # Limit warnings to records cited by supported claims.
    cited = {c for claim in claims for c in claim["citations"]}
    warnings = select_warnings(ctx.warnings, cited, hits)
    result = _result(
        question,
        config,
        route,
        "answered",
        text,
        claims,
        warnings,
        sorted(ctx.blocks),
        raw,
        retrieved,
    )
    if plain:
        # Only sentences that passed the checks go in. In B0 to B3 nothing is checked, so all of them do.
        summary = plain_summary(
            question,
            [f"{c.get('lead', '')} {c['text']}".strip() for c in kept],
            deps.chat,
        )
        if summary:
            result["plain"] = summary
            trace["plain"] = {
                "model": deps.settings.chat_model,
                **{k: summary[k] for k in ("sentences", "terms", "novel")},
            }
    return result


def render(result: dict) -> str:
    lines = [result["text"]]
    if result["warnings"]:
        lines.append("")
        lines += [
            f"⚠ {w['record_id']}: {w['detail']}" for w in result["warnings"]
        ]
    return "\n".join(lines)
