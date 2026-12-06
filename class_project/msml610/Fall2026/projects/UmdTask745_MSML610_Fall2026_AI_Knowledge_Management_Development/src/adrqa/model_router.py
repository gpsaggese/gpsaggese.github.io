"""
Model router: the chat model picks graph, adr or code (and the graph lookup).

Code finds the entities (a known path, known records) and checks the model's choice against them, so the model
cannot invent a path or a record. If the choice cannot be checked, or no model is available, the rule-based
router in router.py decides instead.
"""

import json
import re

import networkx as nx

from .router import find_governed_path, route_with_reason

# lookup -> (entity it needs, what it answers). All are exact graph lookups: no search and no answer model.
GRAPH_LOOKUPS = {
    "governing_records": (
        "path",
        "which decisions govern a given file or directory",
    ),
    "governed_files": ("record", "which code files a given decision governs"),
    "superseded_by": (
        "record",
        "which newer decisions replace (all or part of) a given decision",
    ),
    "supersedes": ("record", "which older decisions a given decision replaces"),
    "references": ("record", "which decisions a given decision links to"),
    "referenced_by": ("record", "which decisions link to a given decision"),
    "list_superseded": (None, "every replacement relation among the decisions"),
    "list_by_date": (None, "decisions in date order: newest or oldest first"),
    "list_stale": (
        None,
        "decisions whose linked code changed the most since they were written",
    ),
    "list_unlinked": (None, "decisions with no linked code"),
}
ROUTES = ("graph", "adr", "code")
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

ROUTER_PROMPT = """You choose which tool answers a question about a software repository's design decision records (ADRs).
Tools:
- graph: exact lookups over the decision graph, no text search. Use it for questions about relations and metadata:
{lookups}
- adr: search the text of the decision records. Use it to explain reasons, rationale, trade-offs, consequences, or how a decision evolved.
- code: search the source code. Use it for where or how something is implemented.
Entities already found in the question (use only these): {entities}
design_intent matters only for adr. It is true when the question asks about the goals, priorities, trade-offs, or what the team wanted to preserve, avoid, reduce or optimise, and false when it asks what a record says, what was decided, or when.
Reply with JSON only: {{"route": "graph|adr|code", "lookup": "<graph lookup or null>", "path": "<path or null>", "record": "<record id or null>", "order": "newest|oldest|null", "design_intent": true|false, "reason": "<one short sentence>"}}"""


def _slug(record_id: str) -> str:
    return record_id[11:].replace("-", " ")


def find_records(question: str, records: dict) -> list[str]:
    """
    Records the question names, by full id, date prefix, title or slug words, in order of appearance.
    """
    q = question.lower()
    spans: dict[str, int] = {}
    for rid, rec in records.items():
        for key in (rid.lower(), (rec.get("title") or "").lower(), _slug(rid)):
            if key and (pos := q.find(key)) >= 0:
                spans[rid] = min(spans.get(rid, pos), pos)
    for date in _DATE.findall(question):
        same = [r for r in records if r.startswith(date)]
        if len(same) == 1:
            spans.setdefault(same[0], q.find(date))
    # A name inside a longer matched name (participant-context inside participant-context-config) is dropped.
    keep = [
        r
        for r in spans
        if not any(o != r and _slug(r) in _slug(o) for o in spans)
    ]
    return sorted(keep or spans, key=spans.get)


def _json(reply: str) -> dict:
    match = re.search(r"\{.*\}", reply or "", re.S)
    try:
        value = json.loads(match.group(0)) if match else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _none(value):
    return None if value in (None, "", "null", "none", "None") else value


def plan_route(
    question: str,
    graph: nx.MultiDiGraph,
    records: dict,
    chat=None,
    mode: str = "model",
) -> tuple[str, dict]:
    """
    Returns (route, reason) like route_with_reason.

    For a graph route the reason also holds `lookup` and `entities`.
    """
    if mode != "model" or chat is None:
        return route_with_reason(question, graph, chat)
    path = find_governed_path(question, graph)
    found = find_records(question, records)
    shown = json.dumps(
        {
            "path": path,
            "records": [{"id": r, "title": records[r]["title"]} for r in found],
        }
    )
    lookups = "\n".join(
        f"    - {name}: {text}" for name, (_, text) in GRAPH_LOOKUPS.items()
    )
    try:
        reply = chat.complete(
            [
                {
                    "role": "system",
                    "content": ROUTER_PROMPT.format(
                        lookups=lookups, entities=shown
                    ),
                },
                {"role": "user", "content": question},
            ]
        )
    except (
        Exception
    ) as exc:  # no key, network error: fall back rather than fail the question
        chosen, reason = route_with_reason(question, graph, None)
        return chosen, {**reason, "model_error": str(exc)[:200]}
    plan = _json(reply)
    route, lookup = _none(plan.get("route")), _none(plan.get("lookup"))
    entities: dict = {}
    problem = None
    if route not in ROUTES:
        problem = "the model did not return a valid route"
    elif route == "graph":
        if lookup not in GRAPH_LOOKUPS:
            problem = "the model chose graph without a valid lookup"
        else:
            need = GRAPH_LOOKUPS[lookup][0]
            said_path, said_record = (
                _none(plan.get("path")),
                _none(plan.get("record")),
            )
            if need == "path":
                use = (
                    said_path
                    if said_path and find_governed_path(said_path, graph)
                    else path
                )
                entities = {"path": use}
                problem = (
                    None
                    if use
                    else "the lookup needs a known path and none was found"
                )
            elif need == "record":
                use = (
                    said_record
                    if said_record in records
                    else (found[0] if found else None)
                )
                entities = {"record": use}
                problem = (
                    None
                    if use
                    else "the lookup needs a known record and none was found"
                )
            else:
                order = _none(plan.get("order"))
                entities = {
                    "order": order if order in ("newest", "oldest") else "newest"
                }
    if problem:
        chosen, reason = route_with_reason(question, graph, None)
        return chosen, {
            **reason,
            "model_rejected": problem,
            "llm_reply": (reply or "").strip()[:300],
        }
    reason = {
        "how": "model",
        "rule": _none(plan.get("reason")) or "chosen by the model",
        "matched": [],
        "entities": entities,
    }
    if route == "graph":
        reason["lookup"] = lookup
    if route == "adr":
        intent = plan.get("design_intent")
        if isinstance(intent, str):
            intent = {"true": True, "false": False}.get(intent.strip().lower())
        if isinstance(intent, bool):
            reason["design_intent"] = (
                intent  # absent when the model gave no usable value: retrieval then uses its keyword check
            )
    return route, reason
