"""
Exact answers from the decision graph: no search and no answer model.

Each lookup returns text plus the
record ids it used. Empty results say "none detected", never "none exist": the graph holds only what was found.
"""

from .graph import (
    _in,
    governing_records,
    linked_files,
    references,
    superseded_by,
    supersedes,
)

LIST_LIMIT = 3


def _title(deps, rid: str) -> str:
    return deps.records[rid]["title"] if rid in deps.records else rid


def _line(deps, rid: str) -> str:
    return f"- {rid}: {_title(deps, rid)}"


def _edge_text(deps, rid: str, edge: dict) -> str:
    scope = " (part of it)" if edge.get("scope") == "partial" else ""
    statement = (
        f' The replaced statement: "{edge["statement"]}"'
        if edge.get("statement")
        else ""
    )
    return f"{_line(deps, rid)}{scope}.{statement}".replace("..", ".")


def run_lookup(lookup: str, entities: dict, deps) -> tuple[str, list[str]]:
    graph, records = deps.graph, deps.records
    if lookup == "governing_records":
        path = entities["path"]
        found = governing_records(graph, path)
        if not found:
            matches = [
                n
                for n, d in graph.nodes(data=True)
                if d["kind"] == "file" and n.endswith("/" + path)
            ]
            found = governing_records(graph, matches[0]) if matches else []
        found = sorted(found, key=lambda r: records[r]["date"])
        text = (
            f"Decisions governing {path}:\n"
            + "\n".join(_line(deps, r) for r in found)
            if found
            else f"No decision governs {path}."
        )
        return text, found
    if lookup in (
        "governed_files",
        "superseded_by",
        "supersedes",
        "references",
        "referenced_by",
    ):
        rid = entities["record"]
        if lookup == "governed_files":
            files = linked_files(graph, rid)
            text = (
                f"Code files linked to {rid} ({len(files)}):\n"
                + "\n".join(f"- {f}" for f in files[:25])
                + (
                    f"\n... and {len(files) - 25} more."
                    if len(files) > 25
                    else ""
                )
                if files
                else f"No code files were detected for {rid}."
            )
            return text, [rid]
        if lookup == "superseded_by":
            found = superseded_by(graph, rid)
            text = (
                f"{rid} is replaced by:\n"
                + "\n".join(_edge_text(deps, r, e) for r, e in found)
                if found
                else f"No record was detected that replaces {rid}."
            )
            return text, [rid] + [r for r, _ in found]
        if lookup == "supersedes":
            found = supersedes(graph, rid)
            text = (
                f"{rid} replaces:\n"
                + "\n".join(_edge_text(deps, r, e) for r, e in found)
                if found
                else f"No record was detected that {rid} replaces."
            )
            return text, [rid] + [r for r, _ in found]
        if lookup == "references":
            found = references(graph, rid)
            text = (
                f"{rid} links to:\n" + "\n".join(_line(deps, r) for r in found)
                if found
                else f"{rid} links to no other record."
            )
            return text, [rid] + found
        found = sorted(u for u, _ in _in(graph, rid, "references"))
        text = (
            f"Records that link to {rid}:\n"
            + "\n".join(_line(deps, r) for r in found)
            if found
            else f"No record links to {rid}."
        )
        return text, [rid] + found
    if lookup == "list_superseded":
        edges = [
            (u, v, d)
            for u, v, d in graph.edges(data=True)
            if d["kind"] == "supersedes"
        ]
        edges.sort(key=lambda e: records[e[0]]["date"])
        if not edges:
            return "No replacement relation was detected among the records.", []
        lines = [
            f"- {u} replaces {'part of ' if d.get('scope') == 'partial' else ''}{v}"
            + (f': "{d["statement"]}"' if d.get("statement") else "")
            for u, v, d in edges
        ]
        return (
            f"Replacement relations detected ({len(edges)}):\n"
            + "\n".join(lines),
            sorted({r for u, v, _ in edges for r in (u, v)}),
        )
    if lookup == "list_by_date":
        newest = entities.get("order", "newest") == "newest"
        ordered = sorted(
            records, key=lambda r: records[r]["date"], reverse=newest
        )[:LIST_LIMIT]
        label = "newest" if newest else "oldest"
        return (
            f"The {len(ordered)} {label} decisions:\n"
            + "\n".join(
                f"{_line(deps, r)} ({records[r]['date']})" for r in ordered
            ),
            ordered,
        )
    if lookup == "list_stale":
        threshold = deps.settings.stale_warn_threshold
        scored = sorted(
            (
                s
                for s in deps.scores.values()
                if s["stale"] is not None and s["stale"] >= threshold
            ),
            key=lambda s: -s["stale"],
        )
        if not scored:
            return (
                f"No decision reaches the staleness threshold of {threshold:g}.",
                [],
            )
        lines = [
            f"{_line(deps, s['record_id'])} (score {s['stale']:g}, {s['churn_code']} later commits)"
            for s in scored
        ]
        return (
            f"Decisions above the staleness threshold ({threshold:g}):\n"
            + "\n".join(lines),
            [s["record_id"] for s in scored],
        )
    if lookup == "list_unlinked":
        found = sorted(r for r, s in deps.scores.items() if s["stale"] is None)
        text = (
            "Decisions with no linked code:\n"
            + "\n".join(_line(deps, r) for r in found)
            if found
            else "Every decision has linked code."
        )
        return text, found
    raise ValueError(f"unknown graph lookup: {lookup}")
