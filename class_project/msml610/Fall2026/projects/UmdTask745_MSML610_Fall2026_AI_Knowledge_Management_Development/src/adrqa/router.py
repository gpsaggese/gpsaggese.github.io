"""
Route a question to adr, code or graph: rules first, one cheap LLM call as the fallback.
"""

import re

import networkx as nx

_PATH = re.compile(r"[\w.-]+(?:/[\w.-]+)+|[\w-]+\.java\b")
_ASKS_GOVERNS = re.compile(
    r"\b(which|what)\b.*\b(decisions?|records?)\b.*\b(govern|apply|cover|affect)",
    re.I,
)
_ADR = re.compile(
    r"\b(why|reasons?|rationale|trade-?offs?|purpose|motivat\w*|evol\w*|decisions?|records?)\b",
    re.I,
)
_CODE_WORDS = re.compile(
    r"\b(where|how|which class|which spi|which interface)\b", re.I
)
_IDENTIFIER = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][A-Za-z0-9]*)+\b")
FALLBACK_PROMPT = (
    "Classify this question about a software repository. Reply with exactly one word: "
    "adr if it asks about design decisions and reasons, code if it asks how or where something is implemented."
)


def find_governed_path(question: str, graph: nx.MultiDiGraph) -> str | None:
    """
    A path in the question that is a file or directory known to the graph.
    """
    files = [n for n, d in graph.nodes(data=True) if d["kind"] == "file"]
    for match in _PATH.findall(question):
        match = match.rstrip(".,?")
        if any(
            f == match or f.startswith(match + "/") or f.endswith("/" + match)
            for f in files
        ):
            return match
    return None


def route_with_reason(
    question: str, graph: nx.MultiDiGraph, chat=None
) -> tuple[str, dict]:
    """
    The route plus how it was chosen: a rule and the words that fired it, or the LLM fallback.
    """
    path = find_governed_path(question, graph)
    if path and _ASKS_GOVERNS.search(question):
        return "graph", {
            "how": "rule",
            "rule": "a known path, and asks which decisions govern it",
            "matched": [path],
            "lookup": "governing_records",
            "entities": {"path": path},
        }
    if m := _ADR.search(question):
        return "adr", {
            "how": "rule",
            "rule": "asks about reasons or decisions",
            "matched": [m.group(0)],
        }
    if m := (_CODE_WORDS.search(question) or _IDENTIFIER.search(question)):
        return "code", {
            "how": "rule",
            "rule": "asks where or how, or names a code identifier",
            "matched": [m.group(0)],
        }
    if chat is None:
        return "adr", {
            "how": "default",
            "rule": "no rule matched and no LLM was available",
            "matched": [],
        }
    reply = chat.complete(
        [
            {"role": "system", "content": FALLBACK_PROMPT},
            {"role": "user", "content": question},
        ]
    )
    chosen = "code" if reply.strip().lower().startswith("code") else "adr"
    return chosen, {
        "how": "fallback",
        "rule": "no rule matched, so the LLM chose",
        "matched": [],
        "llm_reply": reply.strip(),
    }


def route(question: str, graph: nx.MultiDiGraph, chat=None) -> str:
    return route_with_reason(question, graph, chat)[0]
