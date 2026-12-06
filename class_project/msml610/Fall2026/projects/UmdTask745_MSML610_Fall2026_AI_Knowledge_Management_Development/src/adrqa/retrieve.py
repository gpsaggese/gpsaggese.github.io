"""
Which chunk sets each config and route may search (specs/04-online-pipeline.md).
"""

import re

from .config import Flags
from .index import HybridIndex

ADR_TOP, CODE_TOP, MIXED_TOP, CODE_ROUTE_RECORD_TOP = 8, 6, 8, 3
RATIONALE_BOOST = {"rationale": 1.2}
_INTENT = re.compile(
    r"\b(prioriti[sz]\w*|trade-?offs?|preserv\w*|favou?r\w*|reduc\w*|sacrific\w*)\b",
    re.I,
)


def is_design_intent(question: str) -> bool:
    return bool(_INTENT.search(question))


def retrieve(
    index: HybridIndex,
    question: str,
    route: str,
    flags: Flags,
    detail: list | None = None,
    design_intent: bool | None = None,
) -> list[tuple[dict, float]]:
    """
    Detail, if given, collects one entry per search with both rank lists, for the UI.

    design_intent, if given (the model router decides it), replaces the keyword check.
    """
    if not flags.use_links:
        # B0 and B1 have no router: a single pool, as a plain RAG system would have.
        sets = ("readme", "code") + (("record_whole",) if flags.use_adrs else ())
        return index.search(question, sets, MIXED_TOP, detail=detail)
    if route == "code":
        hits = index.search(question, ("code",), CODE_TOP, detail=detail)
        if flags.decision_aware:
            # Replacement code has no link to the record that named its predecessor,
            # so governs edges alone would never surface a record that has drifted.
            hits += index.search(
                question,
                ("record_fields",),
                CODE_ROUTE_RECORD_TOP,
                detail=detail,
            )
        return hits
    if flags.decision_aware:
        intent = (
            is_design_intent(question)
            if design_intent is None
            else design_intent
        )
        boost = RATIONALE_BOOST if intent else None
        return index.search(
            question, ("record_fields",), ADR_TOP, boost=boost, detail=detail
        )
    return index.search(question, ("record_whole",), ADR_TOP, detail=detail)
