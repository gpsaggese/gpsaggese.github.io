"""
A plain-words rewrite of a checked answer, for a reader who doesn't know the codebase.

It runs after the answer has been verified and uses only the answer's own sentences, so it never changes what
the evaluation measures. A lexical guard flags any number, acronym or name in the rewrite that the answer
didn't contain.
"""

import json
import re
from pathlib import Path

GLOSSARY_FILE = Path(__file__).with_name("glossary.json")

PLAIN_PROMPT = """You rewrite a checked answer for a reader who does not know this codebase.
You are given the question, the sentences of the answer, and short definitions of some technical terms.

Rules:
- Use ONLY the facts in the sentences. Do not add reasons, examples, advice or background that they do not state.
- Write 2 to 4 short sentences. Start with the direct answer to the question.
- You may use the labels "Short answer:", "Why:" and "What it means:", each on its own line. Leave out any label the sentences do not support.
- The first time you use a technical term, explain it in a few words using ONLY the definitions given. If a term has no definition, describe it plainly or leave it out. Never guess what a term means.
- Plain words, short sentences. No square brackets, no file names, no code."""

_LABEL = re.compile(r"^\s*(short answer|why|what it means)\s*:\s*", re.I | re.M)


def load_glossary() -> dict:
    return json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))


def _pattern(word: str) -> re.Pattern:
    """
    Acronyms match exactly.

    Everything else ignores case. Never matches inside a longer word.
    """
    return re.compile(
        r"(?<![\w-])" + re.escape(word) + r"(?![\w-])",
        re.I if re.search(r"[a-z]", word) else 0,
    )


def find_terms(text: str, terms: list[dict]) -> list[dict]:
    return [
        t
        for t in terms
        if any(
            _pattern(w).search(text) for w in [t["term"], *t.get("aliases", [])]
        )
    ]


def novel_tokens(summary: str, allowed: str) -> list[str]:
    """
    Numbers, acronyms and mid-sentence names in the summary that appear nowhere in what it was built from.
    """
    allowed = allowed.lower()
    found = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", _LABEL.sub("", summary)):
        for i, word in enumerate(
            re.findall(r"[A-Za-z0-9][A-Za-z0-9.%-]*", sentence)
        ):
            word = word.strip(".,-")
            special = (
                any(c.isdigit() for c in word)
                or (len(word) >= 2 and word.isupper())
                or (i > 0 and word[:1].isupper() and not word.isupper())
            )
            if word and special and word.lower() not in allowed:
                found.add(word)
    return sorted(found)


def plain_summary(
    question: str, sentences: list[str], chat, glossary: dict | None = None
) -> dict | None:
    if not sentences:
        return None
    terms = (glossary or load_glossary())["terms"]
    found = find_terms(" ".join(sentences) + " " + question, terms)
    user = (
        f"Question: {question}\n\nSentences of the checked answer:\n"
        + "\n".join(f"- {s}" for s in sentences)
    )
    if found:
        user += "\n\nDefinitions you may use (only these):\n" + "\n".join(
            f"- {t['term']}: {t['short']}" for t in found
        )
    text = chat.complete(
        [
            {"role": "system", "content": PLAIN_PROMPT},
            {"role": "user", "content": user},
        ]
    ).strip()
    allowed = " ".join(
        [question, *sentences, *[f"{t['term']} {t['short']}" for t in found]]
    )
    return {
        "text": text,
        "terms": [t["term"] for t in found],
        "novel": novel_tokens(text, allowed),
        "sentences": sentences,
    }
