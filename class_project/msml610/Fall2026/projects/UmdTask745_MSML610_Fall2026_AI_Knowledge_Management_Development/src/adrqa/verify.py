"""
Check an answer sentence by sentence: was the citation in context, and does it entail the claim?
"""

import re

ABSTAIN_TOKEN = "NO_RECORDED_RATIONALE"
_CITE = re.compile(r"\[([^\[\]]+)\]")
_SPLIT = re.compile(r"(?<=[.!?\]])\s+(?!\[)|\n+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def split_claims(answer: str) -> list[dict]:
    """
    One claim per sentence.

    A citation after the full stop stays with its sentence.
    """
    claims, lead = [], ""
    for raw in _SPLIT.split(answer):
        raw = raw.strip().lstrip("-*• ").strip()
        if not raw or not re.search(r"\w", raw):
            continue
        citations = []
        for group in _CITE.findall(raw):
            citations += [
                c.strip().strip("`")
                for c in re.split(r"[,;]", group)
                if c.strip()
            ]
        text = re.sub(r"\s+([.,;!?])", r"\1", _CITE.sub("", raw)).strip()
        if text and re.search(r"\w", text):
            if not citations and len(text.split()) <= 2:
                lead = f"{lead} {text}".strip()
                continue
            claims.append(
                {
                    "text": text,
                    "citations": citations,
                    **({"lead": lead} if lead else {}),
                }
            )
            lead = ""
        elif claims and citations:
            claims[-1]["citations"] += citations
    return claims


def premise_windows(text: str, kind: str) -> list[str]:
    """
    Windows of 3 sentences for records, 8 lines for code.
    """
    if kind == "code":
        lines = [
            text_line for text_line in text.splitlines() if text_line.strip()
        ]
        size, step = 8, 4
        units = lines
        joiner = "\n"
    else:
        units = [
            s.strip()
            for s in _SENTENCE.split(re.sub(r"\s*\n\s*", " ", text))
            if s.strip()
        ]
        size, step = 3, 1
        joiner = " "
    if len(units) <= size:
        return [joiner.join(units)] if units else []
    return [
        joiner.join(units[i : i + size])
        for i in range(0, len(units) - size + step, step)
    ]


class NliScorer:
    """
    Local cross-encoder.

    The entailment label's position is read from the model's config.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._cache: dict[tuple[str, str], float] = {}
        self._model = None

    def _load(self):
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        # Load tokenizer and model together on first verification.
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        ).eval()
        labels = {
            v.lower(): int(k) for k, v in self._model.config.id2label.items()
        }
        self._entail = labels["entailment"]

    def entailment(self, premises: list[str], hypothesis: str) -> float:
        return self.best(premises, hypothesis)[0]

    def best(
        self, premises: list[str], hypothesis: str
    ) -> tuple[float, int | None]:
        """
        The highest entailment score and which premise gave it.
        """
        import torch

        # Avoid model inference when no evidence windows were provided.
        if not premises:
            return 0.0, None
        if self._model is None:
            self._load()
        todo = [p for p in premises if (p, hypothesis) not in self._cache]
        for start in range(0, len(todo), 16):
            batch = todo[start : start + 16]
            enc = self._tok(
                batch,
                [hypothesis] * len(batch),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.no_grad():
                probs = (
                    self._model(**enc)
                    .logits.softmax(dim=-1)[:, self._entail]
                    .tolist()
                )
            self._cache.update(
                {(p, hypothesis): s for p, s in zip(batch, probs)}
            )
        scores = [self._cache[(p, hypothesis)] for p in premises]
        top = max(range(len(scores)), key=scores.__getitem__)
        return scores[top], top


def verify_claims(
    claims: list[dict],
    blocks: dict,
    scorer,
    threshold: float,
    check_entailment: bool,
) -> list[dict]:
    """
    Blocks maps source id to an object with .text and .kind.

    Keeps the best-matching passage as evidence.
    """
    checked = []
    for claim in claims:
        in_context = bool(claim["citations"]) and all(
            c in blocks for c in claim["citations"]
        )
        entailment, evidence, evidence_source = None, None, None
        if check_entailment and in_context:
            pairs = []
            for c in claim["citations"]:
                windows = premise_windows(blocks[c].text, blocks[c].kind)
                header = getattr(blocks[c], "header", "")
                pairs += [(c, w) for w in windows]
                if header:
                    # The record's title and date are also what the model was shown. They are added as EXTRA
                    # passages, never prefixed to the existing ones: a prefix dilutes the match for some
                    # sentences, while an extra passage can only raise the best score, so nothing that was
                    # supported before can stop being supported.
                    pairs += [(c, header)] + (
                        [(c, f"{header} {windows[0]}")] if windows else []
                    )
            if hasattr(scorer, "best"):
                score, top = scorer.best([w for _, w in pairs], claim["text"])
                if top is not None:
                    evidence_source, evidence = pairs[top]
            else:
                score = scorer.entailment([w for _, w in pairs], claim["text"])
            entailment = round(score, 4)
        supported = in_context and (
            entailment >= threshold if check_entailment else True
        )
        checked.append(
            {
                **claim,
                "in_context": in_context,
                "entailment": entailment,
                "supported": supported,
                "evidence": evidence,
                "evidence_source": evidence_source,
            }
        )
    return checked
