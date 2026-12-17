"""
Chunking and the hybrid index: Chroma embeddings plus BM25, over named chunk sets.
"""

import json
import os
import re
from functools import lru_cache

import lizard
import tiktoken
from rank_bm25 import BM25Okapi

from .config import CACHE_DIR
from .gitstore import GitStore, is_test
from .llm import Embedder
from .parser import FIELDS

os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CACHE_DIR / "tiktoken"))
CHUNK_FILE = CACHE_DIR / "index" / "chunks.json"
FIELD_MAX = 400
WINDOW, OVERLAP = 300, 50
_ENC = None


def n_tokens(text: str) -> int:
    global _ENC
    _ENC = _ENC or tiktoken.get_encoding("cl100k_base")
    return len(_ENC.encode(text, disallowed_special=()))


def _windows(lines: list[str], offset: int = 0) -> list[tuple[int, int, str]]:
    """
    Fixed token windows over lines: (start_line, end_line, text), 1-based.
    """
    out, start, count = [], 0, 0
    sizes = [n_tokens(text_line) + 1 for text_line in lines]
    for i, size in enumerate(sizes):
        if count + size > WINDOW and i > start:
            out.append(
                (offset + start + 1, offset + i, "\n".join(lines[start:i]))
            )
            back, kept = i, 0
            while back > start + 1 and kept + sizes[back - 1] <= OVERLAP:
                back -= 1
                kept += sizes[back]
            start, count = back, kept
        count += size
    if start < len(lines):
        out.append(
            (offset + start + 1, offset + len(lines), "\n".join(lines[start:]))
        )
    return out


def _chunk(
    chunk_id,
    source_id,
    source_type,
    text,
    field=None,
    title=None,
    start=None,
    end=None,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "source_id": source_id,
        "source_type": source_type,
        "field": field,
        "title": title,
        "start_line": start,
        "end_line": end,
        "text": text,
    }


def record_field_chunks(record: dict) -> list[dict]:
    chunks = []
    for field in FIELDS:
        text = record["fields"][field]
        if not text:
            continue
        parts = [text]
        if n_tokens(text) > FIELD_MAX:
            parts = [
                p.strip() for p in re.split(r"(?m)^(?=### )", text) if p.strip()
            ]
        i = 0
        for part in parts:
            pieces = (
                [part]
                if n_tokens(part) <= FIELD_MAX
                else [w[2] for w in _windows(part.splitlines())]
            )
            for piece in pieces:
                chunks.append(
                    _chunk(
                        f"{record['id']}#{field}#{i}",
                        record["id"],
                        "record",
                        piece,
                        field=field,
                        title=record["title"],
                    )
                )
                i += 1
    return chunks


def record_whole_chunks(record_id: str, title: str, text: str) -> list[dict]:
    return [
        _chunk(
            f"{record_id}#whole#{i}",
            record_id,
            "record",
            w[2],
            field="whole",
            title=title,
            start=w[0],
            end=w[1],
        )
        for i, w in enumerate(_windows(text.splitlines()))
    ]


def code_chunks(path: str, text: str) -> list[dict]:
    """
    One chunk per method where possible: small neighbours merge, large ones are windowed.
    """
    lines = text.splitlines()
    if not lines:
        return []
    if n_tokens(text) <= WINDOW:
        return [_chunk(f"{path}#0", path, "code", text, start=1, end=len(lines))]
    starts = set()
    for fn in lizard.analyze_file.analyze_source_code(path, text).function_list:
        line = fn.start_line - 1
        while line > 0 and lines[line - 1].lstrip().startswith(
            ("*", "/*", "@", "//")
        ):
            line -= 1
        starts.add(line)
    bounds = [0] + sorted(s for s in starts if s > 0) + [len(lines)]
    spans, begin, count = [], bounds[0], 0
    for lo, hi in zip(bounds, bounds[1:]):
        size = n_tokens("\n".join(lines[lo:hi]))
        if count and count + size > WINDOW:
            spans.append((begin, lo))
            begin, count = lo, 0
        count += size
    spans.append((begin, len(lines)))
    chunks = []
    for lo, hi in spans:
        body = lines[lo:hi]
        if not "\n".join(body).strip():
            continue
        pieces = (
            [(lo + 1, hi, "\n".join(body))]
            if n_tokens("\n".join(body)) <= FIELD_MAX
            else _windows(body, lo)
        )
        for start, end, piece in pieces:
            chunks.append(
                _chunk(
                    f"{path}#{len(chunks)}",
                    path,
                    "code",
                    piece,
                    start=start,
                    end=end,
                )
            )
    return chunks


def readme_chunks(text: str) -> list[dict]:
    parts = [p.strip() for p in re.split(r"(?m)^(?=## )", text) if p.strip()]
    return [
        _chunk(f"README.md#{i}", "README.md", "readme", p)
        for i, p in enumerate(parts)
    ]


def build_chunks(store: GitStore, records: list[dict]) -> dict[str, list[dict]]:
    texts = store.read_many([r["path"] for r in records])
    java = [
        f
        for f in store.tree
        if f.endswith(".java") and "/src/main/" in f and not is_test(f)
    ]
    code = []
    for path, text in store.read_many(java).items():
        code += code_chunks(path, text)
    chunks = {
        "readme": readme_chunks(store.read("README.md")),
        "code": code,
        "record_fields": [c for r in records for c in record_field_chunks(r)],
        "record_whole": [
            c
            for r in records
            for c in record_whole_chunks(r["id"], r["title"], texts[r["path"]])
        ],
    }
    CHUNK_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHUNK_FILE.write_text(json.dumps(chunks), encoding="utf-8")
    return chunks


def search_text(chunk: dict) -> str:
    """
    What gets embedded and BM25-indexed: the text with its title or path.
    """
    label = chunk["title"] or chunk["source_id"]
    field = (
        f" ({chunk['field']})"
        if chunk["field"] and chunk["field"] != "whole"
        else ""
    )
    return f"{label}{field}\n{chunk['text']}"


def bm25_tokens(text: str) -> list[str]:
    """
    Lowercased words, keeping CamelCase whole and split, so AssetIndex matches asset and index.
    """
    tokens = []
    for word in re.findall(r"[A-Za-z0-9_]+", text):
        tokens.append(word.lower())
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", word)
        if len(parts) > 1:
            tokens += [p.lower() for p in parts]
    return tokens


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


class HybridIndex:
    def __init__(
        self, chunks: dict[str, list[dict]], embedder: Embedder | None = None
    ):
        self.chunks = chunks
        self.by_id = {
            c["chunk_id"]: c for items in chunks.values() for c in items
        }
        self.set_of = {
            c["chunk_id"]: name for name, items in chunks.items() for c in items
        }
        self.embedder = embedder
        self._bm25 = lru_cache(maxsize=None)(self._make_bm25)
        self._collection = None

    @classmethod
    def load(cls, embedder: Embedder | None = None) -> "HybridIndex":
        return cls(json.loads(CHUNK_FILE.read_text(encoding="utf-8")), embedder)

    def _make_bm25(self, sets: tuple[str, ...]):
        ids = [c["chunk_id"] for s in sets for c in self.chunks[s]]
        return ids, BM25Okapi(
            [bm25_tokens(search_text(self.by_id[i])) for i in ids]
        )

    def _chroma(self):
        if self._collection is None:
            import chromadb

            # Persist vectors separately from the cached chunk descriptions.
            client = chromadb.PersistentClient(path=str(CACHE_DIR / "chroma"))
            name = "chunks_" + self.embedder.settings.embedding_model.replace(
                ".", "_"
            )
            self._collection = client.get_or_create_collection(
                name, configuration={"hnsw": {"space": "cosine"}}
            )
        return self._collection

    def build_vectors(self, log=print) -> None:
        collection = self._chroma()
        ids = list(self.by_id)
        if collection.count() == len(ids):
            log(f"vector index already has {len(ids)} chunks")
            return
        log(f"embedding {len(ids)} chunks")
        vectors = self.embedder.embed(
            [search_text(self.by_id[i]) for i in ids], log=log
        )
        step = 4000
        for start in range(0, len(ids), step):
            batch = ids[start : start + step]
            collection.upsert(
                ids=batch,
                embeddings=vectors[start : start + step].tolist(),
                metadatas=[{"set": self.set_of[i]} for i in batch],
            )

    @property
    def has_vectors(self) -> bool:
        return (
            bool(self.embedder and self.embedder.available)
            and self._chroma().count() > 0
        )

    def rank_bm25(
        self, query: str, sets: tuple[str, ...], top: int
    ) -> list[str]:
        ids, bm25 = self._bm25(sets)
        scores = bm25.get_scores(bm25_tokens(query))
        order = sorted(range(len(ids)), key=lambda i: -scores[i])[:top]
        return [ids[i] for i in order if scores[i] > 0]

    def rank_vector(
        self, query: str, sets: tuple[str, ...], top: int
    ) -> list[str]:
        vector = self.embedder.embed([query])[0].tolist()
        where = (
            {"set": sets[0]} if len(sets) == 1 else {"set": {"$in": list(sets)}}
        )
        return self._chroma().query(
            query_embeddings=[vector], n_results=top, where=where, include=[]
        )["ids"][0]

    def search(
        self,
        query: str,
        sets: tuple[str, ...],
        top: int,
        boost: dict[str, float] | None = None,
        per_method: int = 20,
        detail: list | None = None,
    ) -> list[tuple[dict, float]]:
        rankings = [self.rank_bm25(query, sets, per_method)]
        if self.has_vectors:
            rankings.append(self.rank_vector(query, sets, per_method))
        scores = reciprocal_rank_fusion(rankings)
        for chunk_id in scores:
            scores[chunk_id] *= (boost or {}).get(
                self.by_id[chunk_id]["field"], 1.0
            )
        best = sorted(scores, key=lambda c: (-scores[c], c))[:top]
        if detail is not None:
            keyword = {c: i for i, c in enumerate(rankings[0], 1)}
            vector = (
                {c: i for i, c in enumerate(rankings[1], 1)}
                if len(rankings) > 1
                else {}
            )
            detail.append(
                {
                    "sets": list(sets),
                    "top": top,
                    "boost": boost,
                    "vectors": len(rankings) > 1,
                    "hits": [
                        {
                            "chunk_id": c,
                            "source_id": self.by_id[c]["source_id"],
                            "source_type": self.by_id[c]["source_type"],
                            "field": self.by_id[c]["field"],
                            "score": round(scores[c], 5),
                            "keyword_rank": keyword.get(c),
                            "vector_rank": vector.get(c),
                            "boosted": bool(
                                boost and boost.get(self.by_id[c]["field"])
                            ),
                            "preview": self.by_id[c]["text"][:200],
                        }
                        for c in best
                    ],
                }
            )
        return [(self.by_id[c], scores[c]) for c in best]
