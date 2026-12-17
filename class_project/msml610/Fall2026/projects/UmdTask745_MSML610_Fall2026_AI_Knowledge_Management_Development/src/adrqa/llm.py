"""
OpenAI access with on-disk caching, so re-running costs nothing.

Tests inject fakes instead.
"""

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np

from .config import CACHE_DIR, Settings

EMBED_BATCH = 128


def _key(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


class _Cache:
    def __init__(self, path: Path, value_type: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        # The UI serves requests on worker threads; it runs one question at a time under a lock.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            f"CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value {value_type})"
        )

    def get(self, key: str):
        row = self.db.execute(
            "SELECT value FROM cache WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    def put_many(self, items: list[tuple[str, object]]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO cache VALUES (?, ?)", items)
        self.db.commit()


def _client(settings: Settings):
    from openai import OpenAI

    # Require credentials before creating a network client.
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to prototype/.env (see .env.example)."
        )
    return OpenAI(api_key=settings.openai_api_key, max_retries=5)


class ChatClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.cache = _Cache(CACHE_DIR / "llm.sqlite", "TEXT")
        self._api = None

    def complete(self, messages: list[dict]) -> str:
        model = self.settings.chat_model
        if not model:
            raise RuntimeError(
                "OPENAI_CHAT_MODEL is not set. Run `python -m adrqa doctor` to list options."
            )
        key = _key(model, json.dumps(messages, sort_keys=True))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        self._api = self._api or _client(self.settings)
        try:
            response = self._api.chat.completions.create(
                model=model, messages=messages, temperature=0
            )
        except Exception as exc:
            # Some models only accept their default temperature.
            if "temperature" not in str(exc).lower():
                raise
            response = self._api.chat.completions.create(
                model=model, messages=messages
            )
        text = response.choices[0].message.content or ""
        self.cache.put_many([(key, text)])
        return text


class Embedder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.cache = _Cache(CACHE_DIR / "embeddings.sqlite", "BLOB")
        self._api = None

    @property
    def available(self) -> bool:
        return bool(self.settings.openai_api_key)

    def embed(self, texts: list[str], log=None) -> np.ndarray:
        model = self.settings.embedding_model
        keys = [_key(model, t) for t in texts]
        vectors: dict[str, np.ndarray] = {}
        missing: dict[str, str] = {}
        for k, t in zip(keys, texts):
            blob = self.cache.get(k)
            if blob is None:
                missing[k] = t
            else:
                vectors[k] = np.frombuffer(blob, dtype=np.float32)
        items = list(missing.items())
        for start in range(0, len(items), EMBED_BATCH):
            batch = items[start : start + EMBED_BATCH]
            self._api = self._api or _client(self.settings)
            response = self._api.embeddings.create(
                model=model, input=[t for _, t in batch]
            )
            fresh = [
                (k, np.array(d.embedding, dtype=np.float32))
                for (k, _), d in zip(batch, response.data)
            ]
            self.cache.put_many([(k, v.tobytes()) for k, v in fresh])
            vectors.update(fresh)
            if log:
                log(
                    f"  embedded {min(start + EMBED_BATCH, len(items))}/{len(items)}"
                )
        return np.stack([vectors[k] for k in keys])
