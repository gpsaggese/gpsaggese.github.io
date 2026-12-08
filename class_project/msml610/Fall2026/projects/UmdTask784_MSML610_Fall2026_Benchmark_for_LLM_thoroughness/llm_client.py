"""
Call LLMs from several providers with an on-disk cache and token logging.

Every call goes through `LLMClient.complete()`:
- the request (provider, model, prompts, settings, sample index) is hashed
  into a key, and a cached answer for that key is returned without calling
  the API, so re-runs and notebooks cost nothing
- a real call is saved as one JSON file under the cache dir and one line is
  appended to `usage.jsonl` with its token counts

Supported providers:
- "anthropic": Claude models through the Anthropic SDK (streamed, so long
  rewrites do not hit HTTP timeouts)
- "openai": OpenAI models through the Responses API
- "openai_compatible": open-weight models served with an OpenAI-compatible
  endpoint (e.g. vLLM on Modal or Zaratan), set with the env vars
  `THOROUGHNESS_OPENAI_COMPAT_BASE_URL` and `THOROUGHNESS_OPENAI_COMPAT_API_KEY`

No fallback models are used: a refusal is recorded as the answer, since a
silent switch to another model would corrupt the measurement.

API keys come from the usual env vars (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`).
The cache holds raw model outputs and goes on Google Drive, not in the repo.

Import as:

import llm_client as llmcli
"""

import dataclasses
import datetime
import hashlib
import json
import logging
import os
import pathlib
import time
from typing import Any, Callable, Dict, Optional

_LOG = logging.getLogger(__name__)

# Default cache dir, override with `THOROUGHNESS_CACHE_DIR`.
_DEFAULT_CACHE_DIR = "cache"
PROVIDERS = ("anthropic", "openai", "openai_compatible")


# #############################################################################
# Data
# #############################################################################


@dataclasses.dataclass(frozen=True)
class LLMRequest:
    """
    One model call. Every field is part of the cache key.
    """

    provider: str
    model: str
    prompt: str
    system: str = ""
    max_tokens: int = 16000
    # Reasoning effort ("low", "medium", "high", ...), None for the default.
    effort: Optional[str] = None
    # Index to draw several answers for the same prompt.
    sample: int = 0

    def key(self) -> str:
        """
        Return the sha256 of the request, used as the cache key.
        """
        payload = json.dumps(dataclasses.asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class LLMResponse:
    """
    The answer and its accounting.
    """

    text: str
    input_tokens: int
    output_tokens: int
    # Thinking / reasoning tokens when the provider reports them, else None.
    reasoning_tokens: Optional[int]
    # Normalized: "end", "max_tokens", "refusal", or the provider's raw value.
    stop_reason: str
    # Model id reported by the provider.
    served_model: str
    latency_s: float
    created_at: str
    # True when this answer came from the cache.
    cached: bool = False

    @property
    def truncated(self) -> bool:
        """
        Return whether the answer was cut by the output limit.
        """
        return self.stop_reason == "max_tokens"


# A backend turns a request into a response by calling one provider.
Backend = Callable[[LLMRequest], LLMResponse]


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


# #############################################################################
# Backends
# #############################################################################


def _anthropic_backend() -> Backend:
    """
    Return a backend that calls Claude through the Anthropic SDK.
    """
    import anthropic

    client = anthropic.Anthropic()

    def call(req: LLMRequest) -> LLMResponse:
        kwargs: Dict[str, Any] = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": [{"role": "user", "content": req.prompt}],
        }
        if req.system:
            kwargs["system"] = req.system
        if req.effort:
            kwargs["output_config"] = {"effort": req.effort}
        start = time.monotonic()
        with client.messages.stream(**kwargs) as stream:
            message = stream.get_final_message()
        latency = time.monotonic() - start
        text = "".join(b.text for b in message.content if b.type == "text")
        details = message.usage.output_tokens_details
        stop = {"end_turn": "end", "max_tokens": "max_tokens"}.get(
            message.stop_reason, message.stop_reason or "unknown"
        )
        return LLMResponse(
            text=text,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            reasoning_tokens=details.thinking_tokens if details else None,
            stop_reason=stop,
            served_model=message.model,
            latency_s=latency,
            created_at=_now(),
        )

    return call


def _openai_backend() -> Backend:
    """
    Return a backend that calls OpenAI models through the Responses API.
    """
    import openai

    client = openai.OpenAI()

    def call(req: LLMRequest) -> LLMResponse:
        kwargs: Dict[str, Any] = {
            "model": req.model,
            "input": req.prompt,
            "max_output_tokens": req.max_tokens,
        }
        if req.system:
            kwargs["instructions"] = req.system
        if req.effort:
            kwargs["reasoning"] = {"effort": req.effort}
        start = time.monotonic()
        resp = client.responses.create(**kwargs)
        latency = time.monotonic() - start
        if resp.status == "completed":
            stop = "end"
        elif resp.incomplete_details is not None:
            reason = resp.incomplete_details.reason
            stop = "max_tokens" if reason == "max_output_tokens" else str(reason)
        else:
            stop = str(resp.status)
        details = resp.usage.output_tokens_details if resp.usage else None
        return LLMResponse(
            text=resp.output_text,
            input_tokens=resp.usage.input_tokens if resp.usage else 0,
            output_tokens=resp.usage.output_tokens if resp.usage else 0,
            reasoning_tokens=details.reasoning_tokens if details else None,
            stop_reason=stop,
            served_model=resp.model,
            latency_s=latency,
            created_at=_now(),
        )

    return call


def _openai_compatible_backend() -> Backend:
    """
    Return a backend for an OpenAI-compatible server (e.g. vLLM).
    """
    import openai

    base_url = os.environ.get("THOROUGHNESS_OPENAI_COMPAT_BASE_URL")
    if not base_url:
        raise ValueError("Set THOROUGHNESS_OPENAI_COMPAT_BASE_URL")
    api_key = os.environ.get("THOROUGHNESS_OPENAI_COMPAT_API_KEY", "EMPTY")
    client = openai.OpenAI(base_url=base_url, api_key=api_key)

    def call(req: LLMRequest) -> LLMResponse:
        messages = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": req.prompt})
        start = time.monotonic()
        resp = client.chat.completions.create(
            model=req.model, messages=messages, max_tokens=req.max_tokens
        )
        latency = time.monotonic() - start
        choice = resp.choices[0]
        stop = {"stop": "end", "length": "max_tokens"}.get(
            choice.finish_reason, str(choice.finish_reason)
        )
        usage = resp.usage
        details = usage.completion_tokens_details if usage else None
        return LLMResponse(
            text=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=details.reasoning_tokens if details else None,
            stop_reason=stop,
            served_model=resp.model,
            latency_s=latency,
            created_at=_now(),
        )

    return call


_BACKEND_FACTORIES: Dict[str, Callable[[], Backend]] = {
    "anthropic": _anthropic_backend,
    "openai": _openai_backend,
    "openai_compatible": _openai_compatible_backend,
}


# #############################################################################
# LLMClient
# #############################################################################


class LLMClient:
    """
    Cached, logged access to all providers.
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        *,
        backends: Optional[Dict[str, Backend]] = None,
        offline: bool = False,
    ) -> None:
        """
        :param cache_dir: where answers are stored; defaults to
            `THOROUGHNESS_CACHE_DIR` or "./cache"
        :param backends: provider -> backend, to replace the real APIs (tests)
        :param offline: if True, a request missing from the cache raises
            instead of calling an API (notebooks without keys)
        """
        self.cache_dir = pathlib.Path(
            cache_dir
            or os.environ.get("THOROUGHNESS_CACHE_DIR", _DEFAULT_CACHE_DIR)
        )
        self._backends: Dict[str, Backend] = dict(backends or {})
        self.offline = offline

    def _path(self, key: str) -> pathlib.Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _backend(self, provider: str) -> Backend:
        if provider not in PROVIDERS:
            raise ValueError(
                f"Unknown provider '{provider}', expected {PROVIDERS}"
            )
        if provider not in self._backends:
            self._backends[provider] = _BACKEND_FACTORIES[provider]()
        return self._backends[provider]

    def get_cached(self, req: LLMRequest) -> Optional[LLMResponse]:
        """
        Return the cached answer for `req`, or None.
        """
        path = self._path(req.key())
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        fields = dict(data["response"], cached=True)
        return LLMResponse(**fields)

    def complete(self, req: LLMRequest) -> LLMResponse:
        """
        Return the answer to `req`, from the cache or from the API.

        :param req: the request
        :return: the answer; `cached` says where it came from
        :raises KeyError: in offline mode when `req` is not cached
        """
        cached = self.get_cached(req)
        if cached is not None:
            return cached
        if self.offline:
            raise KeyError(f"Not cached (offline mode): {req.key()}")
        resp = self._backend(req.provider)(req)
        self._save(req, resp)
        return resp

    def count_input_tokens(self, req: LLMRequest) -> int:
        """
        Return the input tokens of `req` without running the model.

        Only Anthropic models: their `count_tokens` endpoint counts with the
        tokenizer of the named model. Used to price a run before paying.

        :raises NotImplementedError: for other providers
        """
        if req.provider != "anthropic":
            raise NotImplementedError(f"No token count for '{req.provider}'")
        import anthropic

        kwargs: Dict[str, Any] = {
            "model": req.model,
            "messages": [{"role": "user", "content": req.prompt}],
        }
        if req.system:
            kwargs["system"] = req.system
        return anthropic.Anthropic().messages.count_tokens(**kwargs).input_tokens

    def _save(self, req: LLMRequest, resp: LLMResponse) -> None:
        """
        Store the answer and append its tokens to the usage log.
        """
        key = req.key()
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "key": key,
            "request": dataclasses.asdict(req),
            "response": dataclasses.asdict(resp),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
        tmp.replace(path)
        usage = {
            "key": key,
            "created_at": resp.created_at,
            "provider": req.provider,
            "model": req.model,
            "effort": req.effort,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "reasoning_tokens": resp.reasoning_tokens,
            "stop_reason": resp.stop_reason,
            "latency_s": round(resp.latency_s, 3),
        }
        with open(self.cache_dir / "usage.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(usage) + "\n")
