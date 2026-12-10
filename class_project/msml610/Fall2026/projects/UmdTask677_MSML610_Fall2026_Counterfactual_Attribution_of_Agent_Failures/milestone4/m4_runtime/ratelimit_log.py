"""
Record the provider's rate-limit headers from the calls a live stage makes.

litellm keeps the response headers in `response._hidden_params
["additional_headers"]` (prefixed `llm_provider-`), and `model_dump()` drops
them, so the ledger and the tapes never see them. `RecordingCompletion` wraps
the completion function, passes every call through unchanged and appends, per
response, only the headers whose name contains `ratelimit` or `retry-after` to
a JSONL file. No other header (the organization id, request ids) is written.
A failure to record is logged and never interrupts the run. No extra calls.

The file describes the account's limits: it stays out of git.

Import as:

import m4_runtime.ratelimit_log as m4rlog
"""

import json
import logging
import pathlib
import threading
import time
from typing import Any, Callable, Dict

_LOG = logging.getLogger(__name__)

FILE_NAME = "ratelimit_headers.jsonl"
KEEP = ("ratelimit", "retry-after")


def extract(response: Any) -> Dict[str, str]:
    """
    Return the rate-limit headers of a litellm response.

    :param response: litellm `ModelResponse`
    :return: header name -> value, only names containing `KEEP` substrings
    """
    hidden = getattr(response, "_hidden_params", None) or {}
    headers = hidden.get("additional_headers") or {}
    out = {
        str(k): str(v)
        for k, v in headers.items()
        if any(s in str(k).lower() for s in KEEP)
    }
    return out


class RecordingCompletion:
    """
    A completion function that records rate-limit headers and changes nothing.
    """

    def __init__(self, completion: Callable, path: pathlib.Path) -> None:
        """
        Wrap `completion`.

        :param completion: the function the transport calls
        :param path: JSONL file to append to
        """
        self.completion = completion
        self.path = pathlib.Path(path)
        self._lock = threading.Lock()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Call the wrapped function and record the response's headers.

        :return: the wrapped function's response, unchanged
        """
        response = self.completion(*args, **kwargs)
        try:
            headers = extract(response)
            if headers:
                row = {
                    "time": round(time.time(), 3),
                    "model": kwargs.get("model"),
                    "headers": headers,
                }
                with self._lock, self.path.open("a") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
        except Exception as exc:  # noqa: BLE001  (recording never stops a run)
            _LOG.warning("Could not record rate-limit headers: %s", exc)
        return response


def summarize(path: pathlib.Path) -> Dict[str, Any]:
    """
    Summarize a recorded file: the limits seen and the lowest remaining values.

    :param path: JSONL file written by `RecordingCompletion`
    :return: per header, the distinct limits or the minimum remaining
    """
    limits: Dict[str, set] = {}
    lowest: Dict[str, float] = {}
    n = 0
    for line in pathlib.Path(path).read_text().splitlines():
        n += 1
        for k, v in json.loads(line)["headers"].items():
            if "-limit" in k:
                limits.setdefault(k, set()).add(v)
            elif "-remaining" in k:
                try:
                    lowest[k] = min(lowest.get(k, float("inf")), float(v))
                except ValueError:
                    continue
    out = {
        "responses": n,
        "limits": {k: sorted(v) for k, v in sorted(limits.items())},
        "lowest_remaining": dict(sorted(lowest.items())),
    }
    return out
