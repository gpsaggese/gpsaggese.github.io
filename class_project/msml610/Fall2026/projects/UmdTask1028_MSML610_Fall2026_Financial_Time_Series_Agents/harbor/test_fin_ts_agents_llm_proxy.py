"""
Test the record-only proxy `fin_ts_agents_llm_proxy.py` against a fake upstream
server, without Ollama.

Import as:

import test_fin_ts_agents_llm_proxy as tfallpr
"""

import http.client
import http.server
import json
import logging
import os
import threading
import time
from typing import Any, ClassVar, Dict, Iterator, List, Optional, Tuple

import fin_ts_agents_llm_proxy as fitallpr
import pytest

_LOG = logging.getLogger(__name__)

# Text that must never reach the log of the proxy.
_SECRET_TEXT = "the-text-of-a-message"
_AUTH_VALUE = "Bearer dummy-value-of-a-header"

# Streamed answer of the native API: thinking, content, and the counts.
_NDJSON_LINES = [
    {"message": {"role": "assistant", "content": "", "thinking": "abcd"}},
    {"message": {"role": "assistant", "content": "xy"}},
    {
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 11,
        "eval_count": 7,
        "total_duration": 5,
    },
]
# Streamed answer of `/v1`: thinking, one tool call in two deltas, and usage.
_SSE_EVENTS = [
    {"choices": [{"index": 0, "delta": {"reasoning": "abc"}}]},
    {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "shell", "arguments": ""},
                        }
                    ]
                },
            }
        ]
    },
    {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]
                },
            }
        ]
    },
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 9}},
]
# Whole answer of `/v1`.
_JSON_ANSWER = {
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
}


class _FakeUpstream(http.server.BaseHTTPRequestHandler):
    """
    Fake Ollama server: it records each request and answers by path.
    """

    protocol_version = "HTTP/1.1"
    requests: ClassVar[List[Dict[str, Any]]] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send_chunked(self, content_type: str, pieces: List[bytes]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for piece in pieces:
            self.wfile.write(b"%x\r\n" % len(piece) + piece + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")

    def _send_json(self, obj: Any) -> None:
        payload = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        type(self).requests.append(
            {"path": self.path, "headers": dict(self.headers)}
        )
        self._send_json({"version": "0.0.0"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        type(self).requests.append(
            {"path": self.path, "headers": dict(self.headers), "body": body}
        )
        if self.path == "/api/chat":
            lines = [json.dumps(obj).encode() + b"\n" for obj in _NDJSON_LINES]
            # Split a line across two pieces, as a stream can.
            pieces = [lines[0][:5], lines[0][5:] + lines[1], lines[2]]
            self._send_chunked("application/x-ndjson", pieces)
        elif self.path == "/v1/chat/completions" and json.loads(body).get(
            "stream"
        ):
            pieces = [
                b"data: " + json.dumps(obj).encode() + b"\n\n"
                for obj in _SSE_EVENTS
            ]
            pieces.append(b"data: [DONE]\n\n")
            self._send_chunked("text/event-stream", pieces)
        else:
            self._send_json(_JSON_ANSWER)


def _start(server: http.server.HTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


@pytest.fixture
def proxy(tmp_path: Any) -> Iterator[Tuple[int, str]]:
    """
    Start a fake upstream and the proxy; yield the proxy port and the log file.
    """
    _FakeUpstream.requests = []
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
    _start(upstream)
    log_file = os.path.join(str(tmp_path), "requests.jsonl")
    server = fitallpr.make_server(
        log_file,
        listen=("127.0.0.1", 0),
        upstream=("127.0.0.1", upstream.server_address[1]),
        models=("qwen3:8b",),
    )
    _start(server)
    try:
        yield server.server_address[1], log_file
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def _request(
    port: int,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if body is not None else None
    all_headers = {"Content-Type": "application/json", **(headers or {})}
    conn.request(method, path, body=data, headers=all_headers)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp.status, payload


def _read_log(log_file: str, n_expected: int = 1) -> List[Dict[str, Any]]:
    """
    Return the request records of the log, after waiting for `n_expected` of
    them: the proxy writes a record after the last byte of its answer.
    """
    deadline = time.monotonic() + 5.0
    while True:
        with open(log_file, encoding="utf-8") as fh:
            records = [json.loads(line) for line in fh]
        records = [record for record in records if record["event"] == "request"]
        if len(records) >= n_expected or time.monotonic() > deadline:
            return records
        time.sleep(0.05)


def _chat_body(**kwargs: Any) -> Dict[str, Any]:
    body = {
        "model": "qwen3:8b",
        "messages": [
            {"role": "system", "content": _SECRET_TEXT},
            {
                "role": "user",
                "content": [{"type": "text", "text": _SECRET_TEXT}],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "shell"}}],
    }
    body.update(kwargs)
    return body


# #############################################################################
# Test_summarize_request
# #############################################################################


class Test_summarize_request:
    def test1(self) -> None:
        """
        Record the controls and the counts, but no text.
        """
        body = _chat_body(
            think=False,
            options={"num_ctx": 8192, "temperature": 0.6, "stop": ["a", "b"]},
            stop=["x"],
            extra_body={"reasoning_effort": "none"},
            temperature=0,
        )
        summary = fitallpr.summarize_request(body)
        assert summary["model"] == "qwen3:8b"
        assert summary["think"] is False
        assert summary["options"] == {
            "num_ctx": 8192,
            "stop": {"list_len": 2},
            "temperature": 0.6,
        }
        assert summary["extra_body"] == {"reasoning_effort": "none"}
        assert summary["sampling"] == {"temperature": 0, "stop_count": 1}
        assert summary["n_messages"] == 2
        assert summary["roles"] == {"system": 1, "user": 1}
        assert summary["message_chars"] == 2 * len(_SECRET_TEXT)
        assert summary["n_tools"] == 1
        assert summary["tool_names"] == ["shell"]
        assert _SECRET_TEXT not in json.dumps(summary)

    def test2(self) -> None:
        """
        Accept a body that is not an object.
        """
        assert fitallpr.summarize_request([1, 2]) == {"body_type": "list"}


# #############################################################################
# Test_check_request
# #############################################################################


class Test_check_request:
    def test1(self) -> None:
        """
        Allow the inference paths and refuse the others and other models.
        """
        models = ("qwen3:8b",)
        body = {"model": "qwen3:8b"}
        check = fitallpr.check_request
        assert check("POST", "/v1/chat/completions", body, models) is None
        assert check("GET", "/v1/models/qwen3:8b", None, models) is None
        assert check("POST", "/api/pull", body, models) == "path_not_allowed"
        assert check("DELETE", "/api/delete", body, models) == "path_not_allowed"
        assert check("GET", "/api/chat", body, models) == "path_not_allowed"
        other = {"model": "llama3"}
        assert check("POST", "/api/chat", other, models) == "model_not_allowed"


# #############################################################################
# Test_proxy
# #############################################################################


class Test_proxy:
    def test1(self, proxy: Tuple[int, str]) -> None:
        """
        Pass a whole answer of `/v1` through and record it without the text.
        """
        port, log_file = proxy
        body = _chat_body(reasoning_effort="none")
        status, payload = _request(
            port,
            "POST",
            "/v1/chat/completions",
            body,
            headers={"Authorization": _AUTH_VALUE},
        )
        assert status == 200
        assert json.loads(payload) == _JSON_ANSWER
        # The upstream got the same body and the same `Authorization` header.
        (seen,) = _FakeUpstream.requests
        assert json.loads(seen["body"]) == body
        assert seen["headers"]["Authorization"] == _AUTH_VALUE
        assert seen["headers"]["Accept-Encoding"] == "identity"
        (record,) = _read_log(log_file)
        assert record["status"] == 200
        assert record["has_authorization"] is True
        assert record["request"]["reasoning_effort"] == "none"
        assert record["response"]["usage"] == {
            "completion_tokens": 2,
            "prompt_tokens": 5,
        }
        assert record["response"]["content_chars"] == len("hello")
        with open(log_file, encoding="utf-8") as fh:
            text = fh.read()
        assert _SECRET_TEXT not in text
        assert "dummy-value-of-a-header" not in text

    def test2(self, proxy: Tuple[int, str]) -> None:
        """
        Pass a native stream through unchanged and record its counts.
        """
        port, log_file = proxy
        status, payload = _request(
            port, "POST", "/api/chat", _chat_body(think=False)
        )
        assert status == 200
        expected = b"".join(
            json.dumps(obj).encode() + b"\n" for obj in _NDJSON_LINES
        )
        assert payload == expected
        (record,) = _read_log(log_file)
        assert record["request"]["think"] is False
        response = record["response"]
        assert response["thinking_chars"] == len("abcd")
        assert response["content_chars"] == len("xy")
        assert response["prompt_eval_count"] == 11
        assert response["eval_count"] == 7
        assert response["finish_reason"] == "stop"
        assert response["n_chunks"] == 3
        assert record["response_bytes"] == len(expected)

    def test3(self, proxy: Tuple[int, str]) -> None:
        """
        Pass a `/v1` stream through and count one tool call over its deltas.
        """
        port, log_file = proxy
        status, payload = _request(
            port, "POST", "/v1/chat/completions", _chat_body(stream=True)
        )
        assert status == 200
        assert payload.endswith(b"data: [DONE]\n\n")
        (record,) = _read_log(log_file)
        response = record["response"]
        assert response["thinking_chars"] == len("abc")
        assert response["n_tool_calls"] == 1
        assert response["finish_reason"] == "tool_calls"
        assert response["usage"] == {"completion_tokens": 9, "prompt_tokens": 20}
        assert record["has_authorization"] is False

    def test4(self, proxy: Tuple[int, str]) -> None:
        """
        Refuse a path that is not allowed and a model that is not allowed.
        """
        port, log_file = proxy
        status, _ = _request(port, "POST", "/api/pull", {"model": "qwen3:8b"})
        assert status == 403
        status, _ = _request(
            port, "POST", "/api/chat", _chat_body(model="llama3")
        )
        assert status == 403
        assert _FakeUpstream.requests == []
        records = _read_log(log_file, n_expected=2)
        assert [record["refused"] for record in records] == [
            "path_not_allowed",
            "model_not_allowed",
        ]

    def test5(self, proxy: Tuple[int, str]) -> None:
        """
        Pass a GET through.
        """
        port, log_file = proxy
        status, payload = _request(port, "GET", "/api/version")
        assert status == 200
        assert json.loads(payload) == {"version": "0.0.0"}
        (record,) = _read_log(log_file)
        assert record["path"] == "/api/version"
        assert record["request_bytes"] == 0

    def test6(self, tmp_path: Any) -> None:
        """
        Answer 502 and record the exception when the upstream is down.
        """
        log_file = os.path.join(str(tmp_path), "requests.jsonl")
        # A port with no server: bind one, then close it.
        probe = http.server.HTTPServer(("127.0.0.1", 0), _FakeUpstream)
        free_port = probe.server_address[1]
        probe.server_close()
        server = fitallpr.make_server(
            log_file,
            listen=("127.0.0.1", 0),
            upstream=("127.0.0.1", free_port),
        )
        _start(server)
        try:
            status, _ = _request(
                server.server_address[1], "POST", "/api/chat", _chat_body()
            )
        finally:
            server.shutdown()
            server.server_close()
        assert status == 502
        (record,) = _read_log(log_file)
        assert record["status"] == 502
        assert record["exception"] == "ConnectionRefusedError"
