#!/usr/bin/env python
"""
Record the requests of the agents to the local model server, without the text.

A reverse proxy on the Mac host between the agent containers and the dedicated
Ollama server of the project (PR_G1):
- It listens on `127.0.0.1:11436` and forwards each allowed request to
  `127.0.0.1:11435` unchanged, except for the hop-by-hop headers and
  `Accept-Encoding`, which it sets to `identity` to read the response
- It passes a streamed response through chunk by chunk, as it arrives
- It refuses, with status 403, a path outside the inference and read-only
  paths of Ollama, e.g., `/api/pull` or `/api/delete`, and a model outside
  `--allow_model`
- It appends one JSON line per request to `--log_file`: the time, the path, the
  status, the duration, the model, the thinking controls (`think`,
  `reasoning_effort`), the sampling settings and `options`, the number of
  messages and tools, the tool names, the token counts, and the number of
  characters of the thinking and of the answer
- It never records the text of a message, of a tool result, or of an answer, nor
  the value of a header; `has_authorization` only says whether a header
  `Authorization` came

The agent containers reach it at `http://host.docker.internal:11436`. It needs
only the standard library.

Usage, from the project dir:
> python3 harbor/fin_ts_agents_llm_proxy.py \
    --log_file experiments/cohort/smoke/<JOB>.requests.jsonl

Import as:

import fin_ts_agents_llm_proxy as fitallpr
"""

import argparse
import datetime
import http.client
import http.server
import json
import logging
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

_LOG = logging.getLogger(__name__)

DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 11436
DEFAULT_UPSTREAM_HOST = "127.0.0.1"
DEFAULT_UPSTREAM_PORT = 11435
DEFAULT_MODELS = ("qwen3:8b",)
# Seconds to wait for the upstream server: a long answer streams for minutes.
_UPSTREAM_TIMEOUT_S = 3600.0
# Largest request body that the proxy reads, and largest line of a stream that
# it parses; a longer line passes through but is not parsed.
_MAX_BODY_BYTES = 64 * 1024 * 1024
_MAX_LINE_BYTES = 8 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024
# Headers of one connection only, per RFC 9110; the proxy sets its own.
_HOP_BY_HOP = frozenset(
    (
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    )
)
# Allowed requests: the inference paths and the read-only paths of Ollama.
_ALLOWED_PATHS = frozenset(
    (
        ("GET", "/"),
        ("HEAD", "/"),
        ("GET", "/api/version"),
        ("GET", "/api/tags"),
        ("GET", "/api/ps"),
        ("POST", "/api/show"),
        ("POST", "/api/chat"),
        ("POST", "/api/generate"),
        ("POST", "/api/embed"),
        ("POST", "/api/embeddings"),
        ("GET", "/v1/models"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
        ("POST", "/v1/embeddings"),
        ("POST", "/v1/responses"),
    )
)
_ALLOWED_PREFIXES = (("GET", "/v1/models/"),)
# Top-level fields of a request that set the sampling or the length.
_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "num_ctx",
    "num_predict",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "n",
    "keep_alive",
    "tool_choice",
    "parallel_tool_calls",
)
# Fields of a message or of a delta that hold the thinking of the model.
_THINKING_KEYS = ("thinking", "reasoning", "reasoning_content")
# Longest string value that the proxy records, e.g., a model name.
_MAX_STR = 120


# #############################################################################
# Request and response summaries
# #############################################################################


def _now_utc() -> str:
    now = datetime.datetime.now(datetime.UTC)
    return now.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _scalar(value: Any) -> Any:
    """
    Return a number, a bool, None, or a short string as is, and the length of
    a list or the type name of anything else.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:_MAX_STR]
    if isinstance(value, (list, tuple)):
        return {"list_len": len(value)}
    return {"type": type(value).__name__}


def _scalars(obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    return {str(key): _scalar(value) for key, value in sorted(obj.items())}


def _get_text_len(content: Any) -> int:
    """
    Return the number of characters of a message content: a string, or a list
    of parts with a `text` field.
    """
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(
            len(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text", ""), str)
        )
    return 0


def _get_tool_name(tool: Any) -> Optional[str]:
    if not isinstance(tool, dict):
        return None
    function = tool.get("function")
    name = function.get("name") if isinstance(function, dict) else None
    name = name or tool.get("name")
    return str(name)[:_MAX_STR] if name else None


def summarize_request(body: Any) -> Dict[str, Any]:
    """
    Summarize the JSON body of a request without its text.

    :param body: the parsed JSON body
    :return: the model, the stream flag, the top-level keys, the thinking
        controls, the sampling settings, `options`, and the counts of the
        messages and of the tools
    """
    if not isinstance(body, dict):
        return {"body_type": type(body).__name__}
    summary: Dict[str, Any] = {
        "model": _scalar(body.get("model", body.get("name"))),
        "stream": _scalar(body.get("stream")),
        "keys": sorted(str(key) for key in body),
    }
    for key in ("think", "reasoning_effort"):
        if key in body:
            summary[key] = _scalar(body[key])
    for key in ("reasoning", "options", "stream_options", "extra_body"):
        if key in body:
            summary[key] = _scalars(body[key]) or _scalar(body[key])
    sampling = {key: _scalar(body[key]) for key in _SAMPLING_KEYS if key in body}
    if "stop" in body:
        stop = body["stop"]
        sampling["stop_count"] = len(stop) if isinstance(stop, list) else 1
    if isinstance(body.get("response_format"), dict):
        sampling["response_format"] = _scalar(
            body["response_format"].get("type")
        )
    summary["sampling"] = sampling
    messages = body.get("messages")
    if isinstance(messages, list):
        roles: Dict[str, int] = {}
        chars = 0
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role"))[:_MAX_STR]
            roles[role] = roles.get(role, 0) + 1
            chars += _get_text_len(message.get("content"))
        summary["n_messages"] = len(messages)
        summary["roles"] = roles
        summary["message_chars"] = chars
    if isinstance(body.get("prompt"), str):
        summary["prompt_chars"] = len(body["prompt"])
    if isinstance(body.get("system"), str):
        summary["system_chars"] = len(body["system"])
    tools = body.get("tools")
    if isinstance(tools, list):
        summary["n_tools"] = len(tools)
        summary["tool_names"] = sorted(
            name for name in (_get_tool_name(tool) for tool in tools) if name
        )
    return summary


class ResponseStats:
    """
    Accumulate the counts of a response, from one JSON body or from the lines of
    a stream: NDJSON of the native API or server-sent events of `/v1`.
    """

    def __init__(self) -> None:
        self.n_chunks = 0
        self.n_unparsed = 0
        self.thinking_chars = 0
        self.content_chars = 0
        self.tool_call_ids: Set[Tuple[str, str]] = set()
        self.n_tool_calls = 0
        self.finish_reason: Optional[str] = None
        self.prompt_eval_count: Optional[int] = None
        self.eval_count: Optional[int] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.durations_ns: Dict[str, Any] = {}
        self.error: Optional[str] = None
        self._buffer = b""
        self._is_overflow = False

    def _add_message(self, message: Any) -> None:
        if not isinstance(message, dict):
            return
        for key in _THINKING_KEYS:
            value = message.get(key)
            if isinstance(value, str):
                self.thinking_chars += len(value)
        self.content_chars += _get_text_len(message.get("content"))
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                # A streamed call of `/v1` comes in deltas with the same
                # `index`; a whole call has an `id`; a native call has neither.
                call = call if isinstance(call, dict) else {}
                if call.get("index") is not None:
                    self.tool_call_ids.add(("index", str(call["index"])))
                elif call.get("id"):
                    self.tool_call_ids.add(("id", str(call["id"])))
                else:
                    self.n_tool_calls += 1

    def add_object(self, obj: Any) -> None:
        """
        Add the counts of one JSON object: a whole body or one chunk.
        """
        if not isinstance(obj, dict):
            return
        self.n_chunks += 1
        # Native API: `message`, `response`, and the counts on the last chunk.
        self._add_message(obj.get("message"))
        if isinstance(obj.get("response"), str):
            self.content_chars += len(obj["response"])
        if isinstance(obj.get("thinking"), str):
            self.thinking_chars += len(obj["thinking"])
        for key in ("prompt_eval_count", "eval_count"):
            if isinstance(obj.get(key), int):
                setattr(self, key, obj[key])
        for key in ("total_duration", "load_duration", "eval_duration"):
            if isinstance(obj.get(key), int):
                self.durations_ns[key] = obj[key]
        if obj.get("done_reason"):
            self.finish_reason = str(obj["done_reason"])[:_MAX_STR]
        # `/v1`: `choices` with a `message` or a `delta`, and `usage`.
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                self._add_message(choice.get("message"))
                self._add_message(choice.get("delta"))
                if isinstance(choice.get("text"), str):
                    self.content_chars += len(choice["text"])
                if choice.get("finish_reason"):
                    self.finish_reason = str(choice["finish_reason"])[:_MAX_STR]
        if isinstance(obj.get("usage"), dict):
            self.usage = _scalars(obj["usage"])
        if obj.get("error"):
            self.error = _scalar(
                obj["error"].get("type") or obj["error"].get("code")
                if isinstance(obj["error"], dict)
                else "error"
            )

    def _add_line(self, line: bytes) -> None:
        line = line.strip()
        if line.startswith(b"data:"):
            line = line[len(b"data:") :].strip()
        if not line or line == b"[DONE]" or line.startswith(b":"):
            return
        if line.startswith((b"event:", b"id:", b"retry:")):
            return
        try:
            self.add_object(json.loads(line))
        except ValueError:
            self.n_unparsed += 1

    def feed(self, data: bytes) -> None:
        """
        Add the complete lines of a piece of a stream; keep the rest.
        """
        self._buffer += data
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            if self._is_overflow:
                # The end of a line that was too long to parse.
                self._is_overflow = False
                self.n_unparsed += 1
                continue
            self._add_line(line)
        if len(self._buffer) > _MAX_LINE_BYTES:
            self._buffer = b""
            self._is_overflow = True

    def close(self) -> None:
        """
        Add the last line of a stream without a final newline.
        """
        if self._buffer and not self._is_overflow:
            self._add_line(self._buffer)
        self._buffer = b""

    def to_dict(self) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "n_chunks": self.n_chunks,
            "thinking_chars": self.thinking_chars,
            "content_chars": self.content_chars,
            "n_tool_calls": self.n_tool_calls + len(self.tool_call_ids),
            "finish_reason": self.finish_reason,
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
            "usage": self.usage,
        }
        if self.durations_ns:
            record["durations_ns"] = self.durations_ns
        if self.n_unparsed:
            record["n_unparsed"] = self.n_unparsed
        if self.error:
            record["error"] = self.error
        return record


def check_request(
    method: str, path: str, body: Any, models: Tuple[str, ...]
) -> Optional[str]:
    """
    Return why a request is refused, or None if it is allowed.
    """
    if (method, path) not in _ALLOWED_PATHS and not any(
        method == pre_method and path.startswith(prefix)
        for pre_method, prefix in _ALLOWED_PREFIXES
    ):
        return "path_not_allowed"
    if isinstance(body, dict):
        model = body.get("model", body.get("name"))
        if model is not None and model not in models:
            return "model_not_allowed"
    return None


# #############################################################################
# Proxy
# #############################################################################


class _LogWriter:
    """
    Append JSON lines to a file, one writer at a time.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()

    def write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True) + "\n"
        with self._lock, open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line)


class ProxyServer(http.server.ThreadingHTTPServer):
    """
    HTTP server that holds the settings of the proxy for its handlers.
    """

    daemon_threads = True

    def __init__(
        self,
        listen: Tuple[str, int],
        upstream: Tuple[str, int],
        models: Tuple[str, ...],
        log_writer: _LogWriter,
    ) -> None:
        super().__init__(listen, ProxyHandler)
        self.upstream = upstream
        self.models = models
        self.log_writer = log_writer
        self.n_requests = 0
        self.lock = threading.Lock()


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    """
    Forward one request to the upstream server and record it.
    """

    protocol_version = "HTTP/1.1"
    server: ProxyServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # The record of `_LogWriter` replaces the access log of `http.server`.
        _LOG.debug(format, *args)

    def _read_body(self) -> bytes:
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            parts = []
            total = 0
            while True:
                size_line = self.rfile.readline(1024)
                size = int(size_line.split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    # Skip the trailers up to the empty line.
                    while self.rfile.readline(1024).strip():
                        pass
                    break
                total += size
                if total > _MAX_BODY_BYTES:
                    raise ValueError("request body too large")
                parts.append(self.rfile.read(size))
                self.rfile.readline(1024)
            return b"".join(parts)
        length = int(self.headers.get("Content-Length") or 0)
        if length > _MAX_BODY_BYTES:
            raise ValueError("request body too large")
        return self.rfile.read(length) if length else b""

    def _send_error_json(self, status: int, reason: str) -> None:
        payload = json.dumps({"error": reason}).encode()
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _handle(self) -> None:
        start = time.monotonic()
        self.close_connection = True
        path = self.path.split("?", 1)[0]
        record: Dict[str, Any] = {
            "event": "request",
            "time_utc": _now_utc(),
            "method": self.command,
            "path": path[:_MAX_STR],
            "user_agent": self.headers.get("User-Agent", "")[:_MAX_STR],
            "has_authorization": "Authorization" in self.headers,
        }
        with self.server.lock:
            self.server.n_requests += 1
            record["seq"] = self.server.n_requests
        status = None
        stats = ResponseStats()
        resp_bytes = 0
        try:
            body = self._read_body()
            record["request_bytes"] = len(body)
            parsed: Any = None
            if body:
                try:
                    parsed = json.loads(body)
                except ValueError:
                    record["request_json"] = False
            if parsed is not None:
                record["request"] = summarize_request(parsed)
            refusal = check_request(
                self.command, path, parsed, self.server.models
            )
            if refusal:
                status = 403
                record["refused"] = refusal
                self._send_error_json(status, refusal)
                return
            headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in _HOP_BY_HOP
                and key.lower()
                not in ("host", "content-length", "accept-encoding")
            }
            headers["Accept-Encoding"] = "identity"
            headers["Connection"] = "close"
            if body or self.command == "POST":
                headers["Content-Length"] = str(len(body))
            conn = http.client.HTTPConnection(
                *self.server.upstream, timeout=_UPSTREAM_TIMEOUT_S
            )
            try:
                conn.request(
                    self.command, self.path, body=body or None, headers=headers
                )
                resp = conn.getresponse()
                status = resp.status
                record["content_type"] = resp.getheader("Content-Type", "")[
                    :_MAX_STR
                ]
                self.send_response_only(resp.status, resp.reason)
                for key, value in resp.getheaders():
                    if key.lower() not in _HOP_BY_HOP and key.lower() != (
                        "content-length"
                    ):
                        self.send_header(key, value)
                length = resp.getheader("Content-Length")
                is_chunked = length is None and self.command != "HEAD"
                if length is not None:
                    self.send_header("Content-Length", length)
                if is_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                if self.command == "HEAD":
                    return
                while True:
                    data = resp.read1(_CHUNK_BYTES)
                    if not data:
                        break
                    resp_bytes += len(data)
                    stats.feed(data)
                    if is_chunked:
                        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                    else:
                        self.wfile.write(data)
                    self.wfile.flush()
                if is_chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            finally:
                conn.close()
        except (OSError, http.client.HTTPException, ValueError) as exc:
            record["exception"] = type(exc).__name__
            if status is None:
                status = 502
                try:
                    self._send_error_json(status, "upstream_error")
                except OSError:
                    pass
        finally:
            stats.close()
            record["status"] = status
            record["response_bytes"] = resp_bytes
            record["response"] = stats.to_dict()
            record["duration_s"] = round(time.monotonic() - start, 3)
            self.server.log_writer.write(record)
            _LOG.info(
                "seq=%s %s %s status=%s duration_s=%s",
                record["seq"],
                record["method"],
                record["path"],
                status,
                record["duration_s"],
            )

    def do_GET(self) -> None:  # noqa: N802
        self._handle()

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle()

    def do_POST(self) -> None:  # noqa: N802
        self._handle()

    def do_PUT(self) -> None:  # noqa: N802
        self._handle()

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle()


def make_server(
    log_file: str,
    *,
    listen: Tuple[str, int] = (DEFAULT_LISTEN_HOST, DEFAULT_LISTEN_PORT),
    upstream: Tuple[str, int] = (DEFAULT_UPSTREAM_HOST, DEFAULT_UPSTREAM_PORT),
    models: Tuple[str, ...] = DEFAULT_MODELS,
) -> ProxyServer:
    """
    Create the proxy server and write the start record to the log.
    """
    log_writer = _LogWriter(log_file)
    server = ProxyServer(listen, upstream, tuple(models), log_writer)
    log_writer.write(
        {
            "event": "start",
            "time_utc": _now_utc(),
            "listen": f"{listen[0]}:{server.server_address[1]}",
            "upstream": f"{upstream[0]}:{upstream[1]}",
            "models": list(models),
        }
    )
    return server


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--log_file", required=True, help="JSON lines file")
    parser.add_argument("--listen_host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--listen_port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--upstream_host", default=DEFAULT_UPSTREAM_HOST)
    parser.add_argument(
        "--upstream_port", type=int, default=DEFAULT_UPSTREAM_PORT
    )
    parser.add_argument(
        "--allow_model",
        action="append",
        default=None,
        help=f"Allowed model; repeatable; default: {list(DEFAULT_MODELS)}",
    )
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> int:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    models: List[str] = args.allow_model or list(DEFAULT_MODELS)
    server = make_server(
        args.log_file,
        listen=(args.listen_host, args.listen_port),
        upstream=(args.upstream_host, args.upstream_port),
        models=tuple(models),
    )
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, _raise_interrupt)
    _LOG.info(
        "Listening on %s:%s, forwarding to %s:%s",
        args.listen_host,
        server.server_address[1],
        args.upstream_host,
        args.upstream_port,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        _LOG.info("Stopping")
    finally:
        server.server_close()
        server.log_writer.write(
            {
                "event": "stop",
                "time_utc": _now_utc(),
                "n_requests": server.n_requests,
            }
        )
    return 0


if __name__ == "__main__":
    sys.exit(_main(_parse()))
