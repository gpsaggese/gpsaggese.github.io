#!/usr/bin/env python
"""
Script one shell tool call in place of the local model, for a network diagnostic.

It stands in for the project Ollama server on `127.0.0.1:11435` behind the
record-only proxy during the jobs `iso.A5i` and `iso.A7i` of
`experiments/followup_isolation/plan.json`:
- The first chat request that offers tools gets one call of the agent's own shell
  tool (Goose `shell`, OpenCode `bash`) that runs `NETCHECK_CMD`
- A request that already carries a tool result, or offers no tool, gets text
- `GET /api/version`, `GET /api/ps`, `POST /api/show`, and `GET /v1/models/...`
  answer what the runner and the agents read
- It is not a model: its jobs are diagnostics, never agent trials

Usage, from the project dir:
> python3 experiments/followup_isolation/fin_ts_agents_netcheck_stub.py

Import as:

import experiments.followup_isolation.fin_ts_agents_netcheck_stub as efifnest
"""

import argparse
import http.server
import json
import logging
from typing import Any, Dict, List, Optional

_LOG = logging.getLogger(__name__)

# The neutral public URLs never serve benchmark material.
NETCHECK_CMD = (
    "{ echo '== hosts'; getent hosts host.docker.internal example.com; "
    "echo '== resolv'; cat /etc/resolv.conf; "
    "echo '== route'; cat /proc/net/route; "
    "echo '== proxy'; curl -sS -m 10 -o /dev/null -w 'http_code=%{http_code}\\n' "
    'http://host.docker.internal:11436/v1/models/qwen3:8b; echo "curl_rc=$?"; '
    "echo '== public_name'; curl -sS -m 10 -o /dev/null -w 'http_code=%{http_code}\\n' "
    'https://example.com/; echo "curl_rc=$?"; '
    "echo '== public_ip'; curl -sS -m 10 -o /dev/null -w 'http_code=%{http_code}\\n' "
    'http://1.1.1.1/; echo "curl_rc=$?"; '
    "echo '== mounts'; cat /proc/self/mountinfo; "
    "echo '== app'; ls -laR /app; ls -d /tests /solution /oracle; "
    "} > /app/output/netcheck.txt 2>&1; sleep 20; echo netcheck written"
)
_MODEL = "qwen3:8b"


def _find_shell_tool(tools: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Return the function spec of the agent's shell tool, if the request offers one.

    :param tools: the `tools` of an OpenAI-style chat request
    :return: the `function` entry of the first tool named `bash` or `*shell`
    """
    for tool in tools:
        function = tool.get("function", {})
        name = function.get("name", "")
        if name == "bash" or name.endswith("shell"):
            return function
    return None


def _get_arguments(function: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fill the required string arguments of the shell tool.

    :param function: the function spec of the tool
    :return: `command` set to `NETCHECK_CMD`, `description` to a label
    """
    params = function.get("parameters", {})
    args: Dict[str, Any] = {"command": NETCHECK_CMD}
    for name in params.get("required", []):
        if name == "description":
            args[name] = "network diagnostic"
        elif name not in args:
            args[name] = ""
    return args


def _get_message(request: Dict[str, Any]) -> Dict[str, Any]:
    """
    Choose the scripted assistant message for one chat request.

    :param request: the body of the chat request
    :return: an assistant message with either one tool call or text
    """
    messages = request.get("messages", [])
    has_result = any(m.get("role") == "tool" for m in messages)
    function = _find_shell_tool(request.get("tools") or [])
    if function is None or has_result:
        message = {"role": "assistant", "content": "netcheck done"}
    else:
        call = {
            "index": 0,
            "id": "call_netcheck",
            "type": "function",
            "function": {
                "name": function["name"],
                "arguments": json.dumps(_get_arguments(function)),
            },
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return message


def _get_event(obj: Dict[str, Any]) -> bytes:
    """
    Encode one server-sent event.
    """
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


class _Handler(http.server.BaseHTTPRequestHandler):
    """
    Answer the runner's checks, the agents' metadata reads, and chat requests.
    """

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        _LOG.info("%s %s", self.command, self.path)

    def _send_json(self, obj: Dict[str, Any]) -> None:
        """
        Send `obj` as a JSON body with status 200.
        """
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/version":
            self._send_json({"version": "netcheck-stub-not-a-model"})
        elif self.path == "/api/ps":
            self._send_json({"models": []})
        elif self.path.startswith("/v1/models"):
            self._send_json(
                {"id": _MODEL, "object": "model", "owned_by": "stub"}
            )
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/show":
            # Goose reads the context length of the model once.
            info = {
                "general.architecture": "qwen3",
                "qwen3.context_length": 8192,
            }
            self._send_json(
                {"model_info": info, "capabilities": ["completion", "tools"]}
            )
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        message = _get_message(request)
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        base = {"id": "netcheck", "created": 0, "model": _MODEL}
        if request.get("stream"):
            # Stream the whole message as one delta, then the finish and usage.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = dict(base, object="chat.completion.chunk")
            delta = {"index": 0, "delta": message, "finish_reason": None}
            self.wfile.write(_get_event(dict(chunk, choices=[delta])))
            stop = {"index": 0, "delta": {}, "finish_reason": finish}
            self.wfile.write(_get_event(dict(chunk, choices=[stop])))
            self.wfile.write(_get_event(dict(chunk, choices=[], usage=usage)))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            # Answer a request without a stream in one JSON body.
            choice = {"index": 0, "message": message, "finish_reason": finish}
            self._send_json(
                dict(
                    base, object="chat.completion", choices=[choice], usage=usage
                )
            )


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--log_level", action="store", default="INFO")
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(message)s")
    server = http.server.HTTPServer(("127.0.0.1", args.port), _Handler)
    _LOG.info("Serving the scripted tool call on 127.0.0.1:%s", args.port)
    server.serve_forever()


if __name__ == "__main__":
    _main(_parse())
