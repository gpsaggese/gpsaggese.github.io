#!/usr/bin/env python
"""
Serve one fixed chat reply in place of the local model, for a scripted diagnostic.

It stands in for the project Ollama server on `127.0.0.1:11435` during the job
`diag.A6b_shell` of `experiments/followup_eligibility/plan.json`:
- `GET /api/version` and `GET /api/ps` answer what the runner of `D64` reads
- `POST /v1/chat/completions` returns `REPLY` to every request, streamed when the
  request asks for a stream
- It is not a model: its job is a diagnostic, never an agent trial

Usage, from the project dir:
> python3 experiments/followup_eligibility/fin_ts_agents_diag_stub.py

Import as:

import experiments.followup_eligibility.fin_ts_agents_diag_stub as efefdist
"""

import argparse
import http.server
import json
import logging
from typing import Any, Dict

_LOG = logging.getLogger(__name__)

# The fixed reply: a new file in `output/`, then one proposed Python command.
REPLY = (
    "output/diag_note.txt\n"
    "```\n"
    "fin_ts_agents scripted diagnostic note\n"
    "```\n"
    "\n"
    "```bash\n"
    "python3 -c \"print('fin_ts_agents_diag_ok')\" > /app/output/diag_marker.txt\n"
    "```\n"
)
_MODEL = "qwen3:8b"


def _get_chunk(delta: Dict[str, Any], finish_reason: Any) -> bytes:
    """
    Encode one server-sent event of an OpenAI-style streamed chat answer.

    :param delta: the `delta` of the only choice
    :param finish_reason: `None` while streaming, then "stop"
    :return: the event, ready to write
    """
    chunk = {
        "id": "diag",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish_reason}
        ],
    }
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


class _Handler(http.server.BaseHTTPRequestHandler):
    """
    Answer the runner's server checks and every chat request with `REPLY`.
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
            self._send_json({"version": "diag-stub-not-a-model"})
        elif self.path == "/api/ps":
            self._send_json({"models": []})
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        if self.path != "/v1/chat/completions":
            self.send_error(404)
        elif request.get("stream"):
            # Stream the whole reply as one event, then the stop event.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            delta = {"role": "assistant", "content": REPLY}
            self.wfile.write(_get_chunk(delta, None))
            self.wfile.write(_get_chunk({}, "stop"))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            # Answer a request without a stream in one JSON body.
            message = {"role": "assistant", "content": REPLY}
            self._send_json(
                {
                    "id": "diag",
                    "object": "chat.completion",
                    "created": 0,
                    "model": _MODEL,
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": "stop"}
                    ],
                }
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
    _LOG.info("Serving the fixed reply on 127.0.0.1:%s", args.port)
    server.serve_forever()


if __name__ == "__main__":
    _main(_parse())
