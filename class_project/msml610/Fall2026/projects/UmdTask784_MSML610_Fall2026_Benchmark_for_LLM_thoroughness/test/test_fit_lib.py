import http.server
import json
import logging
import textwrap
import threading
import urllib.error
from typing import Any, Dict, List, Self, Tuple

import fit_lib as fitlib
import inject_lib as injlib

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


_SOURCE = textwrap.dedent(
    """\
    def f(x):
        try:
            y = int(x)
        except ValueError:
            y = 0
        a = y + 1
        b = a * 2
        return b


    c = 1
    d = 2
    """
)


def _get_corpus() -> injlib.Corpus:
    """
    Return a small corpus made of one clean source repeated.
    """
    return [
        (f"file{i}.py", injlib.split_top_level_chunks(_SOURCE))
        for i in range(40)
    ]


# #############################################################################
# Fake vLLM server
# #############################################################################


class _FakeVllm:
    """
    Serve `/health`, `/version`, `/v1/models` and `/tokenize` on localhost.

    A prompt counts as one token per 4 characters plus 10 for the chat
    template. The first `n_unavailable` health checks answer 503, like a
    Modal server during a cold start.
    """

    def __init__(
        self,
        max_model_len: int,
        n_unavailable: int = 0,
        api_key: str = "",
    ) -> None:
        self.max_model_len = max_model_len
        self.n_unavailable = n_unavailable
        self.api_key = api_key
        self.tokenize_bodies: List[Dict[str, Any]] = []
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, code: int, body: Any) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self) -> bool:
                if not fake.api_key:
                    return True
                return (
                    self.headers.get("Authorization") == f"Bearer {fake.api_key}"
                )

            def do_GET(self) -> None:
                if not self._authorized():
                    self._send(401, {"error": "unauthorized"})
                elif self.path == "/health":
                    if fake.n_unavailable > 0:
                        fake.n_unavailable -= 1
                        self._send(503, {"error": "starting"})
                    else:
                        self._send(200, {})
                elif self.path == "/version":
                    self._send(200, {"version": "0.0.test"})
                elif self.path == "/v1/models":
                    self._send(
                        200,
                        {
                            "data": [
                                {
                                    "id": "m",
                                    "root": "org/m",
                                    "max_model_len": fake.max_model_len,
                                }
                            ]
                        },
                    )
                else:
                    self._send(404, {})

            def do_POST(self) -> None:
                if not self._authorized():
                    self._send(401, {"error": "unauthorized"})
                    return
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                fake.tokenize_bodies.append(body)
                text = body["messages"][0]["content"]
                count = len(text) // 4 + 10
                self._send(
                    200,
                    {
                        "count": count,
                        "max_model_len": fake.max_model_len,
                        "tokens": list(range(count)),
                    },
                )

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.root = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.daemon = True

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()


# #############################################################################
# Test_server_root
# #############################################################################


class Test_server_root(hunitest.TestCase):
    """
    Test the server root derived from a base URL.
    """

    def test1(self) -> None:
        """
        Test that `/v1` and a trailing slash are dropped.
        """
        # Run test.
        actual = fitlib.server_root("https://w--app-server.modal.direct/v1/")
        # Check outputs.
        self.assertEqual(actual, "https://w--app-server.modal.direct")

    def test2(self) -> None:
        """
        Test that a root URL is kept.
        """
        # Run test.
        actual = fitlib.server_root("http://localhost:8000")
        # Check outputs.
        self.assertEqual(actual, "http://localhost:8000")


# #############################################################################
# Test_check_grid
# #############################################################################


class Test_check_grid(hunitest.TestCase):
    """
    Test counting a grid with a fake counter.
    """

    def test1(self) -> None:
        """
        Test one row per planned call and the fit of each against the
        window.
        """
        # Prepare inputs.
        corpus = _get_corpus()
        prompts: List[str] = []

        def count(prompt: str) -> Tuple[int, int]:
            prompts.append(prompt)
            return len(prompt) // 4, 1500

        # Run test.
        rows = fitlib.check_grid(
            count,
            corpus,
            rule="bare_except",
            ns=[1, 4],
            ls=[50, 200],
            n_docs=2,
            max_tokens=1000,
        )
        summary = fitlib.summarize(rows)
        # Check outputs.
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(prompts), 8)
        self.assertTrue(all(r["status"] == "counted" for r in rows))
        for row in rows:
            self.assertEqual(row["fits"], row["prompt_tokens"] + 1000 <= 1500)
        self.assertEqual(summary["calls"], 8)
        self.assertEqual(
            summary["largest_prompt_tokens"],
            max(r["prompt_tokens"] for r in rows),
        )
        self.assertEqual(summary["largest_prompt_cell"]["L"], 200)
        self.assertFalse(summary["all_fit"])
        self.assertEqual(
            len(summary["too_long"]), sum(not r["fits"] for r in rows)
        )

    def test2(self) -> None:
        """
        Test that an infeasible cell gives skipped rows and no counts.
        """
        # Prepare inputs.
        corpus = _get_corpus()
        calls: List[str] = []

        def count(prompt: str) -> Tuple[int, int]:
            calls.append(prompt)
            return 1, 100

        # Run test.
        rows = fitlib.check_grid(
            count,
            corpus,
            rule="bare_except",
            ns=[50],
            ls=[50],
            n_docs=1,
            max_tokens=10,
        )
        summary = fitlib.summarize(rows)
        # Check outputs.
        self.assertEqual(calls, [])
        self.assertTrue(all(r["status"] == "skipped" for r in rows))
        self.assertEqual(summary["calls"], 0)
        self.assertGreater(summary["skipped_seeds"], 0)
        self.assertIsNone(summary["largest_prompt_tokens"])
        self.assertTrue(summary["all_fit"])


# #############################################################################
# Test_vllm_server
# #############################################################################


class Test_vllm_server(hunitest.TestCase):
    """
    Test the HTTP side against a fake vLLM server.
    """

    def test1(self) -> None:
        """
        Test waiting through a cold start, the server info, and counting a
        grid with the prompt sent as the only user message.
        """
        with _FakeVllm(max_model_len=2000, n_unavailable=2) as fake:
            # Run test.
            fitlib.wait_ready(fake.root, timeout_s=10, poll_s=0.01)
            info = fitlib.server_info(fake.root)
            rows = fitlib.check_grid(
                fitlib.vllm_counter(fake.root, "m"),
                _get_corpus(),
                rule="bare_except",
                ns=[1],
                ls=[50],
                n_docs=1,
                max_tokens=500,
            )
        # Check outputs.
        self.assertEqual(info["vllm_version"], "0.0.test")
        self.assertEqual(
            info["models"],
            [{"id": "m", "root": "org/m", "max_model_len": 2000}],
        )
        self.assertEqual(len(rows), 1)
        body = fake.tokenize_bodies[0]
        self.assertEqual(body["model"], "m")
        self.assertEqual(len(body["messages"]), 1)
        self.assertEqual(body["messages"][0]["role"], "user")
        self.assertTrue(body["add_generation_prompt"])
        self.assertEqual(
            rows[0]["prompt_tokens"], rows[0]["prompt_chars"] // 4 + 10
        )
        self.assertEqual(rows[0]["max_model_len"], 2000)

    def test2(self) -> None:
        """
        Test that the key is sent, and that a wrong key fails at once
        instead of waiting.
        """
        with _FakeVllm(max_model_len=2000, api_key="wk-a.ws-b") as fake:
            # Run test.
            fitlib.wait_ready(fake.root, "wk-a.ws-b", timeout_s=10, poll_s=0.01)
            info = fitlib.server_info(fake.root, "wk-a.ws-b")
            with self.assertRaises(urllib.error.HTTPError) as cm:
                fitlib.wait_ready(fake.root, "wrong", timeout_s=10, poll_s=0.01)
        # Check outputs.
        self.assertEqual(info["vllm_version"], "0.0.test")
        self.assertEqual(cm.exception.code, 401)

    def test3(self) -> None:
        """
        Test that a server that never comes up times out.
        """
        # Run test and check output.
        with (
            _FakeVllm(max_model_len=2000, n_unavailable=10**6) as fake,
            self.assertRaises(TimeoutError),
        ):
            fitlib.wait_ready(fake.root, timeout_s=0.05, poll_s=0.01)
