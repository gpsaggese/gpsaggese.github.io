"""
The UI server over real HTTP, with a fake LLM and the tiny corpus from the online tests.

No key needed.
"""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from adrqa import ui
from test_online_units import deps as make_deps


@pytest.fixture
def server():
    d = make_deps("Good claim. [old]")
    d.store = SimpleNamespace(
        tree=["src/Thing.java"],
        read=lambda p: "class Thing {}",
        blame_latest=lambda *a: None,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = srv.server_address[1]
    srv.RequestHandlerClass = ui.make_handler(d, port)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield port
    srv.shutdown()
    srv.server_close()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    res = conn.getresponse()
    data = res.read()
    conn.close()
    return res.status, data


JSON = {"Content-Type": "application/json"}


def test_page_and_meta_load(server):
    status, page = call(server, "GET", "/")
    assert status == 200 and b"Decision QA" in page
    status, data = call(server, "GET", "/api/meta")
    assert status == 200 and [
        c["name"] for c in json.loads(data)["configs"]
    ] == ["B0", "B1", "B2", "B3", "B4"]


def test_ask_returns_answer(server):
    status, data = call(
        server,
        "POST",
        "/api/ask",
        json.dumps({"question": "Why keep the interface?", "config": "B4"}),
        JSON,
    )
    assert status == 200 and json.loads(data)["outcome"] == "answered"


def test_ask_refuses_a_cross_site_form_post(server):
    body = json.dumps({"question": "Spend my credit"})
    assert (
        call(server, "POST", "/api/ask", body, {"Content-Type": "text/plain"})[0]
        == 415
    )


def test_ask_refuses_a_foreign_host_header(server):
    body = json.dumps({"question": "Spend my credit"})
    assert (
        call(server, "POST", "/api/ask", body, {**JSON, "Host": "evil.example"})[
            0
        ]
        == 403
    )
    assert (
        call(server, "GET", "/api/meta", None, {"Host": "evil.example"})[0]
        == 403
    )


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        "{}",
        json.dumps({"question": ""}),
        json.dumps({"question": "x", "config": "B9"}),
    ],
)
def test_ask_rejects_bad_input(server, body):
    assert call(server, "POST", "/api/ask", body, JSON)[0] == 400


def test_source_only_serves_known_ids(server):
    status, data = call(server, "GET", "/api/source?id=src/Thing.java")
    assert status == 200 and json.loads(data)["governed_by"] == ["old"]
    assert (
        json.loads(call(server, "GET", "/api/source?id=old")[1])["type"]
        == "record"
    )
    assert call(server, "GET", "/api/source?id=.env")[0] == 404
    assert call(server, "GET", "/api/source?id=../../.env")[0] == 404


def test_error_messages_never_show_the_key():
    assert "abc" not in ui._scrub(
        "Incorrect API key provided: sk-proj-abc***xyz."
    )
