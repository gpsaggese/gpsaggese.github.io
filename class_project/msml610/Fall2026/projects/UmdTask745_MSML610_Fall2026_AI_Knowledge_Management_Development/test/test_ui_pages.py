"""
The page's static files and the endpoints behind the Decisions view, over real HTTP with a fake LLM.
"""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from adrqa import ui
from test_online_units import deps as make_deps

JSON = {"Content-Type": "application/json"}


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
    fake = SimpleNamespace(get=lambda rid: {"id": rid, "ok": True})
    srv.RequestHandlerClass = ui.make_handler(
        d, port, explainer_factory=lambda: fake
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield port
    srv.shutdown()
    srv.server_close()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    res = conn.getresponse()
    data = res.read()
    kind = res.getheader("Content-Type")
    conn.close()
    return res.status, data, kind


def test_static_files_are_served_with_the_right_type(server):
    status, css, kind = call(server, "GET", "/style.css")
    assert status == 200 and b"--accent" in css and kind.startswith("text/css")
    status, _, kind = call(server, "GET", "/app.js")
    assert status == 200 and kind.startswith("text/javascript")
    assert b"Decision QA" in call(server, "GET", "/")[1]


@pytest.mark.parametrize(
    "path",
    [
        "/../pyproject.toml",
        "/../../.env",
        "/..%2f..%2f.env",
        "/%2e%2e/%2e%2e/.env",
        "/ui.py",
        "/__init__.py",
        "/static",
        "/nope.js",
    ],
)
def test_static_files_refuse_anything_outside_the_page_files(server, path):
    assert call(server, "GET", path)[0] == 404


def test_records_list_is_sorted_by_date(server):
    status, data, _ = call(server, "GET", "/api/records")
    rows = json.loads(data)
    assert status == 200 and [r["id"] for r in rows] == ["gone", "old", "new"]
    assert rows[0]["stale"] is None and rows[2]["stale"] == 20.0


def test_record_endpoint_uses_the_explainer_and_rejects_unknown_ids(server):
    assert json.loads(call(server, "GET", "/api/record?id=old")[1]) == {
        "id": "old",
        "ok": True,
    }
    assert call(server, "GET", "/api/record?id=../../.env")[0] == 404
    assert call(server, "GET", "/api/record")[0] == 404


def test_source_snippet_and_search(server):
    status, data, _ = call(
        server, "GET", "/api/source?id=src/Thing.java&find=Thing"
    )
    assert status == 200 and json.loads(data)["snippet"]["found"] is True
    status, data, _ = call(server, "GET", "/api/search?q=interface&set=records")
    hits = json.loads(data)["hits"]
    assert (
        status == 200
        and hits
        and hits[0]["keyword_rank"] == 1
        and hits[0]["vector_rank"] is None
    )
    assert call(server, "GET", "/api/search?q=interface&set=../../x")[0] == 400
    assert call(server, "GET", "/api/search?q=")[0] == 400
    assert call(server, "GET", "/api/search?q=" + "x" * 301)[0] == 400


def test_ask_over_http_returns_the_trace(server):
    status, data, _ = call(
        server,
        "POST",
        "/api/ask",
        json.dumps({"question": "Why keep the interface?", "config": "B4"}),
        JSON,
    )
    trace = json.loads(data)["trace"]
    assert status == 200 and {
        "route",
        "retrieve",
        "expand",
        "answer",
        "verify",
    } <= set(trace)


def test_snippet_finds_the_declaration_with_its_annotations():
    text = "\n".join(
        [
            "package a;",
            "",
            "/**",
            " * Docs.",
            " */",
            "@ExtensionPoint",
            "public interface Thing {",
            "    void run();",
            "}",
        ]
    )
    s = ui.snippet(text, "Thing")
    assert (
        s["found"]
        and s["start_line"] == 3
        and "public interface Thing" in s["text"]
    )
    assert ui.snippet(text, "Missing")["found"] is False
