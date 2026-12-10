"""
The glossary endpoint and the plain-words flag over real HTTP.
"""

import json

from test_ui_pages import JSON, call

pytest_plugins = ["test_ui_pages"]


def test_glossary_endpoint_serves_the_reviewed_flag_and_terms(server):
    status, data, _ = call(server, "GET", "/api/glossary")
    g = json.loads(data)
    assert (
        status == 200
        and g["reviewed"] is False
        and {t["term"] for t in g["terms"]} >= {"SPI", "XA", "Atomikos"}
    )


def test_plain_is_off_unless_the_page_asks_for_it(server):
    body = {"question": "Why keep the interface?", "config": "B4"}
    assert "plain" not in json.loads(
        call(server, "POST", "/api/ask", json.dumps(body), JSON)[1]
    )
    assert "plain" not in json.loads(
        call(
            server,
            "POST",
            "/api/ask",
            json.dumps({**body, "plain": "yes"}),
            JSON,
        )[1]
    )
    out = json.loads(
        call(
            server, "POST", "/api/ask", json.dumps({**body, "plain": True}), JSON
        )[1]
    )
    assert out["plain"]["text"] and out["trace"]["plain"]["sentences"]
