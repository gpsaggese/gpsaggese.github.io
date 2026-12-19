"""
A local web UI over the pipeline.

Standard library only, and bound to this machine.
POST /api/ask spends OpenAI credit, so it demands JSON and a local Host header: a website the user
happens to visit cannot trigger it, because a cross-site JSON POST needs a preflight we never answer.
"""

import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import lizard

from .answer import Deps, ask, load_deps
from .config import CONFIGS, DATA_DIR, EVAL_DIR, GOLD_DIR, SHA
from .evaluate import read_grades
from .gitstore import is_test
from .graph import governing_records
from .heldout_summary import heldout_summary
from .plain import load_glossary

STATIC = Path(__file__).with_name("static")
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
MAX_QUESTION = 2000
SEARCH_SETS = {
    "records": ("record_fields",),
    "code": ("code",),
    "readme": ("readme",),
    "everything": ("readme", "code", "record_whole"),
}
CONFIG_NOTES = {
    "B0": "Plain RAG over README and code. No decision records.",
    "B1": "Adds decision records as ordinary documents.",
    "B2": "Adds links to code, the router and graph lookup.",
    "B3": "Adds decision awareness: field chunks, supersedes, references, warnings.",
    "B4": "Full system: adds citation checking and abstention.",
}


def _scrub(message: str) -> str:
    return re.sub(r"sk-[\w*-]+", "<key>", message)


def static_file(path: str) -> Path | None:
    target = (STATIC / (path.lstrip("/") or "index.html")).resolve()
    if (
        STATIC.resolve() not in target.parents
        or target.suffix not in TYPES
        or not target.is_file()
    ):
        return None
    return target


def meta(deps: Deps) -> dict:
    items = json.loads((GOLD_DIR / "qa.json").read_text(encoding="utf-8"))[
        "items"
    ]
    return {
        "configs": [{"name": n, "note": CONFIG_NOTES[n]} for n in CONFIGS],
        "samples": [
            {"id": q["id"], "type": q["type"], "question": q["question"]}
            for q in items
        ],
        "chat_model": deps.settings.chat_model,
        "sha": SHA[:9],
        "threshold": deps.settings.stale_warn_threshold,
        "nli_threshold": deps.settings.nli_threshold,
    }


def records_list(deps: Deps) -> list[dict]:
    rows = []
    for rid, record in deps.records.items():
        score = deps.scores[rid]
        rows.append(
            {
                "id": rid,
                "title": record["title"],
                "date": record["date"],
                "stale": score["stale"],
                "reason": score.get("reason"),
                "n_linked_files": score.get("n_linked_files", 0),
                "dead_identifiers": score["dead_identifiers"],
                "edits": score.get("edits_after_first", 0),
            }
        )
    return sorted(rows, key=lambda r: r["date"])


def gaps(deps: Deps) -> list[dict]:
    return json.loads((DATA_DIR / "gap_report.json").read_text(encoding="utf-8"))


def snippet(text: str, token: str, size: int = 40) -> dict:
    """
    The declaration of `token` with its annotations above, or the first lines if it isn't declared here.
    """
    lines = text.splitlines()
    declared = re.compile(
        rf"\b(class|interface|record|enum)\s+{re.escape(token)}\b"
    )
    idx = next(
        (
            i
            for i, linked_entry in enumerate(lines)
            if declared.search(linked_entry)
        ),
        None,
    )
    found = idx is not None
    if idx is None:
        idx = next(
            (i for i, linked_entry in enumerate(lines) if token in linked_entry),
            0,
        )
    start = idx
    while start > 0 and lines[start - 1].lstrip().startswith(
        ("*", "/*", "@", "//")
    ):
        start -= 1
    start = max(start, idx - 12)
    end = min(len(lines), start + size)
    return {
        "start_line": start + 1,
        "end_line": end,
        "total_lines": len(lines),
        "found": found,
        "text": "\n".join(lines[start:end]),
    }


def source(deps: Deps, source_id: str, find: str = "") -> dict | None:
    if source_id in deps.records:
        record = deps.records[source_id]
        return {
            "type": "record",
            "id": source_id,
            "title": record["title"],
            "date": record["date"],
            "fields": record["fields"],
            "score": deps.scores[source_id],
            "linked_files": sorted(
                v
                for _, v, d in deps.graph.out_edges(source_id, data=True)
                if d["kind"] == "governs"
            ),
        }
    if source_id in set(deps.store.tree):
        text = deps.store.read(source_id)
        base = {
            "type": "file",
            "id": source_id,
            "governed_by": governing_records(deps.graph, source_id),
        }
        return (
            {**base, "snippet": snippet(text, find)}
            if find
            else {**base, "text": text}
        )
    return None


def search(deps: Deps, query: str, which: str) -> dict:
    calls: list = []
    deps.index.search(query, SEARCH_SETS[which], 10, detail=calls)
    return calls[0]


def evaluation() -> dict:
    report, note = EVAL_DIR / "results.md", EVAL_DIR / "notes.md"
    heldout = EVAL_DIR / "heldout" / "RESULTS.md"
    corpus = EVAL_DIR / "corpus_summary.json"
    extraction, questions = GOLD_DIR / "extraction.json", GOLD_DIR / "qa.json"
    answers = EVAL_DIR / "answers.json"
    development = {
        "adrs": len(json.loads(extraction.read_text(encoding="utf-8"))["records"]) if extraction.exists() else None,
        "questions": len(json.loads(questions.read_text(encoding="utf-8"))["items"]) if questions.exists() else None,
        "answers": len(json.loads(answers.read_text(encoding="utf-8"))) if answers.exists() else None,
    }
    return {"ready": report.exists(),
            "markdown": report.read_text(encoding="utf-8") if report.exists() else "",
            "notes": note.read_text(encoding="utf-8") if note.exists() else "",
            "heldout": heldout.read_text(encoding="utf-8") if heldout.exists() else "",
            "development": development,
            "corpus": json.loads(corpus.read_text(encoding="utf-8")) if corpus.exists() else None,
            "human_evaluation": heldout_summary(EVAL_DIR / "heldout")}


def eval_questions() -> dict:
    answers, grades = EVAL_DIR / "answers.json", read_grades()
    if not answers.exists():
        return {"ready": False, "questions": []}
    by_question: dict[str, dict] = {}
    for r in json.loads(answers.read_text(encoding="utf-8")):
        by_question.setdefault(r["question"], {})[r["config"]] = r
    out = []
    for q in json.loads((GOLD_DIR / "qa.json").read_text(encoding="utf-8"))[
        "items"
    ]:
        results = {}
        for config, r in by_question.get(q["question"], {}).items():
            results[config] = {
                "outcome": r["outcome"],
                "route": r["route"],
                "text": r["text"],
                "warnings": r["warnings"],
                "sources_checked": r["sources_checked"],
                "grade": grades.get((q["id"], config)),
                "claims": [
                    {
                        "text": c["text"],
                        "supported": c["supported"],
                        "entailment": c["entailment"],
                    }
                    for c in r["claims"]
                ],
            }
        out.append(
            {
                **{
                    k: q.get(k)
                    for k in (
                        "id",
                        "type",
                        "question",
                        "expect",
                        "gold_sources",
                        "reference_answer",
                        "must_include",
                        "must_not",
                    )
                },
                "results": results,
            }
        )
    return {"ready": True, "questions": out}


def gap_module(deps: Deps, module: str) -> dict:
    java = [
        f
        for f in deps.store.tree
        if f.endswith(".java")
        and f.startswith(module + "/src/main/")
        and not is_test(f)
    ]
    texts = deps.store.read_many(java[:300])
    files = []
    for path, text in texts.items():
        info = lizard.analyze_file.analyze_source_code(path, text)
        files.append(
            {
                "file": path,
                "complexity": sum(
                    f.cyclomatic_complexity for f in info.function_list
                ),
                "governed_by": governing_records(deps.graph, path),
            }
        )
    files.sort(key=lambda f: -f["complexity"])
    return {"module": module, "files": files, "n_files": len(java)}


def make_handler(deps: Deps, port: int, explainer_factory=None):
    work_lock = threading.Lock()  # git, the caches and the NLI model are shared
    allowed_hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
    state: dict = {"explainer": None}

    # Create explanations lazily so page startup stays inexpensive.
    def explainer():
        if state["explainer"] is None:
            from .explain import Explainer

            # Reuse the explainer across requests handled by this server.
            state["explainer"] = (
                explainer_factory or (lambda: Explainer(deps.store))
            )()
        return state["explainer"]

    # Bind request handling to this server instance and its dependencies.
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        # Send explicit headers before writing the response body.
        def _send(
            self,
            status: int,
            body: bytes,
            kind: str = "application/json; charset=utf-8",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        # Use one JSON encoder for API responses.
        def _json(self, value, status: int = 200) -> None:
            self._send(
                status, json.dumps(value, ensure_ascii=False).encode("utf-8")
            )

        # Reject requests addressed to another host.
        def _host_ok(self) -> bool:
            return self.headers.get("Host") in allowed_hosts

        # Validate routes before reading project data or static assets.
        def do_GET(self):
            if not self._host_ok():
                return self._json({"error": "forbidden host"}, 403)
            url = urlparse(self.path)
            query = parse_qs(url.query)
            arg = lambda name: query.get(name, [""])[0]
            try:
                if not url.path.startswith("/api/"):
                    target = static_file(url.path)
                    if target is None:
                        return self._json({"error": "not found"}, 404)
                    return self._send(
                        200, target.read_bytes(), TYPES[target.suffix]
                    )
                if url.path == "/api/meta":
                    return self._json(meta(deps))
                if url.path == "/api/glossary":
                    return self._json(load_glossary())
                if url.path == "/api/records":
                    return self._json(records_list(deps))
                if url.path == "/api/gaps":
                    return self._json(gaps(deps))
                if url.path == "/api/eval":
                    return self._json(evaluation())
                if url.path == "/api/eval/questions":
                    return self._json(eval_questions())
                if url.path == "/api/record":
                    if arg("id") not in deps.records:
                        return self._json({"error": "unknown record"}, 404)
                    with work_lock:
                        return self._json(explainer().get(arg("id")))
                if url.path == "/api/source":
                    found = source(deps, arg("id"), arg("find")[:120])
                    return (
                        self._json(found)
                        if found
                        else self._json({"error": "not a known source"}, 404)
                    )
                if url.path == "/api/gap":
                    with work_lock:
                        return self._json(gap_module(deps, arg("module")))
                if url.path == "/api/search":
                    q, which = arg("q").strip(), arg("set") or "records"
                    if not q or len(q) > 300 or which not in SEARCH_SETS:
                        return self._json({"error": "bad search"}, 400)
                    with work_lock:
                        return self._json(search(deps, q, which))
                return self._json({"error": "not found"}, 404)
            except Exception as exc:
                return self._json(
                    {"error": _scrub(f"{type(exc).__name__}: {exc}")[:400]}, 500
                )

        # Validate request origin and input before generating an answer.
        def do_POST(self):
            # Read the body before any refusal: replying first can abort the connection on Windows.
            try:
                raw = self.rfile.read(
                    min(int(self.headers.get("Content-Length") or 0), 65536)
                )
            except ValueError:
                raw = b""
            if not self._host_ok():
                return self._json({"error": "forbidden host"}, 403)
            if urlparse(self.path).path != "/api/ask":
                return self._json({"error": "not found"}, 404)
            if not (self.headers.get("Content-Type") or "").startswith(
                "application/json"
            ):
                return self._json({"error": "JSON required"}, 415)
            try:
                body = json.loads(raw)
                question = str(body["question"]).strip()
                config = body.get("config", "B4")
            except (ValueError, KeyError, TypeError):
                return self._json({"error": "send a question"}, 400)
            if (
                not question
                or len(question) > MAX_QUESTION
                or config not in CONFIGS
            ):
                return self._json({"error": "bad question or config"}, 400)
            try:
                with work_lock:
                    return self._json(
                        ask(
                            question,
                            config,
                            deps,
                            plain=body.get("plain") is True,
                        )
                    )
            except Exception as exc:  # shown in the page; the key is scrubbed from provider messages
                return self._json(
                    {"error": _scrub(f"{type(exc).__name__}: {exc}")[:400]}, 500
                )

    # Return the bound handler class to the HTTP server.
    return Handler


def serve(
    port: int = 8610, open_browser: bool = False, deps: Deps | None = None
) -> None:
    print("loading the index...", flush=True)
    deps = deps or load_deps()
    # Loopback only, unless ADRQA_UI_HOST says otherwise (e.g. 0.0.0.0 inside a
    # container, with the port published on 127.0.0.1 to keep it on this machine).
    host = os.environ.get("ADRQA_UI_HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), make_handler(deps, port))
    url = f"http://localhost:{port}"
    print(f"ready: {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
