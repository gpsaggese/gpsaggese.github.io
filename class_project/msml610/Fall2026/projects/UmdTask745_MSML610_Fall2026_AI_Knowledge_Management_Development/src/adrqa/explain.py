"""
Per-record explanations for the UI: what each offline step did to one decision record.

Everything here is derived from the pinned clone and the files `build` wrote, and is cached under data/explain/
so the UI never waits on git. `python -m adrqa explain` regenerates it.
"""

import json
import re
from collections import Counter, defaultdict

from .config import DATA_DIR, GOLD_DIR, RECORDS, SHA, get_settings
from .gitstore import GitStore, is_test
from .graph import load_graph, references, superseded_by, supersedes
from .index import CHUNK_FILE, n_tokens, search_text
from .linker import NAMED_FILE, NON_CODE, SHARED_CONFIG, Linker
from .parser import section_spans

EXPLAIN_DIR = DATA_DIR / "explain"
_TICK = re.compile(r"`([^`\n]+)`")
_BARE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][A-Za-z0-9]*)+\b")
_REF = re.compile(r"\.\./([\w.-]+)/README\.md")
# A sentence that says something stays as it is. The linker can't read this and links the code anyway.
_STAYS = re.compile(r"\b(unchanged|not affected|won'?t change|remains?)\b", re.I)


def module_of(path: str) -> str:
    return (
        path.split("/src/")[0]
        if "/src/" in path
        else path.rsplit("/", 1)[0]
        if "/" in path
        else "(root)"
    )


class Explainer:
    def __init__(self, store: GitStore | None = None):
        self.store = store or GitStore()
        self.linker = Linker(self.store)
        read = lambda name: json.loads(
            (DATA_DIR / name).read_text(encoding="utf-8")
        )
        self.records = {r["id"]: r for r in read("records.json")}
        self.links = read("links.json")
        self.scores = {s["record_id"]: s for s in read("staleness.json")}
        self.commit_signal = {
            c["record_id"]: c for c in read("adr_commit_signal.json")
        }
        self.graph = load_graph(DATA_DIR / "graph.json")
        self.chunks = json.loads(CHUNK_FILE.read_text(encoding="utf-8"))
        gold = GOLD_DIR / "linking.json"
        self.gold = (
            json.loads(gold.read_text(encoding="utf-8"))["records"]
            if gold.exists()
            else {}
        )
        self.threshold = get_settings().stale_warn_threshold

    # ---- step 1: parse -------------------------------------------------------------------------------------
    def _parse(self, record: dict, text: str) -> dict:
        title = lambda rid: self.records[rid]["title"]
        return {
            "lines": text.splitlines(),
            "sections": section_spans(text),
            "fields": {
                name: len(value or "")
                for name, value in record["fields"].items()
            },
            "title": record["title"],
            "date": record["date"],
            "status": record["status"],
            "missing_fields": record["missing_fields"],
            "references": [
                {"id": r, "title": title(r)} for r in record["references"]
            ],
            "supersedes": [
                {
                    "id": s["target"],
                    "title": title(s["target"]),
                    "scope": s["scope"],
                    "statement": s["statement"],
                }
                for s in record["supersedes"]
            ],
        }

    # ---- step 2: link --------------------------------------------------------------------------------------
    def _classify(self, token: str) -> tuple[str | None, bool]:
        lk = self.linker
        if re.fullmatch(r"[A-Z][A-Za-z0-9]+", token):
            return "class", token in lk.classes
        if re.fullmatch(r"[a-z][a-z0-9]*(-[a-z0-9]+)+", token):
            return "module", token in lk.dirs_by_name
        if "/" in token:
            t = token.strip("./")
            return "path", (
                t in lk.tree_set or t in lk.all_dirs
            ) and not t.startswith("docs/")
        if NAMED_FILE.search(token):
            return "file", len(lk.basenames.get(token, [])) == 1
        return None, False

    def _marks(self, text: str, dead: set[str]) -> list[dict]:
        marks = []

        # Keep source locations with each resolved mention for the UI.
        def add(n, start, end, shown, token, kind, resolved, line):
            status = (
                "linked" if resolved else "dead" if token in dead else "external"
            )
            marks.append(
                {
                    "line": n,
                    "start": start,
                    "end": end,
                    "text": shown,
                    "token": token,
                    "kind": kind,
                    "status": status,
                    "stays": bool(_STAYS.search(line)),
                }
            )

        # Resolve mentions against the exact lines shown to the reader.
        for n, line in enumerate(text.splitlines()):
            ticks = []
            for m in _TICK.finditer(line):
                ticks.append((m.start(), m.end()))
                kind, resolved = self._classify(m.group(1))
                if kind:
                    token = (
                        m.group(1).strip("./") if kind == "path" else m.group(1)
                    )
                    add(
                        n,
                        m.start(1),
                        m.end(1),
                        m.group(1),
                        token,
                        kind,
                        resolved,
                        line,
                    )
            for m in _BARE.finditer(line):
                if any(a <= m.start() < b for a, b in ticks):
                    continue
                if m.group(0) in self.linker.classes or m.group(0) in dead:
                    add(
                        n,
                        m.start(),
                        m.end(),
                        m.group(0),
                        m.group(0),
                        "class",
                        m.group(0) in self.linker.classes,
                        line,
                    )
            for m in _REF.finditer(line):
                known = m.group(1) in self.records
                marks.append(
                    {
                        "line": n,
                        "start": m.start(),
                        "end": m.end(),
                        "text": m.group(0),
                        "token": m.group(1),
                        "kind": "reference",
                        "status": "linked" if known else "external",
                        "stays": False,
                    }
                )
        return sorted(marks, key=lambda x: (x["line"], x["start"]))

    def _expand_gold(self, entry: str) -> set[str]:
        if entry in self.linker.tree_set:
            return {entry}
        return {
            f
            for f in self.store.tree
            if f.startswith(entry + "/")
            and not is_test(f)
            and re.search(r"\.(java|kts|sql)$", f)
        }

    def _last_seen(self, token: str) -> dict | None:
        glob = (
            f"**/{token}.java"
            if re.fullmatch(r"[A-Z][A-Za-z0-9]+", token)
            else f"**/{token}/**"
        )
        found = self.store.last_touch(glob)
        return (
            {"commit": found.split()[0], "date": found.split()[1]}
            if found
            else None
        )

    def _link(self, rid: str, text: str, dead: list[str]) -> dict:
        marks = self._marks(text, set(dead))
        links = [
            linked_entry
            for linked_entry in self.links
            if linked_entry["record_id"] == rid
        ]
        by_token = defaultdict(set)
        for linked_entry in links:
            if linked_entry["signal"].startswith("explicit"):
                by_token[linked_entry["evidence"]].add(linked_entry["file_id"])
        seen: dict[tuple[str, str], dict] = {}
        for m in marks:
            if m["kind"] == "reference":
                continue
            entry = seen.setdefault(
                (m["token"], m["kind"]),
                {
                    "token": m["token"],
                    "kind": m["kind"],
                    "status": m["status"],
                    "count": 0,
                    "stays": False,
                },
            )
            entry["count"] += 1
            entry["stays"] = entry["stays"] or m["stays"]
        tokens = []
        for entry in seen.values():
            files = sorted(by_token.get(entry["token"], ()))
            tokens.append(
                {
                    **entry,
                    "files": files,
                    "n_files": len(files),
                    **(
                        {"last_seen": self._last_seen(entry["token"])}
                        if entry["status"] == "dead"
                        else {}
                    ),
                }
            )
        tokens.sort(
            key=lambda t: (t["status"] != "linked", -t["n_files"], t["token"])
        )
        # Deduplicate governed files before summarizing link coverage.
        files = sorted({linked_entry["file_id"] for linked_entry in links})
        gold_entries = self.gold.get(rid)
        gold = (
            set().union(*map(self._expand_gold, gold_entries))
            if gold_entries
            else set()
        )
        rows = []
        for f in files:
            mine = [
                linked_entry
                for linked_entry in links
                if linked_entry["file_id"] == f
            ]
            rows.append(
                {
                    "file": f,
                    "module": module_of(f),
                    "signals": sorted(
                        {linked_entry["signal"] for linked_entry in mine}
                    ),
                    "evidence": sorted(
                        {linked_entry["evidence"] for linked_entry in mine}
                    ),
                    "shared_config": any(
                        linked_entry["shared_config"] for linked_entry in mine
                    ),
                    "in_gold": (f in gold) if gold_entries is not None else None,
                    "also_governed_by": sorted(
                        u
                        for u, _, d in self.graph.in_edges(f, data=True)
                        if d["kind"] == "governs" and u != rid
                    ),
                }
            )
        gold_report = None
        if gold_entries is not None:
            pred = set(files)
            gold_report = {
                "n_gold": len(gold),
                "n_linked": len(pred),
                "precision": len(pred & gold) / len(pred) if pred else None,
                "recall": len(pred & gold) / len(gold) if gold else None,
                "false_positives": sorted(pred - gold),
                "misses": sorted(gold - pred),
            }
        # Include the commit signal even when it contributes no code links.
        sig = self.commit_signal[rid]
        added = self.store.files_in_commit(sig["commit"])
        first_date = self.store.history(self.records[rid]["path"])[0][1]
        return {
            "marks": marks,
            "tokens": tokens,
            "files": rows,
            "gold": gold_report,
            "signals": dict(
                Counter(
                    s for linked_entry in links for s in [linked_entry["signal"]]
                )
            ),
            "adr_commit": {
                "commit": sig["commit"][:9],
                "date": first_date,
                "files": [
                    {
                        "file": f,
                        "is_code": not NON_CODE.search(f),
                        "exists_now": f in self.linker.tree_set,
                    }
                    for f in added
                ],
                "code_files": sig["code_files"],
                "code_files_still_present": sig["code_files_still_present"],
            },
        }

    # ---- step 3: graph -------------------------------------------------------------------------------------
    def _graph(self, rid: str, link: dict) -> dict:
        related: dict[str, dict] = {}

        # Build one consistent description for each related record.
        def add(other: str, relation: str, statement: str | None = None) -> None:
            entry = related.setdefault(
                other,
                {
                    "id": other,
                    "title": self.records[other]["title"],
                    "date": self.records[other]["date"],
                    "relations": [],
                    "statement": None,
                },
            )
            if relation not in entry["relations"]:
                entry["relations"].append(relation)
            entry["statement"] = entry["statement"] or statement

        # Present references and replacement relations with their evidence.
        for t in references(self.graph, rid):
            add(t, "references")
        for t, e in supersedes(self.graph, rid):
            add(t, "partly replaces", e.get("statement"))
        for t, e in superseded_by(self.graph, rid):
            add(t, "partly replaced by", e.get("statement"))
        for u, _, d in self.graph.in_edges(rid, data=True):
            if d["kind"] == "references":
                add(u, "referenced by")
        shared = Counter(r for f in link["files"] for r in f["also_governed_by"])
        for other, n in shared.items():
            add(other, f"shares {n} file{'s' if n > 1 else ''}")
        modules: dict[str, list[str]] = defaultdict(list)
        for f in link["files"]:
            modules[f["module"]].append(f["file"])
        return {
            "related": sorted(related.values(), key=lambda r: r["date"]),
            "modules": [
                {"name": m, "files": sorted(fs)}
                for m, fs in sorted(modules.items(), key=lambda kv: -len(kv[1]))
            ],
        }

    # ---- step 4: staleness ---------------------------------------------------------------------------------
    def _staleness(self, rid: str, link: dict) -> dict:
        record, score = self.records[rid], self.scores[rid]
        history = self.store.history(record["path"])
        first = history[0][0]
        files = [f["file"] for f in link["files"]]
        counted = [f for f in files if not SHARED_CONFIG.match(f)]
        excluded = [f for f in files if SHARED_CONFIG.match(f)]

        # Cache file history within the explanation request.
        def commits_for(path: str) -> list[tuple[str, str, str]]:
            out = self.store.git(
                "log",
                "--follow",
                "--format=%H%x09%cs%x09%s",
                f"{first}..{self.store.sha}",
                "--",
                path,
            )
            return [
                tuple(line.split("\t", 2)) for line in out.splitlines() if line
            ]

        # Merge repeated commits so shared files do not inflate the summary.
        merged: dict[str, dict] = {}
        for f in counted:
            for sha, date, subject in commits_for(f):
                entry = merged.setdefault(
                    sha,
                    {
                        "sha": sha[:9],
                        "date": date,
                        "subject": subject,
                        "files": [],
                    },
                )
                entry["files"].append(f)
        commits = sorted(merged.values(), key=lambda c: (c["date"], c["sha"]))
        per_file = Counter(f for c in commits for f in c["files"])
        ranking = sorted(
            (
                (r, s["stale"])
                for r, s in self.scores.items()
                if s["stale"] is not None
            ),
            key=lambda x: -x[1],
        )
        edit_dates = [d for _, d in history[1:]]
        return {
            "written": history[0][1],
            "pinned": self.store.git(
                "log", "-1", "--format=%cs", self.store.sha
            ).strip(),
            "edits": [{"commit": s[:9], "date": d} for s, d in history[1:]],
            "edit_dates": edit_dates,
            "commits": commits,
            "n_commits": len(commits),
            "matches_score": len(commits) == (score["churn_code"] or 0),
            "top_files": [
                {"file": f, "commits": n} for f, n in per_file.most_common(8)
            ],
            "excluded_shared": [
                {"file": f, "commits": len(commits_for(f))} for f in excluded
            ],
            "stale": score["stale"],
            "churn_code": score["churn_code"],
            "edits_after_first": score["edits_after_first"],
            "reason": score["reason"],
            "threshold": self.threshold,
            "n_files": len(counted),
            "rank": [
                {"id": r, "title": self.records[r]["title"], "stale": s}
                for r, s in ranking
            ],
            "dead": [
                {"token": t["token"], "last_seen": t.get("last_seen")}
                for t in link["tokens"]
                if t["status"] == "dead"
            ],
        }

    # ---- step 5: index -------------------------------------------------------------------------------------
    def _index(self, rid: str) -> dict:
        items = []
        for name in ("record_fields", "record_whole"):
            for c in self.chunks[name]:
                if c["source_id"] == rid:
                    items.append(
                        {
                            "chunk_id": c["chunk_id"],
                            "set": name,
                            "field": c["field"],
                            "tokens": n_tokens(c["text"]),
                            "text": c["text"],
                            "embedded": search_text(c),
                            "start_line": c["start_line"],
                            "end_line": c["end_line"],
                        }
                    )
        return {
            "chunks": items,
            "corpus": {name: len(v) for name, v in self.chunks.items()},
        }

    # ---- assembly ------------------------------------------------------------------------------------------
    def build(self, rid: str) -> dict:
        record = self.records[rid]
        text = self.store.read(record["path"])
        dead = self.scores[rid]["dead_identifiers"]
        link = self._link(rid, text, dead)
        return {
            "id": rid,
            "sha": SHA,
            "parse": self._parse(record, text),
            "link": link,
            "graph": self._graph(rid, link),
            "staleness": self._staleness(rid, link),
            "index": self._index(rid),
        }

    def get(self, rid: str) -> dict:
        cache = EXPLAIN_DIR / f"{rid}.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        result = self.build(rid)
        EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8"
        )
        return result


def build_explanations(log=print) -> None:
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    explainer = Explainer()
    for rid in RECORDS:
        log(f"explaining {rid}")
        (EXPLAIN_DIR / f"{rid}.json").write_text(
            json.dumps(explainer.build(rid), ensure_ascii=False),
            encoding="utf-8",
        )
