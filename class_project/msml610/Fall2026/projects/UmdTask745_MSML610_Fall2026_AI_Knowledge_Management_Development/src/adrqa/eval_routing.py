"""
Evaluate routing on its own: which tool each question goes to, without running any answer.

Three routers are compared on specs/gold/routing.json:
  rules        the rule-based router with no model (what a keyless user gets)
  rules+llm    the previous router: rules first, the model only as a last-resort adr/code fallback
  model        the model router: the model picks graph, adr or code (and the graph lookup), and code checks it
A graph answer counts as right only if route, lookup and the entity it needs are all right.
"""

import collections
import json

from .config import DATA_DIR, EVAL_DIR, GOLD_DIR, get_settings
from .graph import load_graph
from .llm import ChatClient
from .model_router import plan_route
from .router import route_with_reason


def _correct(item: dict, route: str, reason: dict) -> dict:
    ok_route = route == item["route"]
    ok_lookup = ok_entity = None
    if item["route"] == "graph" and ok_route:
        ok_lookup = reason.get("lookup") == item["lookup"]
        ents = reason.get("entities") or {}
        want = {k: item[k] for k in ("path", "record") if k in item}
        ok_entity = (
            all(ents.get(k) == v for k, v in want.items()) if want else True
        )
    return {
        "route_ok": ok_route,
        "lookup_ok": ok_lookup,
        "entity_ok": ok_entity,
        "all": ok_route and ok_lookup is not False and ok_entity is not False,
    }


def run_routing_eval(log=print, name: str = "routing") -> dict:
    items = json.loads((GOLD_DIR / f"{name}.json").read_text(encoding="utf-8"))[
        "items"
    ]
    graph = load_graph(DATA_DIR / "graph.json")
    records = {
        r["id"]: r
        for r in json.loads(
            (DATA_DIR / "records.json").read_text(encoding="utf-8")
        )
    }
    settings = get_settings()
    chat = ChatClient(settings)
    systems = {
        "rules": lambda q: route_with_reason(q, graph, None),
        "rules+llm": lambda q: route_with_reason(q, graph, chat),
        "model": lambda q: plan_route(q, graph, records, chat, "model"),
    }
    rows = []
    for item in items:
        row = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "expected": item["route"],
            "expected_lookup": item.get("lookup"),
            "systems": {},
        }
        for name, fn in systems.items():
            route, reason = fn(item["question"])
            row["systems"][name] = {
                "route": route,
                "lookup": reason.get("lookup"),
                "how": reason["how"],
                "entities": reason.get("entities"),
                **_correct(item, route, reason),
                **(
                    {"rejected": reason["model_rejected"]}
                    if "model_rejected" in reason
                    else {}
                ),
            }
        rows.append(row)
    # Aggregate routing accuracy for each evaluation variant.
    summary = {}
    for name in systems:
        sel = [r["systems"][name] for r in rows]
        graph_items = [r for r in rows if r["expected"] == "graph"]
        summary[name] = {
            "route_accuracy": sum(s["route_ok"] for s in sel) / len(sel),
            "fully_correct": sum(s["all"] for s in sel) / len(sel),
            "graph_recall": sum(
                r["systems"][name]["route_ok"] for r in graph_items
            )
            / len(graph_items),
            "graph_fully_correct": sum(
                r["systems"][name]["all"] for r in graph_items
            )
            / len(graph_items),
        }
    by_type = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for name in systems:
            by_type[r["type"]][name].append(r["systems"][name]["all"])
    out = {
        "model": settings.chat_model,
        "n": len(rows),
        "summary": summary,
        "rows": rows,
    }
    EVAL_DIR.mkdir(exist_ok=True)
    (EVAL_DIR / f"{name}_results.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    # Include model settings so the report can be interpreted later.
    log(
        f"routing evaluation: {len(rows)} questions, model {settings.chat_model}\n"
    )
    log(
        f"{'router':10} {'route ok':>9} {'fully ok':>9} {'graph recall':>13} {'graph fully ok':>15}"
    )
    for name, s in summary.items():
        log(
            f"{name:10} {s['route_accuracy']:>9.2f} {s['fully_correct']:>9.2f} {s['graph_recall']:>13.2f} {s['graph_fully_correct']:>15.2f}"
        )
    log("\nfully correct by question type (n)")
    for t, bucket in by_type.items():
        log(
            f"  {t:18} (n={len(bucket['rules'])}) "
            + "  ".join(f"{n} {sum(v)}/{len(v)}" for n, v in bucket.items())
        )
    log("\nmodel router misses:")
    for r in rows:
        s = r["systems"]["model"]
        if not s["all"]:
            log(
                f"  {r['id']} expected {r['expected']}/{r['expected_lookup']} got {s['route']}/{s['lookup']} ({s['how']}"
                f"{', rejected: ' + s['rejected'] if 'rejected' in s else ''}) {r['question'][:80]}"
            )
    return out


def run_intent_eval(log=print) -> dict:
    """
    Design-intent detection on its own: the old keyword check against the model router's flag.

    The model's flag is only used when it routes the question to adr, as in the real pipeline.
    """
    from .retrieve import is_design_intent

    # Load the intent labels independently of the routing questions.
    items = json.loads((GOLD_DIR / "intent.json").read_text(encoding="utf-8"))[
        "items"
    ]
    graph = load_graph(DATA_DIR / "graph.json")
    records = {
        r["id"]: r
        for r in json.loads(
            (DATA_DIR / "records.json").read_text(encoding="utf-8")
        )
    }
    chat = ChatClient(get_settings())
    rows = []
    for it in items:
        route, reason = plan_route(it["question"], graph, records, chat, "model")
        keyword = is_design_intent(it["question"])
        flag = reason.get("design_intent")
        model = (
            keyword if flag is None else flag
        )  # no usable flag: the pipeline falls back to the keyword check
        rows.append(
            {
                **it,
                "route": route,
                "keyword": keyword,
                "model": model,
                "model_flag": flag,
            }
        )
    stats = {}
    for name in ("keyword", "model"):
        tp = sum(r[name] and r["intent"] for r in rows)
        fp = sum(r[name] and not r["intent"] for r in rows)
        fn = sum(not r[name] and r["intent"] for r in rows)
        stats[name] = {
            "accuracy": sum(r[name] == r["intent"] for r in rows) / len(rows),
            "intent_recall": tp / max(1, tp + fn),
            "false_triggers": fp,
        }
    out = {"n": len(rows), "stats": stats, "rows": rows}
    (EVAL_DIR / "intent_results.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    log(
        f"design-intent evaluation: {len(rows)} questions ({sum(r['intent'] for r in rows)} with intent)\n"
    )
    for name, s in stats.items():
        log(
            f"{name:8} accuracy {s['accuracy']:.2f}  intent recall {s['intent_recall']:.2f}  false triggers {s['false_triggers']}"
        )
    log("\nmisses:")
    for r in rows:
        for name in ("keyword", "model"):
            if r[name] != r["intent"]:
                log(
                    f"  {r['id']} {name} said {r[name]}, label {r['intent']} (routed {r['route']}) {r['question'][:70]}"
                )
    return out
