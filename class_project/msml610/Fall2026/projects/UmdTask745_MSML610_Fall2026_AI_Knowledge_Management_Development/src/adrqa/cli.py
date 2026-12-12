"""
Command line: doctor, build, retrieve, ask, eval.

The API key is never printed.
"""

import argparse
import json
import sys

from .config import CLONE_DIR, CONFIGS, DATA_DIR, SHA, get_settings


def cmd_doctor(_) -> int:
    settings = get_settings()
    ok = True

    # Accumulate diagnostic failures without printing credentials.
    def report(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        print(
            f"[{'ok' if passed else 'MISSING'}] {name}"
            + (f": {detail}" if detail else "")
        )

    # Check local prerequisites before contacting the model service.
    report("clone at pinned commit", (CLONE_DIR / ".git").is_dir(), SHA[:9])
    report(
        "offline data",
        (DATA_DIR / "staleness.json").exists(),
        "run `build` if missing",
    )
    report(
        "OPENAI_API_KEY",
        bool(settings.openai_api_key),
        "set" if settings.openai_api_key else "add to pr3-online/.env",
    )
    report(
        "OPENAI_CHAT_MODEL",
        bool(settings.chat_model),
        settings.chat_model or "choose one below",
    )
    if settings.openai_api_key:
        from openai import OpenAI

        # Report access failures without exposing the API key.
        try:
            client = OpenAI(api_key=settings.openai_api_key)
            models = sorted(m.id for m in client.models.list())
            chat = [
                m
                for m in models
                if m.startswith(("gpt-", "o1", "o3", "o4", "chatgpt"))
            ]
            print("chat models this key can use:\n  " + "\n  ".join(chat))
            report(
                "embedding model",
                settings.embedding_model in models,
                settings.embedding_model,
            )
        except Exception as exc:
            report("OpenAI access", False, type(exc).__name__)
    return 0 if ok else 1


def cmd_build(_) -> int:
    from .index import HybridIndex, build_chunks
    from .llm import Embedder
    from .offline import build_offline

    # Load the chat client only when the build command runs.
    from .llm import ChatClient

    # Keep relation extraction optional for builds without a key.
    settings = get_settings()
    chat = (
        ChatClient(settings)
        if settings.openai_api_key and settings.chat_model
        else None
    )
    result = build_offline(chat=chat)
    from .gitstore import GitStore

    # Index the same pinned repository used by the offline build.
    print("chunking")
    chunks = build_chunks(GitStore(), result["records"])
    print({name: len(items) for name, items in chunks.items()})
    settings = get_settings()
    if settings.openai_api_key:
        HybridIndex(chunks, Embedder(settings)).build_vectors()
    else:
        print(
            "OPENAI_API_KEY not set: skipped embeddings. BM25 works; hybrid retrieval and answers need the key."
        )
    from .explain import build_explanations

    # Generate explanations after the index is available.
    build_explanations()
    print(
        f"staleness: {sum(s['stale'] is not None for s in result['scores'])} scored, "
        f"{sum(s['stale'] is None for s in result['scores'])} null"
    )
    return 0


def cmd_retrieve(args) -> int:
    from .answer import load_deps
    from .retrieve import retrieve
    from .router import route

    # Load retrieval dependencies only for this command.
    deps = load_deps()
    flags = CONFIGS[args.config]
    chosen = (
        route(args.question, deps.graph, None) if flags.use_links else "none"
    )
    mode = "hybrid" if deps.index.has_vectors else "BM25 only (no key)"
    print(f"route={chosen} retrieval={mode}")
    for chunk, score in retrieve(deps.index, args.question, chosen, flags):
        print(f"{score:.4f}  {chunk['chunk_id']}")
    return 0


def cmd_ask(args) -> int:
    from .answer import ask, load_deps, render

    # Use the configured pipeline and render the requested output.
    result = ask(args.question, args.config, load_deps(), plain=args.plain)
    print(
        json.dumps(result, indent=1, ensure_ascii=False)
        if args.json
        else render(result)
    )
    if result.get("plain"):
        print("\nIn plain words:\n" + result["plain"]["text"])
    return 0


def cmd_eval(args) -> int:
    from .evaluate import run_eval

    # Compare only the requested configurations.
    run_eval(args.configs.split(","))
    return 0


def cmd_eval_routing(args) -> int:
    from .eval_routing import run_routing_eval

    # Evaluate the selected routing question set.
    run_routing_eval(name=args.set)
    return 0


def cmd_eval_intent(_) -> int:
    from .eval_routing import run_intent_eval

    # Evaluate intent detection separately from answer generation.
    run_intent_eval()
    return 0


def cmd_explain(_) -> int:
    from .explain import build_explanations

    # Refresh explanations without rebuilding the repository.
    build_explanations()
    return 0


def cmd_ui(args) -> int:
    from .ui import serve

    # Keep the interface local and honor the browser option.
    serve(port=args.port, open_browser=not args.no_browser)
    return 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="adrqa")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    for name, fn in (("retrieve", cmd_retrieve), ("ask", cmd_ask)):
        p = sub.add_parser(name)
        p.add_argument("question")
        p.add_argument("--config", choices=list(CONFIGS), default="B4")
        p.add_argument("--json", action="store_true")
        p.add_argument(
            "--plain",
            action="store_true",
            help="also write a plain-words summary (one extra LLM call)",
        )
        p.set_defaults(fn=fn)
    p = sub.add_parser("eval")
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("eval-routing")
    p.add_argument("--set", default="routing", help="routing or routing_general")
    p.set_defaults(fn=cmd_eval_routing)
    sub.add_parser("eval-intent").set_defaults(fn=cmd_eval_intent)
    sub.add_parser("explain").set_defaults(fn=cmd_explain)
    p = sub.add_parser("ui")
    p.add_argument("--port", type=int, default=8610)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_ui)
    args = parser.parse_args()
    sys.exit(args.fn(args))
