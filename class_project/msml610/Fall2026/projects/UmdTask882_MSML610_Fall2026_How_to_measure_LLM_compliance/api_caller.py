"""Send every prompt in prompts/ to Claude as one Message Batches API batch and save the responses.

Reads every prompts/prompts_<layout>.jsonl written by the notebook, sends all prompts as one batch
(50% cheaper than standard calls), waits for it to finish, and saves each response to
runs/<layout>/results.jsonl. Failed, expired or canceled requests go to runs/<layout>/failures.jsonl.

Re-running is safe:
  - prompts that already have a result are skipped, so re-running sends only what's missing
  - if the terminal was closed while a batch was running, re-running collects that batch
    instead of sending a new one

Settings match run_tasks.py (model, max_tokens, effort), so both sets of responses are made the same way.

Usage (PowerShell):
    $env:ANTHROPIC_API_KEY = "sk-ant-..."
    python api_caller.py --dry-run     # show what would be sent, without sending
    python api_caller.py               # send, wait, and save
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Settings: keep MODEL, MAX_TOKENS and EFFORT the same as in run_tasks.py
MODEL = "claude-haiku-5-5"
MAX_TOKENS = 32000            # includes thinking tokens
EFFORT = "medium"
POLL_SECONDS = 60             # how often to check on the batch
HERE = Path(__file__).parent
PROMPTS_DIR = HERE / "prompts"
RUNS_DIR = HERE / "runs"
PENDING_FILE = RUNS_DIR / "pending_batch.json"   # records a sent batch until it's collected


# Reads a .jsonl file into a list (empty list if the file doesn't exist)
def load_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Adds rows to the end of a .jsonl file
def append_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# Prints a message w/ the current time
def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# Turns one prompt record into its API request: one user message, plus a system prompt if it has one
def build_request(record: dict) -> dict:
    assert len(record["messages"]) == 1 and record["messages"][0]["role"] == "user", record["id"]
    params = {"model": MODEL, "max_tokens": MAX_TOKENS,
              "output_config": {"effort": EFFORT}, "messages": record["messages"]}
    if record.get("system"):
        params["system"] = record["system"]
    return params


# Loads every prompt & returns {custom_id: (layout, request params, metadata)}
def load_prompts() -> dict:
    files = sorted(PROMPTS_DIR.glob("prompts_*.jsonl"))
    if not files:
        sys.exit(f"No prompts_*.jsonl files in {PROMPTS_DIR}; run the notebook's Building the Prompts section first.")
    prompts = {}
    for f in files:
        for rec in load_jsonl(f):
            if rec["id"] in prompts:
                sys.exit(f"Prompt id {rec['id']} appears more than once in {PROMPTS_DIR}")
            meta = {k: v for k, v in rec.items() if k not in ("messages", "system")}
            prompts[rec["id"]] = (rec["layout"], build_request(rec), meta)
    return prompts


# Saves one batch's results to runs/<layout>/results.jsonl & failures.jsonl
def collect(client, batch_id: str, prompts: dict) -> None:
    # Waits for the batch to finish, printing progress
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        c = batch.request_counts
        total = c.processing + c.succeeded + c.errored + c.canceled + c.expired
        log(f"batch {batch_id}: {total - c.processing}/{total} done "
            f"(ok={c.succeeded} errored={c.errored} expired={c.expired} canceled={c.canceled})")
        if batch.processing_status == "ended":
            break
        time.sleep(POLL_SECONDS)

    # Ids already saved, so a batch collected twice doesn't save duplicates
    saved = {r["custom_id"] for layout in {p[0] for p in prompts.values()}
             for r in load_jsonl(RUNS_DIR / layout / "results.jsonl")}

    # Sorts each response into its layout's results or failures
    results, failures = {}, {}
    for entry in client.messages.batches.results(batch_id):
        entry = entry.model_dump()
        cid = entry["custom_id"]
        if cid not in prompts or cid in saved:
            continue                      # not a current prompt, or already saved
        layout, params, meta = prompts[cid]
        res = entry["result"]
        row = {"custom_id": cid, "batch_id": batch_id, "request": params, "meta": meta, "status": res["type"]}
        if res["type"] == "succeeded":
            msg = res["message"]
            row.update({
                "output": "".join(b.get("text", "") for b in msg["content"] if b.get("type") == "text"),
                "stop_reason": msg.get("stop_reason"),
                "truncated": msg.get("stop_reason") == "max_tokens",
                "usage": {"input_tokens": msg["usage"].get("input_tokens"),
                          "output_tokens": msg["usage"].get("output_tokens")},   # output includes thinking
                "model": msg.get("model"),
            })
            results.setdefault(layout, []).append(row)
        else:
            row["error"] = res.get("error")
            failures.setdefault(layout, []).append(row)

    # Writes everything, then clears the pending batch record
    for layout in sorted(set(results) | set(failures)):
        append_jsonl(RUNS_DIR / layout / "results.jsonl", results.get(layout, []))
        append_jsonl(RUNS_DIR / layout / "failures.jsonl", failures.get(layout, []))
        n_trunc = sum(r["truncated"] for r in results.get(layout, []))
        log(f"{layout}: saved {len(results.get(layout, []))} results "
            f"({n_trunc} truncated), {len(failures.get(layout, []))} failures")
    PENDING_FILE.unlink(missing_ok=True)


def main() -> None:
    dry_run = "--dry-run" in sys.argv[1:]
    prompts = load_prompts()

    # Finds prompts that already have a result, & stops if any result came from a different request
    # (e.g. a rule was edited & the prompts rebuilt), so old & new results never get mixed
    done, stale = set(), []
    for layout in {p[0] for p in prompts.values()}:
        for r in load_jsonl(RUNS_DIR / layout / "results.jsonl"):
            if r["custom_id"] in prompts:
                if r["request"] != prompts[r["custom_id"]][1]:
                    stale.append(r["custom_id"])
                done.add(r["custom_id"])
    if stale:
        sys.exit(f"{len(stale)} saved results in {RUNS_DIR} came from different prompts or settings "
                 f"(e.g. {stale[0]}). Move or rename the {RUNS_DIR.name} folder, then run again.")
    todo = [cid for cid in prompts if cid not in done]
    log(f"{len(prompts)} prompts: {len(done)} already have results, {len(todo)} to send")

    # Shows the first request & stops, when doing a dry run
    if dry_run:
        if todo:
            print(json.dumps({"custom_id": todo[0], "params": prompts[todo[0]][1]}, indent=2, ensure_ascii=False))
        print("Dry run: nothing was sent.")
        return

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set in this terminal.")
    import anthropic
    # max_retries: the SDK retries rate-limit and server errors this many times before giving up
    client = anthropic.Anthropic(max_retries=5)

    # Collects a batch that was sent earlier but never collected (e.g. the terminal was closed)
    if PENDING_FILE.exists():
        batch_id = json.loads(PENDING_FILE.read_text())["batch_id"]
        log(f"found an uncollected batch {batch_id}; collecting it instead of sending a new one")
        collect(client, batch_id, prompts)
        log("run again to send any prompts that are still missing")
        return

    if not todo:
        log("nothing to send")
        return

    # Sends everything missing as one batch, records it, then waits & saves
    batch = client.messages.batches.create(
        requests=[{"custom_id": cid, "params": prompts[cid][1]} for cid in todo])
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    PENDING_FILE.write_text(json.dumps({"batch_id": batch.id, "sent_at": datetime.now().isoformat(),
                                        "n_requests": len(todo), "model": MODEL,
                                        "max_tokens": MAX_TOKENS, "effort": EFFORT}))
    log(f"sent batch {batch.id} with {len(todo)} requests")
    collect(client, batch.id, prompts)


# Run main() only when this file is run as a script, not when it's imported
if __name__ == "__main__":
    main()
