"""Send every task in tasks.json to Claude and save the outputs, one or more times.

Each run writes task_only_runs/responses_YYYYMMDD_HHMMSS.json (folder created if missing).
If a run fails, the error is reported and the next run carries on.

No sampling parameters (temperature etc.) are sent; the model's defaults are used.
The model is claude-haiku-5-5 unless the MODEL environment variable says otherwise.
Effort is set explicitly (EFFORT) so thinking depth is fixed and recorded. Responses are
streamed, which the SDK needs for large max_tokens values; the saved result is the same.

Usage (PowerShell):
    $env:ANTHROPIC_API_KEY = "sk-ant-..."
    python run_tasks.py          # run the tasks once
    python run_tasks.py 10       # run the tasks 10 times
"""

import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Anthropic API client
import anthropic

# Settings: model (overridable with the MODEL env variable), output length cap, effort level,
# and where the tasks are read from and the responses are saved to.
# Thinking tokens count toward MAX_TOKENS, so the cap is set well above the longest expected response.
# Keep these identical to the settings used for the rule-following runs.
MODEL = os.environ.get("MODEL", "claude-haiku-5-5")
MAX_TOKENS = 32000
EFFORT = "medium"
HERE = Path(__file__).parent
TASKS_PATH = HERE / "tasks.json"
OUT_DIR = HERE / "task_only_runs"

# Shown when the command-line argument is invalid
USAGE = "Usage: python run_tasks.py [number_of_runs]   (ie: python run_tasks.py 10; default 1)"


def run_once() -> None:
    # Send every task once and save the responses to a new timestamped file.

    # Create the API client and load the task list.
    # max_retries: the SDK retries rate-limit and server errors this many times before giving up
    client = anthropic.Anthropic(max_retries=5)  # reads ANTHROPIC_API_KEY from the environment
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))

    # Send each task as a single user message, with no system prompt or rules,
    # and keep the text of the reply along with its stop reason and token usage
    results = []
    for t in tasks:
        print(f"[{t['id']}] {t['task']}", flush=True)
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            output_config={"effort": EFFORT},
            messages=[{"role": "user", "content": t["task"]}],
        ) as stream:
            msg = stream.get_final_message()
        # Only the visible text is kept; thinking blocks are left out but their tokens show in usage
        text = "".join(b.text for b in msg.content if b.type == "text")
        if msg.stop_reason == "max_tokens":
            print(f"   warning: [{t['id']}] hit max_tokens ({MAX_TOKENS}) and was cut off", flush=True)
        results.append({
            "id": t["id"],
            "task": t["task"],
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            "effort": EFFORT,
            "stop_reason": msg.stop_reason,
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,     # includes thinking tokens
            "response": text,
        })

    # Save all of this run's responses to a new file named by the current date and time
    OUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"responses_{stamp}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(results)} responses to {out_path}", flush=True)


def main() -> None:
    # Read the optional number of runs (default 1); stop with the usage message if it isn't a positive whole number
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and (not sys.argv[1].isdigit() or int(sys.argv[1]) < 1)):
        sys.exit(USAGE)
    n_runs = int(sys.argv[1]) if len(sys.argv) == 2 else 1

    # Stop before any API call if no API key is set
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set in this terminal.")

    # Do the runs one after another, recording which ones fail
    failed = []
    for i in range(1, n_runs + 1):
        print(f"\n===== Run {i} of {n_runs} =====", flush=True)
        try:
            run_once()
        except Exception:
            # A failed run saves nothing; report it and move on to the next run
            traceback.print_exc()
            print(f"Run {i} failed", flush=True)
            failed.append(i)

    # Report how many runs succeeded and list any that failed
    print(f"\nDone: {n_runs - len(failed)} of {n_runs} runs succeeded.")
    if failed:
        print("Failed runs:", failed)


# Run main() only when this file is run as a script, not when it's imported
if __name__ == "__main__":
    main()
