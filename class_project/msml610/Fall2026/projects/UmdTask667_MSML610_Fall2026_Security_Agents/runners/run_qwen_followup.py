#!/usr/bin/env python

"""
Follow-up chain on the 4B headline config (+CoT+few-shot, `m4b_cotfs`):

1. Re-run it under sampling: temperature 0.3 (x2) and 0.7 (x1).
2. Decide, by a rule fixed here BEFORE the results are known, whether the
   headline result "holds". If it does, run A2 (localize node: a known-vulnerable
   snippet -> only the exact line and CWE) stacked on the config; otherwise skip
   A2 and say so.
3. Update the combined summary and add the over-flag analysis.

Completion of each run is decided by process exit and `meta.json` (see
`run_qwen_matrix.py`); failures are logged and the chain continues.

> runners/run_qwen_followup.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import run_qwen_matrix as mx  # noqa: E402

M4 = mx.M4
COTFS = ["--cot", "--fewshot", "--max_tokens", "2048"]
# Rule: the headline "holds" if the mean over the finished sampled runs keeps
# recall >= 0.60 AND CVE recall >= 0.30. For reference, the other 4B configs
# reach at most recall 0.41 and CVE recall 0.08.
HOLD_RECALL = 0.60
HOLD_CVE = 0.30

SAMPLED = [
    ("m4b_cotfs_t03a", M4, "+CoT+few-shot, temp 0.3 (a)", COTFS + ["--temperature", "0.3"], 90),
    ("m4b_cotfs_t03b", M4, "+CoT+few-shot, temp 0.3 (b)", COTFS + ["--temperature", "0.3"], 90),
    ("m4b_cotfs_t07", M4, "+CoT+few-shot, temp 0.7", COTFS + ["--temperature", "0.7"], 90),
]
A2 = (
    "m4b_cotfs_a2",
    M4,
    "+CoT+few-shot +A2 localize",
    COTFS + ["--localize"],
    120,
)


def _decide(table) -> str:
    ids = [c[0] for c in SAMPLED if c[0] in table.index]
    if not ids:
        return "no sampled run finished: cannot decide"
    sub = table.loc[ids]
    r, c = sub["recall"].mean(), sub["cve_recall"].mean()
    holds = r >= HOLD_RECALL and c >= HOLD_CVE
    return (
        ("HOLDS" if holds else "DOES NOT HOLD")
        + f": mean recall {r:.3f} (need >= {HOLD_RECALL}), "
        + f"mean CVE recall {c:.3f} (need >= {HOLD_CVE}) over {len(ids)} sampled runs"
    )


def _append_section(text: str) -> None:
    with open(mx.SUMMARY, "a") as f:
        f.write("\n" + text + "\n")


def _main() -> None:
    import qwen_ablation as qabl

    statuses = {}
    for cfg in SAMPLED:
        mx.CONFIGS.append(cfg)
    # Show the temp-0 headline next to its sampled re-runs.
    for cfg in SAMPLED:
        st = mx._run_one(*cfg)
        statuses[cfg[0]] = st
        mx._log_status(dict(st, ts=time.strftime("%Y-%m-%dT%H:%M:%S")))
        print(st, flush=True)
        try:
            mx._write_summary(statuses)
        except Exception as e:
            print("summary error:", e, flush=True)
    decision = "no decision"
    try:
        done = [c[0] for c in SAMPLED if os.path.exists(f"{mx.RESULTS}/{c[0]}.meta.json")]
        table = qabl.get_table("results/normalized", "benchmark", ["m4b_cotfs"] + done)
        decision = _decide(table)
    except Exception as e:
        decision = f"decision error: {e}"
    print("STEP2 DECISION:", decision, flush=True)
    holds = decision.startswith("HOLDS")
    if holds:
        mx.CONFIGS.append(A2)
        st = mx._run_one(*A2)
        statuses[A2[0]] = st
        mx._log_status(dict(st, ts=time.strftime("%Y-%m-%dT%H:%M:%S")))
        print(st, flush=True)
    else:
        print("STEP3: A2 SKIPPED (headline did not hold)", flush=True)
    try:
        mx._write_summary(statuses)
        _append_section(
            "## Step 2 decision (rule fixed before the runs)\n\n"
            f"{decision}.\n\n"
            + ("A2 was run." if holds else "A2 was SKIPPED: the headline did not hold up under sampling.")
        )
    except Exception as e:
        print("summary error:", e, flush=True)
    print("FOLLOWUP DONE", flush=True)


if __name__ == "__main__":
    _main()
