#!/usr/bin/env python3
"""Report the M3 effort screen with the analysis frozen in its manifest.

Reads  : experiments/m3_effort_screen_v1/experiment_manifest.json,
         results_live.json, ledger.sqlite (read-only); the default-effort
         Haiku 5.5 reference from experiments/m3_confirm_v1/report.json
Writes : experiments/m3_effort_screen_v1/report.json, REPORT.md

Descriptive only: wins per arm, G with a Newcombe 95% interval, the frozen go
rule (at least 4 of 8 decisions informative), feasibility and cost.
No model calls; the network stays blocked.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sqlite3
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from m3_offline_common import ROOT  # noqa: E402  (blocks the network)

from report_m3_confirm import estimate  # noqa: E402

STAGE = ROOT / "experiments" / "m3_effort_screen_v1"
REFERENCE = ROOT / "experiments" / "m3_confirm_v1" / "report.json"
H55 = "anthropic/claude-haiku-5-5"
RESPONSE_MODEL = "claude-haiku-5-5"
NANO = 1_000_000_000


def ledger_rows() -> list[dict]:
    uri = f"file:{STAGE / 'ledger.sqlite'}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("select * from requests")]


def reference_rows() -> dict:
    """Default-effort Haiku 5.5 estimates per decision from the confirmation report."""
    return json.loads(REFERENCE.read_text())["estimates"]["Haiku 5.5"]


def main() -> int:
    manifest = json.loads((STAGE / "experiment_manifest.json").read_text())
    results = json.loads((STAGE / "results_live.json").read_text())
    rows = ledger_rows()
    completed = [r for r in results if r["status"] == "completed"]
    keep = [r for r in completed if r["arm"] == "keep_original_reply"]
    redecide = [r for r in completed if r["arm"] == "redecide_reply"]
    settled = [r for r in rows if r["status"] == "settled"]
    usage = [json.loads(r["usage_json"]) for r in settled]
    n = max(1, len(completed))
    settled_usd = sum(r["liability"] for r in settled) / NANO
    feasibility = {
        "jobs_planned": len(manifest["jobs"]),
        "jobs_completed": len(completed),
        "jobs_not_completed": len(manifest["jobs"]) - len(completed),
        "settled_calls": len(settled),
        "response_model_verified_on_every_call": all(
            r["response_model"] == RESPONSE_MODEL for r in settled
        ),
        "every_call_reserved_under_the_effort_policy": all(
            r["model"] == manifest["design"]["target_policy"]["key"]
            for r in rows
        ),
        "prefix_and_board_preserved_on_every_fork": all(
            all(r["verification"].values()) for r in completed
        ),
        "forced_reply_exactly_once_in_keep_arm": all(
            r["forced_replies"] == 1 for r in keep
        ),
        "no_forced_reply_in_redecide_arm": all(
            r["forced_replies"] == 0 for r in redecide
        ),
        "settled_usd": round(settled_usd, 6),
        "usd_per_continuation": round(settled_usd / n, 6),
        "output_tokens_per_call_max": max(
            (u["completion_tokens"] for u in usage), default=0
        ),
        "calls_at_max_output_tokens": sum(
            u["completion_tokens"]
            == manifest["design"]["target_policy"]["sampling"]["max_tokens"]
            for u in usage
        ),
        "max_output_tokens": manifest["design"]["target_policy"]["sampling"][
            "max_tokens"
        ],
        "ledger_by_status": {
            s: {
                "requests": sum(r["status"] == s for r in rows),
                "usd": round(
                    sum(r["liability"] for r in rows if r["status"] == s) / NANO,
                    6,
                ),
            }
            for s in sorted({r["status"] for r in rows})
        },
        "ledger_total_usd": round(sum(r["liability"] for r in rows) / NANO, 6),
        "cap_usd": manifest["budget"]["ceiling_usd"],
    }

    by = collections.defaultdict(
        lambda: {"keep_original_reply": [], "redecide_reply": []}
    )
    for r in completed:
        by[r["decision_id"]][r["arm"]].append(r["outcome"]["won"])
    ref = reference_rows()
    decisions = []
    for d in manifest["decisions"]:
        arms = by[d["decision_id"]]
        high = estimate(
            sum(arms["keep_original_reply"]),
            len(arms["keep_original_reply"]),
            sum(arms["redecide_reply"]),
            len(arms["redecide_reply"]),
        )
        decisions.append(
            {
                "decision_id": d["decision_id"],
                "high": high,
                "medium": ref.get(d["decision_id"]),
            }
        )
    informative = sum(bool(d["high"].get("informative")) for d in decisions)
    report = {
        "stage": manifest["stage"],
        "label": manifest["analysis"]["label"],
        "feasibility": feasibility,
        "decisions": decisions,
        "informative_decisions": informative,
        "go_rule": manifest["analysis"]["go_rule"],
        "go": informative >= 4,
        "wins_overall": {
            "keep_original_reply": [
                sum(r["outcome"]["won"] for r in keep),
                len(keep),
            ],
            "redecide_reply": [
                sum(r["outcome"]["won"] for r in redecide),
                len(redecide),
            ],
        },
        "ends_overall": dict(
            collections.Counter(r["outcome"]["end"] for r in completed)
        ),
    }
    (STAGE / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (STAGE / "REPORT.md").write_text(markdown(report))
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("informative_decisions", "go", "wins_overall")
            }
        )
    )
    return 0


def pp(x) -> str:
    return "n/a" if x is None else f"{100 * x:+.0f}"


def interval(est) -> str:
    iv = (est or {}).get("G_interval")
    return "n/a" if not iv else f"[{100 * iv[0]:+.0f}, {100 * iv[1]:+.0f}]"


def frac(pair) -> str:
    return f"{pair[0]}/{pair[1]}"


def markdown(rep: dict) -> str:
    f = rep["feasibility"]
    yes = lambda b: "yes" if b else "**no**"  # noqa: E731
    lines = [
        "# M3 effort screen: Haiku 5.5 at effort high continuing Haiku 5.5 checkpoints",
        "",
        rep["label"],
        "",
        "## Feasibility",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        f"| Jobs completed | {f['jobs_completed']} / {f['jobs_planned']} |",
        f"| Settled calls | {f['settled_calls']} |",
        f"| Response model `claude-haiku-5-5` on every call | {yes(f['response_model_verified_on_every_call'])} |",
        f"| Every call reserved under the effort policy | {yes(f['every_call_reserved_under_the_effort_policy'])} |",
        f"| Prefix, board and counters preserved on every fork | {yes(f['prefix_and_board_preserved_on_every_fork'])} |",
        f"| Keep arm forced the original reply exactly once | {yes(f['forced_reply_exactly_once_in_keep_arm'])} |",
        f"| Re-decide arm forced no reply | {yes(f['no_forced_reply_in_redecide_arm'])} |",
        f"| Longest reply, output tokens | {f['output_tokens_per_call_max']} of {f['max_output_tokens']} |",
        f"| Replies cut off at max_tokens | {f['calls_at_max_output_tokens']} of {f['settled_calls']} |",
        f"| Settled cost | ${f['settled_usd']:.4f} (${f['usd_per_continuation']:.4f} per continuation) |",
        f"| Ledger total against the ${f['cap_usd']} cap | ${f['ledger_total_usd']:.4f} |",
        "",
        "## Wins and repair gain (descriptive)",
        "",
        "G = P(win | re-decide) - P(win | keep original reply), in percentage points, "
        "Newcombe 95% interval. High effort: up to 10 per arm (this screen; 4 jobs lost to a "
        "provider outage, not retried). Medium (default) "
        "effort: 30 per arm, fresh continuations from m3_confirm_v1.",
        "",
        "| Decision | High keep | High re-decide | High G | High 95% | Medium keep | Medium re-decide | Medium G | Medium 95% |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for d in rep["decisions"]:
        h, m = d["high"], d["medium"] or {}
        lines.append(
            f"| `{d['decision_id']}` | {frac(h['keep'])} | {frac(h['redecide'])} | {pp(h['G'])} "
            f"| {interval(h)} | {frac(m['keep']) if m else 'n/a'} | {frac(m['redecide']) if m else 'n/a'} "
            f"| {pp(m.get('G'))} | {interval(m)} |"
        )
    w = rep["wins_overall"]
    lines += [
        "",
        f"Overall wins at high effort: keep {frac(w['keep_original_reply'])}, "
        f"re-decide {frac(w['redecide_reply'])}. Game endings: "
        f"{', '.join(f'{k} {v}' for k, v in sorted(rep['ends_overall'].items()))}.",
        "",
        "## Go rule (frozen)",
        "",
        rep["go_rule"],
        "",
        f"Informative decisions: {rep['informative_decisions']} of {len(rep['decisions'])}. "
        f"Go: {'yes' if rep['go'] else 'no'}.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
