#!/usr/bin/env python3
"""Report the M3 effort-transfer confirmation with the analysis frozen in its manifest.

Reads  : experiments/m3_effort_confirm_v1/experiment_manifest.json,
         results_live.json, ledger.sqlite (read-only); the default-effort
         Haiku 5.5 estimates from experiments/m3_confirm_v1/report.json
Writes : experiments/m3_effort_confirm_v1/report.json, REPORT.md

Per decision: G at high effort (Wilson, Newcombe, Fisher, Holm over 8). Across
settings: D = G(high) - G(medium) with a Wald 95% interval, sign agreement
among decisions informative in both, Spearman correlation of G, mean |D|.
No model calls; the network stays blocked.
"""

from __future__ import annotations

import collections
import json
import math
import pathlib
import sqlite3
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from m3_offline_common import ROOT  # noqa: E402  (blocks the network)

from report_m3_confirm import estimate, holm, r3, spearman  # noqa: E402

STAGE = ROOT / "experiments" / "m3_effort_confirm_v1"
REFERENCE = ROOT / "experiments" / "m3_confirm_v1" / "report.json"
RESPONSE_MODEL = "claude-haiku-5-5"
NANO = 1_000_000_000


def cross_setting(high: dict, medium: dict, ids: list[str]) -> tuple[list, dict]:
    rows, gh, gm = [], [], []
    for d in ids:
        a, b = high[d], medium[d]
        if a["G"] is None or b["G"] is None:
            continue
        var = sum(
            (k / n) * (1 - k / n) / n
            for k, n in (a["keep"], a["redecide"], b["keep"], b["redecide"])
        )
        diff, half = a["G"] - b["G"], 1.96 * math.sqrt(var)
        rows.append(
            {
                "decision_id": d,
                "G_high": a["G"],
                "G_medium": b["G"],
                "D": r3(diff),
                "D_interval": [r3(diff - half), r3(diff + half)],
                "difference_measured": diff - half > 0 or diff + half < 0,
                "informative_in_both": a["informative"] and b["informative"],
            }
        )
        gh.append(a["G"])
        gm.append(b["G"])
    both = [c for c in rows if c["informative_in_both"]]
    summary = {
        "decisions_compared": len(rows),
        "informative_in_both": len(both),
        "sign_agreement": sum(
            (c["G_high"] > 0) == (c["G_medium"] > 0)
            and c["G_high"] != 0
            and c["G_medium"] != 0
            for c in both
        ),
        "spearman_G": r3(spearman(gh, gm)) if len(rows) >= 3 else None,
        "mean_abs_D": r3(sum(abs(c["D"]) for c in rows) / len(rows))
        if rows
        else None,
        "measured_differences": [
            c["decision_id"] for c in rows if c["difference_measured"]
        ],
    }
    return rows, summary


def main() -> int:
    manifest = json.loads((STAGE / "experiment_manifest.json").read_text())
    results = json.loads((STAGE / "results_live.json").read_text())
    completed = [r for r in results if r["status"] == "completed"]
    ids = manifest["selection"]["transfer_decisions"]
    key = manifest["design"]["target_policy"]["key"]
    max_tokens = manifest["design"]["target_policy"]["sampling"]["max_tokens"]

    wins = collections.defaultdict(lambda: [0, 0])
    for r in completed:
        w = wins[(r["decision_id"], r["arm"])]
        w[0] += bool(r["outcome"]["won"])
        w[1] += 1
    high = {}
    for d in ids:
        k, rd = wins[(d, "keep_original_reply")], wins[(d, "redecide_reply")]
        high[d] = estimate(k[0], k[1], rd[0], rd[1])
    tested = [d for d in ids if high[d]["G"] is not None]
    for d, p in zip(tested, holm([high[d]["fisher_p"] for d in tested])):
        high[d]["holm_p"] = p
    medium = json.loads(REFERENCE.read_text())["estimates"]["Haiku 5.5"]
    cross, summary = cross_setting(high, medium, ids)

    uri = f"file:{STAGE / 'ledger.sqlite'}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute("select * from requests")]
    settled = [r for r in rows if r["status"] == "settled"]
    usage = [json.loads(r["usage_json"]) for r in settled]
    settled_usd = sum(r["liability"] for r in settled) / NANO
    keep = [r for r in completed if r["arm"] == "keep_original_reply"]
    redecide = [r for r in completed if r["arm"] == "redecide_reply"]
    feasibility = {
        "jobs_planned": len(manifest["jobs"]),
        "jobs_completed": len(completed),
        "settled_calls": len(settled),
        "response_model_verified_on_every_call": all(
            r["response_model"] == RESPONSE_MODEL for r in settled
        ),
        "every_call_reserved_under_the_policy": all(
            r["model"] == key for r in rows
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
        "longest_reply_output_tokens": max(
            (u["completion_tokens"] for u in usage), default=0
        ),
        "calls_at_max_output_tokens": sum(
            u["completion_tokens"] == max_tokens for u in usage
        ),
        "max_output_tokens": max_tokens,
        "settled_usd": round(settled_usd, 6),
        "usd_per_continuation": round(settled_usd / max(1, len(completed)), 6),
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
    report = {
        "stage": manifest["stage"],
        "feasibility": feasibility,
        "estimates_high": high,
        "estimates_medium": {d: medium[d] for d in ids},
        "cross_setting": {"per_decision": cross, "summary": summary},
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
    print(json.dumps(summary))
    return 0


def pp(x) -> str:
    return "n/a" if x is None else f"{100 * x:+.0f}"


def iv(pair) -> str:
    return "n/a" if not pair else f"[{100 * pair[0]:+.0f}, {100 * pair[1]:+.0f}]"


def frac(pair) -> str:
    return f"{pair[0]}/{pair[1]}"


def markdown(rep: dict) -> str:
    f = rep["feasibility"]
    s = rep["cross_setting"]["summary"]
    yes = lambda b: "yes" if b else "**no**"  # noqa: E731
    lines = [
        "# M3 effort-transfer confirmation: Haiku 5.5 at effort high vs medium",
        "",
        "## Feasibility",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        f"| Jobs completed | {f['jobs_completed']} / {f['jobs_planned']} |",
        f"| Settled calls | {f['settled_calls']} |",
        f"| Response model `claude-haiku-5-5` on every call | {yes(f['response_model_verified_on_every_call'])} |",
        f"| Every call reserved under the frozen policy | {yes(f['every_call_reserved_under_the_policy'])} |",
        f"| Prefix, board and counters preserved on every fork | {yes(f['prefix_and_board_preserved_on_every_fork'])} |",
        f"| Keep arm forced the original reply exactly once | {yes(f['forced_reply_exactly_once_in_keep_arm'])} |",
        f"| Re-decide arm forced no reply | {yes(f['no_forced_reply_in_redecide_arm'])} |",
        f"| Longest reply, output tokens | {f['longest_reply_output_tokens']} of {f['max_output_tokens']} |",
        f"| Replies cut off at max_tokens | {f['calls_at_max_output_tokens']} of {f['settled_calls']} |",
        f"| Settled cost | ${f['settled_usd']:.4f} (${f['usd_per_continuation']:.4f} per continuation) |",
        f"| Ledger total against the ${f['cap_usd']} cap | ${f['ledger_total_usd']:.4f} |",
        "",
        "## Repair gain by setting",
        "",
        "G = P(win | re-decide) - P(win | keep original reply), percentage points, Newcombe 95%. "
        "High effort: this stage, 30 per arm, Holm over 8. Medium (default) effort: fresh "
        "continuations from m3_confirm_v1, 30 per arm. D = G(high) - G(medium), Wald 95%.",
        "",
        "| Decision | High keep | High re-decide | High G | High 95% | High Holm p | Medium G | Medium 95% | D | D 95% |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | :--- |",
    ]
    cross = {c["decision_id"]: c for c in rep["cross_setting"]["per_decision"]}
    for d, h in rep["estimates_high"].items():
        m, c = rep["estimates_medium"][d], cross.get(d, {})
        hp = h.get("holm_p")
        lines.append(
            f"| `{d}` | {frac(h['keep'])} | {frac(h['redecide'])} | {pp(h['G'])} | {iv(h.get('G_interval'))} "
            f"| {'n/a' if hp is None else f'{hp:.2g}'} | {pp(m.get('G'))} | {iv(m.get('G_interval'))} "
            f"| {pp(c.get('D'))} | {iv(c.get('D_interval'))} |"
        )
    w = rep["wins_overall"]
    lines += [
        "",
        f"Overall wins at high effort: keep {frac(w['keep_original_reply'])}, re-decide "
        f"{frac(w['redecide_reply'])}. Game endings: "
        f"{', '.join(f'{k} {v}' for k, v in sorted(rep['ends_overall'].items()))}.",
        "",
        "## Cross-setting summary (frozen, descriptive)",
        "",
        f"- Decisions compared: {s['decisions_compared']}; informative in both settings: "
        f"{s['informative_in_both']}",
        f"- Same sign of G among those: {s['sign_agreement']} of {s['informative_in_both']}",
        f"- Spearman correlation of G: {s['spearman_G']}",
        f"- Mean |D|: {pp(s['mean_abs_D'])} pp",
        f"- Measured differences (D interval excludes 0): "
        f"{', '.join(f'`{d}`' for d in s['measured_differences']) or 'none'}",
        "",
        "Significance in one setting and not the other is not evidence of a difference; only a "
        "D interval that excludes 0 counts as a measured difference.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
