#!/usr/bin/env python3
"""Report the M3 confirmation stage with the analysis frozen in its manifest.

Reads  : experiments/m3_confirm_v1/experiment_manifest.json, results_live.json,
         ledger.sqlite (read-only)
Writes : experiments/m3_confirm_v1/report.json, REPORT.md

Per decision and model: G = P(win | redecide) - P(win | keep), Wilson 95% per
arm, Newcombe 95% for G, two-sided Fisher, Holm within each model family
(13 Haiku 5.5 tests, 8 Haiku 4.5 tests). Across models at the 8 transfer
decisions: D = G(4.5) - G(5.5) with a Wald 95% interval, sign agreement among
decisions informative in both models, Spearman correlation of G, mean |D|.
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

import caaf_utils  # noqa: E402

STAGE = ROOT / "experiments" / "m3_confirm_v1"
H55 = "anthropic/claude-haiku-5-5"
H45 = "anthropic/claude-haiku-4-5-20251001"
NAMES = {H55: "Haiku 5.5", H45: "Haiku 4.5"}
NANO = 1_000_000_000


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(xs: list[float], ys: list[float]) -> float | None:
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy)


def r3(x):
    return None if x is None else round(x, 3)


def estimate(kw: int, kn: int, rw: int, rn: int) -> dict:
    if not (kn and rn):
        return {"keep": [kw, kn], "redecide": [rw, rn], "G": None}
    lo, hi = caaf_utils.newcombe_diff(rw, rn, kw, kn)
    return {
        "keep": [kw, kn],
        "redecide": [rw, rn],
        "keep_interval": [r3(v) for v in caaf_utils.wilson(kw, kn)],
        "redecide_interval": [r3(v) for v in caaf_utils.wilson(rw, rn)],
        "G": r3(rw / rn - kw / kn),
        "G_interval": [r3(lo), r3(hi)],
        "fisher_p": caaf_utils.fisher_two_sided(rw, rn, kw, kn),
        "informative": not ((kw == 0 and rw == 0) or (kw == kn and rw == rn)),
    }


def main() -> int:
    manifest = json.loads((STAGE / "experiment_manifest.json").read_text())
    results = json.loads((STAGE / "results_live.json").read_text())
    completed = [r for r in results if r["status"] == "completed"]
    decisions = {d["decision_id"]: d for d in manifest["decisions"]}
    transfer = manifest["selection"]["transfer_decisions"]
    reference = manifest["selection"]["reference_decisions"]

    wins = collections.defaultdict(lambda: [0, 0])
    for r in completed:
        key = (r["decision_id"], r["target_model"], r["arm"])
        wins[key][0] += bool(r["outcome"]["won"])
        wins[key][1] += 1

    est: dict[str, dict] = {H55: {}, H45: {}}
    for model, family in ((H55, reference), (H45, transfer)):
        for d in family:
            k = wins[(d, model, "keep_original_reply")]
            rd = wins[(d, model, "redecide_reply")]
            est[model][d] = estimate(k[0], k[1], rd[0], rd[1])
        ids = [d for d in family if est[model][d]["G"] is not None]
        for d, p in zip(ids, holm([est[model][d]["fisher_p"] for d in ids])):
            est[model][d]["holm_p"] = p

    # ---- Cross-model comparison at the transfer decisions ----
    cross, gains5, gains4 = [], [], []
    for d in transfer:
        a, b = est[H45][d], est[H55][d]
        if a["G"] is None or b["G"] is None:
            continue
        var = 0.0
        for k, n in (a["keep"], a["redecide"], b["keep"], b["redecide"]):
            p = k / n
            var += p * (1 - p) / n
        diff = a["G"] - b["G"]
        half = 1.96 * math.sqrt(var)
        cross.append(
            {
                "decision_id": d,
                "G_45": a["G"],
                "G_55": b["G"],
                "D": r3(diff),
                "D_interval": [r3(diff - half), r3(diff + half)],
                "difference_measured": diff - half > 0 or diff + half < 0,
                "informative_in_both": a["informative"] and b["informative"],
            }
        )
        gains4.append(a["G"])
        gains5.append(b["G"])
    both = [c for c in cross if c["informative_in_both"]]
    summary = {
        "decisions_compared": len(cross),
        "informative_in_both": len(both),
        "sign_agreement": sum(
            (c["G_45"] > 0) == (c["G_55"] > 0)
            and c["G_45"] != 0
            and c["G_55"] != 0
            for c in both
        ),
        "spearman_G": r3(spearman(gains4, gains5)) if len(cross) >= 3 else None,
        "mean_abs_D": r3(sum(abs(c["D"]) for c in cross) / len(cross))
        if cross
        else None,
        "measured_differences": [
            c["decision_id"] for c in cross if c["difference_measured"]
        ],
    }

    # ---- Replication of the frozen M2 profiles (Haiku 5.5) ----
    replication = []
    for d in reference:
        e, m = est[H55][d], decisions[d]
        if e["G"] is None:
            continue
        m2_lo, m2_hi = caaf_utils.newcombe_diff(
            m["m2_redecide"][0],
            m["m2_redecide"][1],
            m["m2_keep"][0],
            m["m2_keep"][1],
        )
        replication.append(
            {
                "decision_id": d,
                "G_m2": r3(m["m2_repair_gain"]),
                "G_m2_interval": [r3(m2_lo), r3(m2_hi)],
                "m2_holm_p": m["m2_holm_p"],
                "G_fresh": e["G"],
                "G_fresh_interval": e["G_interval"],
                "fresh_holm_p": e.get("holm_p"),
                "same_sign": (e["G"] > 0) == (m["m2_repair_gain"] > 0)
                if e["G"] and m["m2_repair_gain"]
                else None,
                "intervals_overlap": e["G_interval"][0] <= m2_hi
                and m2_lo <= e["G_interval"][1],
            }
        )

    # ---- Cost ----
    uri = f"file:{STAGE / 'ledger.sqlite'}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        ledger = {
            s: (n, c / NANO)
            for s, n, c in db.execute(
                "select status, count(*), coalesce(sum(liability), 0) from requests group by status"
            )
        }
    by_model = collections.Counter(r["target_model"] for r in completed)
    report = {
        "stage": manifest["stage"],
        "jobs_planned": len(manifest["jobs"]),
        "jobs_completed": len(completed),
        "jobs_completed_by_model": {NAMES[k]: v for k, v in by_model.items()},
        "estimates": {NAMES[m]: est[m] for m in est},
        "cross_model": {"per_decision": cross, "summary": summary},
        "replication_of_m2": replication,
        "ledger": {
            s: {"requests": n, "usd": round(c, 6)}
            for s, (n, c) in ledger.items()
        },
        "ledger_total_usd": round(sum(c for _, c in ledger.values()), 6),
        "cap_usd": manifest["budget"]["ceiling_usd"],
    }
    (STAGE / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (STAGE / "REPORT.md").write_text(markdown(report, reference, transfer))
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("jobs_completed", "ledger", "ledger_total_usd")
            },
            indent=1,
        )
    )
    print(json.dumps(summary, indent=1))
    return 0


def pp(x) -> str:
    return "n/a" if x is None else f"{100 * x:+.0f}"


def iv(pair) -> str:
    return "n/a" if not pair else f"[{100 * pair[0]:+.0f}, {100 * pair[1]:+.0f}]"


def markdown(rep: dict, reference: list[str], transfer: list[str]) -> str:
    lines = [
        "# M3 confirmation: fresh repair gains for Haiku 5.5 and Haiku 4.5",
        "",
        f"{rep['jobs_completed']} of {rep['jobs_planned']} continuations completed "
        f"({', '.join(f'{k} {v}' for k, v in rep['jobs_completed_by_model'].items())}). "
        "Analysis as frozen in the manifest. G = P(win | re-decide) - P(win | keep original "
        "reply), in percentage points; Newcombe 95% intervals; Holm within each model family. "
        "A decision with no wins (or all wins) in both arms is uninformative for that model.",
        "",
    ]
    for name, family in (("Haiku 5.5", reference), ("Haiku 4.5", transfer)):
        lines += [
            f"## {name}",
            "",
            "| Decision | Keep | Re-decide | G (pp) | 95% interval | Holm p | Informative |",
            "| :--- | ---: | ---: | ---: | :--- | ---: | :--- |",
        ]
        for d in family:
            e = rep["estimates"][name][d]
            hp = e.get("holm_p")
            lines.append(
                f"| `{d}` | {e['keep'][0]}/{e['keep'][1]} | {e['redecide'][0]}/{e['redecide'][1]} "
                f"| {pp(e['G'])} | {iv(e.get('G_interval'))} | {'n/a' if hp is None else f'{hp:.3g}'} "
                f"| {'yes' if e.get('informative') else 'no'} |"
            )
        lines.append("")
    s = rep["cross_model"]["summary"]
    lines += [
        "## Cross-model comparison (8 transfer decisions)",
        "",
        "D = G(Haiku 4.5) - G(Haiku 5.5), Wald 95% interval, descriptive. Significance in one "
        "model and not the other is not a measured difference; only a D interval excluding 0 is.",
        "",
        "| Decision | G 4.5 (pp) | G 5.5 (pp) | D (pp) | 95% interval | Informative in both |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for c in rep["cross_model"]["per_decision"]:
        lines.append(
            f"| `{c['decision_id']}` | {pp(c['G_45'])} | {pp(c['G_55'])} | {pp(c['D'])} "
            f"| {iv(c['D_interval'])} | {'yes' if c['informative_in_both'] else 'no'} |"
        )
    lines += [
        "",
        f"Informative in both models: {s['informative_in_both']} of {s['decisions_compared']}; "
        f"sign agreement among them: {s['sign_agreement']}. Spearman correlation of G: "
        f"{s['spearman_G']}. Mean |D|: {pp(s['mean_abs_D'])} pp. Decisions with a measured "
        f"difference: {', '.join(f'`{d}`' for d in s['measured_differences']) or 'none'}.",
        "",
        "## Replication of the frozen M2 gains (Haiku 5.5)",
        "",
        "| Decision | M2 G (pp) | M2 interval | M2 Holm p | Fresh G (pp) | Fresh interval | Fresh Holm p | Intervals overlap |",
        "| :--- | ---: | :--- | ---: | ---: | :--- | ---: | :--- |",
    ]
    for r in rep["replication_of_m2"]:
        fh = r["fresh_holm_p"]
        lines.append(
            f"| `{r['decision_id']}` | {pp(r['G_m2'])} | {iv(r['G_m2_interval'])} | {r['m2_holm_p']:.3g} "
            f"| {pp(r['G_fresh'])} | {iv(r['G_fresh_interval'])} | {'n/a' if fh is None else f'{fh:.3g}'} "
            f"| {'yes' if r['intervals_overlap'] else 'no'} |"
        )
    led = rep["ledger"]
    lines += [
        "",
        "## Cost",
        "",
        "| Ledger status | Requests | USD |",
        "| :--- | ---: | ---: |",
        *[
            f"| {k} | {v['requests']} | {v['usd']:.4f} |"
            for k, v in sorted(led.items())
        ],
        f"| total against the ${rep['cap_usd']} cap | | {rep['ledger_total_usd']:.4f} |",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
