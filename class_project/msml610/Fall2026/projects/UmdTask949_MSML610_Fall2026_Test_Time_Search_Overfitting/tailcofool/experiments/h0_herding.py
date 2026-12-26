"""H0: herding check.

Reproduce Weaver's Table 1 baselines on every file (first sample, majority vote, best single reward
model by RewardBench rank, naive average of the top-10 RewardBench reward models, released Weaver
score, pass@N), then rerun the top-10 average after within-problem rank normalization, per-problem
min-max scaling to [-1, 1] (FUSE) and per-problem z-scoring. Selection is best-of-N with exact
uniform tie-breaking; Table 1 corresponds to N = 100. Intervals resample unique prompts conditional on fitted folds.

Single-verifier comparisons include both outcome-only and mixed pools. `best_single_rewardbench` is pre-registered (top
RewardBench score among the file's reward models). `best_single_crossfit` is chosen on calibration
folds and evaluated on the held-out fold (5-fold, repeated), so it carries no selection optimism;
`best_single_empirical` (chosen and evaluated on the same problems) is kept only as the optimistic
reference. Gaps are reported at N = 25 (the trusted range, N <= M / 4) and at the full pool N = M.

    python -m tailcofool.experiments.h0_herding [--file ...] [--n-boot 1000]
"""

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from .. import aggregators as agg
from ..metrics import bon
from . import common

GAP_METHODS = [
    "top10_raw_mean (released scale)",
    "top10_rank_mean",
    "top10_minmax_mean [-1,1]",
    "top10_z_mean",
    "top10_binarized_vote (>0.5 on released scale)",
    "all_orm_rank_mean",
    "all_rm_prm_rank_mean",
    "all_orm_prm_avg_rank_mean",
    "majority_vote@M",
]


def majority_vote_accuracy(table):
    """Per-problem expected correctness of the plurality extracted answer (ties broken uniformly;
    a problem without any extracted answer gets its mean accuracy, i.e. a random pick)."""
    out = []
    for pid, g in table.sort_values(["problem_idx", "sample_idx"]).groupby(
        "problem_idx", sort=True
    ):
        keys = g.answer_key.dropna()
        if len(keys) == 0:
            out.append(g.correct.mean())
            continue
        counts = keys.value_counts()
        top = counts[counts == counts.max()].index
        out.append(np.mean([g.correct[g.answer_key == a].mean() for a in top]))
    return np.array(out)


def crossfit_best_single(curves, n_folds=5, n_rep=10, rng=0, groups=None):
    """curves: dict name -> (P, n_ns) per-problem best-of-N accuracy of each candidate verifier.
    For every repeat and fold, pick the verifier with the highest mean accuracy on the other folds
    (separately for each N) and assign its per-problem accuracy to the held-out fold's problems.
    Returns the averaged (P, n_ns) curve and, per N, how often each verifier was picked."""
    rng = np.random.default_rng(rng)
    names = list(curves)
    A = np.stack([curves[n] for n in names])  # (K, P, n_ns)
    _K, P, n_ns = A.shape
    groups = np.arange(P) if groups is None else np.asarray(groups)
    prompts = np.unique(groups)
    if not 2 <= n_folds <= len(prompts):
        raise ValueError("Each fold needs at least one distinct prompt")
    out = np.zeros((P, n_ns))
    picks = [Counter() for _ in range(n_ns)]
    for _ in range(n_rep):
        folds = [
            np.flatnonzero(np.isin(groups, fold))
            for fold in np.array_split(rng.permutation(prompts), n_folds)
        ]
        for f in range(n_folds):
            test = folds[f]
            calib = np.concatenate([folds[g] for g in range(n_folds) if g != f])
            best = np.argmax(A[:, calib, :].mean(axis=1), axis=0)  # (n_ns,)
            for i in range(n_ns):
                out[test, i] += A[best[i], test, i]
                picks[i][names[best[i]]] += 1
    return out / n_rep, picks


def run(file, n_boot=1000, seed=0, ns=common.N_GRID, subset=None):
    d = common.load(file)
    table = pd.read_parquet(common.CANONICAL / f"{file}.parquet")
    S, C, names, meta = d["S"], d["correct"], d["names"], d["meta"]
    if subset is not None:
        keep = d["subset"] == subset
        S, C = S[keep], C[keep]
        table = table[table.subset == subset]
        if d["weaver_scores"] is not None:
            d["weaver_scores"] = d["weaver_scores"][keep]
        file = f"{file}[{subset}]"
    groups = common.prompt_groups(
        d["problem_ids"] if subset is None else d["problem_ids"][keep]
    )
    P, M, _K = S.shape
    ns = list(ns) + [M]
    rb = meta["rewardbench"]
    rms = [n for n in names if meta.loc[n, "role"] in ("orm",)]
    official = [
        n
        for n in rms
        if pd.notna(rb[n]) and meta.loc[n, "rewardbench_source"] == "official"
    ]
    ranked = sorted(official, key=lambda n: -rb[n])
    top10 = ranked[:10]
    top1 = ranked[0]
    ranked_all = sorted(
        [n for n in rms if pd.notna(rb[n])], key=lambda n: -rb[n]
    )
    idx = {n: i for i, n in enumerate(names)}
    S10 = S[:, :, [idx[n] for n in top10]]
    S10_all = S[:, :, [idx[n] for n in ranked_all[:10]]]
    S_all_orm = S[:, :, [idx[n] for n in rms]]
    S_all_cont = S[
        :, :, [idx[n] for n in names if meta.loc[n, "role"] in ("orm", "prm")]
    ]
    curves = {}  # method -> (P, len(ns)) per-problem expected accuracy

    def add(name, sel):
        curves[name] = bon.bon_accuracy(sel, C, ns)

    curves["first_sample"] = np.repeat(C[:, [0]].astype(float), len(ns), axis=1)
    curves["majority_vote@M"] = np.full((P, len(ns)), np.nan)
    curves["majority_vote@M"][:, -1] = majority_vote_accuracy(table)
    curves["pass@N"] = bon.pass_at_n(C, ns)
    add(f"best_single_rewardbench ({top1})", S[:, :, idx[top1]])
    if ranked_all[0] != top1:
        add(
            f"best_single_rewardbench_incl_selfreported ({ranked_all[0]})",
            S[:, :, idx[ranked_all[0]]],
        )
    rm_curves = {n: bon.bon_accuracy(S[:, :, idx[n]], C, ns) for n in rms}
    emp = {n: rm_curves[n][:, -1].mean() for n in rms}
    best_emp = max(emp, key=emp.get)
    curves[f"best_single_empirical ({best_emp})"] = rm_curves[best_emp]
    cf, picks = crossfit_best_single(rm_curves, rng=seed, groups=groups)
    curves["best_single_crossfit (5-fold x10)"] = cf
    add("top10_raw_mean (released scale)", agg.raw_mean(S10))
    if ranked_all[:10] != top10:
        add("top10_incl_selfreported_raw_mean", agg.raw_mean(S10_all))
    add(
        "top10_binarized_vote (>0.5 on released scale)",
        np.nanmean((S10 > 0.5).astype(float), axis=2),
    )
    add(
        f"best_single_binarized ({top1} > 0.5)",
        (S[:, :, idx[top1]] > 0.5).astype(float),
    )
    add("top10_rank_mean", agg.rank_mean(S10))
    add("top10_minmax_mean [-1,1]", agg.minmax_mean(S10))
    add("top10_z_mean", agg.z_mean(S10))
    add("all_orm_rank_mean", agg.rank_mean(S_all_orm))
    add("all_rm_prm_rank_mean", agg.rank_mean(S_all_cont))
    one_each = [
        n
        for n in names
        if n in rms
        or (meta.loc[n, "role"] == "prm" and meta.loc[n, "aggregation"] == "avg")
    ]
    add(
        "all_orm_prm_avg_rank_mean",
        agg.rank_mean(S[:, :, [idx[n] for n in one_each]]),
    )
    eligible = {
        n: rm_curves[n] if n in rms else bon.bon_accuracy(S[:, :, idx[n]], C, ns)
        for n in one_each
    }
    mixed_cf, _ = crossfit_best_single(eligible, rng=seed, groups=groups)
    curves["best_single_orm_prm_avg_crossfit"] = mixed_cf
    if d["weaver_scores"] is not None:
        add("weaver_released", d["weaver_scores"])
    rng = np.random.default_rng(seed)
    W = common.prompt_weights(groups, n_boot, rng=rng) / P
    rows = []
    bases = {
        "best_single": curves[f"best_single_rewardbench ({top1})"],
        "crossfit": cf,
        "crossfit_mixed": mixed_cf,
    }
    for name, cur in curves.items():
        est = cur.mean(axis=0)
        draws = W @ cur
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        row = {"file": file, "method": name}
        for i, n in enumerate(ns):
            row[f"acc@{n}"] = est[i]
            row[f"acc@{n}_lo"] = lo[i]
            row[f"acc@{n}_hi"] = hi[i]
        for tag, base in bases.items():
            gap = (base - cur).mean(axis=0)
            gd = W @ (base - cur)
            glo, ghi = np.percentile(gd, [2.5, 97.5], axis=0)
            for i, n in enumerate(ns):
                row[f"gap_vs_{tag}@{n}"] = gap[i]
                row[f"gap_vs_{tag}@{n}_lo"] = glo[i]
                row[f"gap_vs_{tag}@{n}_hi"] = ghi[i]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs["top10"] = top10
    df.attrs["crossfit_picks"] = {
        n: dict(c.most_common(3)) for n, c in zip(ns, picks)
    }
    return df, top10, ns


def render(df, top10, ns, file):
    M = ns[-1]
    picks = df.attrs.get("crossfit_picks", {})
    lines = [
        f"## {file}",
        "",
        f"Top-10 RewardBench reward models present: {', '.join(top10)}",
        "",
        (
            f"Cross-fitted best single RM, most frequent picks (of 50 fold choices): "
            f"N=25: {picks.get(25, {})}; N={M}: {picks.get(M, {})}"
        ),
        "",
        (
            f"Accuracy of the best-of-N pick (exact, uniform tie-breaking), 95% prompt-bootstrap intervals. "
            f"Gap = best single RM by RewardBench rank minus the method, at N={M}."
        ),
        "",
    ]
    t = pd.DataFrame(
        {
            "method": df.method,
            **{
                f"N={n}": [
                    common.ci(a, l, h)
                    if n == M
                    else (f"{a:.3f}" if np.isfinite(a) else "—")
                    for a, l, h in zip(
                        df[f"acc@{n}"], df[f"acc@{n}_lo"], df[f"acc@{n}_hi"]
                    )
                ]
                for n in ns
            },
            f"gap@{M}": [
                common.ci(g, l, h)
                for g, l, h in zip(
                    df[f"gap_vs_best_single@{M}"],
                    df[f"gap_vs_best_single@{M}_lo"],
                    df[f"gap_vs_best_single@{M}_hi"],
                )
            ],
        }
    )
    lines += [t.to_markdown(index=False), ""]
    return "\n".join(lines)


def verdict_table(all_df, tag, n):
    rows = []
    for file, df in all_df.groupby("file", sort=False):
        d = df.set_index("method")
        r = {"file": file}
        for m in GAP_METHODS:
            if m in d.index:
                g, lo, hi = d.loc[
                    m,
                    [
                        f"gap_vs_{tag}@{n}",
                        f"gap_vs_{tag}@{n}_lo",
                        f"gap_vs_{tag}@{n}_hi",
                    ],
                ]
                if not np.isfinite(g):
                    continue
                r[m] = f"{100 * g:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        best = next(
            i for i in d.index if i.startswith("best_single_rewardbench")
        )
        r["best_single_rewardbench"] = (
            f"{best.split('(')[1][:-1]}: {100 * d.loc[best, f'acc@{n}']:.1f}"
        )
        r["best_single_crossfit"] = (
            f"{100 * d.loc['best_single_crossfit (5-fold x10)', f'acc@{n}']:.1f}"
        )
        emp = next(i for i in d.index if i.startswith("best_single_empirical"))
        r["best_single_empirical (optimistic)"] = (
            f"{emp.split('(')[1][:-1]}: {100 * d.loc[emp, f'acc@{n}']:.1f}"
        )
        rows.append(r)
    return pd.DataFrame(rows).to_markdown(index=False)


def verdict(all_df, M=100):
    lines = [
        "# H0: does averaging reward models underperform the best single one, and does the gap survive normalization?",
        "",
        (
            "Gap = reference minus method, in percentage points with pointwise intervals conditional on the folds. Positive = the single "
            "reward model beats the aggregate (herding). The references include the RewardBench top model and the "
            "cross-fitted best single RM (chosen on calibration folds, evaluated held-out, no selection optimism). "
            "Ranks and normalizations use all 100 scores. N counts candidates eligible for selection. Majority voting uses all 100."
        ),
        "",
    ]
    for tag, label in [
        ("crossfit", "cross-fitted best single RM"),
        ("crossfit_mixed", "cross-fitted best ORM or average PRM"),
        ("best_single", "RewardBench top RM"),
    ]:
        for n in [25, M]:
            lines += [
                f"## Gap vs {label} at N={n}",
                "",
                verdict_table(all_df, tag, n),
                "",
            ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--file", nargs="+", default=common.FILES)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    out = common.out_dir("h0_herding")
    parts, md = [], []
    jobs = [(f, None) for f in a.file] + [
        (f, "diamond") for f in a.file if "gpqa" in f
    ]
    for f, sub in jobs:
        df, top10, ns = run(f, n_boot=a.n_boot, subset=sub)
        parts.append(df)
        md.append(render(df, top10, ns, df.file.iloc[0]))
        print(md[-1])
    all_df = pd.concat(parts, ignore_index=True)
    all_df.to_parquet(out / "h0_results.parquet", index=False)
    text = verdict(all_df) + "\n" + "\n".join(md)
    (out / "h0_herding.md").write_text(text)
    print(verdict(all_df))


if __name__ == "__main__":
    main()
