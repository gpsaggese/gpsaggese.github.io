"""H1: tail co-fooling atlas.

For every ordered pair (continuous selector k, evaluator l), every q: lambda_kl(q), the exact
independence lift `lift_ind`, rho_z, the Gaussian-copula benchmarks (matched per problem = primary,
pooled realized margins, nominal, finite-sample), the excesses, problem-bootstrap intervals and
one-sided p-values in both directions. Binary judges enter as evaluators through the binary lift.
The matched benchmark reads a small positive excess for an exact Gaussian copula, because rho_z is
fitted on ranks and is too low when a problem has few wrong answers. The calibrated benchmark
(`excess_cal`, added Dec 13, 2026) corrects the correlation and is the unbiased one; the matched
columns are unchanged, since the stored tables and the notebooks use them.
Pairs inside the same `group` (PRM aggregation variants, re-runs) are excluded from the headline
share. Note that min vs max of the same PRM is nearly uncorrelated among wrong answers (rho_z about
0.05) and is NOT a ceiling; the ceiling control is a verifier against a jittered copy of itself
(`--controls`, with the independence floor and the EurusPRM stage-1 vs stage-2 near-duplicate).

    python -m tailcofool.experiments.h1_atlas --file weaver_gpqa_70b [--n-boot 1000]
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..metrics import cofool, ranks, stats
from . import common

EXEMPLARS = [
    (
        "QwenPRM_min",
        "QwenPRM_avg",
        "same model, other aggregation (bulk-only near-duplicate)",
    ),
    ("Skywork", "QRM", "QRM fine-tuned from Skywork"),
    ("QRM", "QRMGemma27B", "same recipe, other base"),
    ("GRM", "GRMLlama32", "same recipe, other base (8B files)"),
    ("ArmoRM", "OffsetBias", "same RM parent (FsfairX)"),
    ("InternLM2Reward7B", "Skywork", "other data, other family"),
    ("ArmoRM", "consensus", "other mechanism"),
]


def binary_atlas(UW, names_k, B, names_l, qs, n_boot, strata, rng, min_tail=200):
    num, den, pos, tot = cofool.binary_lift_counts(UW, B, qs)
    res = stats.bootstrap(
        cofool.binary_lift_from_counts,
        [num, den, pos, tot],
        n_boot=n_boot,
        strata=strata,
        rng=rng,
    )
    p = stats.bootstrap_pvalue(res["draws"], 1.0, "greater")
    den_sum, pos_sum, tot_sum = den.sum(0), pos.sum(0), tot.sum(0)
    rows = []
    for k, nk in enumerate(names_k):
        for l, nl in enumerate(names_l):
            for i, q in enumerate(qs):
                rows.append(
                    {
                        "selector": nk,
                        "evaluator": nl,
                        "q": q,
                        "n_tail": den_sum[k, l, i],
                        "base_rate": pos_sum[k, l] / tot_sum[k, l],
                        "lift": res["est"][k, l, i],
                        "lift_lo": res["lo"][k, l, i],
                        "lift_hi": res["hi"][k, l, i],
                        "p_lift": p[k, l, i],
                        "reliable": den_sum[k, l, i] >= min_tail,
                    }
                )
    return pd.DataFrame(rows)


def pass_rate_strata(correct, bins=4):
    acc = correct.mean(axis=1)
    return np.digitize(acc, np.quantile(acc, np.linspace(0, 1, bins + 1)[1:-1]))


def run(file, n_boot=1000, qs=common.Q_GRID, seed=0, n_rep=3):
    d = common.load(file)
    S, C, names, meta = d["S"], d["correct"], d["names"], d["meta"]
    info = ranks.informative(C)
    S, C = S[info], C[info]
    strata = pass_rate_strata(C)
    cont = np.flatnonzero(d["continuous"])
    binr = np.flatnonzero(d["binary"])
    cnames = [names[i] for i in cont]
    bnames = [names[i] for i in binr]
    UW = ranks.wrong_only_percentiles(S[:, :, cont], C)
    print(
        f"{file}: {info.sum()} informative problems of {len(info)}, {len(cnames)} continuous, {len(bnames)} binary"
    )
    pairs, draws = cofool.pair_atlas(
        UW,
        cnames,
        qs=qs,
        min_tail=200,
        n_boot=n_boot,
        strata=strata,
        rng=seed,
        n_rep=n_rep,
        return_draws=True,
        draws_of="excess_matched",
    )
    g = meta["group"]
    fam = meta["base_family"].fillna("")
    pairs["same_group"] = (
        pairs.selector.map(g).values == pairs.evaluator.map(g).values
    )
    pairs["same_family"] = (
        pairs.selector.map(fam).values == pairs.evaluator.map(fam).values
    ) & (pairs.selector.map(fam).values != "")
    pairs["file"] = file
    out = common.out_dir("h1_atlas")
    pairs.to_parquet(out / f"{file}_pairs.parquet", index=False)
    np.savez_compressed(
        out / f"{file}_excess_matched_draws.npz",
        draws=draws.astype(np.float32),
        names=np.array(cnames),
        qs=np.array(qs),
    )
    binary = None
    if len(binr):
        binary = binary_atlas(
            UW, cnames, S[:, :, binr], bnames, qs, n_boot, strata, seed
        )
        binary["file"] = file
        binary.to_parquet(out / f"{file}_binary.parquet", index=False)
    summary = summarize(pairs, binary, file)
    (out / f"{file}_summary.md").write_text(summary)
    print(summary)
    heatmap(pairs, meta, cnames, file, out, q=0.9)
    curves(pairs, file, out)
    return pairs, binary


def summarize(pairs, binary, file):
    lines = [f"# H1 atlas: {file}", ""]
    for q in sorted(pairs.q.unique()):
        sub = pairs[(pairs.q == q) & pairs.reliable & ~pairs.same_group]
        ctrl = pairs[(pairs.q == q) & pairs.reliable & pairs.same_group]
        if len(sub) == 0:
            lines.append(f"- q={q}: no reliable pairs (n_tail < 200)")
            continue
        rej, _ = stats.bh_fdr(sub.p_excess_eff.values, 0.05)
        rej_neg, _ = stats.bh_fdr(sub.p_excess_eff_neg.values, 0.05)
        rej_m, _ = stats.bh_fdr(sub.p_excess_matched.values, 0.05)
        rej_m_neg, _ = stats.bh_fdr(sub.p_excess_matched_neg.values, 0.05)
        rej_c, _ = stats.bh_fdr(sub.p_excess_cal.values, 0.05)
        rej_c_neg, _ = stats.bh_fdr(sub.p_excess_cal_neg.values, 0.05)
        lines.append(
            f"- q={q}: {len(sub)} reliable cross-group pairs (of {((pairs.q == q) & ~pairs.same_group).sum()}); "
            f"mean lift vs exact independence {sub.lift_ind.mean():.2f} (median {sub.lift_ind.median():.2f}); "
            f"MATCHED benchmark: mean excess {sub.excess_matched.mean():+.3f}, excess>0 in {np.mean(sub.excess_matched > 0):.0%}, "
            f"BH-significant positive {rej_m.mean():.0%}, negative {rej_m_neg.mean():.0%}; "
            f"CALIBRATED benchmark (matched, with the correlation corrected for small m): mean excess {sub.excess_cal.mean():+.3f}, "
            f"excess>0 in {np.mean(sub.excess_cal > 0):.0%}, BH-significant positive {rej_c.mean():.0%}, negative {rej_c_neg.mean():.0%}; "
            f"pooled-margin benchmark (Oct 13 primary): mean excess {sub.excess_eff.mean():+.3f}, excess>0 in {np.mean(sub.excess_eff > 0):.0%}, "
            f"BH-significant positive {rej.mean():.0%}, negative {rej_neg.mean():.0%} "
            f"[nominal-q {sub.excess.mean():+.3f}, finite-sample MC {sub.excess_mc.mean():+.3f}]; "
            f"same-family mean matched excess {sub[sub.same_family].excess_matched.mean():+.3f} vs other-family {sub[~sub.same_family].excess_matched.mean():+.3f}; "
            f"same-group pairs (PRM aggregations, re-runs; n={len(ctrl)}): mean lift_ind {ctrl.lift_ind.mean():.2f}, mean matched excess {ctrl.excess_matched.mean():+.3f}"
        )
    if binary is not None:
        for q in sorted(binary.q.unique()):
            sub = binary[(binary.q == q) & binary.reliable]
            if len(sub):
                rej, _ = stats.bh_fdr(sub.p_lift.values, 0.05)
                lines.append(
                    f"- binary judges, q={q}: {len(sub)} reliable pairs; mean lift {sub.lift.mean():.2f}; "
                    f"lift>1 in {np.mean(sub.lift > 1):.0%}; BH-significant: {rej.mean():.0%}"
                )
    cols = [
        "selector",
        "evaluator",
        "n_tail",
        "lam",
        "lift_ind",
        "rho_z",
        "lam_gauss_matched",
        "excess_matched",
        "excess_matched_lo",
        "excess_matched_hi",
        "excess_cal",
        "excess_eff",
    ]
    rel = pairs[(pairs.q == 0.9) & pairs.reliable & ~pairs.same_group]
    unres = (
        pairs[(pairs.q == 0.9) & ~pairs.resolvable]
        .groupby("evaluator")
        .size()
        .sort_values(ascending=False)
    )
    zero = rel[(rel.rho_z.abs() < 0.1) & (rel.lift_ind_lo > 1.0)]
    lines += [
        "",
        f"Verifiers failing the tail-resolvability filter at q=0.9 (as evaluator, pair count): {dict(unres.head(6))}",
        "",
        f"Pairs with |rho_z| < 0.1 whose lift_ind interval lies above 1 at q=0.9 (tail dependence invisible to correlation): {len(zero)}",
        "",
        "Largest matched excess at q=0.9 (cross-group, reliable):",
        "",
        rel.nlargest(8, "excess_matched")[cols].to_markdown(
            index=False, floatfmt=".3f"
        ),
        "",
        "Smallest matched excess at q=0.9:",
        "",
        rel.nsmallest(5, "excess_matched")[cols].to_markdown(
            index=False, floatfmt=".3f"
        ),
        "",
    ]
    return "\n".join(lines)


def heatmap(pairs, meta, cnames, file, out, q=0.9):
    order = common.family_order(meta, cnames)
    sub = pairs[pairs.q == q]
    M = sub.pivot(
        index="selector", columns="evaluator", values="excess_matched"
    ).reindex(index=order, columns=order)
    R = sub.pivot(
        index="selector", columns="evaluator", values="reliable"
    ).reindex(index=order, columns=order)
    M = M.where(R.fillna(False).astype(bool))
    fig, ax = plt.subplots(
        figsize=(0.42 * len(order) + 3, 0.42 * len(order) + 2)
    )
    v = np.nanmax(np.abs(M.values)) if np.isfinite(M.values).any() else 0.1
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-v, vmax=v)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    fam = meta.loc[order, "base_family"].fillna("").values
    for i in range(1, len(order)):
        if fam[i] != fam[i - 1]:
            ax.axhline(i - 0.5, color="k", lw=0.5)
            ax.axvline(i - 0.5, color="k", lw=0.5)
    ax.set_xlabel("evaluator l")
    ax.set_ylabel("selector k")
    ax.set_title(
        f"{file}: excess tail co-fooling lambda - lambda^G (matched Gaussian copula) at q={q}\n(wrong answers of informative problems; blank = unresolvable tail or < 200 tail points)"
    )
    fig.colorbar(im, ax=ax, fraction=0.03, label="excess")
    common.savefig(fig, out / f"{file}_excess_q{int(q * 100)}.png")
    plt.close(fig)


def curves(pairs, file, out):
    avail = [
        (k, l, t)
        for k, l, t in EXEMPLARS
        if ((pairs.selector == k) & (pairs.evaluator == l)).any()
    ][:6]
    if not avail:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for ax, (k, l, title) in zip(axes.ravel(), avail):
        r = pairs[(pairs.selector == k) & (pairs.evaluator == l)].sort_values(
            "q"
        )
        ax.errorbar(
            r.q,
            r.lam,
            yerr=[r.lam - r.lam_lo, r.lam_hi - r.lam],
            fmt="o-",
            label="observed lambda(q)",
        )
        ax.plot(
            r.q,
            r.lam_gauss_matched,
            "s--",
            label="Gaussian copula, matched counts (primary)",
        )
        ax.plot(
            r.q,
            r.lam_gauss_eff,
            "^:",
            label="Gaussian copula at pooled realized margins",
        )
        ax.plot(r.q, 1 - r.q, color="0.6", label="independence 1-q")
        for q_, n_ in zip(r.q, r.n_tail):
            ax.annotate(f"n={int(n_)}", (q_, 0.02), fontsize=6, ha="center")
        ax.set_title(
            f"{k} -> {l} (rho_z={r.rho_z.iloc[0]:.2f})\n{title}", fontsize=9
        )
        ax.set_xlabel("q")
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("P(u_l > q | u_k > q, wrong)")
    axes[0, 0].legend(fontsize=7)
    for ax in axes.ravel()[len(avail) :]:
        ax.axis("off")
    fig.suptitle(f"{file}: tail co-fooling versus quantile for exemplar pairs")
    common.savefig(fig, out / f"{file}_curves.png")
    plt.close(fig)


CONTROL_VERIFIER = "Skywork"  # present in every file; the ceiling is this verifier against a jittered copy
NEAR_DUPLICATE = (
    "EurusPRM1_avg",
    "EurusPRM2_avg",
)  # successive training stages of the same PRM


def controls(file, n_boot=400, qs=common.Q_GRID, seed=0, jitter=0.1):
    """Floor, ceiling and near-duplicate controls on one file, with the atlas estimator.

    Floor: two synthetic independent uniforms per problem (lift_ind must read 1.0 at every q; the
    nominal lift lambda / (1 - q) does not when problems have few wrong answers). Ceiling: a verifier
    against a copy of itself plus Gaussian noise of `jitter` times its within-problem SD over wrong
    answers (what the metric reads for a near-identical verifier). Near-duplicate: EurusPRM stage 1
    vs stage 2. Returns a tidy DataFrame, one row per control, q."""
    d = common.load(file)
    S, C, names = d["S"], d["correct"], d["names"]
    info = ranks.informative(C)
    S, C = S[info], C[info]
    rng = np.random.default_rng(seed)
    P, M, _ = S.shape
    k = names.index(CONTROL_VERIFIER)
    base = S[:, :, k]
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(np.where(C, np.nan, base), axis=1, keepdims=True)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nanstd(base))
    cols = {
        "indep_a": rng.random((P, M)),
        "indep_b": rng.random((P, M)),
        CONTROL_VERIFIER: base,
        f"{CONTROL_VERIFIER}_jitter": base
        + jitter * sd * rng.standard_normal((P, M)),
    }
    for n in NEAR_DUPLICATE:
        if n in names:
            cols[n] = S[:, :, names.index(n)]
    X = np.stack(list(cols.values()), axis=2)
    UW = ranks.wrong_only_percentiles(X, C)
    df = cofool.pair_atlas(
        UW,
        list(cols),
        qs=qs,
        n_boot=n_boot,
        strata=pass_rate_strata(C),
        rng=seed,
        n_rep=5,
    )
    want = [
        ("indep_a", "indep_b", "floor: independent uniforms"),
        (
            CONTROL_VERIFIER,
            f"{CONTROL_VERIFIER}_jitter",
            f"ceiling: {CONTROL_VERIFIER} vs jittered copy (sd x {jitter})",
        ),
        NEAR_DUPLICATE + ("near-duplicate: EurusPRM stage 1 vs stage 2",),
    ]
    rows = []
    for sel, ev, label in want:
        r = df[(df.selector == sel) & (df.evaluator == ev)]
        if len(r) == 0:
            continue
        r = r.assign(control=label, file=file, n_problems=P)
        rows.append(r)
    cols_out = [
        "file",
        "control",
        "q",
        "n_problems",
        "n_tail",
        "marg_k",
        "marg_l",
        "lift",
        "lift_ind",
        "lift_ind_lo",
        "lift_ind_hi",
        "lam",
        "lam_gauss_matched",
        "lam_gauss_eff",
        "lam_gauss_mc",
        "excess_matched",
        "excess_matched_lo",
        "excess_matched_hi",
        "excess_eff",
        "excess_eff_lo",
        "excess_eff_hi",
        "rho_z",
        "resolvable",
    ]
    return pd.concat(rows, ignore_index=True)[cols_out]


def controls_report(files, n_boot=400, seed=0):
    out = common.out_dir("h1_atlas")
    parts = [controls(f, n_boot=n_boot, seed=seed) for f in files]
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out / "controls.parquet", index=False)
    lines = [
        "# H1 controls: floor, ceiling, near-duplicate (informative problems, atlas estimator)",
        "",
        (
            "`lift` is the nominal lift lambda / (1 - q); `lift_ind` the exact independence baseline "
            "sum n_kl / sum n_k n_l / m (1.0 = independent, with 95% problem-bootstrap interval); `excess_matched` the excess "
            "over the matched Gaussian copula (per-problem simulation at the realized tail counts, the primary benchmark); "
            "`excess_eff` the excess over the Gaussian copula at the pooled realized margins (the Oct 13 primary). The floor "
            "must read lift_ind = 1 and excess 0 at every q; the nominal lift falls below 1 at high q on files with few "
            "wrong answers per problem (rank discreteness), and the pooled-margin benchmark drifts when m varies across problems."
        ),
        "",
    ]
    for label, g in df.groupby("control", sort=False):
        t = g.assign(
            lift_ind_ci=lambda x: [
                common.ci(a, l, h, 2)
                for a, l, h in zip(x.lift_ind, x.lift_ind_lo, x.lift_ind_hi)
            ],
            matched_ci=lambda x: [
                common.ci(a, l, h)
                for a, l, h in zip(
                    x.excess_matched, x.excess_matched_lo, x.excess_matched_hi
                )
            ],
            eff_ci=lambda x: [
                common.ci(a, l, h)
                for a, l, h in zip(
                    x.excess_eff, x.excess_eff_lo, x.excess_eff_hi
                )
            ],
        )
        piv_l = t.pivot(index="file", columns="q", values="lift_ind_ci")
        piv_n = t.pivot(index="file", columns="q", values="lift").round(2)
        piv_m = t.pivot(index="file", columns="q", values="matched_ci")
        piv_e = t.pivot(index="file", columns="q", values="eff_ci")
        lines += [
            f"## {label}",
            "",
            "lift_ind [95% CI]:",
            "",
            piv_l.to_markdown(),
            "",
            "nominal lift lambda / (1 - q):",
            "",
            piv_n.to_markdown(),
            "",
            "excess over the MATCHED Gaussian copula [95% CI]:",
            "",
            piv_m.to_markdown(),
            "",
            "excess over the Gaussian copula at pooled realized margins [95% CI]:",
            "",
            piv_e.to_markdown(),
            "",
        ]
    text = "\n".join(lines)
    (out / "controls.md").write_text(text)
    print(text)
    return df


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--file", nargs="+", default=["weaver_gpqa_70b"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--controls",
        action="store_true",
        help="run only the floor/ceiling/near-duplicate controls",
    )
    a = ap.parse_args()
    if a.controls:
        controls_report(a.file, n_boot=min(a.n_boot, 400), seed=a.seed)
        return
    for f in a.file:
        run(f, n_boot=a.n_boot, seed=a.seed)


if __name__ == "__main__":
    main()
