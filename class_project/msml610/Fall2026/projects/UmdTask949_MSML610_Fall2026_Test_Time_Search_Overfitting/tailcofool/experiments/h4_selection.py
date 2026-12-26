"""H4: does choosing a panel for low tail co-fooling on a small labeled split beat the alternatives?

Per file and per random split of the unique prompts into a labeled calibration set (5, 10 or 20% of the
problems) and a test set: every method produces a selector score for the test problems, and the
score is the exact best-of-25 accuracy of that selector on the test problems. 20 splits.

Methods
  rank_mean_all       rank mean of every pool verifier (no labels)
  best_single_calib   the verifier with the highest best-of-25 accuracy on the calibration problems
  logreg_all          logistic regression on within-problem percentiles of all pool verifiers, fit on
                      the calibration problems
  topk_quality        rank mean of the k verifiers with the highest calibration accuracy
  cd_diverse_k        forward selection minimizing the mean pairwise rho_z among wrong answers on the
                      calibration problems (correlation-based diversification), among verifiers with
                      calibration accuracy at or above the pool median; seeded with the best single
  ta_pair_k           same, minimizing the pooled pairwise log lift_ind at q = 0.75 (tail-aware)
  ta_joint_k          same, minimizing the panel's joint tail log lift at q = 0.5 (falls back to the
                      pairwise criterion when the independence expectation is below 10 joint points)
  logreg_ta_k         logistic regression restricted to the tail-aware panel (selection + weighting)
  logreg_cd_k         logistic regression on correlation-selected members
  logreg_top_k        logistic regression on the k highest calibration accuracies
  rank_mean_prm_avg   rank mean of the process reward models only (label-free mechanism heuristic)
  weaver_released     Weaver's released ensemble score where it is usable (not the GPQA files)
  references          oracle best single verifier on the test problems; pass@25

Pool: outcome reward models plus the avg variant of each process reward model (one per PRM group).
Uncertainty: per problem, the method's test accuracy is averaged over the splits in which the
problem was held out; paired differences between methods are then bootstrapped over prompts conditional on fitted splits
(1,000 resamples). The split-to-split SD of each mean is reported alongside.

    python -m tailcofool.experiments.h4_selection [--file ...] [--n-splits 20] [--n-boot 1000]
"""

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from .. import aggregators as agg
from ..metrics import bon, cofool, ranks
from . import common

BUDGETS = (0.05, 0.10, 0.20)
KS = (3, 5)
N_EVAL = 25
Q_JOINT, Q_PAIR = (
    0.5,
    0.75,
)  # tail quantiles for the panel-joint and pairwise criteria
MIN_EXPECTED = 10.0
REFS = ["best_single_calib", "rank_mean_all"]


def pool_indices(names, meta):
    return [
        i
        for i, n in enumerate(names)
        if meta.loc[n, "role"] == "orm"
        or (meta.loc[n, "role"] == "prm" and meta.loc[n, "aggregation"] == "avg")
    ]


# ------------------------------------------------------------------ calibration statistics
def calibration_stats(Sp, C, calib):
    """Per-verifier calibration accuracy at N_EVAL and tail statistics over the wrong answers of the
    calibration problems: pooled pairwise joint / independence counts at (Q_JOINT, Q_PAIR), rho_z, and
    the top-set indicators at Q_JOINT for the panel-joint criterion."""
    Sc, Cc = Sp[calib], C[calib]
    K = Sp.shape[2]
    acc = np.array(
        [
            bon.bon_accuracy(Sc[:, :, k], Cc, [N_EVAL])[:, 0].mean()
            for k in range(K)
        ]
    )
    info = ranks.informative(Cc)
    UW = ranks.wrong_only_percentiles(Sc[info], Cc[info])
    qs = (Q_JOINT, Q_PAIR)
    _, joint = cofool.pair_tail_counts(UW, qs)
    tail, _ = cofool.tail_counts(UW, qs)
    Z = ranks.normal_scores(UW)
    Sz, Dz, Nz = cofool.cross_moments(Z)
    ind = cofool.independence_expectation(tail, Nz)
    T = np.moveaxis((UW > Q_JOINT)[..., None], 2, 0)  # (K, Pc, M, 1)
    return {
        "acc": acc,
        "joint": joint.sum(0),
        "ind": ind.sum(0),
        "rho": cofool.rho_from_moments(Sz.sum(0), Dz.sum(0)),
        "tail": tail,
        "m": ranks.n_wrong(Cc[info]),
        "T": T,
        "n_calib": int(calib.sum()),
        "n_info": int(info.sum()),
    }


def _off(k):
    return ~np.eye(k, dtype=bool)


def crit_pairwise(S, st, qi=1):
    """Pooled pairwise log lift_ind over the panel's ordered pairs at quantile index qi (1 = Q_PAIR)."""
    if len(S) < 2:
        return 0.0
    idx = np.array(S)
    J = st["joint"][np.ix_(idx, idx)][..., qi][_off(len(S))].sum()
    I = st["ind"][np.ix_(idx, idx)][..., qi][_off(len(S))].sum()
    return float(np.log(max(J, 0.5) / I)) if I > 0 else 0.0


def crit_rho(S, st):
    """Mean pairwise rho_z among wrong answers."""
    if len(S) < 2:
        return 0.0
    idx = np.array(S)
    return float(st["rho"][np.ix_(idx, idx)][_off(len(S))].mean())


def crit_joint(S, st):
    """Panel joint log lift_ind at Q_JOINT; pairwise fallback when the independence expectation is small."""
    if len(S) < 2:
        return 0.0
    J = cofool.panel_joint_counts_from_sets(st["T"], S)[:, 0].sum()
    I = cofool.panel_independence_expectation(st["tail"][:, :, :1], st["m"], S)[
        :, 0
    ].sum()
    if I < MIN_EXPECTED:
        return crit_pairwise(S, st, qi=1)
    return float(np.log(max(J, 0.5) / I))


CRITERIA = {
    "cd_diverse": crit_rho,
    "ta_pair": crit_pairwise,
    "ta_joint": crit_joint,
}


def forward_select(st, k, criterion, quality_filter=True):
    """Greedy: start from the best calibration verifier, add the candidate (calibration accuracy at or
    above the pool median) that minimizes the criterion; ties go to the higher calibration accuracy."""
    acc = st["acc"]
    cands = (
        np.flatnonzero(acc >= np.median(acc))
        if quality_filter
        else np.arange(len(acc))
    )
    S = [int(cands[np.argmax(acc[cands])])]
    while len(S) < min(k, len(cands)):
        best, best_key = None, None
        for c in cands:
            if c in S:
                continue
            key = (round(criterion(S + [int(c)], st), 6), -acc[c])
            if best_key is None or key < best_key:
                best, best_key = int(c), key
        S.append(best)
    return S


# ------------------------------------------------------------------ driver
def run(file, n_splits=20, budgets=BUDGETS, ks=KS, seed=0, n_boot=1000):
    d = common.load(file)
    S, C, names, meta = d["S"], d["correct"], d["names"], d["meta"]
    pool = pool_indices(names, meta)
    pnames = [names[i] for i in pool]
    is_prm = np.array([meta.loc[n, "role"] == "prm" for n in pnames])
    Sp = S[:, :, pool]
    P, _M, K = Sp.shape
    U_all = ranks.percentiles(Sp)
    groups = common.prompt_groups(d["problem_ids"])
    prompts = np.unique(groups)
    weaver = (
        d["weaver_scores"]
        if (d["weaver_scores"] is not None and "gpqa" not in file)
        else None
    )
    acc_single = np.stack(
        [bon.bon_accuracy(Sp[:, :, k], C, [N_EVAL])[:, 0] for k in range(K)]
    )  # (K, P)
    pass_n = bon.pass_at_n(C, [N_EVAL])[:, 0]
    rng = np.random.default_rng(seed)
    sums, counts, split_means, panels = {}, {}, {}, []
    print(
        f"{file}: P={P}, pool K={K} ({int(is_prm.sum())} PRMs), {n_splits} splits x budgets {budgets}, k in {ks}"
    )
    for s in range(n_splits):
        perm = rng.permutation(prompts)
        for b in budgets:
            calib = common.calibration_mask(groups, perm, b)
            test_idx = np.flatnonzero(~calib)
            st = calibration_stats(Sp, C, calib)
            methods = {
                "rank_mean_all": np.nanmean(U_all, axis=2),
                "best_single_calib": Sp[:, :, int(np.argmax(st["acc"]))],
                "logreg_all": agg.logreg_percentiles(U_all, C, calib),
            }
            if is_prm.sum() >= 2:
                methods["rank_mean_prm_avg"] = np.nanmean(
                    U_all[:, :, np.flatnonzero(is_prm)], axis=2
                )
            for k in ks:
                topk = [int(i) for i in np.argsort(-st["acc"])[:k]]
                sel = {f"top{k}_quality": topk}
                for cname, crit in CRITERIA.items():
                    sel[f"{cname}_k{k}"] = forward_select(st, k, crit)
                for tag, key in [
                    ("ta", f"ta_pair_k{k}"),
                    ("cd", f"cd_diverse_k{k}"),
                    ("top", f"top{k}_quality"),
                ]:
                    methods[f"logreg_{tag}_k{k}"] = agg.logreg_percentiles(
                        U_all[:, :, sel[key]], C, calib
                    )
                for mname, members in sel.items():
                    methods[mname] = np.nanmean(U_all[:, :, members], axis=2)
                    panels.append(
                        {
                            "file": file,
                            "split": s,
                            "budget": b,
                            "n_cal_rows": int(calib.sum()),
                            "n_cal_prompts": len(np.unique(groups[calib])),
                            "k": k,
                            "method": mname,
                            "members": ", ".join(pnames[i] for i in members),
                            "share_prm": float(is_prm[members].mean()),
                            "calib_crit_pair": crit_pairwise(members, st),
                            "calib_crit_rho": crit_rho(members, st),
                            "calib_mean_acc": float(st["acc"][members].mean()),
                        }
                    )
            if weaver is not None:
                methods["weaver_released"] = weaver
            evals = {
                name: bon.bon_accuracy(sel[test_idx], C[test_idx], [N_EVAL])[
                    :, 0
                ]
                for name, sel in methods.items()
            }
            evals["oracle_best_single_test"] = acc_single[
                int(np.argmax(acc_single[:, test_idx].mean(axis=1))), test_idx
            ]
            evals["pass@25"] = pass_n[test_idx]
            for name, a in evals.items():
                sums.setdefault((b, name), np.zeros(P))[test_idx] += a
                counts.setdefault((b, name), np.zeros(P))[test_idx] += 1
                split_means.setdefault((b, name), []).append(float(a.mean()))
    # per-problem averages over splits, paired bootstrap over problems
    W = common.prompt_weights(
        groups, n_boot, rng=np.random.default_rng(seed + 1)
    )
    rows = []
    for b in budgets:
        per = {}
        for (bb, name), s_ in sums.items():
            if bb != b:
                continue
            c = counts[(b, name)]
            per[name] = np.where(c > 0, s_ / np.maximum(c, 1), np.nan)
        ok = np.all([np.isfinite(v) for v in per.values()], axis=0)
        Wn = W[:, ok] / W[:, ok].sum(axis=1, keepdims=True)
        for name, v in per.items():
            row = {
                "file": file,
                "budget": b,
                "method": name,
                "acc25": float(v[ok].mean()),
                "acc25_split_sd": float(np.std(split_means[(b, name)], ddof=1)),
                "n_test_problems": int(ok.sum()),
            }
            draws = Wn @ v[ok]
            row["acc25_lo"], row["acc25_hi"] = np.percentile(draws, [2.5, 97.5])
            for ref in (
                REFS
                + ["logreg_all"]
                + [
                    f"{m}_k{k}"
                    for k in ks
                    for m in ("logreg_top", "logreg_cd", "logreg_ta", "ta_pair")
                ]
            ):
                if ref == name or ref not in per:
                    continue
                dd = Wn @ (v[ok] - per[ref][ok])
                row[f"diff_vs_{ref}"] = float((v[ok] - per[ref][ok]).mean())
                row[f"diff_vs_{ref}_lo"], row[f"diff_vs_{ref}_hi"] = (
                    np.percentile(dd, [2.5, 97.5])
                )
                row[f"p_gt_{ref}"] = float(np.mean(dd <= 0))
            for k in ks:
                ref = f"cd_diverse_k{k}"
                if (
                    name.startswith("ta_")
                    and name.endswith(f"_k{k}")
                    and ref in per
                ):
                    dd = Wn @ (v[ok] - per[ref][ok])
                    row["diff_vs_cd"] = float((v[ok] - per[ref][ok]).mean())
                    row["diff_vs_cd_lo"], row["diff_vs_cd_hi"] = np.percentile(
                        dd, [2.5, 97.5]
                    )
                    row["p_gt_cd"] = float(np.mean(dd <= 0))
                ref = f"top{k}_quality"
                if (
                    name.startswith(("ta_", "cd_"))
                    and name.endswith(f"_k{k}")
                    and ref in per
                ):
                    dd = Wn @ (v[ok] - per[ref][ok])
                    row["diff_vs_topk"] = float((v[ok] - per[ref][ok]).mean())
                    row["diff_vs_topk_lo"], row["diff_vs_topk_hi"] = (
                        np.percentile(dd, [2.5, 97.5])
                    )
            rows.append(row)
    res = pd.DataFrame(rows)
    pan = pd.DataFrame(panels)
    out = common.out_dir("h4_selection")
    res.to_parquet(out / f"{file}_methods.parquet", index=False)
    pan.to_parquet(out / f"{file}_panels.parquet", index=False)
    md = summarize(file, res, pan, pnames, n_splits)
    (out / f"{file}_summary.md").write_text(md)
    print(md)
    return res, pan


def fmt(v, lo, hi, nd=1, scale=100):
    return f"{scale * v:+.{nd}f} [{scale * lo:+.{nd}f}, {scale * hi:+.{nd}f}]"


METHOD_ORDER = [
    "pass@25",
    "oracle_best_single_test",
    "best_single_calib",
    "rank_mean_all",
    "rank_mean_prm_avg",
    "logreg_all",
    "weaver_released",
    "top3_quality",
    "cd_diverse_k3",
    "ta_pair_k3",
    "ta_joint_k3",
    "logreg_ta_k3",
    "logreg_cd_k3",
    "logreg_top_k3",
    "top5_quality",
    "cd_diverse_k5",
    "ta_pair_k5",
    "ta_joint_k5",
    "logreg_ta_k5",
    "logreg_cd_k5",
    "logreg_top_k5",
]


def summarize(file, res, pan, pnames, n_splits):
    lines = [
        f"# H4 selection: {file}",
        "",
        (
            f"{n_splits} random splits; test accuracy of the best-of-25 pick (exact), averaged over splits per problem; "
            "Ranks use the full candidate pool. Intervals resample prompts in pairs conditional on the fitted splits. split SD = SD of the per-split means. "
            "Differences are in accuracy points against the calibration-chosen best single verifier."
        ),
        "",
    ]
    for b, g in res.groupby("budget"):
        g = g.set_index("method").reindex(
            [m for m in METHOD_ORDER if m in set(g.method)]
        )
        t = pd.DataFrame(
            {
                "method": g.index,
                "acc@25": [
                    f"{100 * v:.1f} [{100 * l:.1f}, {100 * h:.1f}]"
                    for v, l, h in zip(g.acc25, g.acc25_lo, g.acc25_hi)
                ],
                "split SD": [f"{100 * v:.1f}" for v in g.acc25_split_sd],
                "vs best single (calib)": [
                    fmt(v, l, h) if np.isfinite(v) else ""
                    for v, l, h in zip(
                        g["diff_vs_best_single_calib"],
                        g["diff_vs_best_single_calib_lo"],
                        g["diff_vs_best_single_calib_hi"],
                    )
                ],
                "vs rank mean (all)": [
                    fmt(v, l, h) if np.isfinite(v) else ""
                    for v, l, h in zip(
                        g["diff_vs_rank_mean_all"],
                        g["diff_vs_rank_mean_all_lo"],
                        g["diff_vs_rank_mean_all_hi"],
                    )
                ],
                "vs logreg": [
                    fmt(v, l, h) if np.isfinite(v) else ""
                    for v, l, h in zip(
                        g["diff_vs_logreg_all"],
                        g["diff_vs_logreg_all_lo"],
                        g["diff_vs_logreg_all_hi"],
                    )
                ],
                "TA vs CD (same k)": [
                    fmt(v, l, h)
                    if ("diff_vs_cd" in g and np.isfinite(v))
                    else ""
                    for v, l, h in zip(
                        g.get("diff_vs_cd", np.nan * np.ones(len(g))),
                        g.get("diff_vs_cd_lo", np.nan * np.ones(len(g))),
                        g.get("diff_vs_cd_hi", np.nan * np.ones(len(g))),
                    )
                ],
                "vs top-k quality": [
                    fmt(v, l, h)
                    if ("diff_vs_topk" in g and np.isfinite(v))
                    else ""
                    for v, l, h in zip(
                        g.get("diff_vs_topk", np.nan * np.ones(len(g))),
                        g.get("diff_vs_topk_lo", np.nan * np.ones(len(g))),
                        g.get("diff_vs_topk_hi", np.nan * np.ones(len(g))),
                    )
                ],
            }
        )
        lines += [
            f"## Calibration budget {round(100 * b)}% ({int(res[res.budget == b].n_test_problems.iloc[0])} test problems in the bootstrap)",
            "",
            t.to_markdown(index=False),
            "",
        ]
    lines += [
        "## Selected panels",
        "",
        "Share of PRMs in the chosen panel and the most frequent members (over splits), per method, k and budget.",
        "",
    ]
    rows = []
    for (b, k, m), g in pan.groupby(["budget", "k", "method"]):
        cnt = Counter(x for s in g.members for x in s.split(", "))
        top = ", ".join(f"{n} ({c})" for n, c in cnt.most_common(5))
        rows.append(
            {
                "budget": f"{round(100 * b)}%",
                "k": k,
                "method": m,
                "share PRM": f"{g.share_prm.mean():.2f}",
                "calib pairwise log lift": f"{g.calib_crit_pair.mean():.2f}",
                "calib mean rho_z": f"{g.calib_crit_rho.mean():.2f}",
                "members (count over splits)": top,
            }
        )
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]
    return "\n".join(lines)


def cross_file_summary(files, budget=0.10, k=5):
    out = common.out_dir("h4_selection")
    rows, rows_all = [], []
    for f in files:
        p = out / f"{f}_methods.parquet"
        if not p.exists():
            continue
        r = pd.read_parquet(p)
        g = r[r.budget == budget].set_index("method")
        acc = lambda m, g=g: (
            f"{100 * g.loc[m, 'acc25']:.1f}" if m in g.index else "n/a"
        )
        dif = lambda m, ref, g=g: (
            fmt(
                g.loc[m, f"diff_vs_{ref}"],
                g.loc[m, f"diff_vs_{ref}_lo"],
                g.loc[m, f"diff_vs_{ref}_hi"],
            )
            if m in g.index
            else "n/a"
        )
        ta, cd = f"ta_pair_k{k}", f"cd_diverse_k{k}"
        rows.append(
            {
                "file": f.replace("weaver_", ""),
                "best single (calib)": acc("best_single_calib"),
                "rank mean all": acc("rank_mean_all"),
                "rank mean PRMs": acc("rank_mean_prm_avg"),
                "logreg all": acc("logreg_all"),
                f"top-{k} quality": acc(f"top{k}_quality"),
                f"CD k={k}": acc(cd),
                f"TA pair k={k}": acc(ta),
                f"TA joint k={k}": acc(f"ta_joint_k{k}"),
                f"logreg on TA k={k}": acc(f"logreg_ta_k{k}"),
                "logreg TA - logreg CD": dif(
                    f"logreg_ta_k{k}", f"logreg_cd_k{k}"
                ),
                "logreg TA - logreg top": dif(
                    f"logreg_ta_k{k}", f"logreg_top_k{k}"
                ),
                "logreg TA - rank TA": dif(f"logreg_ta_k{k}", ta),
                "weaver": acc("weaver_released"),
                "oracle single": acc("oracle_best_single_test"),
                "TA pair - best single": dif(ta, "best_single_calib"),
                "TA pair - logreg": dif(ta, "logreg_all"),
                "TA pair - CD": (
                    fmt(
                        g.loc[ta, "diff_vs_cd"],
                        g.loc[ta, "diff_vs_cd_lo"],
                        g.loc[ta, "diff_vs_cd_hi"],
                    )
                    if ta in g.index
                    else "n/a"
                ),
                "TA pair - top-k": (
                    fmt(
                        g.loc[ta, "diff_vs_topk"],
                        g.loc[ta, "diff_vs_topk_lo"],
                        g.loc[ta, "diff_vs_topk_hi"],
                    )
                    if ta in g.index
                    else "n/a"
                ),
            }
        )
        for b in sorted(r.budget.unique()):
            gb = r[r.budget == b].set_index("method")
            for kk in KS:
                t = f"ta_pair_k{kk}"
                if t in gb.index:
                    rows_all.append(
                        {
                            "file": f.replace("weaver_", ""),
                            "budget": f"{round(100 * b)}%",
                            "k": kk,
                            "TA pair - best single": fmt(
                                gb.loc[t, "diff_vs_best_single_calib"],
                                gb.loc[t, "diff_vs_best_single_calib_lo"],
                                gb.loc[t, "diff_vs_best_single_calib_hi"],
                            ),
                            "TA pair - logreg": fmt(
                                gb.loc[t, "diff_vs_logreg_all"],
                                gb.loc[t, "diff_vs_logreg_all_lo"],
                                gb.loc[t, "diff_vs_logreg_all_hi"],
                            ),
                            "TA pair - CD": fmt(
                                gb.loc[t, "diff_vs_cd"],
                                gb.loc[t, "diff_vs_cd_lo"],
                                gb.loc[t, "diff_vs_cd_hi"],
                            ),
                            "TA pair - top-k": fmt(
                                gb.loc[t, "diff_vs_topk"],
                                gb.loc[t, "diff_vs_topk_lo"],
                                gb.loc[t, "diff_vs_topk_hi"],
                            ),
                            "TA joint - CD": (
                                fmt(
                                    gb.loc[f"ta_joint_k{kk}", "diff_vs_cd"],
                                    gb.loc[f"ta_joint_k{kk}", "diff_vs_cd_lo"],
                                    gb.loc[f"ta_joint_k{kk}", "diff_vs_cd_hi"],
                                )
                                if f"ta_joint_k{kk}" in gb.index
                                else "n/a"
                            ),
                        }
                    )
    md = [
        "# H4: tail-aware panel selection with a small labeled split",
        "",
        (
            "Test accuracy averages held-out splits per row. Each split groups repeated prompts. Ranks use the full pool before selection of 25. The paired prompt bootstrap conditions on fitted splits "
            "for the differences (accuracy points). TA = greedy forward selection minimizing the pooled pairwise tail lift at q = 0.75 "
            "(pair) or the panel joint tail lift at q = 0.5 (joint) on the calibration problems, among verifiers with calibration "
            "accuracy at or above the pool median, seeded with the best calibration verifier; CD = the same with mean rho_z "
            "(correlation-based diversification); top-k quality = the k best calibration verifiers, rank mean."
        ),
        "",
        f"## Budget {round(100 * budget)}%, k = {k}",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        "## TA (pairwise criterion) differences at every budget and k",
        "",
        pd.DataFrame(rows_all).to_markdown(index=False),
        "",
    ]
    (out / "h4_selection.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--file", nargs="+", default=common.FILES)
    ap.add_argument("--n-splits", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        for f in a.file:
            run(f, n_splits=a.n_splits, seed=a.seed, n_boot=a.n_boot)
    cross_file_summary(a.file)


if __name__ == "__main__":
    main()
