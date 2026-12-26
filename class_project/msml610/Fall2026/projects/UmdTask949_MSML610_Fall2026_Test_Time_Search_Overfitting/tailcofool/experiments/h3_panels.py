"""H3: does a panel's tail co-fooling predict its best-of-N gain better than global correlation?

Per file: 500 random panels of 2-6 verifiers drawn from the outcome and process reward models (one
aggregation variant per PRM group; consensus and length only in designed panels) plus designed
panels (Section 6 groups). Aggregate = rank mean of within-problem percentiles. Outcomes from the
exact best-of-N estimator at N = 25 (the trusted range): accuracy, regret to pass@25, gain over the
members' mean accuracy, gain over the best member, slope from N = 8 to 25.

Predictors use verifier-level data only, from the wrong answers of informative problems:
  tail      mean pairwise matched excess and mean pairwise log lift_ind at q = 0.9 and 0.95;
            panel joint log lift_ind (all members above q, over the exact independence expectation
            m prod n_k / m) and the panel matched Gaussian log-ratio at q = 0.5, 0.75, 0.9
            (unreliable for large panels at high q: NaN when the expected count is below 5);
  global    mean pairwise rho_z among wrong answers (conditional correlation, what Weaver/FUSE-style
            weighting sees) and mean pairwise correlation of percentiles over all candidates;
  controls  panel size, PRM share, members' mean / max / SD accuracy at N = 25.

Every quantity is a function of per-problem arrays, so the problem bootstrap reweights problems
and recomputes: Spearman(predictor, outcome) over the random panels, the Spearman of linear residuals after
residualizing on the controls, the tail-minus-global difference in |Spearman|, and the increment
in R^2 from adding the tail predictor to a regression that already has the controls and rho_z.

    python -m tailcofool.experiments.h3_panels --file weaver_math500_8b [--n-panels 500] [--n-boot 1000]
"""

import argparse
from collections import Counter

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

from ..metrics import bon, cofool, ranks
from . import common

NS = list(common.N_GRID)  # [1, 2, 4, 8, 16, 25]
QS = (0.5, 0.75, 0.9, 0.95)
QS_PAIR = (0.9, 0.95)
QS_PANEL = (0.5, 0.75, 0.9)
SIZES = (2, 3, 4, 5, 6)
MIN_EXPECTED = (
    5.0  # panel joint statistics need this many expected joint tail points
)
N_OUT = (8, 16, 25)  # outcomes are computed at these N; N = 25 is primary
CONTROLS = ["size", "share_prm", "mean_member_acc25", "sd_member_acc25"]
OUTCOMES = [
    "acc25",
    "regret25",
    "gain_mean25",
    "gain_best25",
    "slope_8_25",
    "gain_best16",
    "gain_mean16",
    "regret16",
    "gain_best8",
    "gain_mean8",
]
SUBSETS = {
    "all": lambda p: np.ones(len(p["size"]), bool),
    "orm_only": lambda p: p["share_prm"] == 0,
    "mixed": lambda p: (p["share_prm"] > 0) & (p["share_prm"] < 1),
    "no_prm_only": lambda p: p["share_prm"] < 1,
}


def outcome_n(name):
    """N at which an outcome is measured (controls are matched to it)."""
    for n in sorted(N_OUT, reverse=True):
        if name.endswith(str(n)) and not name.startswith("slope"):
            return n
    return 25


def controls_for(outcome):
    n = outcome_n(outcome)
    return ["size", "share_prm", f"mean_member_acc{n}", f"sd_member_acc{n}"]


def is_control(name):
    return name in ("size", "share_prm") or name.startswith(
        ("mean_member_acc", "max_member_acc", "sd_member_acc")
    )


TAIL_SET = [
    "panel_joint_loglift_q75",
    "panel_joint_loglift_q90",
    "tail_loglift_q90",
    "tail_loglift_q95",
    "tail_excess_q90",
    "tail_excess_q95",
]
TAIL_PRIMARY, TAIL_SECONDARY, GLOBAL_PRIMARY = (
    "panel_joint_loglift_q75",
    "tail_loglift_q95",
    "global_rho_z",
)
REG_Y = ["gain_mean25", "gain_best25", "regret25", "gain_best16", "gain_best8"]


# ------------------------------------------------------------------ panels
def designed_panels(names, meta):
    role, fam = meta["role"], meta["base_family"]
    orm = [n for n in names if role[n] == "orm"]
    prm_avg = [
        n
        for n in ["QwenPRM_avg", "EurusPRM1_avg", "EurusPRM2_avg"]
        if n in names
    ]
    rb, src = meta["rewardbench"], meta["rewardbench_source"]
    official = [n for n in orm if pd.notna(rb[n]) and src[n] == "official"]
    top10 = sorted(official, key=lambda n: -rb[n])[:10]
    pref = ["Skywork", "SkyworkGemma27B", "InternLM2Reward7B", "QwenMathRM72B"]
    one_per_family, seen = [], set()
    for n in pref + orm:
        if n in names and role[n] == "orm" and fam[n] not in seen:
            seen.add(fam[n])
            one_per_family.append(n)
    have = lambda xs: [n for n in xs if n in names]
    P = {
        "all ORMs": orm,
        "all PRMs (avg)": prm_avg,
        "all ORMs + PRMs": orm + prm_avg,
        "top-10 RewardBench ORMs (H0 panel)": top10,
        "top-10 + PRMs": top10 + prm_avg,
        "Skywork lineage (same parent RM)": have(
            ["Skywork", "QRM", "URM", "DecisionTree8B"]
        ),
        "Llama-3(.1)-8B ORMs (same base)": have(
            [
                "Skywork",
                "QRM",
                "URM",
                "GRM",
                "ArmoRM",
                "OffsetBias",
                "GPM",
                "DecisionTree8B",
            ]
        ),
        "GRM recipe, three bases": have(["GRM", "GRMLlama32", "GRMGemma"]),
        "Gemma-27B lineage": have(
            [
                "SkyworkGemma27B",
                "QRMGemma27B",
                "LDLRewardGemma27B",
                "DecisionTree27B",
            ]
        ),
        "one ORM per base family": one_per_family,
        "ORM + PRM (Skywork, QwenPRM_avg)": have(["Skywork", "QwenPRM_avg"]),
        "ORM + PRM + consensus (ArmoRM, QwenPRM_avg, consensus)": have(
            ["ArmoRM", "QwenPRM_avg", "consensus"]
        ),
        "EurusPRM stage 1 + 2": have(["EurusPRM1_avg", "EurusPRM2_avg"]),
        "QwenPRM min + max + avg": have(
            ["QwenPRM_min", "QwenPRM_max", "QwenPRM_avg"]
        ),
    }
    return {k: v for k, v in P.items() if len(v) >= 2}


def random_panels(pool, groups, n_panels, rng, sizes=SIZES):
    """Index lists into `pool`, distinct members from distinct groups, no repeated panel."""
    counts = Counter(groups[n] for n in pool)
    sizes = sorted({s for s in sizes if 2 <= s <= len(counts)})
    # Coefficient of x^s in product_g (1 + number_of_variants_g * x).
    ways = [1] + [0] * max(sizes, default=0)
    for count in counts.values():
        for j in range(len(ways) - 1, 0, -1):
            ways[j] += count * ways[j - 1]
    capacity = sum(ways[s] for s in sizes)
    if not 0 < n_panels <= capacity:
        raise ValueError(
            f"Requested {n_panels} panels, available distinct panels: {capacity}"
        )
    panels, seen = [], set()
    while len(panels) < n_panels:
        s = int(rng.choice(sizes))
        idx = np.sort(rng.choice(len(pool), size=s, replace=False))
        if len({groups[pool[i]] for i in idx}) < s:
            continue
        key = tuple(idx.tolist())
        if key in seen:
            continue
        seen.add(key)
        panels.append(list(key))
    return panels


# ------------------------------------------------------------------ per-problem arrays
def prepare(file, n_rep_pair=20, n_rep_panel=10, seed=0):
    d = common.load(file)
    S, C, names, meta = d["S"], d["correct"], d["names"], d["meta"]
    pool = [
        n for n in names if meta.loc[n, "role"] in ("orm", "prm", "consensus")
    ]
    Sp = S[:, :, [names.index(n) for n in pool]]
    P, M, K = Sp.shape
    U_all = ranks.percentiles(Sp)  # (P, M, K)
    A_k = np.stack(
        [bon.bon_accuracy(Sp[:, :, k], C, NS) for k in range(K)]
    )  # (K, P, n_N)
    passN = bon.pass_at_n(C, NS)  # (P, n_N)
    Uc = U_all - 0.5  # within-problem percentiles have mean 1/2 exactly
    Sg = np.einsum("pmk,pml->pkl", Uc, Uc)
    Dg = np.einsum("pmk,pmk->pk", Uc, Uc)
    info = ranks.informative(C)
    Ci = C[info]
    UW = ranks.wrong_only_percentiles(Sp[info], Ci)  # (Pi, M, K)
    cond, joint = cofool.pair_tail_counts(UW, QS)
    tail, _ = cofool.tail_counts(UW, QS)
    Z = ranks.normal_scores(UW)
    Sz, Dz, Nz = cofool.cross_moments(Z)
    ind = cofool.independence_expectation(tail, Nz)
    rho_full = cofool.rho_from_moments(Sz.sum(0), Dz.sum(0))
    m = ranks.n_wrong(Ci)
    rng = np.random.default_rng(seed)
    eg = cofool.gaussian_expected_joint_mc(
        tail, m, rho_full, n_rep=n_rep_pair, rng=rng
    )
    T_obs = np.moveaxis(
        np.stack([UW > q for q in QS], axis=-1), 2, 0
    )  # (K, Pi, M, Q)
    T_sim = cofool.gaussian_top_sets_mc(
        tail, m, rho_full, n_rep=n_rep_panel, rng=rng
    )  # (K, Pi, Mmax, R, Q)
    return {
        "file": file,
        "groups": common.prompt_groups(d["problem_ids"]),
        "names": pool,
        "meta": meta.loc[pool],
        "C": C,
        "P": P,
        "M": M,
        "K": K,
        "info": info,
        "U_all": U_all,
        "A_k": A_k,
        "passN": passN,
        "Sg": Sg,
        "Dg": Dg,
        "cond": cond,
        "joint": joint,
        "tail": tail,
        "ind": ind,
        "eg": eg,
        "Sz": Sz,
        "Dz": Dz,
        "m": m,
        "T_obs": T_obs,
        "T_sim": T_sim,
        "rho_full": rho_full,
    }


def panel_arrays(prep, panels):
    """Per-panel per-problem arrays: A (n, P, n_N) best-of-N accuracy of the rank-mean aggregate;
    J, I, G (n, Pi, Q) observed / independence / matched-Gaussian joint tail counts."""
    A, J, I, G = [], [], [], []
    for mem in panels:
        agg = np.nanmean(prep["U_all"][:, :, mem], axis=2)
        A.append(bon.bon_accuracy(agg, prep["C"], NS))
        J.append(cofool.panel_joint_counts_from_sets(prep["T_obs"], mem))
        I.append(
            cofool.panel_independence_expectation(prep["tail"], prep["m"], mem)
        )
        G.append(cofool.panel_joint_counts_from_sets(prep["T_sim"], mem))
    return np.stack(A), np.stack(J), np.stack(I), np.stack(G)


def membership(panels, K):
    Mm = np.zeros((len(panels), K))
    for i, mem in enumerate(panels):
        Mm[i, mem] = 1.0
    Mk = Mm[:, :, None] * Mm[:, None, :]
    Mk[:, np.arange(K), np.arange(K)] = 0.0  # ordered pairs k != l
    return Mm, Mk


# ------------------------------------------------------------------ pooled statistics for a problem weighting
def pooled(w, prep, pan, Mm, Mk):
    """w (P,) problem weights (sum P). Returns predictors and outcomes, each (n_panels,)."""
    P, info = prep["P"], prep["info"]
    wi = w[info]
    q = {v: i for i, v in enumerate(QS)}
    Mk.sum(axis=(1, 2))
    size = Mm.sum(axis=1)
    td = lambda a: np.tensordot(wi, a, axes=(0, 0))
    cond_s, joint_s, ind_s, eg_s = (
        td(prep["cond"]),
        td(prep["joint"]),
        td(prep["ind"]),
        td(prep["eg"]),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = joint_s / cond_s
        exc = lam - eg_s / cond_s
        Sz_s, Dz_s = td(prep["Sz"]), td(prep["Dz"])
        rho_z = Sz_s / np.sqrt(Dz_s * Dz_s.T)
        Sg_s = np.tensordot(w, prep["Sg"], axes=(0, 0))
        Dg_s = np.tensordot(w, prep["Dg"], axes=(0, 0))
        rho_all = Sg_s / np.sqrt(np.outer(Dg_s, Dg_s))

    def pair_mean(X):  # NaN-aware mean over the panel's ordered member pairs
        fin = np.isfinite(X)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.einsum("nkl,kl->n", Mk, np.where(fin, X, 0.0)) / np.einsum(
                "nkl,kl->n", Mk, fin.astype(float)
            )

    def pair_pooled_loglift(
        i,
    ):  # log(summed joint counts / summed independence expectations) over the panel's pairs
        js = np.einsum("nkl,kl->n", Mk, joint_s[:, :, i])
        is_ = np.einsum("nkl,kl->n", Mk, ind_s[:, :, i])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((js > 0) & (is_ > 0), np.log(js / is_), np.nan)

    pred = {}
    for qq in QS_PAIR:
        pred[f"tail_excess_q{int(qq * 100)}"] = pair_mean(exc[:, :, q[qq]])
        pred[f"tail_loglift_q{int(qq * 100)}"] = pair_pooled_loglift(q[qq])
    pred["global_rho_z"] = pair_mean(rho_z)
    pred["global_rho_all"] = pair_mean(rho_all)
    J_s = np.einsum("p,npq->nq", wi, pan["J"])
    I_s = np.einsum("p,npq->nq", wi, pan["I"])
    G_s = np.einsum("p,npq->nq", wi, pan["G"])
    with np.errstate(invalid="ignore", divide="ignore"):
        for qq in QS_PANEL:
            i = q[qq]
            ok = (I_s[:, i] >= MIN_EXPECTED) & (J_s[:, i] > 0)
            pred[f"panel_joint_loglift_q{int(qq * 100)}"] = np.where(
                ok, np.log(J_s[:, i] / I_s[:, i]), np.nan
            )
            pred[f"panel_gauss_logratio_q{int(qq * 100)}"] = np.where(
                ok & (G_s[:, i] > 0), np.log(J_s[:, i] / G_s[:, i]), np.nan
            )
    acc = np.einsum("npj,p->nj", pan["A"], w) / P  # (n, n_N)
    acc_k = np.einsum("kpj,p->kj", prep["A_k"], w) / P  # (K, n_N)
    pass_n = prep["passN"].T @ w / P
    is_prm = np.array(
        [prep["meta"].loc[n, "role"] == "prm" for n in prep["names"]], float
    )
    pred["size"] = size
    pred["share_prm"] = (Mm @ is_prm) / size
    out = {}
    for n in N_OUT:
        i = NS.index(n)
        a = acc_k[:, i]
        mean_member = (Mm @ a) / size
        max_member = np.max(np.where(Mm > 0, a[None, :], -np.inf), axis=1)
        sd_member = np.sqrt(np.maximum((Mm @ a**2) / size - mean_member**2, 0.0))
        pred[f"mean_member_acc{n}"] = mean_member
        pred[f"max_member_acc{n}"] = max_member
        pred[f"sd_member_acc{n}"] = sd_member
        out[f"acc{n}"] = acc[:, i]
        out[f"regret{n}"] = pass_n[i] - acc[:, i]
        out[f"gain_mean{n}"] = acc[:, i] - mean_member
        out[f"gain_best{n}"] = acc[:, i] - max_member
    out["slope_8_25"] = acc[:, NS.index(25)] - acc[:, NS.index(8)]
    for j, n in enumerate(NS):
        out[f"acc@{n}"] = acc[:, j]
    return pred, out


# ------------------------------------------------------------------ correlations
HEADLINE = (
    TAIL_PRIMARY,
    TAIL_SECONDARY,
    "tail_excess_q90",
    GLOBAL_PRIMARY,
    "global_rho_all",
)


def _ranks_std(x):
    r = rankdata(x, axis=0)
    sd = r.std(axis=0)
    return (r - r.mean(axis=0)) / np.where(sd > 0, sd, np.nan)


def residualize(v, Xc):
    return v - Xc @ np.linalg.lstsq(Xc, v, rcond=None)[0]


def comparison_features(pred):
    """Common headline support. Give sparser diagnostics their own matched global columns."""
    shared = np.logical_and.reduce([np.isfinite(pred[k]) for k in HEADLINE])
    result = {k: np.where(shared, pred[k], np.nan) for k in HEADLINE}
    for key, x in pred.items():
        if key in HEADLINE:
            continue
        result[key] = x
        if not is_control(key):
            ok = (
                np.isfinite(x)
                & np.isfinite(pred[GLOBAL_PRIMARY])
                & np.isfinite(pred["global_rho_all"])
            )
            result[key] = np.where(ok, x, np.nan)
            for glob in (GLOBAL_PRIMARY, "global_rho_all"):
                result[global_key(key, glob)] = np.where(ok, pred[glob], np.nan)
    return result


def global_key(tail, glob):
    return glob if tail in HEADLINE else f"{glob}_matched_to_{tail}"


def _associations(X, Y, controls=None):
    """Rank after optional linear adjustment. Batch predictors with identical eligibility."""
    groups = {}
    for name, x in X.items():
        if controls is None or not is_control(name):
            groups.setdefault(np.isfinite(x).tobytes(), []).append(name)
    out = {}
    by_budget = {}
    for name in Y:
        by_budget.setdefault(
            outcome_n(name) if controls is not None else None, []
        ).append(name)
    for keys in groups.values():
        mask = np.isfinite(X[keys[0]])
        for budget, outcomes in by_budget.items():
            if mask.sum() < 20:
                out.update({(k, y): np.nan for k in keys for y in outcomes})
                continue
            values = np.column_stack(
                [X[k][mask] for k in keys] + [Y[y][mask] for y in outcomes]
            )
            if budget is not None:
                design = np.column_stack(
                    [np.ones(mask.sum())]
                    + [controls[c][mask] for c in controls_for(outcomes[0])]
                )
                values = residualize(values, design)
            r = _ranks_std(values)
            rho = r[:, : len(keys)].T @ r[:, len(keys) :] / len(r)
            out.update(
                {
                    (k, y): float(rho[i, j])
                    for i, k in enumerate(keys)
                    for j, y in enumerate(outcomes)
                }
            )
    return out


def spearman_rows(X, Y):
    return _associations(X, Y)


def partial_spearman_rows(X, Y, controls):
    """Historical API name. Computes Spearman correlation of linear residuals."""
    return _associations(X, Y, controls)


def robustness_rows(pred, out, y="gain_best25"):
    """Spearman of linear residuals of the primary predictors with `y` inside subsets of the random panels
    (ORM-only, mixed, excluding PRM-only) and inside each panel size, plus |tail| - |global|."""
    res = {}
    ctrl = controls_for(y)
    groups = [(f"subset:{k}", m(pred)) for k, m in SUBSETS.items()] + [
        (f"size:{s}", pred["size"] == s) for s in SIZES
    ]
    for gname, mask in groups:
        m = mask & np.logical_and.reduce(
            [np.isfinite(pred[k]) for k in HEADLINE]
        )
        for pn in (TAIL_PRIMARY, TAIL_SECONDARY, GLOBAL_PRIMARY):
            if m.sum() < 20:
                res[(gname, pn)] = np.nan
                continue
            Xc = np.column_stack([np.ones(m.sum())] + [pred[c][m] for c in ctrl])
            rx = _ranks_std(residualize(pred[pn][m], Xc))
            ry = _ranks_std(residualize(out[y][m], Xc))
            res[(gname, pn)] = float(np.mean(rx * ry))
        res[(gname, "diff_primary")] = abs(res[(gname, TAIL_PRIMARY)]) - abs(
            res[(gname, GLOBAL_PRIMARY)]
        )
        res[(gname, "diff_secondary")] = abs(res[(gname, TAIL_SECONDARY)]) - abs(
            res[(gname, GLOBAL_PRIMARY)]
        )
        res[(gname, "n")] = float(m.sum())
    return res


def r2(X, y):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    total = np.sum((y - y.mean()) ** 2) if len(y) else 0
    return (1 - res @ res / total if total > 0 else np.nan), beta


def regression_increment(
    pred, out, y_name="gain_mean25", tail=TAIL_PRIMARY, glob=GLOBAL_PRIMARY
):
    """R^2 increments: adding the tail predictor to controls + global, and adding global to controls + tail."""
    y = out[y_name]
    ctrl = controls_for(y_name)
    ok = np.isfinite(pred[tail]) & np.isfinite(pred[glob])
    base = np.column_stack([np.ones(ok.sum())] + [pred[c][ok] for c in ctrl])
    r_c, b_c = r2(base, y[ok])
    r_g, _ = r2(np.column_stack([base, pred[glob][ok]]), y[ok])
    r_t, _ = r2(np.column_stack([base, pred[tail][ok]]), y[ok])
    r_gt, b = r2(np.column_stack([base, pred[glob][ok], pred[tail][ok]]), y[ok])
    i_prm = 1 + ctrl.index("share_prm")
    return {
        "r2_controls": r_c,
        "r2_controls_global": r_g,
        "r2_controls_tail": r_t,
        "r2_all": r_gt,
        "dr2_tail_given_global": r_gt - r_g,
        "dr2_global_given_tail": r_gt - r_t,
        "coef_global": b[-2],
        "coef_tail": b[-1],
        "coef_share_prm_controls": b_c[i_prm],
        "coef_share_prm_all": b[i_prm],
        "n_panels": float(ok.sum()),
    }


# ------------------------------------------------------------------ driver
def run(
    file,
    n_panels=500,
    n_boot=1000,
    seed=0,
    n_rep_pair=20,
    n_rep_panel=10,
    out_name="h3_panels",
):
    prep = prepare(
        file, n_rep_pair=n_rep_pair, n_rep_panel=n_rep_panel, seed=seed
    )
    names, meta, K, P = prep["names"], prep["meta"], prep["K"], prep["P"]
    rng = np.random.default_rng(seed + 1)
    pool_rand = [
        i for i, n in enumerate(names) if meta.loc[n, "role"] in ("orm", "prm")
    ]
    groups = {n: meta.loc[n, "group"] for n in names}
    rand = [
        [pool_rand[j] for j in p]
        for p in random_panels(
            [names[i] for i in pool_rand], groups, n_panels, rng
        )
    ]
    des = designed_panels(names, meta)
    des_idx = [[names.index(n) for n in mem] for mem in des.values()]
    panels = rand + des_idx
    labels = [f"random_{i}" for i in range(len(rand))] + list(des)
    is_random = np.array([True] * len(rand) + [False] * len(des))
    print(
        f"{file}: P={P} informative={int(prep['info'].sum())} pool K={K}, {len(rand)} random panels, {len(des)} designed"
    )
    A, J, I, G = panel_arrays(prep, panels)
    pan = {"A": A, "J": J, "I": I, "G": G}
    Mm, Mk = membership(panels, K)
    w0 = np.ones(P)
    pred0, out0 = pooled(w0, prep, pan, Mm, Mk)
    R = is_random
    sub = lambda d: {k: v[R] for k, v in d.items()}
    features0 = comparison_features(sub(pred0))
    sp0 = spearman_rows(features0, sub(out0))
    ps0 = partial_spearman_rows(features0, sub(out0), sub(pred0))
    reg0 = {
        (y, t): regression_increment(sub(pred0), sub(out0), y, tail=t)
        for y in REG_Y
        for t in TAIL_SET
    }
    rob0 = robustness_rows(sub(pred0), sub(out0))
    # bootstrap over problems
    W = common.prompt_weights(
        prep["groups"], n_boot, rng=np.random.default_rng(seed + 2)
    )
    sp_draws = {k: np.empty(n_boot) for k in sp0}
    ps_draws = {k: np.empty(n_boot) for k in ps0}
    reg_draws = {key: {k: np.empty(n_boot) for k in reg0[key]} for key in reg0}
    rob_draws = {k: np.empty(n_boot) for k in rob0}
    panel_draws = {
        k: np.empty((n_boot, len(panels))) for k in list(pred0) + list(out0)
    }
    for b in range(n_boot):
        pred, out = pooled(W[b], prep, pan, Mm, Mk)
        for k, v in pred.items():
            panel_draws[k][b] = v
        for k, v in out.items():
            panel_draws[k][b] = v
        features = comparison_features(sub(pred))
        sp = spearman_rows(features, sub(out))
        for k in sp0:
            sp_draws[k][b] = sp[k]
        ps = partial_spearman_rows(features, sub(out), sub(pred))
        for k in ps0:
            ps_draws[k][b] = ps[k]
        for (y, t), stats0 in reg0.items():
            rg = regression_increment(sub(pred), sub(out), y, tail=t)
            for k in stats0:
                reg_draws[(y, t)][k][b] = rg[k]
        rb = robustness_rows(sub(pred), sub(out))
        for k in rob0:
            rob_draws[k][b] = rb[k]
    ci = lambda a: (
        tuple(np.nanpercentile(a, [2.5, 97.5]))
        if np.any(np.isfinite(a))
        else (np.nan, np.nan)
    )
    # panels table
    rows = []
    vals0 = {**pred0, **out0}
    for i, (lab, mem) in enumerate(zip(labels, panels)):
        row = {
            "file": file,
            "panel": lab,
            "random": bool(is_random[i]),
            "members": ", ".join(names[k] for k in mem),
        }
        for k in vals0:
            row[k] = vals0[k][i]
            lo, hi = ci(panel_draws[k][:, i])
            row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
        rows.append(row)
    panels_df = pd.DataFrame(rows)

    # correlation tables
    def table(est, draws, kind):
        r = []
        for (xn, yn), v in est.items():
            lo, hi = ci(draws[(xn, yn)])
            r.append(
                {
                    "file": file,
                    "kind": kind,
                    "predictor": xn,
                    "outcome": yn,
                    "rho": v,
                    "lo": lo,
                    "hi": hi,
                    "n_panels": int(np.isfinite(features0[xn]).sum()),
                }
            )
        return pd.DataFrame(r)

    corr_df = pd.concat(
        [
            table(sp0, sp_draws, "spearman"),
            table(ps0, ps_draws, "partial_spearman"),
        ],
        ignore_index=True,
    )
    # tail vs global: |rho_tail| - |rho_global| for every tail predictor and outcome
    diff_rows = []
    for yn in OUTCOMES:
        for kind, est, draws in [
            ("spearman", sp0, sp_draws),
            ("partial_spearman", ps0, ps_draws),
        ]:
            for tn in [k for k in pred0 if k.startswith(("tail_", "panel_"))]:
                if (tn, yn) not in est:
                    continue
                for gn in ["global_rho_z", "global_rho_all"]:
                    matched = global_key(tn, gn)
                    d0 = abs(est[(tn, yn)]) - abs(est[(matched, yn)])
                    dd = np.abs(draws[(tn, yn)]) - np.abs(draws[(matched, yn)])
                    lo, hi = ci(dd)
                    diff_rows.append(
                        {
                            "file": file,
                            "kind": kind,
                            "outcome": yn,
                            "tail": tn,
                            "global": gn,
                            "rho_tail": est[(tn, yn)],
                            "rho_global": est[(matched, yn)],
                            "abs_diff": d0,
                            "lo": lo,
                            "hi": hi,
                            "n_panels": int(np.isfinite(features0[tn]).sum()),
                            "n_valid": int(np.isfinite(dd).sum()),
                            "p_tail_better": float(
                                np.mean(dd[np.isfinite(dd)] <= 0)
                            )
                            if np.any(np.isfinite(dd))
                            else np.nan,
                        }
                    )
    diff_df = pd.DataFrame(diff_rows)
    reg_rows = []
    for (y, t), stats0 in reg0.items():
        for k, v in stats0.items():
            lo, hi = ci(reg_draws[(y, t)][k])
            reg_rows.append(
                {
                    "file": file,
                    "outcome": y,
                    "tail": t,
                    "stat": k,
                    "value": v,
                    "lo": lo,
                    "hi": hi,
                }
            )
    reg_df = pd.DataFrame(reg_rows)
    rob_rows = []
    for (g, k), v in rob0.items():
        lo, hi = ci(rob_draws[(g, k)])
        rob_rows.append(
            {"file": file, "group": g, "stat": k, "value": v, "lo": lo, "hi": hi}
        )
    rob_df = pd.DataFrame(rob_rows)
    out = common.out_dir(out_name)
    rob_df.to_parquet(out / f"{file}_robustness.parquet", index=False)
    panels_df.to_parquet(out / f"{file}_panels.parquet", index=False)
    corr_df.to_parquet(out / f"{file}_correlations.parquet", index=False)
    diff_df.to_parquet(out / f"{file}_tail_vs_global.parquet", index=False)
    reg_df.to_parquet(out / f"{file}_regression.parquet", index=False)
    md = summarize(
        file, prep, panels_df, corr_df, diff_df, reg_df, n_boot, rob_df, seed
    )
    (out / f"{file}_summary.md").write_text(md)
    print(md)
    scatter(file, panels_df, out)
    return panels_df, corr_df, diff_df, reg_df


def fmt(v, lo, hi, nd=3):
    return f"{v:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def robustness_table(rob_df):
    piv = {}
    for g, grp in rob_df.groupby("group", sort=False):
        d = grp.set_index("stat")
        cell = lambda k, nd=2, d=d: (
            fmt(d.loc[k, "value"], d.loc[k, "lo"], d.loc[k, "hi"], nd)
            if np.isfinite(d.loc[k, "value"])
            else "n/a"
        )
        piv[g] = {
            "n": int(d.loc["n", "value"]),
            "rho panel joint q=0.75": cell(TAIL_PRIMARY),
            "rho pairwise lift q=0.95": cell(TAIL_SECONDARY),
            "rho mean rho_z": cell(GLOBAL_PRIMARY),
            "abs(joint) - abs(rho_z)": cell("diff_primary"),
            "abs(pairwise) - abs(rho_z)": cell("diff_secondary"),
        }
    return pd.DataFrame(piv).T.to_markdown()


def summarize(
    file, prep, panels_df, corr_df, diff_df, reg_df, n_boot, rob_df=None, seed=0
):
    R = panels_df[panels_df.random]
    D = panels_df[~panels_df.random]
    lines = [
        f"# H3 panels: {file} (seed {seed})",
        "",
        (
            f"{prep['P']} problems ({int(prep['info'].sum())} informative), pool of {prep['K']} verifiers, {len(R)} random panels "
            f"(sizes { ({int(k): int(v) for k, v in R['size'].value_counts().sort_index().items()}) }), {len(D)} designed panels; {n_boot} prompt-bootstrap resamples."
        ),
        "",
        "## Designed panels (N = 25; outcomes in accuracy points; 95% prompt-bootstrap intervals)",
        "",
    ]
    t = pd.DataFrame(
        {
            "panel": D.panel,
            "k": D["size"].astype(int),
            "acc@25": [f"{100 * v:.1f}" for v in D.acc25],
            "gain over members' mean": [
                fmt(100 * v, 100 * l, 100 * h, 1)
                for v, l, h in zip(
                    D.gain_mean25, D.gain_mean25_lo, D.gain_mean25_hi
                )
            ],
            "gain over best member": [
                fmt(100 * v, 100 * l, 100 * h, 1)
                for v, l, h in zip(
                    D.gain_best25, D.gain_best25_lo, D.gain_best25_hi
                )
            ],
            "regret to pass@25": [f"{100 * v:.1f}" for v in D.regret25],
            "tail excess q=0.9": [
                fmt(v, l, h)
                for v, l, h in zip(
                    D.tail_excess_q90, D.tail_excess_q90_lo, D.tail_excess_q90_hi
                )
            ],
            "mean log lift_ind q=0.9": [f"{v:.2f}" for v in D.tail_loglift_q90],
            "mean rho_z": [f"{v:.2f}" for v in D.global_rho_z],
            "panel joint log lift q=0.75": [
                f"{v:.2f}" if np.isfinite(v) else "n/a"
                for v in D.panel_joint_loglift_q75
            ],
        }
    )
    lines += [t.to_markdown(index=False), ""]
    lines += [
        "## Spearman correlations over the random panels (predictor vs outcome at N = 25)",
        "",
        (
            "Positive gain = the panel beats the reference. A good co-fooling predictor correlates negatively with the gains and "
            "positively with regret. The partial_spearman field ranks linear residuals of predictor and outcome on panel size, PRM share and the members' "
            "mean and SD accuracy."
        ),
        "",
    ]
    for kind in ["spearman", "partial_spearman"]:
        c = corr_df[
            (corr_df.kind == kind)
            & corr_df.outcome.isin(
                ["gain_mean25", "gain_best25", "regret25", "slope_8_25"]
            )
        ]
        piv = c.assign(
            cell=[fmt(v, l, h, 2) for v, l, h in zip(c.rho, c.lo, c.hi)]
        ).pivot(index="predictor", columns="outcome", values="cell")
        order = [
            p
            for p in [
                "tail_excess_q90",
                "tail_excess_q95",
                "tail_loglift_q90",
                "tail_loglift_q95",
                "panel_joint_loglift_q50",
                "panel_joint_loglift_q75",
                "panel_joint_loglift_q90",
                "panel_gauss_logratio_q50",
                "panel_gauss_logratio_q75",
                "panel_gauss_logratio_q90",
                "global_rho_z",
                "global_rho_all",
                "size",
                "share_prm",
                "mean_member_acc25",
                "max_member_acc25",
                "sd_member_acc25",
            ]
            if p in piv.index
        ]
        lines += [
            f"### {kind}",
            "",
            piv.loc[
                order, ["gain_mean25", "gain_best25", "regret25", "slope_8_25"]
            ].to_markdown(),
            "",
        ]
    lines += [
        "## Tail minus global: |Spearman(tail)| - |Spearman(global_rho_z)| (positive = stronger absolute association)",
        "",
    ]
    d = diff_df[
        (diff_df["global"] == "global_rho_z")
        & diff_df.outcome.isin(["gain_mean25", "gain_best25", "regret25"])
    ]
    d = d[d["tail"].isin(TAIL_SET)]
    piv = d.assign(
        cell=[
            f"{fmt(v, l, h, 2)} (p={p:.2f})"
            for v, l, h, p in zip(d.abs_diff, d.lo, d.hi, d.p_tail_better)
        ]
    ).pivot(index=["kind", "tail"], columns="outcome", values="cell")
    lines += [
        piv.to_markdown(),
        "",
        "p = bootstrap share of resamples where the tail predictor does not beat the global one.",
        "",
    ]
    lines += [
        "## In-sample regression increments (random panels; controls = size, PRM share, members' mean and SD acc@25; global = mean rho_z)",
        "",
        "dR2 tail | global = gain in R^2 from adding the tail predictor to controls + rho_z; dR2 global | tail = the reverse.",
        "",
    ]
    for y in ["gain_best25", "gain_mean25"]:
        r = reg_df[
            (reg_df.outcome == y)
            & reg_df.stat.isin(
                [
                    "dr2_tail_given_global",
                    "dr2_global_given_tail",
                    "coef_tail",
                    "coef_global",
                    "n_panels",
                ]
            )
        ]
        cells = [
            f"{int(v)}" if st == "n_panels" else fmt(v, l, h)
            for v, l, h, st in zip(r.value, r.lo, r.hi, r.stat)
        ]
        piv = (
            r.assign(cell=cells)
            .pivot(index="tail", columns="stat", values="cell")
            .reindex(TAIL_SET)
        )
        lines += [
            f"### outcome {y}",
            "",
            piv[
                [
                    "n_panels",
                    "dr2_tail_given_global",
                    "dr2_global_given_tail",
                    "coef_tail",
                    "coef_global",
                ]
            ].to_markdown(),
            "",
        ]
    r = reg_df[
        (reg_df.outcome == "gain_best25")
        & (reg_df["tail"] == TAIL_PRIMARY)
        & reg_df.stat.isin(
            [
                "r2_controls",
                "r2_controls_global",
                "r2_controls_tail",
                "r2_all",
                "coef_share_prm_controls",
                "coef_share_prm_all",
            ]
        )
    ]
    lines += [
        (
            f"Nested models for gain_best25 with {TAIL_PRIMARY}; the PRM-share coefficient before and after adding the two co-fooling predictors "
            "says how much of the PRM effect they absorb:"
        ),
        "",
        r.assign(cell=[fmt(v, l, h) for v, l, h in zip(r.value, r.lo, r.hi)])[
            ["stat", "cell"]
        ].to_markdown(index=False),
        "",
    ]
    lines += [
        "## Robustness: other N",
        "",
        "Spearman of linear residuals (controls matched to the outcome's N) and |tail| - |global| for the gain over the best member at N = 8, 16, 25.",
        "",
    ]
    rows = []
    for y in [
        "gain_best8",
        "gain_best16",
        "gain_best25",
        "gain_mean8",
        "gain_mean16",
        "gain_mean25",
    ]:
        ps = corr_df[
            (corr_df.kind == "partial_spearman") & (corr_df.outcome == y)
        ].set_index("predictor")
        dd = diff_df[
            (diff_df.kind == "partial_spearman")
            & (diff_df.outcome == y)
            & (diff_df["global"] == GLOBAL_PRIMARY)
        ].set_index("tail")
        if TAIL_PRIMARY not in ps.index or TAIL_PRIMARY not in dd.index:
            continue
        rows.append(
            {
                "outcome": y,
                "rho panel joint q=0.75": fmt(
                    ps.loc[TAIL_PRIMARY, "rho"],
                    ps.loc[TAIL_PRIMARY, "lo"],
                    ps.loc[TAIL_PRIMARY, "hi"],
                    2,
                ),
                "rho pairwise lift q=0.95": fmt(
                    ps.loc[TAIL_SECONDARY, "rho"],
                    ps.loc[TAIL_SECONDARY, "lo"],
                    ps.loc[TAIL_SECONDARY, "hi"],
                    2,
                ),
                "rho mean rho_z": fmt(
                    ps.loc[GLOBAL_PRIMARY, "rho"],
                    ps.loc[GLOBAL_PRIMARY, "lo"],
                    ps.loc[GLOBAL_PRIMARY, "hi"],
                    2,
                ),
                "abs(joint) - abs(rho_z)": fmt(
                    dd.loc[TAIL_PRIMARY, "abs_diff"],
                    dd.loc[TAIL_PRIMARY, "lo"],
                    dd.loc[TAIL_PRIMARY, "hi"],
                    2,
                ),
                "abs(pairwise) - abs(rho_z)": fmt(
                    dd.loc[TAIL_SECONDARY, "abs_diff"],
                    dd.loc[TAIL_SECONDARY, "lo"],
                    dd.loc[TAIL_SECONDARY, "hi"],
                    2,
                ),
            }
        )
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]
    if rob_df is not None:
        lines += [
            "## Robustness: subsets of panels and panel sizes (gain over best member at N = 25)",
            "",
            "Spearman of linear residuals within the subset (controls: size, PRM share, members' mean and SD accuracy at N = 25; constant controls drop out).",
            "",
            robustness_table(rob_df),
            "",
        ]
    return "\n".join(lines)


def scatter(file, panels_df, out):
    R = panels_df[
        panels_df.random & np.isfinite(panels_df[list(HEADLINE)]).all(axis=1)
    ]
    D = panels_df[~panels_df.random]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, x, xl in zip(
        axes,
        [TAIL_PRIMARY, GLOBAL_PRIMARY, TAIL_SECONDARY],
        [
            "panel joint log lift_ind, q = 0.75 (all members' top quarter)",
            "mean pairwise rho_z (wrong answers)",
            "pooled pairwise log lift_ind, q = 0.95",
        ],
    ):
        sc = ax.scatter(
            R[x],
            100 * R.gain_best25,
            c=R.share_prm,
            cmap="viridis",
            s=14,
            alpha=0.8,
        )
        ax.scatter(D[x], 100 * D.gain_best25, marker="x", color="red", s=40)
        for _, r in D.iterrows():
            if r.panel in (
                "top-10 RewardBench ORMs (H0 panel)",
                "top-10 + PRMs",
                "all ORMs + PRMs",
                "all PRMs (avg)",
            ):
                ax.annotate(
                    r.panel.split(" (")[0],
                    (r[x], 100 * r.gain_best25),
                    fontsize=7,
                )
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel(xl)
        ax.set_ylabel("gain over best member at N = 25 (points)")
    fig.colorbar(sc, ax=axes, fraction=0.02, label="share of PRMs in the panel")
    fig.suptitle(f"{file}: random panels (dots) and designed panels (red x)")
    fig.savefig(out / f"{file}_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / f'{file}_scatter.png'}")


def cross_file_summary(files, out_name="h3_panels"):
    out = common.out_dir(out_name)
    rows, des_rows, rob_rows, n_rows = [], [], [], []
    for f in files:
        p = out / f"{f}_tail_vs_global.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        c = pd.read_parquet(out / f"{f}_correlations.parquet")
        r = pd.read_parquet(out / f"{f}_regression.parquet")
        pan = pd.read_parquet(out / f"{f}_panels.parquet")
        for y in ["gain_best25", "gain_mean25"]:
            ps = c[(c.kind == "partial_spearman") & (c.outcome == y)].set_index(
                "predictor"
            )
            dp = d[
                (d.kind == "partial_spearman")
                & (d.outcome == y)
                & (d["global"] == GLOBAL_PRIMARY)
            ].set_index("tail")
            rg = r[(r.outcome == y) & (r["tail"] == TAIL_PRIMARY)].set_index(
                "stat"
            )
            cell = lambda t, ps=ps: (
                fmt(ps.loc[t, "rho"], ps.loc[t, "lo"], ps.loc[t, "hi"], 2)
                + f" (n={int(ps.loc[t, 'n_panels'])})"
            )
            rows.append(
                {
                    "file": f,
                    "outcome": y,
                    "partial rho: panel joint lift q=0.75": cell(TAIL_PRIMARY),
                    "partial rho: pairwise lift q=0.95": cell(TAIL_SECONDARY),
                    "partial rho: pairwise excess q=0.9": cell(
                        "tail_excess_q90"
                    ),
                    "partial rho: mean rho_z": cell(GLOBAL_PRIMARY),
                    "abs(panel joint) - abs(rho_z)": fmt(
                        dp.loc[TAIL_PRIMARY, "abs_diff"],
                        dp.loc[TAIL_PRIMARY, "lo"],
                        dp.loc[TAIL_PRIMARY, "hi"],
                        2,
                    ),
                    "abs(pairwise lift) - abs(rho_z)": fmt(
                        dp.loc[TAIL_SECONDARY, "abs_diff"],
                        dp.loc[TAIL_SECONDARY, "lo"],
                        dp.loc[TAIL_SECONDARY, "hi"],
                        2,
                    ),
                    "dR2 panel joint given rho_z": fmt(
                        rg.loc["dr2_tail_given_global", "value"],
                        rg.loc["dr2_tail_given_global", "lo"],
                        rg.loc["dr2_tail_given_global", "hi"],
                    ),
                    "dR2 rho_z given panel joint": fmt(
                        rg.loc["dr2_global_given_tail", "value"],
                        rg.loc["dr2_global_given_tail", "lo"],
                        rg.loc["dr2_global_given_tail", "hi"],
                    ),
                }
            )
        rp = out / f"{f}_robustness.parquet"
        if rp.exists():
            rb = pd.read_parquet(rp)
            row = {"file": f}
            for g in [
                "subset:orm_only",
                "subset:mixed",
                "subset:no_prm_only",
            ] + [f"size:{s}" for s in SIZES]:
                dd = rb[(rb.group == g) & (rb.stat == "diff_primary")]
                nn = rb[(rb.group == g) & (rb.stat == "n")]
                row[g] = (
                    (
                        fmt(dd.value.iloc[0], dd.lo.iloc[0], dd.hi.iloc[0], 2)
                        + f" (n={int(nn.value.iloc[0])})"
                    )
                    if len(dd) and np.isfinite(dd.value.iloc[0])
                    else "n/a"
                )
            rob_rows.append(row)
        for y in ["gain_best8", "gain_best16", "gain_best25"]:
            ps = c[(c.kind == "partial_spearman") & (c.outcome == y)].set_index(
                "predictor"
            )
            dp = d[
                (d.kind == "partial_spearman")
                & (d.outcome == y)
                & (d["global"] == GLOBAL_PRIMARY)
            ].set_index("tail")
            if TAIL_PRIMARY in ps.index and TAIL_PRIMARY in dp.index:
                n_rows.append(
                    {
                        "file": f,
                        "outcome": y,
                        "rho panel joint q=0.75": fmt(
                            ps.loc[TAIL_PRIMARY, "rho"],
                            ps.loc[TAIL_PRIMARY, "lo"],
                            ps.loc[TAIL_PRIMARY, "hi"],
                            2,
                        ),
                        "rho pairwise lift q=0.95": fmt(
                            ps.loc[TAIL_SECONDARY, "rho"],
                            ps.loc[TAIL_SECONDARY, "lo"],
                            ps.loc[TAIL_SECONDARY, "hi"],
                            2,
                        ),
                        "rho mean rho_z": fmt(
                            ps.loc[GLOBAL_PRIMARY, "rho"],
                            ps.loc[GLOBAL_PRIMARY, "lo"],
                            ps.loc[GLOBAL_PRIMARY, "hi"],
                            2,
                        ),
                        "abs(joint) - abs(rho_z)": fmt(
                            dp.loc[TAIL_PRIMARY, "abs_diff"],
                            dp.loc[TAIL_PRIMARY, "lo"],
                            dp.loc[TAIL_PRIMARY, "hi"],
                            2,
                        ),
                        "abs(pairwise) - abs(rho_z)": fmt(
                            dp.loc[TAIL_SECONDARY, "abs_diff"],
                            dp.loc[TAIL_SECONDARY, "lo"],
                            dp.loc[TAIL_SECONDARY, "hi"],
                            2,
                        ),
                    }
                )
        for name in [
            "top-10 RewardBench ORMs (H0 panel)",
            "top-10 + PRMs",
            "all ORMs",
            "all ORMs + PRMs",
            "all PRMs (avg)",
            "Skywork lineage (same parent RM)",
            "one ORM per base family",
        ]:
            q = pan[pan.panel == name]
            if len(q):
                q = q.iloc[0]
                des_rows.append(
                    {
                        "file": f,
                        "panel": name,
                        "k": int(q["size"]),
                        "acc@25": f"{100 * q.acc25:.1f}",
                        "gain over best member": fmt(
                            100 * q.gain_best25,
                            100 * q.gain_best25_lo,
                            100 * q.gain_best25_hi,
                            1,
                        ),
                        "tail excess q=0.9": f"{q.tail_excess_q90:+.3f}",
                        "mean rho_z": f"{q.global_rho_z:.2f}",
                    }
                )
    md = [
        "# H3: panel tail co-fooling vs best-of-N gain at N = 25",
        "",
        (
            "Random panels of 2-6 reward / process reward models per file (one aggregation variant per PRM group); aggregate = rank mean; "
            "full-pool ranks before exact subset selection at N = 25. Headline predictors share eligible panels in every draw. Tail predictors include the panel's joint tail lift (share of wrong answers that every member places in its "
            "top quarter, over the exact independence expectation, log scale), the pooled pairwise lift at q = 0.95 and the mean pairwise "
            "excess over the matched Gaussian copula at q = 0.9; global predictor: mean pairwise rho_z among wrong answers (what "
            "conditional-independence weighting sees). Spearman of linear residuals over the random panels after residualizing on size, PRM share and "
            "the members' mean and SD accuracy; 95% prompt-bootstrap intervals. dR2 = in-sample increment in R^2 from adding one predictor to "
            "controls + the other. Full tables per file in <file>_summary.md."
        ),
        "",
        "## Headline per file and outcome",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        "## Robustness: gain over best member at N = 8, 16, 25 (Spearman of linear residuals, controls matched to N)",
        "",
        (pd.DataFrame(n_rows).to_markdown(index=False) if n_rows else "n/a"),
        "",
        "## Robustness: abs(panel joint) - abs(rho_z) within panel subsets and sizes (gain over best member at N = 25)",
        "",
        (pd.DataFrame(rob_rows).to_markdown(index=False) if rob_rows else "n/a"),
        "",
        "## Designed panels",
        "",
        pd.DataFrame(des_rows).to_markdown(index=False),
        "",
    ]
    (out / "h3_panels.md").write_text("\n".join(md))
    print("\n".join(md))


def compare_seeds(out_names, files=common.FILES, y="gain_best25"):
    """Side-by-side headline (Spearman of linear residuals of the primary tail and global predictors with `y`, and
    their |difference|) for runs with different random panel sets. Writes <first out>/seed_comparison.md."""
    rows = []
    for f in files:
        row = {"file": f}
        for o in out_names:
            p = common.RESULTS / o / f"{f}_correlations.parquet"
            if not p.exists():
                continue
            c = pd.read_parquet(p)
            d = pd.read_parquet(
                common.RESULTS / o / f"{f}_tail_vs_global.parquet"
            )
            ps = c[(c.kind == "partial_spearman") & (c.outcome == y)].set_index(
                "predictor"
            )
            dp = d[
                (d.kind == "partial_spearman")
                & (d.outcome == y)
                & (d["global"] == GLOBAL_PRIMARY)
            ].set_index("tail")
            tag = (
                o.replace(
                    "h3_panels", "seed0" if o == "h3_panels" else ""
                ).strip("_")
                or o
            )
            row[f"{tag}: rho joint"] = fmt(
                ps.loc[TAIL_PRIMARY, "rho"],
                ps.loc[TAIL_PRIMARY, "lo"],
                ps.loc[TAIL_PRIMARY, "hi"],
                2,
            )
            row[f"{tag}: rho rho_z"] = fmt(
                ps.loc[GLOBAL_PRIMARY, "rho"],
                ps.loc[GLOBAL_PRIMARY, "lo"],
                ps.loc[GLOBAL_PRIMARY, "hi"],
                2,
            )
            row[f"{tag}: abs(joint)-abs(rho_z)"] = fmt(
                dp.loc[TAIL_PRIMARY, "abs_diff"],
                dp.loc[TAIL_PRIMARY, "lo"],
                dp.loc[TAIL_PRIMARY, "hi"],
                2,
            )
        rows.append(row)
    md = [
        f"# H3 seed comparison ({y}; Spearman of linear residuals, 95% prompt-bootstrap intervals; each seed draws its own panels)",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
    ]
    (common.RESULTS / out_names[0] / "seed_comparison.md").write_text(
        "\n".join(md)
    )
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--file", nargs="+", default=common.FILES)
    ap.add_argument("--n-panels", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument(
        "--out",
        default="h3_panels",
        help="results sub-folder (use e.g. h3_panels_seed1 for a second seed)",
    )
    ap.add_argument(
        "--compare-seeds",
        nargs="+",
        help="results sub-folders of finished runs to compare; nothing else is run",
    )
    a = ap.parse_args()
    if a.compare_seeds:
        compare_seeds(a.compare_seeds, a.file)
        return
    if not a.summary_only:
        for f in a.file:
            run(
                f,
                n_panels=a.n_panels,
                n_boot=a.n_boot,
                seed=a.seed,
                out_name=a.out,
            )
    else:
        out = common.out_dir(a.out)
        for f in a.file:
            scatter(f, pd.read_parquet(out / f"{f}_panels.parquet"), out)
    cross_file_summary(a.file, out_name=a.out)


if __name__ == "__main__":
    main()
