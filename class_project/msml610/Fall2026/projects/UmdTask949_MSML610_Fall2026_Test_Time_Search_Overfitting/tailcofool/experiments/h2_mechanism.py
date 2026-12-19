"""H2: does mechanism organize tail co-fooling?

Inputs: the H1 atlas outputs (results/h1_atlas/<file>_pairs.parquet and the problem-bootstrap draws of
excess_matched in <file>_excess_matched_draws.npz). Pair features come from data/metadata.csv.

Primary: pre-registered contrasts (handoff Section 6) as mean excess over the pairs in each contrast
group, with intervals from the problem bootstrap (each replicate re-averages the same pairs' resampled
excess). Secondary: OLS of excess on pair features with file fixed effects, coefficients bootstrapped
over problems the same way. Binary judges: lift grouped by reasoning / family flags.

    python -m tailcofool.experiments.h2_mechanism [--q 0.9]
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..metrics import cofool, ranks
from . import common

DATA_TAGS = [
    ("Skywork-Reward-Preference-80K", "skywork80k"),
    ("INF-ORM", "skywork80k"),
    ("HelpSteer2", "helpsteer2"),
    ("HelpSteer+", "helpsteer"),
    ("HelpSteer", "helpsteer"),
    ("UltraFeedback", "ultrafeedback"),
    ("InternLM", "internlm"),
    ("Qwen2.5-Math", "qwenmath"),
    ("Eurus", "eurus"),
    ("OffsetBias", "offsetbias"),
    ("BeaverTails", "beavertails"),
    ("hh-rlhf", "hhrlhf"),
    ("PKU", "pkusafe"),
]
PARENT_KEYS = [
    ("Skywork-Reward-Llama-3.1-8B", "Skywork"),
    ("Skywork-Reward-Gemma-2-27B", "SkyworkGemma27B"),
    ("FsfairX", "FsfairX"),
    ("EurusPRM-Stage1", "EurusPRM1"),
]


def data_tags(s):
    s = "" if pd.isna(s) else str(s)
    return frozenset(tag for key, tag in DATA_TAGS if key in s)


def lineage_root(name, parent):
    if pd.isna(parent) or not str(parent).strip():
        return name
    for key, root in PARENT_KEYS:
        if key in str(parent):
            return root
    return name


def pair_features(meta, pairs):
    m = meta
    tags = {n: data_tags(m.loc[n, "training_data"]) for n in m.index}
    root = {
        n: lineage_root(m.loc[n, "group"], m.loc[n, "rm_parent"])
        for n in m.index
    }
    k, l = pairs.selector.values, pairs.evaluator.values
    get = lambda col: (m.loc[k, col].values, m.loc[l, col].values)
    bm = get("base_model")
    bf = get("base_family")
    meth = get("training_method")
    role = get("role")
    size = get("size_b")
    gen = get("shares_generator_family")
    f = pd.DataFrame(index=pairs.index)
    f["same_base_model"] = (bm[0] == bm[1]) & pd.notna(bm[0])
    f["same_base_family"] = (bf[0] == bf[1]) & pd.notna(bf[0])
    f["same_lineage"] = np.array([root[a] == root[b] for a, b in zip(k, l)])
    f["shared_data"] = np.array(
        [len(tags[a] & tags[b]) > 0 for a, b in zip(k, l)]
    )
    f["same_data"] = np.array(
        [tags[a] == tags[b] and len(tags[a]) > 0 for a, b in zip(k, l)]
    )
    f["same_method"] = (meth[0] == meth[1]) & pd.notna(meth[0])
    f["same_role"] = role[0] == role[1]
    f["both_orm"] = (role[0] == "orm") & (role[1] == "orm")
    f["both_prm"] = (role[0] == "prm") & (role[1] == "prm")
    f["orm_prm"] = ((role[0] == "orm") & (role[1] == "prm")) | (
        (role[0] == "prm") & (role[1] == "orm")
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        f["log_size_ratio"] = np.abs(
            np.log(size[0].astype(float) / size[1].astype(float))
        )
    f["both_llama"] = (gen[0] == 1) & (gen[1] == 1)
    f["neither_llama"] = (gen[0] == 0) & (gen[1] == 0)
    f["involves_control"] = np.isin(role[0], ["consensus", "control"]) | np.isin(
        role[1], ["consensus", "control"]
    )
    f["selector_role"], f["evaluator_role"] = role
    return f


CONTRASTS = [
    (
        "C1 same model, other aggregation (ceiling)",
        lambda p, f: p.same_group & ~f.involves_control,
    ),
    (
        "C2 same base model, other lineage, ORM pairs",
        lambda p, f: (
            ~p.same_group & f.same_base_model & ~f.same_lineage & f.both_orm
        ),
    ),
    (
        "C2p same base model, other lineage, PRM pairs (Qwen2.5-Math-7B)",
        lambda p, f: (
            ~p.same_group & f.same_base_model & ~f.same_lineage & f.both_prm
        ),
    ),
    (
        "C2b same lineage (fine-tuned from the same RM)",
        lambda p, f: ~p.same_group & f.same_lineage & ~f.involves_control,
    ),
    (
        "C2b-ORM same lineage, ORM pairs only",
        lambda p, f: ~p.same_group & f.same_lineage & f.both_orm,
    ),
    (
        "C3 same recipe, other base family",
        lambda p, f: (
            ~p.same_group
            & f.same_method
            & f.same_data
            & ~f.same_base_family
            & ~f.involves_control
        ),
    ),
    (
        "C4 same data (Skywork-80K), other base family, other method",
        lambda p, f: (
            ~p.same_group
            & f.shared_data
            & ~f.same_base_family
            & ~f.same_method
            & ~f.involves_control
            & f.both_orm
        ),
    ),
    (
        "C5 different mechanism (ORM vs PRM)",
        lambda p, f: ~p.same_group & f.orm_prm,
    ),
    (
        "C5b both ORM, other family, no recorded shared data",
        lambda p, f: (
            ~p.same_group & f.both_orm & ~f.same_base_family & ~f.shared_data
        ),
    ),
    ("C5c both PRM, other group", lambda p, f: ~p.same_group & f.both_prm),
    (
        "C7 both Llama-family (generator family), ORM pairs",
        lambda p, f: ~p.same_group & f.both_orm & f.both_llama,
    ),
    (
        "C7b neither Llama-family, ORM pairs",
        lambda p, f: ~p.same_group & f.both_orm & f.neither_llama,
    ),
    (
        "C8 length as evaluator (spurious probe)",
        lambda p, f: p.evaluator == "length",
    ),
    (
        "C8b length as selector (spurious probe)",
        lambda p, f: p.selector == "length",
    ),
    (
        "C9 consensus as selector (popular wrong answers)",
        lambda p, f: p.selector == "consensus",
    ),
    ("C9b consensus as evaluator", lambda p, f: p.evaluator == "consensus"),
]


def load_atlas(files):
    pairs, draws = [], {}
    for f in files:
        p = common.RESULTS / "h1_atlas" / f"{f}_pairs.parquet"
        z = common.RESULTS / "h1_atlas" / f"{f}_excess_matched_draws.npz"
        if not p.exists() or not z.exists():
            raise FileNotFoundError(
                f"Run the H1 atlas with intervals for {f} first"
            )
        df = pd.read_parquet(p)
        df["file"] = f
        pairs.append(df)
        with np.load(z, allow_pickle=False) as d:
            draws[f] = {
                "draws": d["draws"],
                "names": list(d["names"]),
                "qs": list(d["qs"]),
            }
    return pd.concat(pairs, ignore_index=True), draws


def draw_matrix(pairs, draws, q):
    """(n_boot, n_pairs) bootstrap draws of excess_matched aligned to `pairs` rows (NaN if unavailable)."""
    B = next(iter(draws.values()))["draws"].shape[0]
    out = np.full((B, len(pairs)), np.nan, np.float32)
    for f, g in pairs.groupby("file"):
        if f not in draws:
            continue
        d = draws[f]
        qi = list(d["qs"]).index(q)
        idx = {n: i for i, n in enumerate(d["names"])}
        ks = np.array([idx[s] for s in g.selector])
        ls = np.array([idx[e] for e in g.evaluator])
        out[:, g.index.values] = d["draws"][:, ks, ls, qi]
    return out


def contrasts_table(pairs, feats, D, q):
    rows = []
    for name, rule in CONTRASTS:
        sel = rule(pairs, feats) & pairs.reliable & (pairs.q == q)
        n = int(sel.sum())
        if n == 0:
            rows.append({"contrast": name, "n_pairs": 0})
            continue
        est = pairs.loc[sel, "excess_matched"].mean()
        lift = pairs.loc[sel, "lift_ind"].mean()
        d = np.nanmean(D[:, sel.values], axis=1)
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(
            {
                "contrast": name,
                "n_pairs": n,
                "n_files": pairs.loc[sel, "file"].nunique(),
                "mean_lift": lift,
                "mean_excess": est,
                "lo": lo,
                "hi": hi,
                "share_positive": np.mean(pairs.loc[sel, "excess_matched"] > 0),
                # Excess over the calibrated benchmark (no interval: H1 stores the draws
                # of the matched excess only).
                "mean_excess_cal": pairs.loc[sel, "excess_cal"].mean(),
                "share_positive_cal": np.mean(pairs.loc[sel, "excess_cal"] > 0),
            }
        )
    return pd.DataFrame(rows)


def regression(pairs, feats, D, q):
    """OLS of excess_matched on pair features (+ file fixed effects) over reliable cross-group RM/PRM pairs;
    coefficient intervals from the problem bootstrap."""
    sel = (
        (pairs.q == q)
        & pairs.reliable
        & ~pairs.same_group
        & ~feats.involves_control
    )
    X = feats.loc[
        sel,
        [
            "same_base_model",
            "same_base_family",
            "same_lineage",
            "shared_data",
            "same_method",
            "same_role",
            "both_llama",
            "log_size_ratio",
        ],
    ].astype(float)
    files = pd.get_dummies(pairs.loc[sel, "file"], drop_first=True).astype(float)
    X = pd.concat([X, files], axis=1)
    X.insert(0, "intercept", 1.0)
    X = X.fillna(0.0)
    y = pairs.loc[sel, "excess_matched"].values
    beta = np.linalg.lstsq(X.values, y, rcond=None)[0]
    pinv = np.linalg.pinv(X.values)
    Y = D[:, sel.values]
    ok = ~np.isnan(Y).any(axis=1)
    betas = (pinv @ Y[ok].T).T  # (B_ok, p)
    lo, hi = np.percentile(betas, [2.5, 97.5], axis=0)
    out = pd.DataFrame({"feature": X.columns, "coef": beta, "lo": lo, "hi": hi})
    out["n_pairs"] = int(sel.sum())
    return out[~out.feature.str.startswith("weaver_")]


def independence_floor(file, K=6, n_boot=200, seed=0):
    """Synthetic noisy oracles on the file's actual correctness matrix: what the metric reads under
    true conditional independence at this sample size."""
    d = common.load(file)
    C = d["correct"][ranks.informative(d["correct"])]
    rng = np.random.default_rng(seed)
    P, M = C.shape
    seps = np.linspace(0.3, 1.5, K)
    S = np.stack([s * C + rng.standard_normal((P, M)) for s in seps], axis=2)
    UW = ranks.wrong_only_percentiles(S, C)
    df = cofool.pair_atlas(
        UW,
        [f"oracle{i}" for i in range(K)],
        qs=common.Q_GRID,
        n_boot=n_boot,
        rng=seed,
        discrete_benchmark=False,
    )
    g = (
        df[df.reliable]
        .groupby("q")
        .agg(
            mean_lift=("lift_ind", "mean"),
            mean_excess=("excess_matched", "mean"),
            sd_excess=("excess_matched", "std"),
            n_pairs=("excess_matched", "size"),
        )
        .reset_index()
    )
    g.insert(0, "file", file)
    return g


def binary_table(files):
    rows = []
    meta = common.load_metadata()
    for f in files:
        p = common.RESULTS / "h1_atlas" / f"{f}_binary.parquet"
        if not p.exists():
            continue
        b = pd.read_parquet(p)
        b = b[b.reliable]
        b["reasoning"] = meta.loc[b.evaluator, "reasoning"].values
        b["judge_llama"] = meta.loc[
            b.evaluator, "shares_generator_family"
        ].values
        b["selector_role"] = meta.loc[b.selector, "role"].values
        for q, g in b.groupby("q"):
            for (r, jl), h in g.groupby(["reasoning", "judge_llama"]):
                rows.append(
                    {
                        "file": f,
                        "q": q,
                        "reasoning": int(r),
                        "judge_llama": int(jl),
                        "n_pairs": len(h),
                        "mean_lift": h.lift.mean(),
                        "share_lift_gt1": np.mean(h.lift > 1),
                        "share_sig": np.mean(h.p_lift < 0.05),
                    }
                )
    return pd.DataFrame(rows)


def lineage_sensitivity(pairs, feats, meta, q):
    """One PRM reduction per model, no probes. Recompute after omitting each lineage."""
    keep = meta[
        (meta.role == "orm")
        | ((meta.role == "prm") & (meta.aggregation == "avg"))
    ]
    roots = {
        n: lineage_root(row.group, row.rm_parent) for n, row in keep.iterrows()
    }
    a, b = pairs.selector.map(roots), pairs.evaluator.map(roots)
    ok = a.notna() & b.notna() & pairs.reliable & (pairs.q == q)
    rows = []
    for name, rule in CONTRASTS:
        eligible = ok & rule(pairs, feats)
        if not eligible.any():
            continue
        for omit in [None] + sorted(set(a[ok]) | set(b[ok])):
            sub = pairs[
                eligible
                if omit is None
                else eligible & (a != omit) & (b != omit)
            ]
            rows.append(
                {
                    "q": q,
                    "contrast": name,
                    "omitted": omit or "none",
                    "n_pairs": len(sub),
                    "n_files": sub.file.nunique(),
                    "mean_lift": sub.lift_ind.mean(),
                    "mean_excess": sub.excess_matched.mean(),
                    "mean_excess_cal": sub.excess_cal.mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--file", nargs="+", default=common.FILES)
    ap.add_argument("--q", type=float, nargs="+", default=[0.9, 0.95])
    a = ap.parse_args()
    out = common.out_dir("h2_mechanism")
    pairs, draws = load_atlas(a.file)
    meta = common.load_metadata()
    feats = pair_features(meta, pairs)
    md = [
        "# H2: mechanism contrasts",
        "",
        (
            "Mean excess tail co-fooling (lambda - matched Gaussian copula) over the pairs in each contrast, "
            "reliable cells only; intervals from the problem bootstrap (replicates re-average the same pairs). "
            "mean_lift averages exact within-problem independence lifts (lift_ind). Intervals cover excess conditional on the fitted Gaussian benchmark. C1 compares reductions of one model. C8/C9 are probes."
        ),
        "",
    ]
    sensitivity = pd.concat(
        [lineage_sensitivity(pairs, feats, meta, q) for q in a.q],
        ignore_index=True,
    )
    sensitivity.to_parquet(out / "lineage_sensitivity.parquet", index=False)
    md += [
        "## One score per verifier",
        "",
        "Use average PRM scores and exclude probes. Both directions count separately. The range drops each recorded lineage in turn, omitting empty contrasts. It describes sensitivity to the available models. The metadata link both Eurus stages.",
        "",
    ]
    for q, block in sensitivity.groupby("q"):
        point = block[block.omitted == "none"].set_index("contrast")
        spread = (
            block[block.omitted != "none"]
            .groupby("contrast")
            .mean_lift.agg(["min", "max", "count"])
        )
        md += [
            f"### q={q}",
            "",
            point.drop(columns=["omitted", "q"])
            .join(spread)
            .to_markdown(floatfmt=".3f"),
            "",
        ]
    all_c, all_r = [], []
    for q in a.q:
        D = draw_matrix(pairs, draws, q)
        ct = contrasts_table(pairs, feats, D, q)
        ct.insert(0, "q", q)
        all_c.append(ct)
        md += [
            f"## Contrasts at q={q} (all files pooled)",
            "",
            ct.to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
        for f, g in pairs.groupby("file"):
            Df = D[:, g.index.values]
            ctf = contrasts_table(
                g.reset_index(drop=True),
                feats.loc[g.index].reset_index(drop=True),
                Df,
                q,
            )
            ctf.insert(0, "file", f)
            ctf.insert(1, "q", q)
            all_c.append(ctf)
        reg = regression(pairs, feats, D, q)
        reg.insert(0, "q", q)
        reg.insert(0, "file", "pooled")
        all_r.append(reg)
        md += [
            f"## Regression of excess on pair features at q={q} (pooled, file fixed effects omitted)",
            "",
            reg.to_markdown(index=False, floatfmt=".4f"),
            "",
        ]
        per = []
        for f, g in pairs.groupby("file"):
            try:
                r = regression(
                    g.reset_index(drop=True),
                    feats.loc[g.index].reset_index(drop=True),
                    D[:, g.index.values],
                    q,
                )
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"Regression failed for {f} at q={q}") from exc
            r.insert(0, "q", q)
            r.insert(0, "file", f)
            per.append(r)
            all_r.append(r)
        if per:
            pf = pd.concat(per)
            md += [
                f"## Per-file regression coefficients at q={q} (coef [lo, hi])",
                "",
                pf.assign(
                    cell=lambda x: x.apply(
                        lambda row: (
                            f"{row.coef:+.3f} [{row.lo:+.3f}, {row.hi:+.3f}]"
                        ),
                        axis=1,
                    )
                )
                .pivot(index="feature", columns="file", values="cell")
                .to_markdown(),
                "",
            ]
    per_file = pd.concat(
        [c for c in all_c if "file" in c.columns], ignore_index=True
    )
    md += [
        "## Contrasts per file at q=0.9",
        "",
        per_file[per_file.q == 0.9]
        .pivot(index="contrast", columns="file", values="mean_excess")
        .to_markdown(floatfmt=".3f"),
        "",
    ]
    bt = binary_table(a.file)
    if len(bt):
        md += [
            "## Binary judges: lift by reasoning and generator-family flags",
            "",
            bt[bt.q.isin(a.q)].to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    floor = pd.concat(
        [independence_floor(f) for f in a.file if f in draws], ignore_index=True
    )
    md += [
        "## Independence floor: synthetic noisy oracles on each file's correctness matrix",
        "",
        floor.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    pd.concat(all_c, ignore_index=True).to_parquet(
        out / "contrasts.parquet", index=False
    )
    pd.concat(all_r, ignore_index=True).to_parquet(
        out / "regression.parquet", index=False
    )
    (out / "h2_mechanism.md").write_text("\n".join(md))
    print("\n".join(md))
    # figure: pooled contrasts at q=0.9 and 0.95
    fig, ax = plt.subplots(figsize=(10, 5))
    pooled = pd.concat(
        [c for c in all_c if "file" not in c.columns], ignore_index=True
    )
    for i, q in enumerate(a.q):
        c = pooled[(pooled.q == q) & (pooled.n_pairs > 0)]
        y = np.arange(len(c)) + 0.35 * i
        ax.errorbar(
            c.mean_excess,
            y,
            xerr=[c.mean_excess - c.lo, c.hi - c.mean_excess],
            fmt="o",
            label=f"q={q}",
        )
        if i == 0:
            ax.set_yticks(
                np.arange(len(c)),
                [f"{n} (n={k})" for n, k in zip(c.contrast, c.n_pairs)],
                fontsize=8,
            )
    ax.axvline(0, color="0.5")
    ax.set_xlabel("mean excess tail co-fooling over the matched Gaussian copula")
    ax.legend()
    ax.invert_yaxis()
    common.savefig(fig, out / "contrasts.png")


if __name__ == "__main__":
    main()
