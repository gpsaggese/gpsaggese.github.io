"""Validate and summarize a complete Step 2 run."""

import argparse
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import common
from . import step2_pairs as s

LABELS = [
    "MATH-500 8B",
    "MATH-500 70B",
    "GPQA 8B",
    "GPQA 70B",
    "MMLU 8B",
    "MMLU 70B",
    "MMLU-Pro 8B",
    "MMLU-Pro 70B",
]
LABEL = dict(zip(common.FILES, LABELS))


def review_rows():
    """Identify the protocol examples without exporting benchmark text."""
    file = common.FILES[0]
    t = pd.read_parquet(common.CANONICAL / f"{file}.parquet").sort_values(
        ["problem_idx", "sample_idx"]
    )
    t["total"] = (
        t.groupby("problem_id")[["s__Skywork", "s__QRM"]].rank().sum(axis=1)
    )
    t = t[(~t.correct) & t.groupby("problem_id").correct.transform("any")]
    t = t.sort_values(
        ["total", "problem_idx", "sample_idx"], ascending=[False, True, True]
    )
    return t.drop_duplicates("problem_id").head(5)[
        ["problem_id", "sample_idx", "total"]
    ]


def validate(out):
    frames = {}
    for stem in [
        "shuffle",
        "shuffle_groups",
        "subset",
        "picks",
        "pick_groups",
        "predictions",
        "coverage",
        "lineages",
    ]:
        frames[stem] = pd.concat(
            [pd.read_parquet(out / f"{f}_{stem}.parquet") for f in common.FILES],
            ignore_index=True,
        )
        if frames[stem].isna().any().any():
            raise ValueError(f"Missing values in {stem}")
    for f in common.FILES:
        d = {k: v[v.file == f] for k, v in frames.items()}
        num = len(d["subset"])
        if not (
            num == (78 if f.endswith("_8b") else 210)
            and len(d["shuffle"]) == 4 * num
            and len(d["picks"]) == 16 * num
            and len(d["coverage"]) == 15
            and len(d["predictions"]) == d["coverage"].eligible.sum()
        ):
            raise ValueError(f"Incomplete results for {f}")
        if (
            d["shuffle"].duplicated(["a", "b", "n"]).any()
            or d["picks"].duplicated(["selector", "evaluator", "n", "tie"]).any()
        ):
            raise ValueError("Repeated pair keys")
        a = d["picks"]
        if (
            not a[["selected", "random", "event_rate"]]
            .apply(lambda x: x.between(0, 1))
            .all()
            .all()
        ):
            raise ValueError("Invalid probabilities")
        np.testing.assert_allclose(
            a.gap_pp, 100 * (a.selected - a.random), atol=1e-10
        )
    return frames


def prediction_table(frames):
    pred = frames["predictions"]
    mae = pred.groupby(["file", "repeat", "fold"])[
        ["ae_" + k for k in s.MODELS]
    ].mean()
    mae.columns = list(s.MODELS)
    mae["delta"] = mae.wrong - mae.both
    table = mae.groupby("file").mean().reindex(common.FILES)
    table["direct"] = pred.groupby("file").ae_direct.mean()
    table["split_wins"] = (mae.delta > 0).groupby("file").sum()
    lin = frames["lineages"].groupby(["file", "root"])[["wrong", "both"]].mean()
    wins = (lin.wrong > lin.both).groupby("file")
    table["roots_helped"] = wins.sum()
    table["roots"] = wins.size()
    return table


def draw(out, g, t):
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.3, 6.3),
        sharey=True,
        gridspec_kw={"width_ratios": [1.55, 1]},
    )
    fig.subplots_adjust(
        left=0.145, right=0.968, top=0.745, bottom=0.20, wspace=0.135
    )
    y = np.arange(len(g))
    for a in [ax, ax2]:
        for i in (0, 4):
            a.axhspan(i - 0.5, i + 1.5, color="#f2f6f9", lw=0)
        a.axvline(0, color="#738398", lw=1)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=7, labelsize=10, colors="#304458")
        a.grid(axis="x", color="#d4dee7", alpha=0.55)
        a.set_axisbelow(True)
    for key, offset, color, label in [
        ("wrong", -0.21, "#00796d", "Wrong only"),
        ("correct", 0, "#bd4d2a", "Correct only"),
        ("both", 0.21, "#485a80", "Both separately"),
    ]:
        ax.hlines(
            y + offset, g[key + "_lo"], g[key + "_hi"], color=color, lw=2.1
        )
        ax.scatter(g[key], y + offset, s=32, color=color, label=label, zorder=4)
    ax.set_yticks(y, LABELS)
    ax.set_ylim(len(g) - 0.5, -0.5)
    ax.set_xlim(-12, 14)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.005),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.2,
        handletextpad=0.18,
        borderaxespad=0,
    )
    ax.set_title(
        "Effect of shuffling outcome-model scores",
        loc="left",
        pad=32,
        weight="bold",
        fontsize=12,
    )
    ax.set_xlabel(
        "Change in best-of-25 accuracy (percentage points)", labelpad=10
    )
    ax2.barh(
        y,
        t.delta,
        height=0.47,
        color=np.where(t.delta > 0, "#00796d", "#bd4d2a"),
        zorder=3,
    )
    ax2.set_title(
        "Value of correct-answer overlap",
        loc="left",
        pad=32,
        weight="bold",
        fontsize=12,
    )
    ax2.text(
        0,
        1.025,
        "All pairs  ·  Positive means lower prediction error",
        fontsize=9.5,
        color="#304458",
        transform=ax2.transAxes,
    )
    ax2.set_xlim(-0.059, 0.091)
    ax2.set_xticks([-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08])
    for i, value in enumerate(t.delta):
        ax2.text(
            value + (0.002 if value >= 0 else -0.002),
            i,
            f"{value:+.4f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
        )
    ax2.set_xlabel("Reduction in held-out MAE (percentage points)", labelpad=10)
    fig.text(
        0.025,
        0.929,
        "Shared mistakes hurt selection. Shared correct answers help.",
        fontsize=18,
        weight="bold",
        color="#142b42",
    )
    fig.text(
        0.025,
        0.878,
        "Across eight Weaver settings, this pattern is consistent for outcome-model pairs. Its predictive value varies.",
        color="#304458",
        fontsize=11,
    )
    fig.text(
        0.025,
        0.056,
        "Left   Mean over outcome-model pairs within each file. Lines show pointwise 95% prompt intervals. Ranks use all 100 candidates.\n"
        "Right   Error with wrong overlap minus error with both overlaps, averaged over 15 prompt splits with verifier lineages held out of fitting.",
        color="#42566a",
        fontsize=9.5,
        linespacing=1.55,
    )
    fig.savefig(out / "agreement.png", dpi=165)
    plt.close(fig)


def write_report(out):
    data = validate(out)
    a, g, subset = (data[k] for k in ("shuffle", "shuffle_groups", "subset"))
    a = a[a.n == 25].copy()
    g25 = (
        g[(g.n == 25) & (g.kind == "orm-orm")]
        .set_index("file")
        .reindex(common.FILES)
    )
    t = prediction_table(data)
    draw(out, g25, t)
    for key in ("shuffle_groups", "pick_groups", "coverage", "lineages"):
        data[key].to_csv(out / (key + ".csv"), index=False)
    t.to_csv(out / "prediction_mae.csv")
    review_rows().to_csv(out / "review_keys.csv", index=False)

    def table(df, digits=2):
        return df.rename(index=LABEL).to_markdown(floatfmt=f".{digits}f")

    def ci(df, key):
        return [
            f"{v:+.2f} [{l:+.2f}, {h:+.2f}]"
            for v, l, h in zip(df[key], df[key + "_lo"], df[key + "_hi"])
        ]

    def signs(df):
        return (df.wrong > 0) & (df.correct < 0)

    def by_kind(df):
        x = df.assign(
            opposing=signs(df), intervals=(df.wrong_lo > 0) & (df.correct_hi < 0)
        )
        return x.groupby("kind").agg(
            pairs=("a", "size"),
            opposing=("opposing", "sum"),
            intervals=("intervals", "sum"),
        )

    show = g25[["pairs", "opposing"]].copy()
    for name in s.CONDITIONS:
        show[name] = ci(g25, name)
    rows = []
    for file in common.FILES:
        x = a[(a.file == file) & (a.kind == "orm-orm")]
        for root, train, _ in s.lineage_folds(x):
            rows.append(
                dict(
                    file=file,
                    omitted=root,
                    pairs=train.sum(),
                    **x[train][list(s.CONDITIONS)].mean().to_dict(),
                )
            )
    leave = pd.DataFrame(rows)
    leave.to_csv(out / "omitted_roots.csv", index=False)
    cross = a[(a.kind == "orm-orm") & (a.root_a != a.root_b)]
    budget = (
        g[g.kind == "orm-orm"]
        .groupby("n")
        .agg(
            wrong=("wrong", "mean"),
            correct=("correct", "mean"),
            both=("both", "mean"),
            opposing=("opposing", "sum"),
            pairs=("pairs", "sum"),
        )
    )
    selected = data["pick_groups"]
    strict = selected[(selected.n == 25) & (selected.tie == "strict")]
    ties = (
        selected[selected.n == 25]
        .groupby(["kind", "tie"])[["gap_pp", "event_rate", "selected", "random"]]
        .mean()
    )
    ties[["event_rate", "selected", "random"]] *= 100
    local = (
        subset[subset.kind == "orm-orm"]
        .groupby("file")[list(s.CONDITIONS)]
        .mean()
        .reindex(common.FILES)
    )
    n_ok = (t.delta > 0).sum()
    pred = data["predictions"]
    coverage = data["coverage"]
    md = [
        "# When two verifiers agree on the same answer",
        "",
        (
            "The [protocol](../../docs/step2_protocol.md) was written after a pilot and before this full run. "
            "Every outcome model (ORM) and one average reduction per process model (PRM) enter. "
            "The files reuse generators, benchmarks and verifiers. Pair counts are descriptive."
        ),
        "",
        "![Shuffling results and held-out prediction](agreement.png)",
        "",
        "## Main result",
        "",
        (
            f"Across files weighted equally at N = 25, shuffling wrong scores alone changed outcome-pair accuracy by {g25.wrong.mean():+.2f} points, "
            f"correct scores alone by {g25.correct.mean():+.2f} and both classes separately by {g25.both.mean():+.2f}. "
            "The small mean for both classes hides larger opposing effects. File-level changes after shuffling both classes vary in sign. "
            "Correct upper-tail overlap added little predictive accuracy on average."
        ),
        "",
        "## Breaking agreement in a rank-mean ensemble",
        "",
        (
            "Hold one verifier fixed and reassign the other’s scores among wrong candidates, correct candidates, or within each class separately. "
            "This preserves each verifier’s own best-of-N accuracy exactly. The two class-specific effects need not add because selection takes a maximum. "
            "The reassignment uses labels and changes relationships throughout the class. It tests the role of alignment, including features such as style and length."
        ),
        "",
        "### Outcome-model pairs at N = 25",
        "",
        (
            "Changes from the unaltered ensemble are percentage points, with equal weight per pair inside each file. "
            "Intervals resample unique prompts 1,000 times using the same weights for all pairs, conditional on 50 permutations. "
            "Opposing counts a positive wrong-only change and a negative correct-only change."
        ),
        "",
        table(show),
        "",
        (
            f"After omitting each ORM lineage in turn, {((leave.wrong > 0) & (leave.correct < 0)).sum()} of {len(leave)} file and omission combinations keep both signs. "
            f"Excluding same-lineage pairs, {signs(cross).sum()} of {len(cross)} pair comparisons keep both signs. "
            "This leave-one-out analysis is an additional sensitivity check."
        ),
        "",
        "### How often the two signs appear",
        "",
        (
            "The intervals column requires both pointwise intervals to exclude zero in those directions. Pair-level intervals have no multiple-testing adjustment. "
            "There are only three process-model pairs per file."
        ),
        "",
        table(by_kind(a)),
        "",
        "### Search budget",
        "",
        "Outcome-model effects average each file equally. Counts sum pair comparisons across files. Ranks use all 100 candidates before exact subset selection.",
        "",
        table(budget),
        "",
        "### Reranking inside the 25 candidates",
        "",
        (
            "Here each row gets 128 subsets, with one paired shuffle inside each subset. Estimates include Monte Carlo noise. "
            "The table gives mean changes for outcome-model pairs."
        ),
        "",
        table(local),
        "",
        (
            f"Both signs occur in {signs(subset[subset.kind == 'orm-orm']).sum()} of {len(subset[subset.kind == 'orm-orm'])} outcome-model comparisons. "
            "The full-pool and subset analyses target different ranking procedures."
        ),
        "",
        "## Endorsement of selected mistakes",
        "",
        (
            "When the selector chooses a wrong answer and the subset contains a correct one, does the evaluator score that mistake above every correct alternative? "
            "The control averages all wrong candidates in the same subset. The event percentage is unconditional. Selected and random percentages condition on the event. "
            "Kinds give selector then evaluator. The averages weight each directed pair equally inside a file, then each file equally."
        ),
        "",
        table(ties.reset_index().set_index("kind")),
        "",
        "Strict endorsement gap in percentage points at N = 25",
        "",
        table(
            strict.pivot(index="file", columns="kind", values="gap_pp").reindex(
                common.FILES
            )
        ),
        "",
        (
            f"The smallest support at N = 25 is {data['picks'].query('n==25').prompts.min()} unique prompts. "
            "Inclusive counts evaluator ties as endorsements. Both rules average selector ties uniformly. "
            "Intervals in the saved tables condition on sampled subsets. See the [five candidate checks](../../docs/step2_examples.md)."
        ),
        "",
        "## Does agreement on correct answers improve prediction?",
        "",
        (
            f"The primary comparison improved mean absolute error in {n_ok} of eight settings. "
            f"Equal-file MAE went from {t.wrong.mean():.4f} to {t.both.mean():.4f} percentage points, a reduction of {t.delta.mean():.4f}. "
            "The effect is small and varies by benchmark. The class-specific shuffle effects do not establish a generally useful upper-tail predictor."
        ),
        "",
        (
            "Fit ridge regressions to predict rank-mean gain over a calibration-chosen member. One third of prompts supplies features and selects the member, "
            "one third supplies training gains and the remaining third supplies evaluation gains. Hold each lineage out of fitting and average predictions per pair. "
            "Features still require labels for each verifier on calibration prompts. Positive delta means lower error when adding correct upper-quarter lift to the wrong-lift model."
        ),
        "",
        table(
            t[
                [
                    "base",
                    "wrong",
                    "both",
                    "delta",
                    "direct",
                    "split_wins",
                    "roots_helped",
                    "roots",
                ]
            ],
            4,
        ),
        "",
        "Direct is an additional reference added after the planned analysis. It uses the measured ensemble gain on the calibration prompts as the forecast, with the same calibration-chosen member and no regression.",
        "",
        (
            f"Direct had lower error than the two-tail regression in {(t.direct < t.both).sum()} of eight settings. Equal-file MAE was {t.direct.mean():.4f} points. "
            "With labeled calibration pools available, measuring the gain directly is a strong baseline. The lower-quarter and Gaussian checks below also give no consistent advantage to the upper-quarter specification."
        ),
        "",
        (
            f"Eligible pair and split combinations total {len(pred):,} of {coverage.total.sum():,}. "
            "The 15 rotations overlap. Roots helped counts lineages with lower mean incident-pair error when that lineage is held out. "
            "A pair can enter two lineage diagnostics. These counts measure stability."
        ),
        "",
        "### Alternative predictors",
        "",
        (
            "All models retain quality, mechanism, lineage and correlation controls. Correct uses correct upper overlap alone in addition to controls. "
            "Lower uses both lower quarters. Gauss uses continuous Gaussian-implied overlap with per-problem marginal rates. "
            "Wrong_low and wrong_gauss add the respective correct-class control to observed wrong upper overlap."
        ),
        "",
        table(
            t[["correct", "lower", "gauss", "wrong_low", "wrong_gauss", "both"]],
            4,
        ),
        "",
        "## Reproduction",
        "",
        (
            "See the [README](../../README.md) for commands. The CSV files summarize the permutation groups, directed comparisons, prediction errors and fold coverage. "
            "Per-file Parquet outputs include the unrounded estimates and prediction rows. The run manifest hashes the protocol and inputs."
        ),
        "",
    ]
    (out / "report.md").write_text("\n".join(md))
    paths = [
        common.ROOT / "docs/step2_protocol.md",
        common.METADATA,
        *[common.CANONICAL / (f + ".parquet") for f in common.FILES],
    ]
    hashes = {
        str(q.relative_to(common.ROOT)): hashlib.sha256(
            q.read_bytes()
        ).hexdigest()
        for q in paths
    }
    (out / "manifest.json").write_text(
        json.dumps({"seed": s.SEED, "budgets": s.NS, "sha256": hashes}, indent=2)
        + "\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="step2_pairs")
    write_report(common.RESULTS / ap.parse_args().out)


if __name__ == "__main__":
    main()
