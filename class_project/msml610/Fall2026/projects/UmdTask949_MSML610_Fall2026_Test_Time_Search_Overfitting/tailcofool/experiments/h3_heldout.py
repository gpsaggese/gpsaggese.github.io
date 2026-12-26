"""Separate calibration and evaluation prompts for the H3 association diagnostic."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..metrics import bon, cofool, ranks
from . import common
from . import h3_panels as h3


def evaluate(members, single, panel, train):
    """Compare to both the test-best member and the calibration-chosen member."""
    quality = single[:, train].mean(axis=1)
    held = single[:, ~train].mean(axis=1)
    chosen = np.argmax(np.where(members, quality, -np.inf), axis=1)
    best = np.where(members, held, -np.inf).max(axis=1)
    acc = panel[:, ~train].mean(axis=1)
    return quality, acc - best, acc - held[chosen]


def run(file, directory, repeats):
    d = common.load(file)
    frame = pd.read_parquet(
        common.RESULTS / directory / f"{file}_panels.parquet"
    )
    frame = frame[frame.random]
    sets = [
        [d["names"].index(k) for k in row.split(", ")] for row in frame.members
    ]
    S, C = d["S"], d["correct"]
    K = S.shape[2]
    members, pair_mask = h3.membership(sets, K)
    size = members.sum(axis=1)
    groups = common.prompt_groups(d["problem_ids"])
    prompts = np.unique(groups)
    single = np.stack(
        [bon.bon_accuracy(S[:, :, k], C, [25])[:, 0] for k in range(K)]
    )
    U = ranks.percentiles(S)
    panel = np.stack(
        [
            bon.bon_accuracy(U[:, :, ix].mean(axis=2), C, [25])[:, 0]
            for ix in sets
        ]
    )
    # These arrays are computed separately for each problem and pooled on calibration rows only.
    info = ranks.informative(C)
    wrong = ranks.wrong_only_percentiles(S[info], C[info])
    sz, dz, _ = cofool.cross_moments(ranks.normal_scores(wrong))
    top = wrong > 0.75
    count = top.sum(axis=1)
    m = ranks.n_wrong(C[info])
    J = np.stack([top[:, :, ix].all(axis=2).sum(axis=1) for ix in sets])
    I = np.stack([m * (count[:, ix] / m[:, None]).prod(axis=1) for ix in sets])
    top = top.astype(float)
    pair_j = top.transpose(0, 2, 1) @ top
    pair_i = count[:, :, None] * count[:, None, :] / m[:, None, None]
    rows = []
    for seed in range(repeats):
        half = np.isin(
            groups,
            np.random.default_rng(seed).permutation(prompts)[
                : len(prompts) // 2
            ],
        )
        for direction, train in enumerate((half, ~half)):
            cal = train[info]
            quality, oracle, chosen = evaluate(members, single, panel, train)
            mean = members @ quality / size
            sd = np.sqrt(np.maximum(members @ quality**2 / size - mean**2, 0))
            X = np.column_stack(
                [np.ones(len(size)), size, frame.share_prm, mean, sd]
            )
            j, i = J[:, cal].sum(axis=1), I[:, cal].sum(axis=1)
            rho = cofool.rho_from_moments(sz[cal].sum(0), dz[cal].sum(0))

            def pooled_pairs(matrix):
                return np.einsum("nkl,kl->n", pair_mask, np.nan_to_num(matrix))

            with np.errstate(divide="ignore", invalid="ignore"):
                joint = np.log(j / i)
                pair = np.log(
                    pooled_pairs(pair_j[cal].sum(0))
                    / pooled_pairs(pair_i[cal].sum(0))
                )
                glob = pooled_pairs(rho) / pooled_pairs(
                    np.isfinite(rho).astype(float)
                )
            ok = (
                (i >= h3.MIN_EXPECTED)
                & np.isfinite(joint)
                & np.isfinite(pair)
                & np.isfinite(glob)
            )
            if ok.sum() < 20:
                raise ValueError(
                    f"{file} has too few supported panels in split {seed}"
                )
            for ref, gain in [("hindsight", oracle), ("calibration", chosen)]:
                values = np.column_stack([joint, pair, glob, gain])[ok]
                adj = h3.residualize(values, X[ok])
                t, p, g = [spearmanr(x, adj[:, -1]).statistic for x in adj.T[:3]]
                rows.append(
                    {
                        "file": file,
                        "reference": ref,
                        "split": seed,
                        "direction": direction,
                        "eligible": ok.sum(),
                        "rho_joint": t,
                        "rho_pair": p,
                        "rho_global": g,
                        "delta": abs(t) - abs(g),
                        "joint_win": int(abs(t) > abs(g)),
                        "pair_win": int(abs(p) > abs(g)),
                    }
                )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", default="h3_panels", help="Existing H3 result directory"
    )
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    out = common.RESULTS / a.out
    result = pd.concat(
        [run(f, a.out, a.repeats) for f in common.FILES], ignore_index=True
    )
    result.to_parquet(out / "heldout.parquet", index=False)
    summary = (
        result.groupby(["reference", "file"])
        .agg(
            {
                **{
                    key: "median"
                    for key in [
                        "eligible",
                        "rho_joint",
                        "rho_pair",
                        "rho_global",
                        "delta",
                    ]
                },
                "joint_win": "sum",
                "pair_win": "sum",
            }
        )
        .reset_index()
    )
    md = [
        "# H3 on separate prompts",
        "",
        (
            f"Each file has {a.repeats} half splits evaluated in both directions. Predictors and quality controls use calibration labels. "
            "The reference member is chosen on either the evaluation half (hindsight) or the calibration half. "
            "Both tail measures use q = 0.75. Values are medians across directions, except wins which count larger absolute residual correlations than the global measure. "
            "Delta is the paired difference in absolute correlations for joint versus global. Repeated splits overlap. Ranks use full candidate pools."
        ),
        "",
        summary.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (out / "heldout.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
