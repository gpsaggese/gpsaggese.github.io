"""Check the H4 headline using only the selected N candidates for test-time ranks.

Fit on the same fully labeled calibration pools as H4. Each test row gets independent
subsets without replacement within a draw, shared across methods and splits.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from ..metrics import ranks
from . import common
from . import h4_selection as h4


def winner_accuracy(scores, labels):
    ties = scores == scores.max(axis=-1, keepdims=True)
    return (ties * labels).sum(axis=-1) / ties.sum(axis=-1)


def run(file, draws=128, seed=0):
    d = common.load(file)
    names, meta = d["names"], d["meta"]
    pool = h4.pool_indices(names, meta)
    pnames = [names[i] for i in pool]
    S, C = d["S"][:, :, pool], d["correct"]
    P, M, K = S.shape
    N = h4.N_EVAL
    if not np.isfinite(S).all():
        raise ValueError("Subset comparison requires a complete score matrix")
    base = common.RESULTS / "h4_selection"
    panels = pd.read_parquet(base / f"{file}_panels.parquet")
    panels = panels[(panels.budget == 0.1) & (panels.k == 5)]
    stats = pd.read_parquet(base / f"{file}_methods.parquet")
    ref = stats[stats.budget == 0.1].set_index("method").acc25
    methods = [
        "ta_pair_k5",
        "logreg_ta_k5",
        "logreg_cd_k5",
        "logreg_top_k5",
        "logreg_all",
    ]
    U = ranks.percentiles(S)
    groups = common.prompt_groups(d["problem_ids"])
    splits = np.random.default_rng(seed)
    # Store the fitted coefficients once. The intercept is constant within each draw.
    weights, test = [], []
    for split in range(panels.split.nunique()):
        cal = common.calibration_mask(
            groups, splits.permutation(np.unique(groups)), 0.1
        )
        test.append(~cal)
        st = h4.calibration_stats(S, C, cal)
        sel = panels[panels.split == split].set_index("method")
        expected = h4.forward_select(st, 5, h4.crit_pairwise)
        if sel.loc["ta_pair_k5", "members"] != ", ".join(
            pnames[i] for i in expected
        ):
            raise ValueError(
                "Panel file and reconstructed calibration split disagree"
            )
        w = np.zeros((K, len(methods)))
        for col, key in enumerate(
            ["ta_pair_k5", "ta_pair_k5", "cd_diverse_k5", "top5_quality", None]
        ):
            ix = (
                list(range(K))
                if key is None
                else [
                    pnames.index(n) for n in sel.loc[key, "members"].split(", ")
                ]
            )
            if col == 0 or len(np.unique(C[cal])) < 2:
                w[ix, col] = 1
            else:
                x = U[cal][:, :, ix].reshape(-1, len(ix))
                w[ix, col] = (
                    LogisticRegression(max_iter=1000)
                    .fit(x, C[cal].ravel().astype(int))
                    .coef_[0]
                )
        weights.append(w)
    held = np.stack(test)
    W = np.concatenate(weights, axis=1)
    rng = np.random.default_rng(949)
    totals = []
    # Average repeated held-out predictions per row in the same order as the H4 estimand.
    for start in range(0, draws, 4):
        r = min(draws - start, 4)
        ix = np.argpartition(rng.random((P, r, M)), N - 1, axis=2)[:, :, :N]
        rows = np.arange(P)[:, None, None]
        local = rankdata(S[rows, ix], axis=2)
        scores = (local.reshape(-1, K) @ W).reshape(
            P, r, N, len(test), len(methods)
        )
        hits = winner_accuracy(
            np.moveaxis(scores, 2, -1), C[rows, ix][:, :, None, None, :]
        )
        avg = (hits * held.T[:, None, :, None]).sum(axis=2) / held.sum(axis=0)[
            :, None, None
        ]
        totals.append(avg.mean(axis=0))
    samples = np.concatenate(totals)
    result = []
    for i, name in enumerate(methods):
        full = ref[name]
        local = samples[:, i].mean()
        diff = samples[:, -1] - samples[:, i]
        result.append(
            {
                "file": file,
                "method": name,
                "draws": draws,
                "full": full,
                "subset": local,
                "change_pp": 100 * (local - full),
                "mc_se_pp": 100 * samples[:, i].std(ddof=1) / np.sqrt(draws),
                "all_minus_method_pp": 100 * diff.mean(),
                "gap_mc_se_pp": 100 * diff.std(ddof=1) / np.sqrt(draws),
            }
        )
    return pd.DataFrame(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draws", type=int, default=128)
    ap.add_argument(
        "--seed", type=int, default=0, help="Use the same split seed as H4"
    )
    a = ap.parse_args()
    out = common.out_dir("h4_selection")
    result = pd.concat([run(f, a.draws, a.seed) for f in common.FILES])
    result.to_parquet(out / "subset.parquet", index=False)
    md = [
        "# Recomputing test ranks on 25 candidates",
        "",
        (
            "Each split retains the full pools on the 10% calibration prompts. The test ranks use only the 25 sampled candidates. "
            "Full and subset are accuracies. Changes and gaps are percentage points. MC errors measure sampling noise conditional on these problems and fitted panels."
        ),
        "",
        result.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    (out / "subset.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
