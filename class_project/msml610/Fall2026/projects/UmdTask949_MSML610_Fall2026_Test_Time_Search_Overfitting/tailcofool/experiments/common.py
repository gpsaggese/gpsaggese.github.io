"""Shared loading, selection and output helpers for the experiment scripts."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import weaver
from ..metrics import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CANONICAL = ROOT / "data" / "canonical"
METADATA = ROOT / "tailcofool" / "data" / "metadata.csv"

FILES = [
    "weaver_math500_8b",
    "weaver_math500_70b",
    "weaver_gpqa_8b",
    "weaver_gpqa_70b",
    "weaver_mmlu_8b",
    "weaver_mmlu_70b",
    "weaver_mmlu_pro_8b",
    "weaver_mmlu_pro_70b",
]
N_GRID = [1, 2, 4, 8, 16, 25]
Q_GRID = [0.5, 0.75, 0.9, 0.95]

# Top-10 reward models of Weaver's 70B panel by RewardBench score (see data/metadata.csv) and the
# top-ranked one, as used for Weaver's Table 1 baselines.
TOP10_REWARDBENCH = [
    "DecisionTree27B",
    "INFORM70B",
    "LDLRewardGemma27B",
    "DecisionTree8B",
    "QRMGemma27B",
    "SkyworkGemma27B",
    "QRM",
    "Skywork",
    "URM",
    "GPM",
]
TOP1_REWARDBENCH = "INFORM70B"


def load_metadata():
    return pd.read_csv(METADATA).set_index("name")


def load(file, drop=("weaver",)):
    """Dense arrays for one canonical file plus metadata-driven masks.

    Returns dict with S (P, M, K), correct (P, M), names, meta (DataFrame aligned to names), masks:
    continuous (orm/prm/consensus/control), binary (judge_binary), plus problem ids and subsets.
    """
    table = pd.read_parquet(CANONICAL / f"{file}.parquet")
    d = weaver.to_dense(table)
    meta = load_metadata()
    keep = [i for i, n in enumerate(d["names"]) if n not in drop]
    names = [d["names"][i] for i in keep]
    missing = [n for n in names if n not in meta.index]
    if missing:
        raise KeyError(f"verifiers without metadata: {missing}")
    m = meta.loc[names]
    continuous = m.role.isin(
        ["orm", "prm", "judge_continuous", "consensus", "control"]
    ).to_numpy()
    complete = np.isfinite(d["S"][:, :, keep]).all(axis=(0, 1))
    if np.any(continuous & ~complete):
        missing_scores = list(m.index[continuous & ~complete])
        raise ValueError(
            f"Exact overlap requires complete continuous scores. Repair or exclude {missing_scores}"
        )
    d.update(
        S=d["S"][:, :, keep],
        names=names,
        meta=m,
        file=file,
        continuous=continuous,
        binary=np.array((m.role == "judge_binary").values),
        weaver_scores=d["S"][:, :, d["names"].index("weaver")]
        if "weaver" in d["names"]
        else None,
    )
    return d


def family_order(meta, names):
    """Order verifiers for heatmaps: by role, then base family, then group, then name."""
    key = (
        meta.loc[names, ["role", "base_family", "group"]]
        .fillna("")
        .astype(str)
        .reset_index(drop=True)
    )
    key["verifier"] = names
    return list(
        key.sort_values(["role", "base_family", "group", "verifier"]).verifier
    )


def out_dir(experiment):
    p = RESULTS / experiment
    p.mkdir(parents=True, exist_ok=True)
    return p


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def ci(x, lo, hi, nd=3):
    return f"{x:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def prompt_groups(problem_ids):
    """Weaver appends -dupN to subsequent batches from exactly the same prompt."""
    keys = np.asarray([re.sub(r"-dup[0-9]+$", "", pid) for pid in problem_ids])
    return pd.factorize(keys, sort=False)[0]


def prompt_weights(groups, n_boot, rng):
    """Resample unique prompts. Keep all rows in each cluster and preserve total weight P."""
    ids, inverse = np.unique(groups, return_inverse=True)
    w = stats.resample_weights(len(ids), n_boot, rng=rng)[:, inverse]
    return w * (len(groups) / w.sum(axis=1, keepdims=True))


def calibration_mask(groups, order, fraction):
    """Take a prefix of the shuffled prompt IDs for nested calibration budgets."""
    count = max(round(fraction * len(order)), 10)
    if count >= len(order):
        raise ValueError("Calibration would leave no test prompts")
    return np.isin(groups, order[:count])
