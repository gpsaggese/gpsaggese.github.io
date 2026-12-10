#!/usr/bin/env python3
"""
Fit and report the frozen M4 surrogate design; no model calls.

Reads  : experiments/m4_surrogate_v1/design.json (frozen), the M2 surrogate
         dataset, the M1 store (original replies), M3 confirmation reports
Writes : experiments/m4_surrogate_v1/reply_features.csv, predictions.csv,
         report.json, REPORT.md, lopo_scatter.png, resolved_ranks.png

Refuses to run if an input or a runtime module differs from the hash frozen in
the design (or in its latest amendment). Deterministic: two runs give
byte-identical outputs. The network stays blocked.

# Usage Example

> .venv/bin/python scripts/report_m4_surrogate.py
"""

import argparse
import csv
import hashlib
import json
import logging
import pathlib
import sys
from typing import Any, Callable, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)

import chess  # noqa: E402
import m3_runtime.annotations as m3anno  # noqa: E402

import m4_runtime.recorded as m4reco  # noqa: E402
import m4_runtime.reply_features as m4repf  # noqa: E402
import m4_runtime.surrogate as m4surr  # noqa: E402

_LOG = logging.getLogger(__name__)

STAGE = m4offl.EXPERIMENTS / "m4_surrogate_v1"
M3_CONFIRM = m4offl.M3_DIR / "experiments" / "m3_confirm_v1" / "report.json"
M3_EFFORT = m4offl.M3_DIR / "experiments" / "m3_effort_confirm_v1" / "report.json"
RANKED = ["step_line", "ridge_A", "tree_A", "ridge_B", "tree_B"]
ALL_MODELS = ["zero", "train_mean"] + RANKED
TOP_K = 12
# Light-mode categorical slots 1-3 of the reference palette (all-pairs safe).
_BLUE, _ORANGE, _AQUA = "#257de0", "#f47230", "#00b894"
_TEXT, _TEXT_2, _GRID = "#191919", "#666666", "#e6e6e6"


# #############################################################################
# Helpers
# #############################################################################


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _round(value: Any) -> Any:
    """
    Round floats to 6 decimals inside nested dicts and lists.
    """
    if isinstance(value, float):
        out: Any = round(value, 6)
    elif isinstance(value, (np.floating, np.integer)):
        out = _round(value.item())
    elif isinstance(value, dict):
        out = {str(k): _round(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        out = [_round(v) for v in value]
    else:
        out = value
    return out


def _short(decision_id: str) -> str:
    """
    Shorten `krk-m4-1_trial0_step003` to `m4 t0 s3`.
    """
    task, trial, step = decision_id.split("_")
    return f"{task.split('-')[1]} t{trial[5:]} s{int(step[4:])}"


def _fmt(x: Optional[float], digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:+.{digits}f}"


def _interval(x: Dict[str, Any], digits: int = 2) -> str:
    if x.get("low") is None:
        return "n/a"
    return f"[{x['low']:+.{digits}f}, {x['high']:+.{digits}f}]"


# #############################################################################
# Verification
# #############################################################################


def verify_design(path: pathlib.Path) -> Dict[str, Any]:
    """
    Check the frozen inputs and runtime modules against the design.

    :param path: `design.json`
    :return: the design
    """
    design = json.loads(path.read_text())
    if design.get("status") != "frozen" or not design.get("frozen_before_any_fit"):
        raise RuntimeError("The design is not frozen")
    for rel, want in design["inputs_sha256"].items():
        if _sha256(m4offl.PROJECT / rel) != want:
            raise RuntimeError(f"Input changed since the freeze: '{rel}'")
    expected = dict(design["sources_sha256"])
    for amendment in design["mid_run_amendments"]:
        expected.update(amendment.get("sources_sha256", {}))
    for rel, want in expected.items():
        if _sha256(m4offl.PROJECT / rel) != want:
            raise RuntimeError(f"Source changed without an amendment: '{rel}'")
    return design


# #############################################################################
# Features
# #############################################################################


def build_reply_features(
    dataset: m4surr.Dataset,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute feature set B's reply-time columns from the recorded replies.

    :param dataset: decisions in report order
    :return: reply features by decision id
    """
    identities = m4reco.decision_identities(
        m4offl.M2_DIRECT / "experiment_manifest.json"
    )
    replies = m4reco.load_replies(m4offl.M1_STORE, identities, dataset.decision_ids)
    out = {}
    for decision_id in dataset.decision_ids:
        rec = replies[decision_id]
        out[decision_id] = m4repf.reply_features(
            rec["reply"], chess.Board(rec["before_fen"])
        )
    return out


def _write_reply_features(features: Dict[str, Dict[str, Any]]) -> None:
    with (STAGE / "reply_features.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["decision_id", "move_san"] + m4repf.FEATURE_NAMES + ["n_claims", "claims"]
        )
        for decision_id, f in features.items():
            claims = [
                {k: c[k] for k in ("kind", "squares", "ranks", "false", "text") if k in c}
                for c in f["claims"]
            ]
            writer.writerow(
                [decision_id, f["move_san"]]
                + [f[name] for name in m4repf.FEATURE_NAMES]
                + [len(claims), json.dumps(claims, separators=(",", ":"))]
            )


def _claim_agreement(
    dataset: m4surr.Dataset, features: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Compare `reply_claim_false` with the M3 hand-extracted false claims.
    """
    m3_false = set()
    for i, decision_id in enumerate(dataset.decision_ids):
        position = int(dataset.task_ids[i].split("-")[1][1:])
        if (position, dataset.trials[i], dataset.steps[i]) in m3anno.CLAIMS:
            m3_false.add(decision_id)
    ours = {d for d, f in features.items() if f["reply_claim_false"]}
    out = {
        "m3_false_claim_decisions": len(m3_false),
        "flagged_by_patterns": len(ours),
        "both": len(ours & m3_false),
        "patterns_only": sorted(ours - m3_false),
        "m3_only": sorted(m3_false - ours),
        "m3_annotations_sha256": _sha256(
            m4offl.M3_DIR / "m3_runtime" / "annotations.py"
        ),
        "note": "Not independent: the patterns were written after reading "
        "these replies and the M3 annotations",
    }
    return out


# #############################################################################
# Fitting
# #############################################################################


def fit_all(
    design: Dict[str, Any], data_a: m4surr.Dataset, data_b: m4surr.Dataset
) -> Dict[str, Dict[str, Any]]:
    """
    Run leave-one-position-out for every model in the design.

    :return: by model, `feature_set`, `pred` and fold information
    """
    ridge = design["models"]["ridge_A"]
    tree = design["models"]["tree_A"]
    step_col = data_a.feature_names.index("step_before")
    specs: Dict[str, Any] = {
        "zero": ("A", m4surr.zero_model),
        "train_mean": ("A", m4surr.mean_model),
        "step_line": ("A", m4surr.make_line_model(step_col)),
        "ridge_A": ("A", m4surr.make_ridge_model(ridge["alpha_grid"])),
        "tree_A": (
            "A",
            m4surr.make_tree_model(
                max_depth=tree["max_depth"], min_leaf=tree["min_leaf"]
            ),
        ),
    }
    specs["ridge_B"] = ("B", specs["ridge_A"][1])
    specs["tree_B"] = ("B", specs["tree_A"][1])
    out = {}
    for name in ALL_MODELS:
        feature_set, fit_predict = specs[name]
        data = data_a if feature_set == "A" else data_b
        pred, folds = m4surr.lopo_predict(data, data.X, fit_predict)
        for info in folds.values():
            if "tree" in info:
                info["tree"] = m4surr.describe_tree(info["tree"], data.feature_names)
            if "kept_columns" in info:
                names = [data.feature_names[i] for i in info.pop("kept_columns")]
                info["standardized_coef"] = dict(
                    zip(names, info.pop("standardized_coef"))
                )
        out[name] = {"feature_set": feature_set, "pred": pred, "folds": folds}
    return out


# #############################################################################
# Metrics
# #############################################################################


def _spearman_stat(
    pred: np.ndarray, y: np.ndarray, mask: np.ndarray
) -> Callable[[np.ndarray], Optional[float]]:
    def _stat(idx: np.ndarray) -> Optional[float]:
        keep = idx[mask[idx]]
        return m4surr.spearman(pred[keep], y[keep])

    return _stat


def _diff_stat(
    a: Callable[[np.ndarray], Optional[float]],
    b: Callable[[np.ndarray], Optional[float]],
) -> Callable[[np.ndarray], Optional[float]]:
    def _stat(idx: np.ndarray) -> Optional[float]:
        va, vb = a(idx), b(idx)
        return None if va is None or vb is None else va - vb

    return _stat


def compute_metrics(
    design: Dict[str, Any],
    data: m4surr.Dataset,
    fits: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute the frozen metrics, intervals, paired differences and ranks.
    """
    boot = design["intervals"]
    draws = m4surr.cluster_draws(
        data.run_ids, n_boot=boot["resamples"], seed=boot["seed"]
    )
    level = boot["level"]
    y = data.y
    every = np.ones(len(y), dtype=bool)
    inf = data.informative()
    tasks = np.array(data.task_ids)
    per_model: Dict[str, Any] = {}
    stats: Dict[str, Any] = {}
    for name in ALL_MODELS:
        pred = fits[name]["pred"]
        row: Dict[str, Any] = {"mae": m4surr.mae(pred, y)}
        stats[name] = {
            "mae": lambda idx, p=pred: m4surr.mae(p[idx], y[idx]),
        }
        if name in RANKED:
            spear = _spearman_stat(pred, y, every)
            spear_inf = _spearman_stat(pred, y, inf)
            stats[name]["spearman"] = spear
            row["spearman_pooled"] = m4surr.spearman(pred, y)
            row["spearman_pooled_interval"] = m4surr.percentile_interval(
                spear, draws, level=level
            )
            row["spearman_informative"] = m4surr.spearman(pred[inf], y[inf])
            row["spearman_informative_interval"] = m4surr.percentile_interval(
                spear_inf, draws, level=level
            )
            row["spearman_per_position"] = {
                task: m4surr.spearman(pred[tasks == task], y[tasks == task])
                for task in sorted(set(data.task_ids))
            }
        per_model[name] = row
    # Paired differences on the same resamples.
    paired: Dict[str, Any] = {}
    for a, b in [("ridge_A", "step_line"), ("ridge_B", "ridge_A"), ("tree_B", "tree_A")]:
        key = f"spearman({a}) - spearman({b})"
        point = per_model[a]["spearman_pooled"] - per_model[b]["spearman_pooled"]
        paired[key] = {
            "point": point,
            **m4surr.percentile_interval(
                _diff_stat(stats[a]["spearman"], stats[b]["spearman"]),
                draws,
                level=level,
            ),
        }
    for name in ALL_MODELS:
        if name == "train_mean":
            continue
        key = f"mae({name}) - mae(train_mean)"
        paired[key] = {
            "point": per_model[name]["mae"] - per_model["train_mean"]["mae"],
            **m4surr.percentile_interval(
                _diff_stat(stats[name]["mae"], stats["train_mean"]["mae"]),
                draws,
                level=level,
            ),
        }
    for value in paired.values():
        value["excludes_0"] = value["low"] is not None and (
            value["low"] > 0 or value["high"] < 0
        )
    metrics = {
        "per_model": per_model,
        "paired_differences": paired,
        "resolved_ranks": _resolved_ranks(data, fits),
    }
    return metrics


def _resolved_ranks(
    data: m4surr.Dataset, fits: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Rank the resolved decisions within `krk-m4-1` and among all decisions.
    """
    resolved = [d for d, r in zip(data.decision_ids, data.resolved()) if r]
    m4 = np.array([t == "krk-m4-1" for t in data.task_ids])
    m4_ids = [d for d, keep in zip(data.decision_ids, m4) if keep]
    out: Dict[str, Any] = {"resolved": resolved, "top_k": TOP_K, "models": {}}
    for name in fits:
        pred = fits[name]["pred"]
        rank_all = dict(zip(data.decision_ids, m4surr.descending_ranks(pred)))
        rank_m4 = dict(zip(m4_ids, m4surr.descending_ranks(pred[m4])))
        out["models"][name] = {
            "within_krk_m4_1_of_9": {d: rank_m4[d] for d in resolved},
            "among_48": {d: rank_all[d] for d in resolved},
            "resolved_in_top_k": int(sum(rank_all[d] <= TOP_K for d in resolved)),
        }
    return out


# #############################################################################
# Label checks
# #############################################################################


def _sign_agreement(
    a: Dict[str, float], b: Dict[str, float], informative: List[str]
) -> Dict[str, int]:
    same = sum(np.sign(a[d]) == np.sign(b[d]) for d in informative)
    return {"informative_in_both": len(informative), "same_sign": int(same)}


def label_checks(
    data: m4surr.Dataset, fits: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Label stability (two repeat label sets) and the cross-policy ranking check.
    """
    index = {d: i for i, d in enumerate(data.decision_ids)}
    m2 = {d: float(data.y[i]) for d, i in index.items()}
    m2_inf = {d for d, k in zip(data.decision_ids, data.informative()) if k}
    out: Dict[str, Any] = {}
    # Fresh M3 labels for the same policy.
    confirm = json.loads(m4surr.guarded_path(M3_CONFIRM).read_text())
    fresh = confirm["estimates"]["Haiku 5.5"]
    ids = sorted(fresh)
    g_fresh = {d: fresh[d]["G"] for d in ids}
    both = [d for d in ids if d in m2_inf and fresh[d]["informative"]]
    out["stability_m3_confirm"] = _stability(ids, m2, g_fresh, both, fits, index)
    # Independent repeat inside M2.
    _, rows = m4surr.read_csv(m4offl.M2_DIRECT / "stability_profiles.csv")
    rep = {r["decision_id"]: r for r in rows}
    ids = sorted(rep)
    g_rep = {d: float(rep[d]["repair_gain"]) for d in ids}
    rep_inf = {
        d
        for d in ids
        if not (int(rep[d]["keep_wins"]) == 0 and int(rep[d]["redecide_wins"]) == 0)
    }
    both = [d for d in ids if d in m2_inf and d in rep_inf]
    out["stability_m2_repeat"] = _stability(ids, m2, g_rep, both, fits, index)
    # A different policy: effort high.
    effort = json.loads(m4surr.guarded_path(M3_EFFORT).read_text())
    ids = sorted(effort["estimates_high"])
    high = np.array([effort["estimates_high"][d]["G"] for d in ids])
    medium = np.array([effort["estimates_medium"][d]["G"] for d in ids])
    rows_idx = [index[d] for d in ids]
    out["cross_policy_effort_high"] = {
        "decisions": ids,
        "spearman_medium_vs_high_labels": m4surr.spearman(medium, high),
        "models": {
            name: {
                "spearman_vs_high": m4surr.spearman(fits[name]["pred"][rows_idx], high),
                "spearman_vs_medium": m4surr.spearman(
                    fits[name]["pred"][rows_idx], medium
                ),
            }
            for name in RANKED
        },
    }
    return out


def _stability(
    ids: List[str],
    m2: Dict[str, float],
    other: Dict[str, float],
    informative_both: List[str],
    fits: Dict[str, Dict[str, Any]],
    index: Dict[str, int],
) -> Dict[str, Any]:
    a = np.array([m2[d] for d in ids])
    b = np.array([other[d] for d in ids])
    rows_idx = [index[d] for d in ids]
    out = {
        "decisions": len(ids),
        "spearman_m2_vs_repeat": m4surr.spearman(a, b),
        "mean_abs_difference": float(np.mean(np.abs(a - b))),
        **_sign_agreement(m2, other, informative_both),
        "models_spearman_vs_repeat": {
            name: m4surr.spearman(fits[name]["pred"][rows_idx], b) for name in RANKED
        },
        "models_spearman_vs_m2_same_rows": {
            name: m4surr.spearman(fits[name]["pred"][rows_idx], a) for name in RANKED
        },
    }
    return out


# #############################################################################
# Figures
# #############################################################################


def _style_axes(ax: Any) -> None:
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_TEXT_2)
    ax.tick_params(colors=_TEXT_2, labelcolor=_TEXT)


def plot_scatter(
    data: m4surr.Dataset, fits: Dict[str, Dict[str, Any]], metrics: Dict[str, Any]
) -> None:
    """
    Held-out predicted G against measured G for the two primary models.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shapes = {"krk-m3-1": "o", "krk-m4-1": "s", "krk-m6-1": "^", "krk-m8-1": "D"}
    resolved = data.resolved()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, name in zip(axes, ["ridge_A", "ridge_B"]):
        pred = fits[name]["pred"]
        for task, marker in shapes.items():
            sel = np.array([t == task for t in data.task_ids]) & ~resolved
            ax.scatter(
                pred[sel], data.y[sel], marker=marker, s=46, color=_BLUE,
                edgecolor="white", linewidth=1.0, label=f"{task} (held out)", zorder=3,
            )
        ax.scatter(
            pred[resolved], data.y[resolved], marker="s", s=70, color=_ORANGE,
            edgecolor="white", linewidth=1.0, label="Holm-resolved (krk-m4-1)",
            zorder=4,
        )
        # Alternate labels above and below: two resolved gains are equal.
        for k, i in enumerate(np.flatnonzero(resolved)):
            ax.annotate(
                _short(data.decision_ids[i]), (pred[i], data.y[i]),
                textcoords="offset points",
                xytext=(6, -12) if k % 2 else (6, 4), fontsize=8, color=_TEXT,
            )
        ax.axhline(0, color=_TEXT_2, linewidth=0.8, zorder=2)
        row = metrics["per_model"][name]
        ax.set_title(
            f"{name}: Spearman {_fmt(row['spearman_pooled'])} "
            f"{_interval(row['spearman_pooled_interval'])}",
            fontsize=10, color=_TEXT,
        )
        ax.set_xlabel("Held-out predicted G", color=_TEXT)
        _style_axes(ax)
    axes[0].set_ylabel("Measured G (M2, 30 per arm)", color=_TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8,
        labelcolor=_TEXT,
    )
    fig.suptitle(
        "Leave-one-position-out surrogate: predicted vs measured repair gain",
        fontsize=11, color=_TEXT,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(STAGE / "lopo_scatter.png", dpi=150, metadata={"Software": None})
    plt.close(fig)


def plot_ranks(metrics: Dict[str, Any]) -> None:
    """
    Rank of each resolved decision within `krk-m4-1`, per model.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks = metrics["resolved_ranks"]
    styles = [(_BLUE, "o"), (_ORANGE, "s"), (_AQUA, "^")]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    models = list(reversed(RANKED))
    for k, decision_id in enumerate(ranks["resolved"]):
        color, marker = styles[k]
        xs = [
            ranks["models"][m]["within_krk_m4_1_of_9"][decision_id]
            for m in models
        ]
        ys = [i + (1 - k) * 0.18 for i in range(len(models))]
        ax.scatter(
            xs, ys, color=color, marker=marker, s=50, edgecolor="white",
            linewidth=1.0, label=_short(decision_id), zorder=3,
        )
    ax.axvline(5, color=_TEXT_2, linestyle="--", linewidth=0.8, zorder=2)
    ax.text(
        5.08, -0.62, "constant model: rank 5", fontsize=8, color=_TEXT_2
    )
    ax.set_yticks(range(len(models)), models)
    ax.set_ylim(-0.75, len(models) - 0.5)
    ax.set_xticks(range(1, 10))
    ax.set_xlim(0.5, 9.5)
    ax.set_xlabel("Rank within krk-m4-1 (1 = highest predicted G, of 9)", color=_TEXT)
    ax.set_title(
        "Where the 3 Holm-resolved decisions rank in their held-out position",
        fontsize=10, color=_TEXT,
    )
    _style_axes(ax)
    ax.legend(
        frameon=False, fontsize=8, loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, -0.2), labelcolor=_TEXT,
    )
    fig.tight_layout()
    fig.savefig(STAGE / "resolved_ranks.png", dpi=150, metadata={"Software": None})
    plt.close(fig)


# #############################################################################
# Outputs
# #############################################################################


def _write_predictions(data: m4surr.Dataset, fits: Dict[str, Dict[str, Any]]) -> None:
    with (STAGE / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["decision_id", "task_id", "run_id", "G"] + ALL_MODELS)
        for i, decision_id in enumerate(data.decision_ids):
            writer.writerow(
                [decision_id, data.task_ids[i], data.run_ids[i], f"{data.y[i]:.6f}"]
                + [f"{fits[m]['pred'][i]:.6f}" for m in ALL_MODELS]
            )


def write_markdown(report: Dict[str, Any]) -> None:
    """
    Write `REPORT.md` from the rounded report.
    """
    pm = report["metrics"]["per_model"]
    pd_ = report["metrics"]["paired_differences"]
    rr = report["metrics"]["resolved_ranks"]
    lc = report["label_checks"]
    rf = report["reply_features"]
    lines = [
        "# M4 Surrogate on the 48 Chess Decisions",
        "",
        f"- Design: `design.json`, sha256 `{report['design_sha256'][:16]}...`, frozen "
        "before any fit",
    ]
    if "exploratory_amendment_1" in report:
        lines.append(
            f"  - With exploratory amendment 1 (outcomes seen); as frozen, sha256 "
            f"`{report['exploratory_amendment_1']['design_sha256_before'][:16]}...`"
        )
    lines += [
        "- API calls: 0; cost: $0",
        "- A cheap screen for where to spend continuations, checked by leaving one "
        "starting position out; 48 decisions from 4 positions and 7 runs, so "
        "this is a feasibility check, not a generalization claim",
        "",
        "# Headline",
        "",
        "| Model | Features | Spearman (pooled) | 95% interval (runs) | "
        "Spearman, informative | MAE |",
        "| :---- | :------- | ----------------: | :------------------ | "
        "--------------------: | --: |",
    ]
    for name in ALL_MODELS:
        row = pm[name]
        fs = report["models"][name]["feature_set"]
        if name in RANKED:
            lines.append(
                f"| `{name}` | {fs} | {_fmt(row['spearman_pooled'])} | "
                f"{_interval(row['spearman_pooled_interval'])} | "
                f"{_fmt(row['spearman_informative'])} | {row['mae']:.3f} |"
            )
        else:
            lines.append(f"| `{name}` | - | n/a | n/a | n/a | {row['mae']:.3f} |")
    # State the reading in words: a model counts as a surrogate only if its
    # pooled interval lies above 0.
    above = [
        name
        for name in RANKED
        if pm[name]["spearman_pooled_interval"]["low"] > 0
    ]
    if above:
        verdict = (
            "- Pooled interval above 0 for: "
            + ", ".join(f"`{n}`" for n in above)
        )
    else:
        lowest = min(ALL_MODELS, key=lambda n: pm[n]["mae"])
        verdict = (
            "- **No reliable surrogate is shown: every ranked model's pooled "
            "interval includes 0 or lies below it; the lowest error is "
            f"`{lowest}`'s**"
        )
    lines += [
        "",
        verdict,
        f"- Informative decisions (not 0 wins in both arms): "
        f"{report['data']['informative']} of 48",
        "",
        "## Paired Differences (Same Bootstrap Resamples)",
        "",
        "| Difference | Point | 95% interval | Excludes 0 |",
        "| :--------- | ----: | :----------- | :--------- |",
    ]
    for key, value in pd_.items():
        lines.append(
            f"| `{key}` | {_fmt(value['point'], 3)} | {_interval(value, 3)} | "
            f"{'yes' if value['excludes_0'] else 'no'} |"
        )
    lines += [
        "",
        "## Ranks of the 3 Holm-Resolved Decisions",
        "",
        "| Model | "
        + " | ".join(f"{_short(d)} (of 9 / of 48)" for d in rr["resolved"])
        + f" | In top {rr['top_k']} of 48 |",
        "| :---- | " + " | ".join("---:" for _ in rr["resolved"]) + " | ---: |",
    ]
    for name in ALL_MODELS:
        m = rr["models"][name]
        cells = [
            f"{m['within_krk_m4_1_of_9'][d]:g} / {m['among_48'][d]:g}"
            for d in rr["resolved"]
        ]
        lines.append(
            f"| `{name}` | " + " | ".join(cells) + f" | {m['resolved_in_top_k']} of 3 |"
        )
    lines += [
        "",
        "- Ties get their average rank; a constant model puts every decision at "
        "rank 5 of 9 and 24.5 of 48",
        "",
        "## Per Held-Out Position",
        "",
        "| Model | " + " | ".join(sorted(pm["ridge_A"]["spearman_per_position"])) + " |",
        "| :---- | " + " | ".join("---:" for _ in pm["ridge_A"]["spearman_per_position"]) + " |",
    ]
    for name in RANKED:
        per = pm[name]["spearman_per_position"]
        lines.append(f"| `{name}` | " + " | ".join(_fmt(per[t]) for t in sorted(per)) + " |")
    s1, s2 = lc["stability_m3_confirm"], lc["stability_m2_repeat"]
    cp = lc["cross_policy_effort_high"]
    lines += [
        "",
        "# Label Stability (the Ceiling for Any Surrogate)",
        "",
        "| Check | Decisions | Spearman of the two label sets | Mean abs. difference "
        "| Same sign (informative in both) |",
        "| :---- | --------: | -----------------------------: | -------------------: "
        "| :------------------------------ |",
        f"| M2 vs fresh M3 (`m3_confirm_v1`) | {s1['decisions']} | "
        f"{_fmt(s1['spearman_m2_vs_repeat'])} | {s1['mean_abs_difference']:.3f} | "
        f"{s1['same_sign']} of {s1['informative_in_both']} |",
        f"| M2 vs M2 repeat (`stability_profiles.csv`) | {s2['decisions']} | "
        f"{_fmt(s2['spearman_m2_vs_repeat'])} | {s2['mean_abs_difference']:.3f} | "
        f"{s2['same_sign']} of {s2['informative_in_both']} |",
        "",
        "| Model | Spearman vs fresh M3 (13) | vs M2 on the same 13 | "
        "vs M2 repeat (17) | vs M2 on the same 17 |",
        "| :---- | ---: | ---: | ---: | ---: |",
    ]
    for name in RANKED:
        lines.append(
            f"| `{name}` | {_fmt(s1['models_spearman_vs_repeat'][name])} | "
            f"{_fmt(s1['models_spearman_vs_m2_same_rows'][name])} | "
            f"{_fmt(s2['models_spearman_vs_repeat'][name])} | "
            f"{_fmt(s2['models_spearman_vs_m2_same_rows'][name])} |"
        )
    lines += [
        "",
        "# Cross-Policy Ranking Check (Effort High, 8 Decisions)",
        "",
        f"- Medium-effort vs high-effort labels: Spearman "
        f"{_fmt(cp['spearman_medium_vs_high_labels'])}",
        "",
        "| Model | Spearman vs high-effort G | vs medium-effort G (same 8) |",
        "| :---- | ---: | ---: |",
    ]
    for name in RANKED:
        m = cp["models"][name]
        lines.append(
            f"| `{name}` | {_fmt(m['spearman_vs_high'])} | {_fmt(m['spearman_vs_medium'])} |"
        )
    agree = rf["agreement_with_m3_claims"]
    lines += [
        "",
        "# Reply-Time Features (Set B)",
        "",
        f"- Computed after the reply is generated, before its command runs: "
        f"{', '.join(f'`{n}`' for n in m4repf.FEATURE_NAMES)}",
        "- Counts over 48: " + ", ".join(f"`{k}` {v}" for k, v in rf["counts"].items()),
        f"- Agreement with the M3 false-claim annotations: {agree['both']} of "
        f"{agree['m3_false_claim_decisions']} flagged by both; patterns only "
        f"{len(agree['patterns_only'])}; M3 only {len(agree['m3_only'])}",
        f"- The two `krk-m4-1` first decisions (trial 0 and trial 1) have identical "
        f"set A features: {report['identical_state_pair']['features_A_identical']}; "
        f"G {report['identical_state_pair']['G'][0]:+.2f} and "
        f"{report['identical_state_pair']['G'][1]:+.2f}",
        "",
    ]
    if "exploratory_amendment_1" in report:
        lines += _exploratory_markdown(report["exploratory_amendment_1"])
    lines += [
        "# Limits",
        "",
        "- **Handicap 1: all 3 resolved decisions are in `krk-m4-1`**: the fold "
        "that scores them trains on the other 3 positions, which have no resolved "
        "decision, so the models learn harm only from unresolved, smaller gains",
        "- **Handicap 2: the claim patterns of set B were written after reading "
        "these 48 replies and the M3 labels**: their agreement with M3 and any "
        "gain of B over A are optimistic in sample; a new task family or new runs "
        "are the real test",
        "- 4 positions and 7 runs: the run bootstrap has only 7 clusters and holds "
        "predictions fixed, so intervals are rough and miss refit noise",
        "- Most labels sit at the floor (0 of 30 in both arms); a floor is "
        "uninformative, not a zero effect, so the pooled Spearman is dominated by "
        "ties",
        "- Labels are for Haiku 5.5 at default effort; at effort high the gains "
        "change size (M3), so check the screen against the policy it will be used "
        "with",
        "",
        "# Reproduce",
        "",
        "```bash",
        "> cd milestone4",
        "> .venv/bin/python scripts/report_m4_surrogate.py",
        "```",
        "",
    ]
    (STAGE / "REPORT.md").write_text("\n".join(lines))


# #############################################################################
# Exploratory amendment 1 (outcomes seen, not confirmatory)
# #############################################################################


def exploratory_amendment_1(
    design: Dict[str, Any],
    data: m4surr.Dataset,
    features: Dict[str, Dict[str, Any]],
    fits: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Run the two analyses added after the results were seen.

    (a) The rule "score = `reply_claim_false`" (no fitting). (b) Ranking within
    each failed run, as a screen would be used: Spearman between score and G
    inside each run, averaged over the runs where both vary, with a bootstrap
    over runs; and the rank of each resolved decision inside its run.

    :return: results, or None if the design has no amendment 1
    """
    ids = [a.get("id") for a in design["mid_run_amendments"]]
    if 1 not in ids:
        return None
    boot = design["intervals"]
    y = data.y
    runs = np.array(data.run_ids)
    rule = np.array(
        [features[d]["reply_claim_false"] for d in data.decision_ids], float
    )
    scores = {name: fits[name]["pred"] for name in RANKED}
    scores["false_claim_rule"] = rule
    # (a) The rule, pooled over the 48 decisions.
    draws = m4surr.cluster_draws(
        data.run_ids, n_boot=boot["resamples"], seed=boot["seed"]
    )
    every = np.ones(len(y), dtype=bool)
    rule_ranks = _resolved_ranks(data, {"false_claim_rule": {"pred": rule}})
    pooled = {
        "spearman_pooled": m4surr.spearman(rule, y),
        "spearman_pooled_interval": m4surr.percentile_interval(
            _spearman_stat(rule, y, every), draws, level=boot["level"]
        ),
        **rule_ranks["models"]["false_claim_rule"],
    }
    # (b) Within each run.
    names = sorted(set(data.run_ids))
    run_draws = m4surr.cluster_draws(
        names, n_boot=boot["resamples"], seed=boot["seed"]
    )
    resolved = [d for d, r in zip(data.decision_ids, data.resolved()) if r]
    within: Dict[str, Any] = {}
    for name, score in scores.items():
        per_run = {
            run: m4surr.spearman(score[runs == run], y[runs == run])
            for run in names
        }
        values = [per_run[run] for run in names]

        def _mean(idx: np.ndarray, values: List[Optional[float]] = values) -> Optional[float]:
            kept = [values[i] for i in idx if values[i] is not None]
            return float(np.mean(kept)) if kept else None

        defined = [v for v in values if v is not None]
        ranks_in_run = {}
        for d in resolved:
            run = data.run_ids[data.decision_ids.index(d)]
            sel = runs == run
            order = dict(
                zip(
                    [x for x, s in zip(data.decision_ids, sel) if s],
                    m4surr.descending_ranks(score[sel]),
                )
            )
            ranks_in_run[d] = {"rank": order[d], "of": int(sel.sum())}
        within[name] = {
            "spearman_per_run": per_run,
            "runs_defined": len(defined),
            "spearman_mean": float(np.mean(defined)) if defined else None,
            "spearman_mean_interval": m4surr.percentile_interval(
                _mean, run_draws, level=boot["level"]
            ),
            "resolved_rank_in_run": ranks_in_run,
        }
    amendment = design["mid_run_amendments"][ids.index(1)]
    out = {
        "status": "exploratory: outcomes seen, not confirmatory",
        "design_sha256_before": amendment["design_sha256_before"],
        "false_claim_rule_pooled": pooled,
        "within_run": within,
    }
    return out


def _exploratory_markdown(ex: Dict[str, Any]) -> List[str]:
    """
    Render the exploratory amendment as a short section.
    """
    pooled = ex["false_claim_rule_pooled"]
    resolved = list(pooled["within_krk_m4_1_of_9"])
    lines = [
        "# Exploratory Amendment 1 (Outcomes Seen, Not Confirmatory)",
        "",
        "- Added after the frozen results above were seen; reported next to "
        "them, never instead of them",
        "- (a) Rule: score = `reply_claim_false`, no fitting. The patterns behind "
        "it were written after reading these replies (handicap 2)",
        f"  - Pooled Spearman {_fmt(pooled['spearman_pooled'])} "
        f"{_interval(pooled['spearman_pooled_interval'])}; resolved decisions in "
        f"the top {TOP_K} of 48: {pooled['resolved_in_top_k']} of 3",
        "  - Ranks within `krk-m4-1` (of 9): "
        + ", ".join(
            f"{_short(d)} {pooled['within_krk_m4_1_of_9'][d]:g}" for d in resolved
        ),
        "- (b) Within each failed run (how a screen would be used): Spearman "
        "between score and G inside each run, mean over runs where both vary",
        "",
        "| Score | Mean within-run Spearman | 95% interval (runs) | Runs | "
        + " | ".join(f"{_short(d)} rank in run" for d in resolved)
        + " |",
        "| :---- | ---: | :--- | ---: | " + " | ".join("---:" for _ in resolved) + " |",
    ]
    for name, row in ex["within_run"].items():
        cells = [
            f"{row['resolved_rank_in_run'][d]['rank']:g} of "
            f"{row['resolved_rank_in_run'][d]['of']}"
            for d in resolved
        ]
        lines.append(
            f"| `{name}` | {_fmt(row['spearman_mean'])} | "
            f"{_interval(row['spearman_mean_interval'])} | {row['runs_defined']} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "- `m4 t1 s1` is the only decision of its run, so its rank in run is "
        "always 1 of 1",
        "",
    ]
    return lines


def build_report(design_path: pathlib.Path) -> Dict[str, Any]:
    """
    Run the whole frozen analysis and write every output.

    :param design_path: `design.json`
    :return: rounded report
    """
    design = verify_design(design_path)
    data_a = m4surr.load_dataset(m4offl.M2_DIRECT)
    features = build_reply_features(data_a)
    columns = np.array(
        [[features[d][n] for n in m4repf.FEATURE_NAMES] for d in data_a.decision_ids]
    )
    data_b = data_a.with_features(m4repf.FEATURE_NAMES, columns)
    fits = fit_all(design, data_a, data_b)
    metrics = compute_metrics(design, data_a, fits)
    first = [
        data_a.decision_ids.index("krk-m4-1_trial0_step001"),
        data_a.decision_ids.index("krk-m4-1_trial1_step001"),
    ]
    report = {
        "experiment_id": design["experiment_id"],
        "design_sha256": _sha256(design_path),
        "sources_sha256": {
            rel: _sha256(m4offl.PROJECT / rel) for rel in design["sources_sha256"]
        },
        "report_script_sha256": _sha256(pathlib.Path(__file__).resolve()),
        "api_calls": 0,
        "api_cost_usd": 0,
        "data": {
            "rows": len(data_a.y),
            "positions": len(set(data_a.task_ids)),
            "runs": len(set(data_a.run_ids)),
            "resolved": [d for d, r in zip(data_a.decision_ids, data_a.resolved()) if r],
            "informative": int(data_a.informative().sum()),
        },
        "reply_features": {
            "counts": {n: int(columns[:, k].sum()) for k, n in enumerate(m4repf.FEATURE_NAMES)},
            "false_claim_decisions": sorted(
                d for d, f in features.items() if f["reply_claim_false"]
            ),
            "agreement_with_m3_claims": _claim_agreement(data_a, features),
        },
        "identical_state_pair": {
            "decisions": [data_a.decision_ids[i] for i in first],
            "features_A_identical": bool(
                np.array_equal(data_a.X[first[0]], data_a.X[first[1]])
            ),
            "G": [float(data_a.y[i]) for i in first],
            "pred": {m: [float(fits[m]["pred"][i]) for i in first] for m in RANKED},
        },
        "models": {
            name: {"feature_set": fit["feature_set"], "folds": fit["folds"]}
            for name, fit in fits.items()
        },
        "metrics": metrics,
        "label_checks": label_checks(data_a, fits),
    }
    exploratory = exploratory_amendment_1(design, data_a, features, fits)
    if exploratory is not None:
        report["exploratory_amendment_1"] = exploratory
    report = _round(report)
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    _write_reply_features(features)
    _write_predictions(data_a, fits)
    write_markdown(report)
    plot_scatter(data_a, fits, report["metrics"])
    plot_ranks(report["metrics"])
    return report


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-v", dest="log_level", default="INFO", help="Logging level")
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level)
    report = build_report(STAGE / "design.json")
    _LOG.info("Wrote '%s' (design sha256 %s)", STAGE / "report.json", report["design_sha256"])


if __name__ == "__main__":
    _main(_parse())
