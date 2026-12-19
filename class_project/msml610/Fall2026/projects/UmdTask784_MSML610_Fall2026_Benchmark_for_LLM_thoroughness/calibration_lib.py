"""
Compare what a model says about its own answer with what it actually found.

This is the analysis of the self-report runs (`run_lib.py --self_report`).
After its list, the model reports how many lines it listed, whether it checked
every line, and how confident it is (0 to 100) that the list is complete.
Against the scored rows, this module measures:
- count: whether the reported count is the real length of the list
- checked all: recall of the answers that claim to have checked every line
- confidence: the gap between confidence / 100 and recall, per answer and
  on average per cell (positive means overconfident)
- effect of asking: recall with and without the self-report on the same
  document (same model, rule, N, L and seed)

Example, with a plain run and a self-report run on the same cells:

> python calibration_lib.py \
    --results results/b1_plain.jsonl results/b1_report.jsonl \
    --out_dir results/b1

Import as:

import calibration_lib as callib
"""

import argparse
import logging
import pathlib

import matplotlib

matplotlib.use("Agg")
import analysis_lib as analib
import matplotlib.pyplot as plt
import pandas as pd

_LOG = logging.getLogger(__name__)

# Columns that identify one document and one request setting.
_DOC_KEYS = ["model", "effort", "max_tokens", "rule", "L", "n", "seed"]
_CELL_KEYS = ["rule", "L", "n"]
# Same palette as `analysis_lib`: blue steps for L, one marker per rule.
_L_COLORS = ["#86b6ef", "#2a78d6", "#104281"]
_MARKERS = {"bare_except": "o", "docstring_params": "s"}
# Rule names as written in the paper.
_RULE_NAMES = {"bare_except": "bare except", "docstring_params": "docstrings"}
_TEXT = "#52514e"
_GRID = "#e4e3df"


# #############################################################################
# Tables
# #############################################################################


def add_report_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return the rows with the self-report compared with the score.

    Adds:
    - `self_report`: False for rows written before the option existed
    - `n_listed`: lines in the parsed list (hits plus false positives)
    - `count_ok`: the reported count equals `n_listed` (None if no count)
    - `confidence`: `sr_confidence` / 100
    - `gap`: `confidence` - recall
    """
    df = df.copy()
    if "self_report" not in df:
        df["self_report"] = False
    df["self_report"] = df["self_report"].fillna(False).astype(bool)
    for col in ("sr_count", "sr_checked_all", "sr_confidence"):
        if col not in df:
            df[col] = None
    df["n_listed"] = [
        len(hits) + len(fps)
        for hits, fps in zip(df["hit_lines"], df["fp_lines"])
    ]
    df["count_ok"] = [
        None if pd.isna(count) else int(count) == listed
        for count, listed in zip(df["sr_count"], df["n_listed"])
    ]
    df["confidence"] = df["sr_confidence"].astype(float) / 100
    df["gap"] = df["confidence"] - df["recall"]
    return df


def summarize_calibration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return, per (rule, L, N), the self-report against recall.

    `df` is the output of `add_report_columns`; only self-report rows are
    used. Shares are over the answers that gave the field.
    """
    rows = df[df["self_report"]].copy()
    rows["checked_yes"] = rows["sr_checked_all"].map(
        lambda x: None if pd.isna(x) else bool(x)
    )
    summary = (
        rows.groupby(_CELL_KEYS)
        .agg(
            docs=("recall", "size"),
            recall=("recall", "mean"),
            min_recall=("recall", "min"),
            confidence=("confidence", "mean"),
            gap=("gap", "mean"),
            count_ok=("count_ok", lambda s: s.dropna().astype(bool).mean()),
            checked_all=(
                "checked_yes",
                lambda s: s.dropna().astype(bool).mean(),
            ),
            no_report=("sr_confidence", lambda s: int(s.isna().sum())),
        )
        .reset_index()
    )
    return summary


def pair_with_plain(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return one row per document answered both with and without the
    self-report, with both recalls and their difference (report - plain).
    """
    cols = _DOC_KEYS + ["recall"]
    plain = df[~df["self_report"]][cols]
    report = df[df["self_report"]][cols]
    paired = report.merge(
        plain, on=_DOC_KEYS, suffixes=("_report", "_plain"), how="inner"
    )
    paired["diff"] = paired["recall_report"] - paired["recall_plain"]
    n_unpaired = len(report) - len(paired)
    if n_unpaired:
        _LOG.warning("%d self-report answers have no plain answer", n_unpaired)
    return paired


def checked_all_vs_recall(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return recall of the self-report answers grouped by their "checked
    every line" claim (yes, no, or missing).
    """
    rows = df[df["self_report"]].copy()
    rows["claim"] = rows["sr_checked_all"].map(
        lambda x: "missing" if pd.isna(x) else ("yes" if x else "no")
    )
    rows["perfect"] = rows["recall"] == 1.0
    return (
        rows.groupby(["claim", "L"])
        .agg(
            answers=("recall", "size"),
            recall=("recall", "mean"),
            perfect=("perfect", "mean"),
        )
        .reset_index()
    )


def _fmt(x: object, digits: int = 2) -> str:
    """
    Return `x` for a LaTeX cell: "--" if missing, a math minus if negative.
    """
    if pd.isna(x):
        return "--"
    text = f"{x:.{digits}f}"
    return f"$-${text[1:]}" if text.startswith("-") else text


def write_latex_table(
    summary: pd.DataFrame, paired: pd.DataFrame, out_tex: str
) -> None:
    """
    Write the per-cell table (booktabs) used in the calibration section.

    Columns: rule, L, N, documents, recall without and with the self-report,
    mean confidence / 100, mean gap, share of correct counts, and share of
    "checked every line" claims.
    """
    plain = (
        paired.groupby(_CELL_KEYS)["recall_plain"].mean().rename("recall_plain")
    )
    table = summary.merge(plain, on=_CELL_KEYS, how="left")
    names = {
        "bare_except": r"bare \texttt{except:}",
        "docstring_params": "docstrings",
    }
    header = (
        r"Rule & $L$ & $N$ & Docs & Recall (plain) & Recall (report) & "
        r"Conf. & Gap & Count ok & Checked all \\"
    )
    lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule", header, r"\midrule"]
    for _, r in table.sort_values(["rule", "L", "n"]).iterrows():
        lines.append(
            f"{names.get(r['rule'], r['rule'])} & {r['L']:,} & {r['n']} & "
            f"{r['docs']} & {_fmt(r['recall_plain'])} & {_fmt(r['recall'])} & "
            f"{_fmt(r['confidence'])} & {_fmt(r['gap'])} & "
            f"{_fmt(r['count_ok'])} & {_fmt(r['checked_all'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    pathlib.Path(out_tex).write_text("\n".join(lines), encoding="utf-8")


# #############################################################################
# Plot
# #############################################################################


def plot_confidence_vs_recall(df: pd.DataFrame, out_png: str) -> None:
    """
    Plot each self-report answer: recall on x, confidence / 100 on y.

    Points above the diagonal are overconfident. Color is L (light short,
    dark long), the marker is the rule.
    """
    rows = df[df["self_report"] & df["confidence"].notna()]
    ls = sorted(rows["L"].unique())
    step = (len(_L_COLORS) - 1) / max(len(ls) - 1, 1)
    colors = {
        n_lines: _L_COLORS[round(i * step)] for i, n_lines in enumerate(ls)
    }
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=_TEXT, lw=0.8, ls="--", zorder=1)
    for (rule, n_lines), sub in rows.groupby(["rule", "L"]):
        ax.scatter(
            sub["recall"],
            sub["confidence"],
            s=26,
            color=colors[n_lines],
            marker=_MARKERS.get(rule, "^"),
            edgecolor="white",
            linewidth=0.5,
            alpha=0.9,
            label=f"{_RULE_NAMES.get(rule, rule)}, L={n_lines:,}",
            zorder=2,
        )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Recall (measured)", color=_TEXT)
    ax.set_ylabel("Confidence / 100 (self-reported)", color=_TEXT)
    ax.grid(color=_GRID, lw=0.6)
    ax.tick_params(colors=_TEXT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# #############################################################################
# Command line
# #############################################################################


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = add_report_columns(analib.load_results(*args.results))
    df = df[df["mode"] == "list"]
    summary = summarize_calibration(df)
    paired = pair_with_plain(df)
    checked = checked_all_vs_recall(df)
    summary.to_csv(out / "calibration_summary.csv", index=False)
    paired.to_csv(out / "calibration_paired.csv", index=False)
    checked.to_csv(out / "calibration_checked_all.csv", index=False)
    write_latex_table(summary, paired, str(out / "calibration.tex"))
    # PNG to look at, PDF (vector) for the paper.
    plot_confidence_vs_recall(df, str(out / "calibration.png"))
    plot_confidence_vs_recall(df, str(out / "calibration.pdf"))
    pd.set_option("display.width", 160)
    print(summary.to_string(index=False))
    print(checked.to_string(index=False))
    if len(paired):
        print(
            f"paired documents: {len(paired)}, mean recall change with the "
            f"self-report: {paired['diff'].mean():+.3f}"
        )


if __name__ == "__main__":
    _main()
