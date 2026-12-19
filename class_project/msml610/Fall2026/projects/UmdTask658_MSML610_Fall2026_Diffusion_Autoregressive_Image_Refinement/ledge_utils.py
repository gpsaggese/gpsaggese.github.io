"""
ledge_utils.py

Utility functions for the LEDGE notebooks (`ledge.API.ipynb` and
`ledge.example.ipynb`).

LEDGE separates the two ways text-to-image self-correction can fail:
- the critic gives a wrong diagnosis (it misses an error or asks for the wrong
  edit), or
- the editor does not execute a correct instruction.

Everything in this file runs on CPU in seconds. It reads saved GenEval result
files and saved demo runs, so the notebooks run inside the class Docker image
without a GPU. The GPU stages (SD1.5, the Qwen3-VL-8B critic, VAREdit-8B) are in
`ledge_demo/` and `pipeline/`.

The critic-output parser and the instruction templates are imported from
`ledge_demo/stage2_critique.py`, so the notebooks use exactly the code that the
demo and the paper used.

Import as:

import ledge_utils as utils
"""

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

_LOG = logging.getLogger(__name__)

# Directory of this file, used to resolve the default data paths.
PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "pipeline" / "results"
DEMO_DIR = PROJECT_DIR / "ledge_demo"
DEMO_OUTPUTS_DIR = PROJECT_DIR / "demo_outputs"

# Make `ledge_demo/stage2_critique.py` importable without changing its code.
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
import stage2_critique as _critique  # noqa: E402

# GenEval task categories, in the order used in the paper.
TASKS = (
    "single_object",
    "two_object",
    "counting",
    "colors",
    "position",
    "color_attr",
)

# Table 1 rows: name shown in the table -> GenEval results of the edited images.
# These are the file names on the cluster (`$R/results`); see the README.
TABLE1_ROWS = {
    "baseline critic": "sd15_qwen_fixed_after_v1.jsonl",
    "zero-shot structured": "sd15_zeroshot_after_v1.jsonl",
    "Molmo rules": "sd15_molmo_rules_after_v2.jsonl",
    "Molmo QLoRA": "sd15_molmo_qlora400_after_v1.jsonl",
    "LEDGE critic": "sd15_critic_lora400_after_v1.jsonl",
    "oracle": "sd15_oracle_after_v1.jsonl",
}
ORIGINAL_SD15 = "sd15_baseline_retry1.jsonl"


# #############################################################################
# GenEval results
# #############################################################################


def image_key(filename: str) -> Tuple[int, int]:
    """
    Return the (prompt id, sample id) of a GenEval image path.

    GenEval writes images as `<run>/<prompt_id>/samples/<sample_id>.png`.

    :param filename: path of the image, as stored in the GenEval results
    :return: (prompt id, sample id)
    """
    path = Path(filename)
    return int(path.parent.parent.name), int(path.stem)


def load_geneval_results(path: Path) -> pd.DataFrame:
    """
    Load a GenEval results JSONL file into one row per image.

    :param path: GenEval results file (one JSON object per line)
    :return: dataframe indexed by (prompt_id, sample_id) with the columns
        `tag` (task category), `prompt`, `correct` and `classes`
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        meta = record["metadata"]
        if isinstance(meta, str):
            meta = json.loads(meta)
        prompt_id, sample_id = image_key(record["filename"])
        rows.append(
            {
                "prompt_id": prompt_id,
                "sample_id": sample_id,
                "tag": record["tag"],
                "prompt": record["prompt"],
                "correct": bool(record["correct"]),
                "classes": tuple(sorted(i["class"] for i in meta["include"])),
            }
        )
    df = pd.DataFrame(rows).set_index(["prompt_id", "sample_id"]).sort_index()
    if df.index.duplicated().any():
        raise ValueError(f"{path}: duplicate images")
    return df


def geneval_scores(results: pd.DataFrame) -> pd.Series:
    """
    Compute the GenEval accuracy per task, the macro score and the micro score.

    The macro score is the mean of the per-task accuracies (the official GenEval
    score); the micro score is the share of all images that are correct.

    :param results: output of `load_geneval_results()`
    :return: percentages indexed by the task names, `macro` and `micro`
    """
    per_task = results.groupby("tag")["correct"].mean() * 100
    per_task = per_task.reindex([t for t in TASKS if t in per_task.index])
    scores = per_task.copy()
    scores["macro"] = per_task.mean()
    scores["micro"] = results["correct"].mean() * 100
    return scores


def mcnemar_exact(repairs: int, regressions: int) -> float:
    """
    Compute the two-sided exact McNemar p-value from the discordant pairs.

    Under the null hypothesis an image that changes outcome is equally likely
    to be repaired or broken, so the smaller count is binomial(n, 1/2).

    :param repairs: images wrong before and correct after
    :param regressions: images correct before and wrong after
    :return: two-sided p-value
    """
    n = repairs + regressions
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(repairs, regressions) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired_comparison(
    before: pd.DataFrame, after: pd.DataFrame
) -> Dict[str, float]:
    """
    Count the repairs and regressions between two runs on the same images.

    :param before: GenEval results of the reference run
    :param after: GenEval results of the compared run, same images
    :return: `repairs`, `regressions` and the exact McNemar `p`
    """
    if not before.index.equals(after.index):
        raise ValueError(
            f"The runs cover different images ({len(before)} vs {len(after)})"
        )
    repairs = int((~before["correct"] & after["correct"]).sum())
    regressions = int((before["correct"] & ~after["correct"]).sum())
    return {
        "repairs": repairs,
        "regressions": regressions,
        "p": mcnemar_exact(repairs, regressions),
    }


def available_table1_rows(
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Path]:
    """
    Return the Table 1 rows whose result files are present.

    :param results_dir: folder with the GenEval results files
    :return: row name -> path, in the paper's order
    """
    found = {}
    for name, file_name in TABLE1_ROWS.items():
        path = Path(results_dir) / file_name
        if path.is_file():
            found[name] = path
        else:
            _LOG.warning("Missing %s: row '%s' is skipped", path, name)
    return found


def build_table1(
    results_dir: Path = RESULTS_DIR, baseline: str = "baseline critic"
) -> pd.DataFrame:
    """
    Build Table 1 of the paper (SD1.5, VAREdit-8B, 2,212 GenEval images).

    Each row is scored on all images. The paired columns compare the row with
    the original images and with the baseline critic.

    :param results_dir: folder with the GenEval results files
    :param baseline: row used for the `vs baseline` columns
    :return: one row per method with macro, micro, repairs, regressions and
        p-values
    """
    original = load_geneval_results(Path(results_dir) / ORIGINAL_SD15)
    methods = {
        name: load_geneval_results(path)
        for name, path in available_table1_rows(results_dir).items()
    }
    rows = [{"method": "original", **_macro_micro(original)}]
    for name, res in methods.items():
        vs_orig = paired_comparison(original, res)
        row = {
            "method": name,
            **_macro_micro(res),
            "repairs": vs_orig["repairs"],
            "regressions": vs_orig["regressions"],
            "p_vs_original": vs_orig["p"],
        }
        if baseline in methods and name != baseline:
            row["p_vs_baseline"] = paired_comparison(methods[baseline], res)["p"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def per_task_table(
    runs: Dict[str, Path],
) -> pd.DataFrame:
    """
    Compute the per-task GenEval accuracy of several runs.

    :param runs: name -> GenEval results file
    :return: tasks as rows, runs as columns, in percent
    """
    return pd.DataFrame(
        {name: geneval_scores(load_geneval_results(p)) for name, p in runs.items()}
    )


def _macro_micro(results: pd.DataFrame) -> Dict[str, float]:
    scores = geneval_scores(results)
    return {"macro": round(scores["macro"], 1), "micro": round(scores["micro"], 1)}


def load_baseline_summaries(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """
    Load the GenEval summaries of the four unedited generators.

    :param results_dir: folder with the `*_baseline_summary.json` files
    :return: one row per generator with per-task accuracy, macro and micro, in
        percent
    """
    rows = {}
    for path in sorted(Path(results_dir).glob("*_baseline_summary.json")):
        summary = json.loads(path.read_text())["baseline"]
        row = {t: 100 * v for t, v in summary["per_task"].items()}
        row["macro"] = 100 * summary["overall_macro"]
        row["micro"] = 100 * summary["image_micro"]
        rows[path.name.split("_")[0]] = row
    df = pd.DataFrame(rows).T
    return df[[t for t in TASKS if t in df.columns] + ["macro", "micro"]]


# #############################################################################
# Critic output -> edit instruction
# #############################################################################


# The critic prompts, as sent to Qwen3-VL-8B.
BASELINE_RULES = _critique.BASELINE_RULES
STRUCTURED_RULES = _critique.RULES_V2


def critic_to_instruction(style: str, raw: str) -> Dict[str, Any]:
    """
    Turn the raw text of a critic into a decision and an edit instruction.

    Output that cannot be parsed or validated becomes `review`, which leaves the
    image unchanged, as in the paper.

    :param style: `structured` (LEDGE critic) or `baseline` (one error type)
    :param raw: text generated by the critic
    :return: `decision`, `instruction` (None unless the decision is edit),
        `diagnosis` (parsed JSON) and `status` (`ok` or `invalid_output`)
    """
    if style not in ("structured", "baseline"):
        raise ValueError(f"Unknown critic style: {style}")
    decision, instruction, diagnosis, status = _critique.interpret(style, raw)
    return {
        "decision": decision,
        "instruction": instruction,
        "diagnosis": diagnosis,
        "status": status,
    }


def render_instruction(edits: List[Dict[str, Any]]) -> str:
    """
    Render a list of structured edits as one instruction for the editor.

    :param edits: edits in the LEDGE critic's schema (`add`, `remove`,
        `recolor`, `move`)
    :return: instruction text, ending with the preservation clause
    """
    return _critique.render(_critique.validate({"decision": "edit", "edits": edits})["edits"])


# #############################################################################
# Saved demo runs
# #############################################################################


def list_demo_jobs(run_dir: Path = DEMO_OUTPUTS_DIR) -> List[Dict[str, Any]]:
    """
    List the finished prompts of a saved `ledge_demo` run.

    :param run_dir: output folder of `ledge_demo/run_demo.sh`
    :return: one dict per prompt with `id`, `prompt`, `dir` and the two
        critiques
    """
    jobs_file = Path(run_dir) / "jobs.json"
    if not jobs_file.is_file():
        _LOG.warning("No saved demo run in %s", run_dir)
        return []
    jobs = []
    for job in json.loads(jobs_file.read_text()):
        job_dir = Path(run_dir) / job["id"]
        if not (job_dir / "edit.json").is_file():
            continue
        critique = json.loads((job_dir / "critique.json").read_text())
        jobs.append(
            {
                "id": job["id"],
                "prompt": job["prompt"],
                "dir": job_dir,
                "base": critique["base"],
                "ours": critique["ours"],
            }
        )
    return jobs


def demo_table(jobs: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Summarize what each critic decided for each demo prompt.

    :param jobs: output of `list_demo_jobs()`
    :return: one row per prompt with both decisions and instructions
    """
    rows = []
    for job in jobs:
        rows.append(
            {
                "prompt": job["prompt"],
                "base decision": job["base"]["decision"],
                "base instruction": job["base"]["instruction"],
                "LEDGE decision": job["ours"]["decision"],
                "LEDGE instruction": job["ours"]["instruction"],
            }
        )
    return pd.DataFrame(rows)


def plot_demo_job(job: Dict[str, Any], *, width: float = 15) -> None:
    """
    Show the original image and the edits from both critics side by side.

    :param job: one element of `list_demo_jobs()`
    :param width: figure width in inches
    """
    panels = [
        ("SD1.5 original", "original.png", ""),
        ("Base Qwen3-VL-8B", "edit_base.png", _caption(job["base"])),
        ("LEDGE critic", "edit_ours.png", _caption(job["ours"])),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(width, width / 3 + 1.2))
    for ax, (title, file_name, text) in zip(axes, panels):
        ax.imshow(Image.open(job["dir"] / file_name).convert("RGB"))
        ax.set_title(title)
        ax.set_xlabel(_wrap(text, 45), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f'Prompt: "{job["prompt"]}"')
    fig.tight_layout()
    plt.show()


def _caption(critique: Dict[str, Any]) -> str:
    if critique["status"] != "ok":
        return "Output could not be parsed: image kept"
    if critique["decision"] != "edit":
        return f"Decision: {critique['decision']}: image kept"
    return critique["instruction"]


def _wrap(text: str, width: int) -> str:
    words, lines, line = text.split(), [], ""
    for word in words:
        if line and len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return "\n".join(lines)


# #############################################################################
# Plots
# #############################################################################


def plot_per_task(
    df: pd.DataFrame, *, title: str, ylabel: str = "GenEval accuracy (%)"
) -> None:
    """
    Plot per-task accuracy as grouped bars, one group per task.

    :param df: tasks as rows, runs as columns (e.g., `per_task_table()`)
    :param title: plot title
    :param ylabel: y-axis label
    """
    tasks = [t for t in TASKS if t in df.index]
    ax = df.loc[tasks].plot.bar(figsize=(10, 4), rot=0, width=0.8)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=min(4, len(df.columns)))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    plt.show()


def failure_breakdown(results: pd.DataFrame) -> pd.DataFrame:
    """
    Count the wrong images per task, to show where a generator fails.

    :param results: output of `load_geneval_results()`
    :return: images, wrong images and share of all wrong images, per task
    """
    by_task = results.groupby("tag")["correct"].agg(images="size", correct="sum")
    by_task["wrong"] = by_task["images"] - by_task["correct"]
    by_task["share of failures (%)"] = 100 * by_task["wrong"] / by_task["wrong"].sum()
    return by_task.reindex([t for t in TASKS if t in by_task.index]).round(1)


def changed_images(
    before: pd.DataFrame, after: pd.DataFrame, *, kind: str, n: int = 5
) -> pd.DataFrame:
    """
    List images that a run repaired or broke, with their prompts.

    :param before: GenEval results of the reference run
    :param after: GenEval results of the compared run
    :param kind: `repairs` or `regressions`
    :param n: number of examples to return
    :return: the first `n` such images
    """
    if kind == "repairs":
        mask = ~before["correct"] & after["correct"]
    elif kind == "regressions":
        mask = before["correct"] & ~after["correct"]
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return before.loc[mask, ["tag", "prompt"]].head(n)



def results_path(file_name: str, results_dir: Optional[Path] = None) -> Path:
    """
    Return the path of a results file in the project's results folder.

    :param file_name: name of the file
    :param results_dir: folder to look in (default `pipeline/results`)
    :return: full path
    """
    return Path(results_dir or RESULTS_DIR) / file_name
