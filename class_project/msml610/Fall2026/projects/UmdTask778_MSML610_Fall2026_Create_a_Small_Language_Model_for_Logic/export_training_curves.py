#!/usr/bin/env python
"""
Export the training curves and settings of the six final models to one small
JSON file.

The pretraining curves (validation loss, training loss, learning rate) come from
the TensorBoard files in `models/<run>/tb/`, the GRPO curves from
`models/<run>/reward_history.json`, and the settings (epochs, batch size,
learning rate, seed, ...) from the `args.json` of each run. `models/` is not
versioned, so the exported `results/analysis/training_curves.json` is what
`make_figures.py` plots: the figures and tables can be rebuilt without the
checkpoints and without TensorBoard.

This script needs the `tensorboard` package.

# Usage Example

- Export the curves of the six final models:
  > export_training_curves.py

- Write the file somewhere else, keeping at most 100 training-loss points per run:
  > export_training_curves.py --out_file /tmp/curves.json --max_points 100
"""

import argparse
import glob
import json
import logging
import os
from typing import Dict, List, Sequence, Tuple

import confidence_intervals as ci

_LOG = logging.getLogger(__name__)

# #############################################################################
# Constants
# #############################################################################

# Decimals kept for every exported value.
_NDIGITS = 5

# Tolerance between the last logged validation loss and the reported final one.
_LOSS_TOL = 1e-3

# #############################################################################
# Helpers
# #############################################################################


def _read_json(path: str) -> object:
    """
    Read a JSON file.

    :param path: path of the file
    :return: the parsed content
    """
    with open(path, "r") as f:
        return json.load(f)


def _read_scalars(
    tb_dir: str, tags: Sequence[str]
) -> Dict[str, List[Tuple[int, float]]]:
    """
    Read some scalar series of a TensorBoard run.

    :param tb_dir: dir with one `events.out.tfevents.*` file
    :param tags: names of the series to read, e.g., `val/loss`
    :return: {tag: [(step, value)]}
    """
    # Import here, so that the other helpers work without `tensorboard`.
    from tensorboard.backend.event_processing import event_accumulator

    pattern = os.path.join(tb_dir, "**", "*tfevents*")
    files = sorted(glob.glob(pattern, recursive=True))
    if len(files) != 1:
        raise ValueError(
            f"'{tb_dir}': expected 1 event file, found {len(files)}"
        )
    # `scalars=0` keeps every point instead of a 10k sample.
    acc = event_accumulator.EventAccumulator(
        files[0], size_guidance={"scalars": 0}
    )
    acc.Reload()
    available = acc.Tags()["scalars"]
    out: Dict[str, List[Tuple[int, float]]] = {}
    for tag in tags:
        if tag not in available:
            raise ValueError(f"'{tb_dir}': no series '{tag}'")
        out[tag] = [(int(p.step), float(p.value)) for p in acc.Scalars(tag)]
    return out


def _thin(
    points: Sequence[Tuple[int, float]], max_points: int
) -> List[Tuple[int, float]]:
    """
    Keep about `max_points` evenly spaced points, always including the last one.

    :param points: (step, value) pairs
    :param max_points: number of points to keep, at least
    :return: the kept points, in the same order
    """
    if len(points) <= max_points:
        return list(points)
    stride = -(-len(points) // max_points)
    kept = list(points[::stride])
    if kept[-1] != points[-1]:
        kept.append(points[-1])
    return kept


def _columns(
    points: Sequence[Tuple[int, float]], batch_tokens: int, name: str
) -> Dict[str, List[float]]:
    """
    Turn (step, value) pairs into columns, with the tokens seen after each step.

    :param points: (step, value) pairs
    :param batch_tokens: tokens per optimizer step
    :param name: name of the value column, e.g., `loss`
    :return: {`step`, `tokens`, name: lists of equal length}
    """
    return {
        "step": [s for s, _ in points],
        "tokens": [s * batch_tokens for s, _ in points],
        name: [round(v, _NDIGITS) for _, v in points],
    }


# #############################################################################
# Curves
# #############################################################################


def _pretraining_curves(models_dir: str, run: str, max_points: int) -> dict:
    """
    Read the curves of one pretraining run.

    :param run: run name, e.g., `pt2_q125m`
    :param max_points: number of points to keep of the training loss and the
        learning rate; every validation point is kept
    """
    run_dir = os.path.join(models_dir, run)
    args = _read_json(os.path.join(run_dir, "args.json"))
    metrics = _read_json(os.path.join(run_dir, "metrics.json"))
    series = _read_scalars(
        os.path.join(run_dir, "tb"), ["val/loss", "train/loss", "train/lr"]
    )
    val = series["val/loss"]
    # The curve must end at the loss that the paper reports.
    if abs(val[-1][1] - metrics["val_loss"]) > _LOSS_TOL:
        raise ValueError(
            f"'{run}': last val loss {val[-1][1]} != reported {metrics['val_loss']}"
        )
    lr = series["train/lr"]
    batch_tokens = int(args["batch_tokens"])
    return {
        "run": run,
        "batch_tokens": batch_tokens,
        "total_steps": int(args["total_steps"]),
        "peak_lr": float(f"{max(v for _, v in lr):.4g}"),
        "final_lr": float(f"{lr[-1][1]:.4g}"),
        "val": _columns(val, batch_tokens, "loss"),
        "train": _columns(
            _thin(series["train/loss"], max_points), batch_tokens, "loss"
        ),
        "lr": _columns(_thin(lr, max_points), batch_tokens, "lr"),
    }


def _settings(models_dir: str, key: str, pretraining: dict, grpo: dict) -> dict:
    """
    Collect the training settings of the four stages of one size.

    The learning rate of pretraining and of GRPO is the peak of the logged
    schedule, as the run configs hold only a size default for it.

    :param key: size key, e.g., `q125m`
    :param pretraining: curves of the pretraining run, from `_pretraining_curves`
    :param grpo: curves of the GRPO run, from `_grpo_curves`
    :return: {stage: {setting: value}}
    """
    pre_args = _read_json(
        os.path.join(models_dir, pretraining["run"], "args.json")
    )
    out: Dict[str, dict] = {
        "pretrain": {
            "tokens": pre_args["tokens"],
            "batch_tokens": pretraining["batch_tokens"],
            "steps": pretraining["total_steps"],
            "peak_lr": pretraining["peak_lr"],
            "final_lr": pretraining["final_lr"],
            "warmup_fraction": pre_args["warmup_frac"],
            "weight_decay": pre_args["weight_decay"],
            "grad_clip": pre_args["grad_clip"],
            "seed": pre_args["seed"],
        }
    }
    for stage in ("sft_fixes", "rft"):
        args = _read_json(
            os.path.join(models_dir, ci.run_name(stage, key), "args.json")
        )
        out[stage] = {
            "epochs": args["epochs"],
            "batch_size": args["batch_size"],
            "lr": args["lr"],
            "warmup_fraction": args["warmup_frac"],
            "steps": args["total_steps"],
            "examples": args["n_train"],
            "seed": args["seed"],
        }
    grpo_metrics = _read_json(
        os.path.join(models_dir, grpo["run"], "metrics.json")
    )
    out["grpo"] = {"steps": grpo_metrics["steps"], "lr": grpo["learning_rate"]}
    return out


def _grpo_curves(models_dir: str, run: str) -> dict:
    """
    Read the training curves of one GRPO run.

    :param run: run name, e.g., `grpo2_q125m`
    """
    path = os.path.join(models_dir, run, "reward_history.json")
    # The last entry of the history is a training summary, not a logged step.
    rows = [
        r for r in _read_json(path) if "rewards/correctness_reward/mean" in r
    ]
    return {
        "run": run,
        "step": [int(r["step"]) for r in rows],
        "correctness": [
            round(r["rewards/correctness_reward/mean"], _NDIGITS) for r in rows
        ],
        "format": [
            round(r["rewards/format_reward/mean"], _NDIGITS) for r in rows
        ],
        "mean_length": [round(r["completions/mean_length"], 2) for r in rows],
        "entropy": [round(r["entropy"], _NDIGITS) for r in rows],
        "learning_rate": float(f"{max(r['learning_rate'] for r in rows):.4g}"),
    }


# #############################################################################
# Main
# #############################################################################


def _parse() -> argparse.ArgumentParser:
    """
    Build the argument parser.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--models_dir", default="models", help="Training runs")
    parser.add_argument(
        "--out_file",
        default="results/analysis/training_curves.json",
        help="Output file",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=300,
        help="Points kept of the training loss and learning rate of a run",
    )
    parser.add_argument(
        "-v",
        dest="log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosity",
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    """
    Export the pretraining and GRPO curves of the six final models.
    """
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    out: Dict[str, Dict[str, dict]] = {
        "pretraining": {},
        "grpo": {},
        "settings": {},
    }
    for label, key in ci.SIZES:
        pre_run = ci.run_name("pretrained", key)
        grpo_run = ci.run_name("grpo", key)
        _LOG.info("exporting '%s' and '%s'", pre_run, grpo_run)
        out["pretraining"][label] = _pretraining_curves(
            args.models_dir, pre_run, args.max_points
        )
        out["grpo"][label] = _grpo_curves(args.models_dir, grpo_run)
        out["settings"][label] = _settings(
            args.models_dir, key, out["pretraining"][label], out["grpo"][label]
        )
    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)
    with open(args.out_file, "w") as f:
        # Compact: the file is data for the figures, not for reading.
        json.dump(out, f, separators=(",", ":"))
    _LOG.info(
        "wrote '%s' (%d bytes)", args.out_file, os.path.getsize(args.out_file)
    )


if __name__ == "__main__":
    _main(_parse())
