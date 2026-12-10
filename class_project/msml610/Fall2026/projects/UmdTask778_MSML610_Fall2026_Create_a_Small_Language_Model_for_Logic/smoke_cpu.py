#!/usr/bin/env python
"""
CPU smoke run: every training stage end to end on a tiny model, no GPU.

Runs the same scripts as the real experiments, in order, with the tiny
settings of `configs/smoke_cpu.json`:

1. `build_corpus.py`     synthetic corpus + tokenizer (no downloads)
2. `pretrain.py`         2-layer Qwen2-style model (`qtiny`)
3. `sft.py`              supervised fine-tuning (loss on solutions only)
4. `posttrain_sample.py` sample and score completions, write RFT pairs
5. `sft.py`              RFT: fine-tune on the correct samples
6. `grpo.py`             GRPO with the exact-match reward (TRL)
7. `evaluate.py`         greedy + pass@k evaluation of the GRPO model

It checks that the code path of each stage works (shapes, file formats,
checkpoints, metrics files); the model is far too small to learn the tasks.
It takes seconds on a laptop and a few minutes on a slow CPU node (174 s on a
Zaratan CPU node); the Docker test runs it.

Example:

> python smoke_cpu.py --out models/smoke_cpu
> python smoke_cpu.py --out /tmp/smoke --stages corpus pretrain sft

Import as:

import smoke_cpu
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List

_LOG = logging.getLogger("smoke_cpu")

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs",
                              "smoke_cpu.json")
STAGES = ["corpus", "pretrain", "sft", "sample", "rft", "grpo", "evaluate"]


def to_argv(flags: Dict[str, Any]) -> List[str]:
    """
    Turn a `{"--flag": value}` dict from the config into command-line arguments.

    - `True` becomes a bare flag and `False` / `None` drop it.
    - A list becomes several values after one flag (e.g. `--ks 1 2`).
    - Everything else is converted with `str()`.

    :param flags: flag -> value
    :return: argument list for a script's `main(argv)`
    """
    argv: List[str] = []
    for flag, value in flags.items():
        if not flag.startswith("--"):
            raise ValueError(f"config keys must be command-line flags, got {flag!r}")
        if value is True:
            argv.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            argv.append(flag)
            argv.extend(str(v) for v in value)
        else:
            argv.extend([flag, str(value)])
    return argv


def load_config(path: str) -> Dict[str, Any]:
    """
    Load and check a smoke config (a mixture plus one flag dict per stage).
    """
    with open(path) as f:
        cfg = json.load(f)
    missing = [s for s in STAGES if s not in cfg.get("stages", {})]
    if "mixture" not in cfg or missing:
        raise ValueError(f"{path}: needs 'mixture' and stages {STAGES}; missing {missing}")
    return cfg


def paths(out: str) -> Dict[str, str]:
    """
    Return the directory of every stage's output under `out`.
    """
    return {
        "mixture": os.path.join(out, "mixture.json"),
        "corpus": os.path.join(out, "corpus"),
        "pretrain": os.path.join(out, "pretrain"),
        "sft": os.path.join(out, "sft"),
        "sample": os.path.join(out, "samples"),
        "rft": os.path.join(out, "rft"),
        "grpo": os.path.join(out, "grpo"),
        "evaluate": os.path.join(out, "eval"),
        "ledger": os.path.join(out, "runs.jsonl"),
        # Never created: points the real-data options to "nothing there", so a
        # smoke run on the cluster ignores the real datasets too.
        "no_real": os.path.join(out, "no_real_data"),
    }


def stage_argv(stage: str, cfg: Dict[str, Any], p: Dict[str, str]) -> List[str]:
    """
    Build the full argument list of one stage: inputs / outputs plus config flags.
    """
    flags = to_argv(cfg["stages"][stage])
    ledger = ["--ledger", p["ledger"]]
    no_real = ["--real-eval-dir", p["no_real"], "--raw-dir", p["no_real"]]
    if stage == "corpus":
        return ["--out", p["corpus"], "--mixture", p["mixture"]] + flags
    if stage == "pretrain":
        return ["--corpus", p["corpus"], "--out", p["pretrain"], "--eval-jsonl"] + flags + ledger
    if stage == "sft":
        return (["--init", os.path.join(p["pretrain"], "final"), "--corpus", p["corpus"],
                 "--out", p["sft"]] + no_real + flags + ledger)
    if stage == "sample":
        return (["--model", os.path.join(p["sft"], "best"), "--corpus", p["corpus"],
                 "--out", p["sample"]] + no_real + flags)
    if stage == "rft":
        return (["--init", os.path.join(p["sft"], "best"), "--corpus", p["corpus"],
                 "--out", p["rft"],
                 "--extra-pairs", os.path.join(p["sample"], "rft_pairs.jsonl")]
                + no_real + flags + ledger)
    if stage == "grpo":
        return (["--init", os.path.join(p["rft"], "best"), "--corpus", p["corpus"],
                 "--out", p["grpo"]] + no_real + flags + ledger)
    if stage == "evaluate":
        return (["--model", os.path.join(p["grpo"], "final"), "--name", "smoke_grpo",
                 "--stage", "grpo", "--eval-dir", os.path.join(p["corpus"], "eval"),
                 "--out", p["evaluate"]] + flags + ledger)
    raise ValueError(f"unknown stage {stage!r}")


def _entry_points() -> Dict[str, Callable[[List[str]], Any]]:
    """
    Import the stage scripts lazily (torch / transformers load only when needed).
    """
    import build_corpus
    import evaluate
    import grpo
    import posttrain_sample
    import pretrain
    import sft

    return {
        "corpus": build_corpus.main,
        "pretrain": pretrain.main,
        "sft": sft.main,
        "sample": posttrain_sample.main,
        "rft": sft.main,
        "grpo": grpo.main,
        "evaluate": evaluate.main,
    }


def expected_outputs(p: Dict[str, str]) -> Dict[str, str]:
    """
    Return the file each stage must leave behind (checked after the stage runs).
    """
    return {
        "corpus": os.path.join(p["corpus"], "tokenizer", "tokenizer.json"),
        "pretrain": os.path.join(p["pretrain"], "final", "config.json"),
        "sft": os.path.join(p["sft"], "best", "config.json"),
        "sample": os.path.join(p["sample"], "summary.json"),
        "rft": os.path.join(p["rft"], "best", "config.json"),
        "grpo": os.path.join(p["grpo"], "final", "config.json"),
        "evaluate": os.path.join(p["evaluate"], "eval_metrics.json"),
    }


def run(out: str, config: str = DEFAULT_CONFIG, stages: List[str] = None) -> Dict[str, Any]:
    """
    Run the selected stages in pipeline order and write `<out>/smoke_summary.json`.

    :param out: output directory (created if missing)
    :param config: smoke config JSON
    :param stages: subset of `STAGES` (default: all); later stages need the
        outputs of earlier ones, from this run or a previous one in `out`
    :return: summary with the seconds per stage and the evaluation metrics
    """
    stages = stages or STAGES
    unknown = sorted(set(stages) - set(STAGES))
    if unknown:
        raise ValueError(f"unknown stages {unknown}; choose from {STAGES}")
    cfg = load_config(config)
    p = paths(out)
    os.makedirs(out, exist_ok=True)
    with open(p["mixture"], "w") as f:
        json.dump(cfg["mixture"], f, indent=2)
    mains = _entry_points()
    outputs = expected_outputs(p)
    summary: Dict[str, Any] = {"config": os.path.abspath(config), "out": os.path.abspath(out),
                               "seconds": {}}
    t_all = time.time()
    for stage in [s for s in STAGES if s in stages]:
        argv = stage_argv(stage, cfg, p)
        _LOG.info("=== %s: %s", stage, " ".join(argv))
        t0 = time.time()
        mains[stage](argv)
        summary["seconds"][stage] = round(time.time() - t0, 1)
        if not os.path.exists(outputs[stage]):
            raise RuntimeError(f"stage {stage!r} did not write {outputs[stage]}")
        _LOG.info("=== %s done in %.1f s", stage, summary["seconds"][stage])
    summary["total_seconds"] = round(time.time() - t_all, 1)
    if "evaluate" in stages:
        with open(outputs["evaluate"]) as f:
            per_set = json.load(f)["per_set"]
        summary["eval_sets"] = sorted(per_set)
        summary["exact_match"] = {k: v.get("exact_match") for k, v in per_set.items()}
    with open(os.path.join(out, "smoke_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="models/smoke_cpu", help="output dir (gitignored under models/)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    a = ap.parse_args(argv)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    summary = run(a.out, a.config, a.stages)
    print(f"SMOKE OK: {len(summary['seconds'])} stages in {summary['total_seconds']} s "
          f"-> {os.path.join(a.out, 'smoke_summary.json')}")


if __name__ == "__main__":
    _main()
