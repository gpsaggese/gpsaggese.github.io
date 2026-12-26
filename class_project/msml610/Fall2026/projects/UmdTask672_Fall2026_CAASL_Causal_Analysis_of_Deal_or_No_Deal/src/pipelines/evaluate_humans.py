"""Prepare and optionally evaluate human decisions with audited run artifacts."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

from src.build_dataset import build_dataset
from src.cleaner import clean
from src.evaluation.human_decisions import (
    accepted_offer_shortfalls, compare_decisions, offer_ev_by_round, validate_decision_rows,
)
from src.evaluation.uncertainty import bootstrap_summary, make_indices
from src.features import build_features
from src.load_zbw import load_zbw
from src.strategies.ev_strategy import validate_tolerance


SHOW_ID = "show_id"
ROUND = "round"
SERIES_ID = "series_id"
STAGE = "stage"
REASON = "reason"
CONFIG_KEYS = {
    "series", "seed", "output_dir", "stages", "tol", "sample_policy",
    "exclude_special_show_flags", "raw_path", "bootstrap_reps", "min_group_n",
}
REQUIRED_CONFIG_KEYS = {"seed", "output_dir", "stages", "tol"}
EVALUATION_ARTIFACTS = ("decision_comparison", "accepted_offer_shortfalls", "offer_ev_by_round", "summary")


def resolve_config(config: dict) -> dict:
    """Validate settings and resolve the fixed baseline_v1 sample policy."""
    if not isinstance(config, dict):
        raise ValueError("config must be an object")
    unknown = config.keys() - CONFIG_KEYS
    missing = REQUIRED_CONFIG_KEYS - config.keys()
    if unknown or missing:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}; missing keys: {sorted(missing)}")
    policy = config.get("sample_policy", "baseline_v1")
    if policy != "baseline_v1":
        raise ValueError(f"Unknown sample_policy: {policy!r}")
    config = {
        "sample_policy": policy, "series": [2.0, 3.0, 3.1],
        "exclude_special_show_flags": [1, 2, 3],
        "raw_path": "data/raw/zbw/deal-data.txt", "bootstrap_reps": 2000, "min_group_n": 20, **config,
    }
    series = config["series"]
    if (not isinstance(series, list) or not series
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in series)):
        raise ValueError("series must be a nonempty list of finite numbers")
    if series != [2.0, 3.0, 3.1]:
        raise ValueError("series must match sample_policy baseline_v1: [2.0, 3.0, 3.1]")
    flags = config["exclude_special_show_flags"]
    if (not isinstance(flags, list) or any(type(flag) is not int for flag in flags)
            or flags != [1, 2, 3]):
        raise ValueError("exclude_special_show_flags must match sample_policy baseline_v1: [1, 2, 3]")
    if not isinstance(config["raw_path"], str) or not config["raw_path"].strip():
        raise ValueError("raw_path must be a nonempty string")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(config["bootstrap_reps"]) is not int or config["bootstrap_reps"] <= 0:
        raise ValueError("bootstrap_reps must be a positive integer")
    if type(config["min_group_n"]) is not int or config["min_group_n"] <= 0:
        raise ValueError("min_group_n must be a positive integer")
    if not isinstance(config["output_dir"], str) or not config["output_dir"].strip():
        raise ValueError("output_dir must be a nonempty string")
    if config["stages"] not in (["prepare"], ["prepare", "evaluate"]):
        raise ValueError('stages must be ["prepare"] or ["prepare", "evaluate"]')
    validate_tolerance(config["tol"])
    return config


def load_config(path: str | Path) -> dict:
    """Load and validate the preparation configuration."""
    config = json.loads(Path(path).read_text())
    return resolve_config(config)


def load_audited_run(run_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load features and configuration from one explicitly selected completed run."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if (manifest.get("status") not in ("complete", "failed")
            or manifest.get("stages", {}).get("prepare") != "complete"):
        raise ValueError(f"Run is not a completed preparation: {run_dir}")
    config_path = run_dir / "config.json"
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != manifest.get("config_sha256"):
        raise ValueError(f"Run config hash does not match manifest: {run_dir}")
    config = load_config(config_path)
    features = pd.read_csv(run_dir / "features.csv")
    sample_ids = pd.read_csv(run_dir / "sample_ids.csv")
    if not features[[SHOW_ID, ROUND]].equals(sample_ids):
        raise ValueError(f"{SHOW_ID}, {ROUND}: run features do not match sample_ids")
    counts = pd.read_csv(run_dir / "stage_counts.csv")
    offers = counts.loc[counts[STAGE].eq("offers")]
    if (len(offers) != 1 or offers.iloc[0]["rows"] != len(features)
            or offers.iloc[0]["shows"] != features[SHOW_ID].nunique()):
        raise ValueError(f"{SHOW_ID}: run feature row/show counts do not match stage_counts")
    return features, config


def load_stage_counts(run_dir: str | Path) -> pd.DataFrame:
    """Load stage counts after verifying the selected run's audit records."""
    load_audited_run(run_dir)
    return pd.read_csv(Path(run_dir) / "stage_counts.csv")


def _prepare(raw: pd.DataFrame, config: dict) -> tuple:
    """Prepare artifacts in O(n log n) time and O(n) space for n rounds."""
    cleaned = clean(
        raw, series=config["series"],
        exclude_special_show_flags=config["exclude_special_show_flags"],
    )
    series_rows = raw.loc[raw[SERIES_ID].isin(config["series"])]
    reconstructed, mismatches = build_dataset(cleaned)
    features = build_features(reconstructed, tol=config["tol"])
    features = validate_decision_rows(features, tol=config["tol"])
    frames = [raw, series_rows, cleaned, reconstructed, features]
    stages = ["raw", "series_filter", "special_show", "reconstruction", "offers"]
    reasons = ["series_filter", "special_show", "reconstruction_mismatch", "no_usable_offers"]
    counts = pd.DataFrame([
        {STAGE: stage, "rows": len(frame), "shows": frame[SHOW_ID].nunique()}
        for stage, frame in zip(stages, frames)
    ])
    exclusions = []
    for before, after, stage, reason in zip(frames, frames[1:], stages[1:], reasons):
        before_ids = pd.Index(before[SHOW_ID].unique())
        after_ids = pd.Index(after[SHOW_ID].unique())
        removed = before_ids.difference(after_ids, sort=False)
        before_keys = pd.MultiIndex.from_frame(before[[SHOW_ID, ROUND]])
        after_keys = pd.MultiIndex.from_frame(after[[SHOW_ID, ROUND]])
        removed_rows = (~before_keys.isin(after_keys)).sum()
        if (not after_keys.isin(before_keys).all()
                or len(before) != len(after) + removed_rows
                or len(before_ids) != len(after_ids) + len(removed)):
            raise ValueError(
                f"{SHOW_ID}: stage {stage} counts do not reconcile "
                f"({len(before)} to {len(after)} rows)"
            )
        exclusions.append(pd.DataFrame({SHOW_ID: removed, STAGE: stage, REASON: reason}))
    exclusions = pd.concat(exclusions, ignore_index=True)
    mismatch_ids = set(mismatches[SHOW_ID])
    recorded_ids = set(exclusions.loc[exclusions[STAGE].eq("reconstruction"), SHOW_ID])
    if mismatch_ids != recorded_ids:
        raise ValueError(
            f"{SHOW_ID}: reconstruction mismatch counts do not reconcile "
            f"({len(mismatches)} mismatch rows)"
        )
    return features, exclusions, counts


def evaluate_tables(features: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Return validated evaluation artifacts using one seeded eligible-show draw matrix."""
    config = resolve_config(config)
    comparison = compare_decisions(features, tol=config["tol"])
    shortfalls = accepted_offer_shortfalls(features, tol=config["tol"])
    idx = (make_indices(len(shortfalls), config["bootstrap_reps"], config["seed"])
           if len(shortfalls) else np.empty((config["bootstrap_reps"], 0), dtype=int))
    return {
        "decision_comparison": comparison,
        "accepted_offer_shortfalls": shortfalls,
        "offer_ev_by_round": offer_ev_by_round(features),
        "summary": bootstrap_summary(comparison, shortfalls, idx, config["min_group_n"], tol=config["tol"]),
    }


def _git_state() -> tuple[str, bool | str]:
    try:
        root = Path(__file__).resolve().parents[2]
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, check=True,
            capture_output=True, text=True,
        ).stdout
        return commit, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


def parse_pipeline_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Load optional JSON defaults while preserving existing CLI overrides."""
    parser.add_argument("--config", type=Path)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config", type=Path)
    config_path = probe.parse_known_args()[0].config
    if config_path is not None:
        config = json.loads(config_path.read_text())
        actions = {action.dest: action for action in parser._actions if action.dest not in {"help", "config"}}
        if not isinstance(config, dict) or config.keys() - actions.keys():
            raise ValueError("config: unknown keys or non-object settings")
        for name, value in config.items():
            action = actions[name]
            values = value if action.nargs == "+" else [value]
            if action.nargs == "+" and (not isinstance(values, list) or not values):
                raise ValueError(f"{name}: config requires a nonempty list")
            converted = []
            for item in values:
                if ((action.type in (int, float) and (
                        isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)))
                        or (action.type is int and not isinstance(item, int))
                        or (action.type is Path and not isinstance(item, str))):
                    raise ValueError(f"{name}: invalid config value")
                try:
                    item = action.type(item) if action.type else item
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{name}: invalid config value") from error
                if action.choices is not None and item not in action.choices:
                    raise ValueError(f"{name}: invalid config choice")
                converted.append(item)
            action.default = converted if action.nargs == "+" else converted[0]
            action.required = False
    return parser.parse_args()


def write_pipeline_metadata(
    output_dir: Path, settings: dict, inputs: list[Path], sample_ids: pd.DataFrame,
) -> None:
    """Save resolved settings, sample/split IDs, input hashes and software beside outputs."""
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in settings.items() if key not in {"config", "pipeline", "resolved"}}
    config_bytes = (json.dumps(config, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    commit, dirty = _git_state()
    manifest = {
        "status": "complete", "git_commit": commit, "dirty": dirty,
        "pipeline": settings["pipeline"], "resolved_settings": settings.get("resolved", {}),
        "end_time": datetime.now(timezone.utc).isoformat(),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "python_version": platform.python_version(), "python_executable": sys.executable,
        "package_versions": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "statsmodels",
        )},
        "artifacts": {path.stem: str(path) for path in sorted(output_dir.glob("*.csv"))},
    }
    (output_dir / "config.json").write_bytes(config_bytes)
    sample_ids.to_csv(output_dir / "sample_ids.csv", index=False)
    manifest["artifacts"].update(config=str(output_dir / "config.json"),
                                 sample_ids=str(output_dir / "sample_ids.csv"))
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run_prepare(config: dict, raw_path: str | Path) -> Path:
    """Run requested stages and return the unique directory containing their audit trail."""
    config = resolve_config(config)
    config["raw_path"] = str(raw_path)
    config_bytes = (json.dumps(config, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    start = datetime.now(timezone.utc)
    run_dir = Path(config["output_dir"]) / f'{start.strftime("%Y%m%dT%H%M%S%fZ")}-{config_hash[:8]}'
    run_dir.mkdir(parents=True, exist_ok=False)
    artifacts = {
        name: str(run_dir / filename) for name, filename in {
            "config": "config.json", "features": "features.csv",
            "exclusions": "exclusions.csv", "stage_counts": "stage_counts.csv",
            "sample_ids": "sample_ids.csv", "manifest": "manifest.json",
        }.items()
    }
    if "evaluate" in config["stages"]:
        artifacts.update({name: str(run_dir / f"{name}.csv") for name in EVALUATION_ARTIFACTS})
    manifest = {
        "git_commit": "unknown", "dirty": "unknown", "raw_sha256": None,
        "config_sha256": config_hash, "status": "running",
        "stages": {"prepare": "running"}, "start_time": start.isoformat(),
        "end_time": None, "artifacts": artifacts,
        "sample_policy": {
            "name": config["sample_policy"],
            "reconstruction_failures": "exclude_entire_show",
            "offer_selection": "observed_nonterminal_offers_through_first_deal",
        },
    }
    manifest_path = Path(artifacts["manifest"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    current_stage = "prepare"
    try:
        Path(artifacts["config"]).write_bytes(config_bytes)
        manifest["git_commit"], manifest["dirty"] = _git_state()
        manifest["raw_sha256"] = hashlib.sha256(Path(raw_path).read_bytes()).hexdigest()
        features, exclusions, counts = _prepare(load_zbw(raw_path), config)
        features.to_csv(artifacts["features"], index=False)
        exclusions.to_csv(artifacts["exclusions"], index=False)
        counts.to_csv(artifacts["stage_counts"], index=False)
        features[[SHOW_ID, ROUND]].to_csv(artifacts["sample_ids"], index=False)
        manifest["stages"]["prepare"] = "complete"
        if "evaluate" in config["stages"]:
            current_stage = "evaluate"
            manifest["stages"]["evaluate"] = "running"
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            tables = evaluate_tables(features, config)
            for name, table in tables.items():
                table.to_csv(artifacts[name], index=False)
            missing = [name for name in EVALUATION_ARTIFACTS if not Path(artifacts[name]).is_file()]
            if missing:
                raise ValueError(f"evaluate: {len(missing)} missing artifacts: {missing}")
            manifest["stages"]["evaluate"] = "complete"
        manifest["status"] = "complete"
        manifest["end_time"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    except Exception as error:
        manifest.update(status="failed", error=str(error), end_time=datetime.now(timezone.utc).isoformat())
        manifest["stages"][current_stage] = "failed"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        raise
    return run_dir


def main() -> None:
    """Parse the configuration path and run its requested stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    run_prepare(config, config["raw_path"])


if __name__ == "__main__":
    main()
