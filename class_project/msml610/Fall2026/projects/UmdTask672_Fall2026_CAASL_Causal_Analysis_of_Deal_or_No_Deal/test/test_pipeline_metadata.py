"""Regression checks for extension run metadata and unchanged calculations."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from src.pipelines.evaluate_humans import parse_pipeline_args, resolve_config


@pytest.mark.parametrize("name", [
    "evaluate_risk", "analyze_risk_patterns", "evaluate_smooth_round_gamma",
    "analyze_previous_outcomes", "analyze_matched_outcomes",
])
def test_pipeline_metadata_preserves_outputs_and_replays_config(name, tmp_path, monkeypatch):
    module = importlib.import_module(f"src.pipelines.{name}")
    features = pd.DataFrame({
        "show_id": [1, 2, 3, 4, 5, 6], "round": [2] * 6,
        "board_list": ["[0, 100]"] * 6, "board_ev": [50.] * 6,
        "bank_offer": [40., 60., 40., 60., 40., 60.], "decision": [0, 1, 0, 1, 0, 1],
        "offer_ev_ratio": [.8, 1.2, .8, 1.2, .8, 1.2],
        "normalized_luck": [-.1, .1, -.2, .2, -.3, .3],
    })
    run = tmp_path / "run"
    run.mkdir()
    features.to_csv(run / "features.csv", index=False)
    features[["show_id", "round"]].to_csv(run / "sample_ids.csv", index=False)
    pd.DataFrame([{"stage": "offers", "rows": 6, "shows": 6}]).to_csv(run / "stage_counts.csv", index=False)
    config = resolve_config({"seed": 42, "output_dir": "unused", "stages": ["prepare"], "tol": 1e-6})
    (run / "config.json").write_text(json.dumps(config))
    (run / "manifest.json").write_text(json.dumps({
        "status": "complete", "stages": {"prepare": "complete"},
        "config_sha256": hashlib.sha256((run / "config.json").read_bytes()).hexdigest(),
    }))
    if name == "evaluate_risk":
        args = ["--run-dir", str(run), "--gammas", "-0.3", "0", "0.3"]
        input_path = run / "features.csv"
    elif name in {"analyze_risk_patterns", "evaluate_smooth_round_gamma"}:
        rows = pd.concat([features.assign(gamma=gamma) for gamma in [-.3, 0., .3]], ignore_index=True)
        rows = rows.assign(actual_deal=rows.decision, predicted_deal=rows.decision, agreement=True)
        input_path = tmp_path / "risk.csv"
        rows.to_csv(input_path, index=False)
        args = ["--input", str(input_path)]
    else:
        input_path = run / "features.csv"
        args = ["--input", str(input_path), "--bootstrap-reps", "0"]
        if name == "analyze_matched_outcomes":
            args += ["--caliper", "3"]
        if name == "analyze_previous_outcomes":
            # Regression fitting is independent of metadata; six rows exercise the prediction path.
            monkeypatch.setattr(module, "association_analysis", lambda *args: None)
            monkeypatch.setattr(module, "robustness_analysis", lambda *args: None)
            args += ["--test-size", ".5"]
    original_writer = module.write_pipeline_metadata
    before, after, replay = [tmp_path / label for label in ["before", "after", "replay"]]
    for output, writer in [(before, lambda *args: None), (after, original_writer)]:
        monkeypatch.setattr(module, "write_pipeline_metadata", writer)
        monkeypatch.setattr(sys, "argv", [name, *args, "--output-dir", str(output)])
        module.main()
    manifest = json.loads((after / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["pipeline"] == name
    assert manifest["config_sha256"] == hashlib.sha256((after / "config.json").read_bytes()).hexdigest()
    assert manifest["input_sha256"][str(input_path)] == hashlib.sha256(input_path.read_bytes()).hexdigest()
    assert all(manifest["package_versions"].values())
    assert manifest["python_version"]
    assert manifest["git_commit"]
    assert all(Path(path).is_file() for path in manifest["artifacts"].values())
    ids = pd.read_csv(after / "sample_ids.csv")
    assert len(ids) == 6
    assert not ids.duplicated(["show_id", "round"]).any()
    if name in {"evaluate_smooth_round_gamma", "analyze_previous_outcomes"}:
        assert set(ids.split) == {"train", "test"}
        assert set(ids.loc[ids.split.eq("train"), "show_id"]).isdisjoint(
            ids.loc[ids.split.eq("test"), "show_id"])
    monkeypatch.setattr(sys, "argv", [name, "--config", str(after / "config.json"), "--output-dir", str(replay)])
    module.main()
    for path in before.glob("*.csv"):
        expected = pd.read_csv(path)
        pd.testing.assert_frame_equal(expected, pd.read_csv(after / path.name), check_exact=True)
        pd.testing.assert_frame_equal(expected, pd.read_csv(replay / path.name), check_exact=True)


@pytest.mark.parametrize("config, message", [
    ({"unknown": 1}, "unknown keys"),
    ([], "non-object"),
    ({"seed": True}, "seed: invalid"),
    ({"seed": 1.5}, "seed: invalid"),
    ({"input": 3}, "input: invalid"),
    ({"metric": "unknown"}, "metric: invalid config choice"),
    ({"gammas": []}, "gammas: config requires a nonempty list"),
    ({"gammas": 1}, "gammas: config requires a nonempty list"),
    ({"seed": "invalid"}, "seed: invalid"),
    ({"seed": float("nan")}, "seed: invalid"),
    ({"gammas": [float("inf")]}, "gammas: invalid"),
])
def test_pipeline_config_rejects_invalid_settings(config, message, tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--metric", choices=["balanced_accuracy"])
    parser.add_argument("--gammas", type=float, nargs="+")
    monkeypatch.setattr(sys, "argv", ["pipeline", "--config", str(path)])
    with pytest.raises(ValueError, match=message):
        parse_pipeline_args(parser)
