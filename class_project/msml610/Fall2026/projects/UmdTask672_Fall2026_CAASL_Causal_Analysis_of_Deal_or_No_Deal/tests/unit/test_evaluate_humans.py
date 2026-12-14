"""Synthetic preparation runs verify configuration and audit artifacts."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from src.pipelines.evaluate_humans import (
    EVALUATION_ARTIFACTS, evaluate_tables, load_audited_run, load_config,
    load_stage_counts, resolve_config, run_prepare,
)
from src.evaluation.human_decisions import accepted_offer_shortfalls, compare_decisions
from src.evaluation.uncertainty import bootstrap_summary
from src.load_zbw import ZBW_COLUMNS


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _evaluation_config(config: dict, **overrides) -> dict:
    return dict(config, bootstrap_reps=10, **overrides)


@pytest.fixture
def prepare_config(tmp_path):
    return {
        "series": [2.0, 3.0, 3.1], "seed": 42,
        "sample_policy": "baseline_v1", "exclude_special_show_flags": [1, 2, 3],
        "raw_path": str(tmp_path / "data/raw/zbw/deal-data.txt"),
        "output_dir": str(tmp_path / "runs"), "stages": ["prepare"], "tol": 1e-6, "bootstrap_reps": 2000, "min_group_n": 20,
    }


@pytest.fixture
def prepare_raw(tmp_path):
    frame = pd.DataFrame(-999, index=range(6), columns=ZBW_COLUMNS)
    frame = frame.assign(
        year=2004, month=2, day=2, show_id=[1, 1, 2, 3, 4, 5],
        series_id=[2., 2., 2.1, 3., 3.1, 2.], round=[1, 2, 1, 1, 1, 1],
        special_show=[0, 0, 0, 1, 0, 0],
        bank_offer=[-999, 1000, 1000, 1000, 1000, -999],
        decision=[-999, 0, 0, 0, 0, -999],
        case_1=[200000, 100000, 200000, 200000, 999999, 200000],
    )
    path = tmp_path / "data/raw/zbw/deal-data.txt"
    path.parent.mkdir(parents=True)
    frame.to_csv(path, sep="\t", index=False, header=False)
    return path


def test_prepare_counts_and_exclusions_reconcile(prepare_config, prepare_raw):
    run_dir = run_prepare(prepare_config, prepare_raw)
    counts = pd.read_csv(run_dir / "stage_counts.csv")
    assert counts.to_dict("list") == {
        "stage": ["raw", "series_filter", "special_show", "reconstruction", "offers"],
        "rows": [6, 5, 4, 3, 1], "shows": [5, 4, 3, 2, 1],
    }
    exclusions = pd.read_csv(run_dir / "exclusions.csv")
    assert exclusions.to_dict("list") == {
        "show_id": [2, 3, 4, 5],
        "stage": ["series_filter", "special_show", "reconstruction", "offers"],
        "reason": ["series_filter", "special_show", "reconstruction_mismatch", "no_usable_offers"],
    }
    assert len(exclusions) + counts.iloc[-1]["shows"] == counts.iloc[0]["shows"]
    assert pd.read_csv(run_dir / "sample_ids.csv").to_dict("list") == {"show_id": [1], "round": [2]}
    features = pd.read_csv(run_dir / "features.csv")
    assert len(features) == 1
    manifest = _read_json(run_dir / "manifest.json")
    assert manifest["status"] == "complete"
    assert manifest["stages"] == {"prepare": "complete"}
    assert manifest["start_time"] <= manifest["end_time"]
    assert manifest["raw_sha256"] == hashlib.sha256(prepare_raw.read_bytes()).hexdigest()
    assert manifest["config_sha256"] == hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest()
    assert run_dir.name.endswith(manifest["config_sha256"][:8])
    assert _read_json(run_dir / "config.json") == prepare_config
    assert all(Path(path).is_file() for path in manifest["artifacts"].values())
    assert set(path.name for path in run_dir.iterdir()) == {
        "config.json", "features.csv", "exclusions.csv", "stage_counts.csv", "sample_ids.csv", "manifest.json",
    }


@pytest.mark.parametrize("key,value,message", [
    ("unknown", True, "Unknown config keys"),
    ("tol", True, "tol"),
    ("tol", "0.001", "tol"),
    ("tol", None, "tol"),
    ("tol", -1., "tol"),
    ("tol", float("inf"), "tol"),
    ("tol", float("nan"), "tol"),
    ("series", "2.0", "series"),
    ("series", [], "series"),
    ("series", [True], "series"),
    ("series", ["2.0"], "series"),
    ("series", [float("nan")], "series"),
    ("series", [float("inf")], "series"),
    ("bootstrap_rep", 100, "Unknown config keys"),
    ("bootstrap_reps", 0, "bootstrap_reps"),
    ("bootstrap_reps", -1, "bootstrap_reps"),
    ("bootstrap_reps", True, "bootstrap_reps"),
    ("bootstrap_reps", 2., "bootstrap_reps"),
    ("bootstrap_reps", None, "bootstrap_reps"),
    ("min_group_n", 0, "min_group_n"),
    ("min_group_n", -1, "min_group_n"),
    ("min_group_n", True, "min_group_n"),
    ("min_group_n", 2., "min_group_n"),
    ("min_group_n", None, "min_group_n"),
    ("seed", -1, "seed"),
    ("seed", True, "seed"),
    ("seed", 42., "seed"),
    ("output_dir", 42, "output_dir"),
    ("output_dir", " ", "output_dir"),
    ("stages", "prepare", "stages"),
    ("stages", ["evaluate"], "stages"),
    ("stages", [], "stages"),
], ids=str)
def test_config_rejects_invalid_values(tmp_path, prepare_config, key, value, message):
    prepare_config[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(prepare_config))
    with pytest.raises(ValueError, match=message):
        load_config(path)


@pytest.mark.parametrize("config", [[], {}, {"series": [2.]}], ids=str)
def test_config_rejects_nonobject_and_missing_keys(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="object|missing keys"):
        load_config(path)


def test_prepare_failure_preserves_failed_manifest(prepare_config, prepare_raw, monkeypatch):
    import src.pipelines.evaluate_humans as pipeline

    def fail_features(frame, *, tol):
        manifest_path, = Path(prepare_config["output_dir"]).glob("*/manifest.json")
        manifest = _read_json(manifest_path)
        assert manifest["status"] == "running"
        assert manifest["stages"] == {"prepare": "running"}
        raise ValueError("synthetic feature failure")

    monkeypatch.setattr(pipeline, "build_features", fail_features)
    with pytest.raises(ValueError, match="synthetic feature failure"):
        run_prepare(prepare_config, prepare_raw)
    manifest_path, = Path(prepare_config["output_dir"]).glob("*/manifest.json")
    manifest = _read_json(manifest_path)
    assert manifest["status"] == "failed"
    assert manifest["stages"] == {"prepare": "failed"}
    assert manifest["error"] == "synthetic feature failure"
    assert manifest["end_time"] >= manifest["start_time"]
    assert not (manifest_path.parent / "features.csv").exists()


def test_missing_raw_file_leaves_failed_manifest(prepare_config, tmp_path):
    with pytest.raises(FileNotFoundError):
        run_prepare(prepare_config, tmp_path / "absent.txt")
    manifest_path, = Path(prepare_config["output_dir"]).glob("*/manifest.json")
    manifest = _read_json(manifest_path)
    assert manifest["status"] == "failed"
    assert "absent.txt" in manifest["error"]


def test_second_prepare_run_uses_new_directory(prepare_config, prepare_raw):
    first = run_prepare(prepare_config, prepare_raw)
    original = (first / "manifest.json").read_bytes()
    second = run_prepare(prepare_config, prepare_raw)
    assert first != second
    assert (first / "manifest.json").read_bytes() == original
    assert (second / "manifest.json").is_file()


def test_prepare_collision_never_overwrites(prepare_config, prepare_raw, monkeypatch):
    import src.pipelines.evaluate_humans as pipeline

    instant = pipeline.datetime.now(pipeline.timezone.utc)

    class FixedDatetime:
        @staticmethod
        def now(tz):
            return instant

    monkeypatch.setattr(pipeline, "datetime", FixedDatetime)
    first = run_prepare(prepare_config, prepare_raw)
    original = (first / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        run_prepare(prepare_config, prepare_raw)
    assert (first / "manifest.json").read_bytes() == original


@pytest.mark.parametrize("error", [FileNotFoundError("git"), subprocess.CalledProcessError(1, "git")], ids=str)
def test_prepare_records_unknown_git_state(prepare_config, prepare_raw, monkeypatch, error):
    import src.pipelines.evaluate_humans as pipeline

    def unavailable(*args, **kwargs):
        raise error

    monkeypatch.setattr(pipeline.subprocess, "run", unavailable)
    run_dir = run_prepare(prepare_config, prepare_raw)
    manifest = _read_json(run_dir / "manifest.json")
    assert manifest["git_commit"] == manifest["dirty"] == "unknown"
    assert manifest["status"] == "complete"


def test_cli_needs_only_raw_data_and_config(tmp_path, prepare_config, prepare_raw):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(prepare_config))
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-m", "src.pipelines.evaluate_humans", "--config", str(config_path)],
        cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(root)},
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "data/processed").exists()
    manifest_path, = Path(prepare_config["output_dir"]).glob("*/manifest.json")
    assert _read_json(manifest_path)["status"] == "complete"


@pytest.mark.parametrize("series", [[2.0], [3.0]], ids=str)
def test_policy_rejects_series_overrides(prepare_config, prepare_raw, series):
    prepare_config["series"] = series
    with pytest.raises(ValueError, match="series must match sample_policy baseline_v1"):
        run_prepare(prepare_config, prepare_raw)



def test_prepare_rejects_unreconciled_rows(prepare_config, prepare_raw, monkeypatch):
    import src.pipelines.evaluate_humans as pipeline

    build = pipeline.build_dataset

    def changed_keys(frame):
        reconstructed, mismatches = build(frame)
        reconstructed.loc[0, "round"] = 99
        return reconstructed, mismatches

    monkeypatch.setattr(pipeline, "build_dataset", changed_keys)
    with pytest.raises(ValueError, match="show_id: stage reconstruction counts do not reconcile"):
        run_prepare(prepare_config, prepare_raw)


def test_prepare_rejects_unrecorded_mismatches(prepare_config, prepare_raw, monkeypatch):
    import src.pipelines.evaluate_humans as pipeline

    build = pipeline.build_dataset

    def missing_mismatch(frame):
        reconstructed, mismatches = build(frame)
        return reconstructed, mismatches.iloc[:0]

    monkeypatch.setattr(pipeline, "build_dataset", missing_mismatch)
    with pytest.raises(ValueError, match="show_id: reconstruction mismatch counts do not reconcile"):
        run_prepare(prepare_config, prepare_raw)


def test_load_audited_run_uses_selected_run_not_legacy_csv(prepare_config, prepare_raw, tmp_path, monkeypatch):
    selected = run_prepare(prepare_config, prepare_raw)
    second_config = {**prepare_config, "seed": 43}
    run_prepare(second_config, prepare_raw)
    legacy = tmp_path / "data/processed/zbw_features.csv"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("show_id,round,bank_offer,board_ev\n999,1,999,1\n")
    monkeypatch.chdir(tmp_path)

    features, config = load_audited_run(selected)

    assert features["show_id"].tolist() == [1]
    assert config == prepare_config


@pytest.mark.parametrize("status,stage_status", [("running", "running"), ("failed", "failed"), ("complete", "failed")], ids=str)
def test_load_audited_run_rejects_incomplete_run(prepare_config, prepare_raw, status, stage_status):
    run_dir = run_prepare(prepare_config, prepare_raw)
    manifest_path = run_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    manifest.update(status=status, stages={"prepare": stage_status})
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="not a completed preparation"):
        load_audited_run(run_dir)


def test_load_audited_run_rejects_changed_config(prepare_config, prepare_raw):
    run_dir = run_prepare(prepare_config, prepare_raw)
    config_path = run_dir / "config.json"
    config_path.write_text(config_path.read_text() + "\n")

    with pytest.raises(ValueError, match="config hash does not match"):
        load_audited_run(run_dir)


def test_load_audited_run_rejects_changed_sample(prepare_config, prepare_raw):
    run_dir = run_prepare(prepare_config, prepare_raw)
    sample_ids = pd.read_csv(run_dir / "sample_ids.csv")
    sample_ids["show_id"] = 999
    sample_ids.to_csv(run_dir / "sample_ids.csv", index=False)

    with pytest.raises(ValueError, match="features do not match sample_ids"):
        load_audited_run(run_dir)


@pytest.mark.parametrize("column", ["rows", "shows"], ids=str)
def test_load_audited_run_rejects_changed_counts(prepare_config, prepare_raw, column):
    run_dir = run_prepare(prepare_config, prepare_raw)
    counts_path = run_dir / "stage_counts.csv"
    counts = pd.read_csv(counts_path)
    counts.loc[counts["stage"].eq("offers"), column] += 1
    counts.to_csv(counts_path, index=False)

    with pytest.raises(ValueError, match="counts do not match stage_counts"):
        load_audited_run(run_dir)


def test_load_audited_run_missing_file_never_falls_back(prepare_config, prepare_raw, tmp_path, monkeypatch):
    selected = run_prepare(prepare_config, prepare_raw)
    run_prepare(prepare_config, prepare_raw)
    monkeypatch.chdir(tmp_path)
    (selected / "features.csv").rename(selected / "unavailable.csv")

    with pytest.raises(FileNotFoundError):
        load_audited_run(selected)


def test_decision_notebook_loads_explicit_run_and_saved_tolerance(prepare_config, prepare_raw, tmp_path, monkeypatch):
    prepare_config["tol"] = 10000.
    selected = run_prepare(prepare_config, prepare_raw)
    newer_config = {**prepare_config, "tol": 0.}
    run_prepare(newer_config, prepare_raw)
    notebook_path = Path(__file__).resolve().parents[2] / "notebooks/strategy_evaluation.ipynb"
    notebook = json.loads(notebook_path.read_text())
    namespace = {"RUN_DIR": selected}
    monkeypatch.chdir(tmp_path)

    exec(compile("".join(notebook["cells"][1]["source"]), str(notebook_path), "exec"), namespace)

    assert namespace["results"]["show_id"].tolist() == [1]
    assert namespace["results"]["ev_strategy"].tolist() == [1]
    assert namespace["run_config"]["tol"] == 10000.


def test_load_audited_run_rejects_missing_offer_stage(prepare_config, prepare_raw):
    run_dir = run_prepare(prepare_config, prepare_raw)
    counts_path = run_dir / "stage_counts.csv"
    counts = pd.read_csv(counts_path)
    counts.loc[counts["stage"].ne("offers")].to_csv(counts_path, index=False)

    with pytest.raises(ValueError, match="counts do not match stage_counts"):
        load_audited_run(run_dir)


@pytest.mark.parametrize("policy", ["unknown", "baseline_v2", "", None, 1, True, []], ids=str)
def test_unknown_sample_policy_raises(prepare_config, prepare_raw, policy):
    prepare_config["sample_policy"] = policy
    with pytest.raises(ValueError, match="Unknown sample_policy"):
        run_prepare(prepare_config, prepare_raw)


@pytest.mark.parametrize("flags", [[1, 2], [1, 2, True], "1,2,3", None], ids=str)
def test_policy_rejects_excluded_flag_overrides(prepare_config, prepare_raw, flags):
    prepare_config["exclude_special_show_flags"] = flags
    with pytest.raises(ValueError, match="exclude_special_show_flags must match"):
        run_prepare(prepare_config, prepare_raw)


@pytest.mark.parametrize("raw_path", [None, 42, " "], ids=str)
def test_config_rejects_invalid_raw_path(prepare_config, tmp_path, raw_path):
    prepare_config["raw_path"] = raw_path
    path = tmp_path / "invalid_config.json"
    path.write_text(json.dumps(prepare_config))
    with pytest.raises(ValueError, match="raw_path must be a nonempty string"):
        load_config(path)


def test_policy_missing_special_flag_is_clean(prepare_config, prepare_raw):
    raw = pd.read_csv(prepare_raw, sep=r"\s+", names=ZBW_COLUMNS)
    raw.loc[0, "special_show"] = -999
    raw.to_csv(prepare_raw, sep="\t", index=False, header=False)

    run_dir = run_prepare(prepare_config, prepare_raw)

    assert pd.read_csv(run_dir / "features.csv")["show_id"].tolist() == [1]
    exclusions = pd.read_csv(run_dir / "exclusions.csv")
    assert 1 not in exclusions["show_id"].tolist()


def test_saved_config_contains_fully_resolved_defaults(prepare_config, prepare_raw, tmp_path):
    supplied = {key: prepare_config[key] for key in ("seed", "output_dir", "stages", "tol")}
    path = tmp_path / "minimal_config.json"
    path.write_text(json.dumps(supplied))
    loaded = load_config(path)
    assert loaded == {
        **supplied, "sample_policy": "baseline_v1", "series": [2.0, 3.0, 3.1],
        "exclude_special_show_flags": [1, 2, 3], "raw_path": "data/raw/zbw/deal-data.txt", "bootstrap_reps": 2000, "min_group_n": 20,
    }
    original = json.loads(json.dumps(supplied))
    first = run_prepare(supplied, prepare_raw)
    resolved = {**loaded, "raw_path": str(prepare_raw)}
    second = run_prepare(resolved, prepare_raw)
    assert json.loads((first / "config.json").read_text()) == resolved
    assert (first / "config.json").read_bytes() == (second / "config.json").read_bytes()
    assert supplied == original
    assert resolve_config(resolved) == resolved
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["sample_policy"] == {
        "name": "baseline_v1", "reconstruction_failures": "exclude_entire_show",
        "offer_selection": "observed_nonterminal_offers_through_first_deal",
    }


def test_stage_count_display_loads_verified_run(prepare_config, prepare_raw):
    run_dir = run_prepare(prepare_config, prepare_raw)
    counts = load_stage_counts(run_dir)
    assert counts["rows"].tolist() == [6, 5, 4, 3, 1]
    assert counts["shows"].tolist() == [5, 4, 3, 2, 1]


@pytest.mark.parametrize("key", ["exclude_reconstruction_failures", "truncate_at_first_deal"], ids=str)
def test_fixed_algorithm_rules_are_not_config_options(prepare_config, key, tmp_path):
    prepare_config[key] = False
    path = tmp_path / "invalid_options.json"
    path.write_text(json.dumps(prepare_config))
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(path)


def test_human_preparation_notebook_runs_on_small_synthetic_data(prepare_config, prepare_raw, tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    root = Path(__file__).resolve().parents[2]
    config_path = tmp_path / "notebook_config.json"
    config_path.write_text(json.dumps(prepare_config))
    notebook = json.loads((root / "notebooks/human_decision_evaluation.ipynb").read_text())
    namespace = {"CONFIG_PATH": config_path}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and "parameters" not in cell["metadata"].get("tags", []):
            exec(compile("".join(cell["source"]), "<human preparation notebook>", "exec"), namespace)
    assert not namespace["run_dir"].exists()
    assert namespace["resolved_config"] == {
        **prepare_config, "output_dir": namespace["temp_dir"],
    }
    assert namespace["features"]["show_id"].tolist() == [1]


def test_prepare_passes_config_tolerance_to_decision_validation(prepare_config, prepare_raw, monkeypatch):
    import src.pipelines.evaluate_humans as pipeline

    prepare_config["tol"] = .125
    validate = pipeline.validate_decision_rows
    observed = []

    def capture(frame, tol):
        observed.append(tol)
        return validate(frame, tol=tol)

    monkeypatch.setattr(pipeline, "validate_decision_rows", capture)
    run_dir = run_prepare(prepare_config, prepare_raw)
    features = pd.read_csv(run_dir / "features.csv")
    assert observed == [.125]
    assert features["offer_above_board_max"].tolist() == [False]
    assert len(features) == 1


def test_failed_decision_validation_leaves_failed_manifest(prepare_config, prepare_raw, monkeypatch):
    import src.pipelines.evaluate_humans as pipeline

    def invalid_decisions(frame, tol):
        raise ValueError("decision: 1 rows occur after the show's first Deal")

    monkeypatch.setattr(pipeline, "validate_decision_rows", invalid_decisions)
    with pytest.raises(ValueError, match="decision: 1 rows"):
        run_prepare(prepare_config, prepare_raw)
    manifest_path, = Path(prepare_config["output_dir"]).glob("*/manifest.json")
    manifest = _read_json(manifest_path)
    assert manifest["status"] == "failed"
    assert "decision: 1 rows" in manifest["error"]
    assert not (manifest_path.parent / "features.csv").exists()


@pytest.fixture
def evaluation_features():
    return pd.DataFrame({
        "show_id": [1, 1, 2, 2, 3, 4], "series_id": [2., 2., 2., 2., 3., 3.1],
        "round": [1, 2, 1, 2, 1, 1], "decision": [0, 1, 0, 1, 0, 1],
        "bank_offer": [5., 8., 12., 14., 5., 30.], "board_ev": [10.] * 6,
        "board_list": [[0., 20.]] * 6, "n_remaining": [2] * 6,
        "offer_ev_ratio": [.5, .8, 1.2, 1.4, .5, 3.],
    })


def test_evaluation_point_estimates_and_whole_show_sensitivity(prepare_config, evaluation_features):
    tables = evaluate_tables(evaluation_features, _evaluation_config(prepare_config, min_group_n=1))
    summary = tables["summary"].query('group_by == "all"').set_index(["sample", "statistic"])
    assert summary.loc[("all", "offer_weighted_disagreement_rate"), "estimate"] == pytest.approx(1 / 3)
    assert summary.loc[("all", "mean_within_show_disagreement_rate"), "estimate"] == .25
    assert summary.loc[("all", "signed_mean"), "estimate"] == pytest.approx(-22 / 3)
    assert summary.loc[("all", "signed_median"), "estimate"] == -4.
    assert summary.loc[("all", "share_below_ev"), "estimate"] == pytest.approx(1 / 3)
    assert summary.loc[("excluding_flagged", "offer_weighted_disagreement_rate"), "estimate"] == .4
    assert summary.loc[("excluding_flagged", "mean_within_show_disagreement_rate"), "estimate"] == pytest.approx(1 / 3)
    assert summary.loc[("excluding_flagged", "signed_mean"), "estimate"] == -1.
    assert summary.loc[("excluding_flagged", "signed_median"), "estimate"] == -1.
    assert summary.loc[("excluding_flagged", "share_below_ev"), "estimate"] == .5
    round_points = tables["summary"].query('sample == "all" and group_by == "round"').set_index(["group", "statistic"])
    assert round_points.loc[(1, "signed_mean"), "estimate"] == -20.
    assert round_points.loc[(1, "signed_mean"), "n"] == 1
    assert round_points.loc[(2, "signed_mean"), "estimate"] == -1.
    assert round_points.loc[(2, "offer_weighted_disagreement_rate"), "estimate"] == .5
    series_points = tables["summary"].query('sample == "all" and group_by == "series"').set_index(["group", "statistic"])
    assert series_points.loc[(2., "signed_mean"), "estimate"] == -1.
    assert series_points.loc[(2., "offer_weighted_disagreement_rate"), "estimate"] == .5
    assert len(tables["accepted_offer_shortfalls"]) == 4
    assert tables["offer_ev_by_round"].query('scope == "round"')["count"].sum() == 6


def test_sparse_groups_keep_estimates_and_zero_acceptors_stay_undefined(prepare_config, evaluation_features):
    summary = evaluate_tables(evaluation_features, _evaluation_config(prepare_config, min_group_n=3))["summary"]
    sparse = summary.loc[summary.n.lt(3)]
    assert sparse[["lower", "upper"]].isna().all().all()
    assert sparse.dropped.isna().all()
    assert sparse.reason.eq("n<min_group_n").all()
    pooled = summary.query('sample == "all" and group_by == "all" and statistic == "signed_mean"').iloc[0]
    assert pooled.n == 3 and pd.notna(pooled.lower)
    e2_series = summary.query('sample == "all" and group_by == "series" and group == 3 and statistic == "signed_mean"').iloc[0]
    assert e2_series.n == 0 and pd.isna(e2_series.estimate) and pd.isna(e2_series.dropped)
    sparse_point = summary.query('sample == "all" and group_by == "series" and group == 3.1 and statistic == "signed_mean"').iloc[0]
    assert sparse_point.n == 1 and sparse_point.estimate == -20.


def test_summary_uses_one_shared_matrix_and_counts_dropped_draws(prepare_config, evaluation_features, monkeypatch):
    import numpy as np
    import src.pipelines.evaluate_humans as pipeline
    import src.evaluation.uncertainty as uncertainty

    indices = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]])
    calls = []
    original_ratio, original_e2 = uncertainty.bootstrap_ratio, uncertainty.bootstrap_e2

    def ratio(num, den, idx):
        assert idx is indices
        calls.append("E1")
        return original_ratio(num, den, idx)

    def e2(sf, idx, tol):
        assert idx is indices
        calls.append("E2")
        return original_e2(sf, idx, tol)

    def draws(n_shows, reps, seed):
        assert (n_shows, reps, seed) == (4, 4, 42)
        calls.append("indices")
        return indices

    monkeypatch.setattr(pipeline, "make_indices", draws)
    monkeypatch.setattr(uncertainty, "bootstrap_ratio", ratio)
    monkeypatch.setattr(uncertainty, "bootstrap_e2", e2)
    summary = pipeline.evaluate_tables(evaluation_features, dict(prepare_config, bootstrap_reps=4, min_group_n=1))["summary"]
    assert calls.count("indices") == 1 and "E1" in calls and "E2" in calls
    pooled = summary.query('sample == "all" and group_by == "all"').set_index("statistic")
    assert pooled.loc["signed_mean", "dropped"] == 1
    assert pooled.loc["offer_weighted_disagreement_rate", "dropped"] == 0
    assert pooled.loc["mean_within_show_disagreement_rate", "estimate"] == .25
    assert pooled.loc["mean_within_show_disagreement_rate", "lower"] == 0.
    assert pooled.loc["mean_within_show_disagreement_rate", "upper"] == .5


def test_evaluation_is_repeatable_and_does_not_mutate_inputs(prepare_config, evaluation_features):
    original = evaluation_features.copy(deep=True)
    config = _evaluation_config(prepare_config)
    first = evaluate_tables(evaluation_features, config)["summary"]
    pd.testing.assert_frame_equal(first, evaluate_tables(evaluation_features, config)["summary"])
    pd.testing.assert_frame_equal(evaluation_features, original)
    assert config == _evaluation_config(prepare_config)


def test_empty_evaluation_reports_undefined_pooled_statistics(prepare_config, evaluation_features):
    summary = evaluate_tables(evaluation_features.iloc[:0], _evaluation_config(prepare_config))["summary"]
    assert len(summary) == 10
    assert summary[["estimate", "lower", "upper"]].isna().all().all()
    assert summary.n.eq(0).all() and summary.dropped.isna().all()
    assert summary.reason.eq("n<min_group_n").all()


def test_requested_evaluate_writes_validated_outputs_and_completed_stage(prepare_config, prepare_raw):
    config = _evaluation_config(prepare_config, stages=["prepare", "evaluate"])
    run_dir = run_prepare(config, prepare_raw)
    manifest = _read_json(run_dir / "manifest.json")
    assert manifest["status"] == "complete"
    assert manifest["stages"] == {"prepare": "complete", "evaluate": "complete"}
    for name in EVALUATION_ARTIFACTS:
        assert Path(manifest["artifacts"][name]).is_file()
        assert not pd.read_csv(run_dir / f"{name}.csv").empty
    assert _read_json(run_dir / "config.json") == config


@pytest.mark.parametrize("failure", ["validation", "missing_file"], ids=str)
def test_evaluation_failure_preserves_completed_prepare(prepare_config, prepare_raw, monkeypatch, failure):
    import src.pipelines.evaluate_humans as pipeline

    config = _evaluation_config(prepare_config, stages=["prepare", "evaluate"])
    evaluate = pipeline.evaluate_tables
    if failure == "validation":
        def invalid(features, config):
            invalid_features = features.assign(decision=7)
            return evaluate(invalid_features, config)
        monkeypatch.setattr(pipeline, "evaluate_tables", invalid)
        message = "decision"
    else:
        write = pd.DataFrame.to_csv
        def skip_summary(frame, path, **kwargs):
            if Path(path).name != "summary.csv":
                return write(frame, path, **kwargs)
        monkeypatch.setattr(pd.DataFrame, "to_csv", skip_summary)
        message = "missing artifacts"
    with pytest.raises(ValueError, match=message):
        run_prepare(config, prepare_raw)
    manifest_path, = Path(config["output_dir"]).glob("*/manifest.json")
    manifest = _read_json(manifest_path)
    assert manifest["status"] == "failed"
    assert manifest["stages"] == {"prepare": "complete", "evaluate": "failed"}
    assert message in manifest["error"]
    assert not (manifest_path.parent / "summary.csv").exists()
    features, loaded = pipeline.load_audited_run(manifest_path.parent)
    assert len(features) == 1 and loaded == config



def test_flagged_rejected_offer_excludes_whole_show(prepare_config, evaluation_features):
    evaluation_features.loc[0, ["bank_offer", "offer_ev_ratio"]] = [30., 3.]
    tables = evaluate_tables(evaluation_features, _evaluation_config(prepare_config, min_group_n=1))
    assert not tables["accepted_offer_shortfalls"].iloc[0].offer_above_board_max
    pooled = tables["summary"].query('sample == "excluding_flagged" and group_by == "all"').set_index("statistic")
    assert pooled.loc["signed_mean", "n"] == 1
    assert pooled.loc["signed_mean", "estimate"] == -4.
    assert pooled.loc["offer_weighted_disagreement_rate", "n"] == 2
    assert pooled.loc["offer_weighted_disagreement_rate", "estimate"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("case,message", [
    ("order", "show_id, series_id: 4 rows"),
    ("missing_flag", "offer_above_board_max: 6 rows"),
    ("flag_dtype", "offer_above_board_max: 6 rows"),
    ("missing_flag_value", "offer_above_board_max: 1 rows"),
    ("indices", "idx"), ("min_group_n", "min_group_n"),
], ids=str)
def test_summary_rejects_invalid_boundary_inputs(evaluation_features, case, message):
    import numpy as np
    cmp = compare_decisions(evaluation_features, tol=1e-6)
    sf = accepted_offer_shortfalls(evaluation_features)
    idx, minimum = np.array([[0, 1, 2, 3]]), 1
    if case == "order":
        sf = sf.iloc[::-1]
    elif case == "missing_flag":
        cmp = cmp.drop(columns="offer_above_board_max")
    elif case == "flag_dtype":
        cmp["offer_above_board_max"] = 0
    elif case == "missing_flag_value":
        cmp["offer_above_board_max"] = pd.array([None, False, False, False, False, True], dtype="boolean")
    elif case == "indices":
        idx = np.array([[0, 1, 2]])
    else:
        minimum = 0
    with pytest.raises(ValueError, match=message):
        bootstrap_summary(cmp, sf, idx, minimum)


@pytest.mark.parametrize("idx", [[], [[]], [[0]], [[], []]], ids=str)
def test_empty_summary_rejects_invalid_index_shape_or_dtype(evaluation_features, idx):
    import numpy as np
    empty = evaluation_features.iloc[:0]
    with pytest.raises(ValueError, match="idx"):
        bootstrap_summary(compare_decisions(empty, tol=1e-6), accepted_offer_shortfalls(empty), np.asarray(idx), 1)



def test_defined_estimates_with_no_valid_draws_report_reason(prepare_config, evaluation_features, monkeypatch):
    import numpy as np
    import src.pipelines.evaluate_humans as pipeline

    monkeypatch.setattr(pipeline, "make_indices", lambda n, reps, seed: np.array([[2, 2, 2, 2]]))
    summary = pipeline.evaluate_tables(evaluation_features, dict(prepare_config, bootstrap_reps=1, min_group_n=1))["summary"]
    pooled = summary.query('sample == "all" and group_by == "all" and statistic == "signed_mean"').iloc[0]
    assert pooled.estimate == pytest.approx(-22 / 3)
    assert pooled.n == 3 and pooled.dropped == 1
    assert pd.isna(pooled.lower) and pd.isna(pooled.upper)
    assert pooled.reason == "no_valid_draws"



def test_many_eligible_shows_do_not_supply_e2_acceptors(prepare_config, evaluation_features):
    features = evaluation_features.loc[[0] * 20].reset_index(drop=True).assign(
        show_id=range(20), bank_offer=8., offer_ev_ratio=.8,
        decision=[1] * 3 + [0] * 17,
    )
    summary = evaluate_tables(features, _evaluation_config(prepare_config))["summary"]
    pooled = summary.query('sample == "all" and group_by == "all"').set_index("statistic")
    e1 = pooled.loc[["offer_weighted_disagreement_rate", "mean_within_show_disagreement_rate"]]
    assert e1.n.eq(20).all() and e1.n_shows.eq(20).all()
    assert e1.events.eq(3).all() and e1.n_accepted.isna().all()
    assert e1.estimate.eq(3 / 20).all()
    assert e1[["lower", "upper"]].notna().all().all() and e1.reason.eq("").all()
    e2 = pooled.loc[["signed_mean", "signed_median", "share_below_ev"]]
    assert e2.n.eq(3).all() and e2.n_accepted.eq(3).all()
    assert e2.n_shows.isna().all() and e2.events.isna().all()
    assert e2.estimate.tolist() == [2., 2., 1.]
    assert e2[["lower", "upper"]].isna().all().all()
    assert e2.reason.eq("n<min_group_n").all()


@pytest.mark.parametrize("n,mean,rate", [(19, -16 / 19, 10 / 19), (20, -1., .5)], ids=str)
def test_interval_size_boundary_is_inclusive(prepare_config, evaluation_features, n, mean, rate):
    offers = ([8., 14.] * 10)[:n]
    features = evaluation_features.loc[[0] * n].reset_index(drop=True).assign(
        show_id=range(n), bank_offer=offers, offer_ev_ratio=[value / 10 for value in offers], decision=1,
    )
    summary = evaluate_tables(features, _evaluation_config(prepare_config))["summary"]
    pooled = summary.query('sample == "all" and group_by == "all"').set_index("statistic")
    assert pooled.n.eq(n).all()
    assert pooled.loc["offer_weighted_disagreement_rate", "estimate"] == pytest.approx(rate)
    assert pooled.loc["signed_mean", "estimate"] == pytest.approx(mean)
    assert pooled.estimate.notna().all()
    if n == 20:
        assert pooled[["lower", "upper"]].notna().all().all() and pooled.reason.eq("").all()
    else:
        assert pooled[["lower", "upper"]].isna().all().all()
        assert pooled.reason.eq("n<min_group_n").all()


@pytest.mark.parametrize("decision,estimate,events", [(0, 0., 0), (1, 1., 6)], ids=str)
def test_e1_zero_or_all_events_suppress_intervals_only(prepare_config, evaluation_features, decision, estimate, events):
    features = evaluation_features.loc[[0] * 6].reset_index(drop=True).assign(
        show_id=range(6), bank_offer=8., offer_ev_ratio=.8, decision=decision,
    )
    summary = evaluate_tables(features, _evaluation_config(prepare_config, min_group_n=3))["summary"]
    e1 = summary.loc[summary.n_shows.notna()]
    assert e1.n_shows.eq(6).all() and e1.events.eq(events).all()
    assert e1.estimate.eq(estimate).all()
    assert e1[["lower", "upper"]].isna().all().all()
    assert e1.dropped.isna().all()
    assert e1.reason.eq("no variation").all()
    if decision == 1:
        e2 = summary.loc[summary.n_accepted.notna()]
        assert e2[["lower", "upper"]].notna().all().all() and e2.reason.eq("").all()


def test_e1_series_size_counts_each_show_once(prepare_config, evaluation_features):
    summary = evaluate_tables(evaluation_features, _evaluation_config(prepare_config, min_group_n=3))["summary"]
    series = summary.query('sample == "all" and group_by == "series" and group == 2 and n_shows == 2')
    assert len(series) == 2
    assert series.n.eq(2).all() and series.events.eq(2).all()
    assert series.estimate.eq(.5).all()
    assert series[["lower", "upper"]].isna().all().all()
    assert series.reason.eq("n<min_group_n").all()


def test_round_summary_omits_duplicate_e1_and_zero_acceptor_e2(prepare_config, evaluation_features):
    features = evaluation_features.assign(decision=[0, 1, 0, 1, 0, 0])
    summary = evaluate_tables(features, _evaluation_config(prepare_config, min_group_n=1))["summary"]
    rounds = summary.loc[summary.group_by.eq("round")]
    assert not rounds.statistic.eq("mean_within_show_disagreement_rate").any()
    assert rounds.loc[rounds.n_shows.notna(), "statistic"].tolist() == ["offer_weighted_disagreement_rate"] * 4
    e2 = rounds.loc[rounds.n_accepted.notna()]
    assert e2.group.eq(2).all() and len(e2) == 6
    assert e2.groupby("sample").statistic.agg(list).to_dict() == {
        "all": ["signed_mean", "signed_median", "share_below_ev"],
        "excluding_flagged": ["signed_mean", "signed_median", "share_below_ev"],
    }
    assert e2.n.eq(2).all()


@pytest.mark.parametrize("min_group_n,no_variation", [
    pytest.param(100, False, id="sparse"),
    pytest.param(1, True, id="no-variation"),
])
def test_suppressed_groups_skip_bootstrap_and_leave_dropped_blank(
    prepare_config, evaluation_features, monkeypatch, min_group_n, no_variation,
):
    import src.evaluation.uncertainty as uncertainty

    def unexpected(*args, **kwargs):
        raise AssertionError("suppressed groups must not run bootstrap")

    monkeypatch.setattr(uncertainty, "bootstrap_ratio", unexpected)
    monkeypatch.setattr(uncertainty, "bootstrap_e2", unexpected)
    features = (evaluation_features.assign(decision=0, bank_offer=5., offer_ev_ratio=.5)
                if no_variation else evaluation_features)
    summary = evaluate_tables(features, _evaluation_config(prepare_config, min_group_n=min_group_n))["summary"]
    assert summary[["lower", "upper", "dropped"]].isna().all().all()
    e1 = summary.loc[summary.n_shows.notna()]
    assert e1.reason.eq("no variation" if no_variation else "n<min_group_n").all()
    pooled = summary.loc[summary["sample"].eq("all") & summary.group_by.eq("all")].set_index("statistic")
    assert pooled.loc["offer_weighted_disagreement_rate", "estimate"] == (0. if no_variation else pytest.approx(1 / 3))
    if no_variation:
        assert pd.isna(pooled.loc["signed_mean", "estimate"])
    else:
        assert pooled.loc["signed_mean", "estimate"] == pytest.approx(-22 / 3)
