"""
Stage 3.3b, completing 3.3: the missing-job selection and the merge of the
two stages' records on made-up data, and the frozen manifest against 3.3's
records (skipped when they are absent). No network.
"""

import gzip
import importlib.util
import json
import pathlib
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402  (blocks the network first)
import m4_runtime.stage as m4stag  # noqa: E402


def _script(name: str) -> Any:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILD = _script("build_m4_sokoban_blame_completion_manifest")
REPORT = _script("report_m4_sokoban_blame_completion")
BASE_DIR = m4offl.EXPERIMENTS / BUILD.BASE
STAGE_DIR = m4offl.EXPERIMENTS / BUILD.STAGE
LOCAL = (BASE_DIR / "store").exists() and (
    STAGE_DIR / "experiment_manifest.json"
).exists()


def _job(i: int, decision: str, arm: str) -> dict:
    return {"job_id": f"j{i}", "decision_id": decision, "arm": arm}


def test_missing_jobs_keep_the_frozen_order() -> None:
    base = {
        "jobs": [
            _job(0, "d1", "keep"),
            _job(1, "d1", "redecide"),
            _job(2, "d2", "keep"),
            _job(3, "d2", "redecide"),
        ]
    }
    # j0 completed, j1 errored, j2 and j3 never ran.
    results = [
        {"job_id": "j0", "status": "completed"},
        {"job_id": "j1", "status": "error"},
    ]
    out = BUILD.missing_jobs(base, results)
    assert [j["job_id"] for j in out["jobs"]] == ["j1", "j2", "j3"]
    assert out["errors"] == ["j1"] and out["not_run"] == ["j2", "j3"]
    assert out["per_decision"] == {
        "d1": {"redecide": 1},
        "d2": {"keep": 1, "redecide": 1},
    }
    # Two records for one job would hide which one counts.
    with pytest.raises(ValueError):
        BUILD.missing_jobs(base, results + [{"job_id": "j0", "status": "error"}])


def test_combine_drops_base_errors_and_refuses_double_counting() -> None:
    base = [
        {"job_id": "a", "completed": True},
        {"job_id": "b", "completed": False},
    ]
    new = [{"job_id": "b", "completed": True}]
    out = REPORT.combine(base, new)
    assert [(r["job_id"], r["completed"]) for r in out] == [
        ("a", True),
        ("b", True),
    ]
    with pytest.raises(ValueError):
        REPORT.combine(base, [{"job_id": "a", "completed": True}])


@pytest.mark.skipif(not LOCAL, reason="3.3's store is local only (not in git)")
def test_frozen_manifest_runs_exactly_the_missing_jobs() -> None:
    manifest = m4stag.load_stage(STAGE_DIR)
    base = json.loads((BASE_DIR / "experiment_manifest.json").read_text())
    with gzip.open(BASE_DIR / "results_live.json.gz", "rt") as fh:
        results = json.load(fh)
    missing = BUILD.missing_jobs(base, results)
    # The jobs are 3.3's own, unchanged and in 3.3's order.
    assert manifest["jobs"] == missing["jobs"]
    assert len(manifest["jobs"]) == 78
    assert (
        sum(sum(v.values()) for v in manifest["design"]["completes"].values())
        == 78
    )
    for key in ("family", "configs", "store_seed", "policy"):
        assert manifest[key] == base[key], key
    assert (
        manifest["design_basis"]["base_design_sha256"]
        == json.loads((BASE_DIR / "freeze.json").read_text())["design_sha256"]
    )
    assert manifest["frozen_before_any_outcome"] is False
