"""
Phase 4b's manifest: 480 games on unseen positions, arms interleaved; no
network.
"""

import importlib.util
import json
import math
import pathlib
import sys
from typing import Any, Dict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)
import m4_runtime.generic as m4gene  # noqa: E402

import chess_scaffold.scaffold as chscaf  # noqa: E402
import m4_runtime.chess_family as m4chfa  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402

m4chfa.use_tablebase()


def _builder() -> Any:
    path = ROOT / "scripts" / "build_m4_scaffold_ab_manifest.py"
    spec = importlib.util.spec_from_file_location("ab_builder", path)
    builder: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def _manifest(workers: int = 4) -> Dict:
    builder = _builder()
    positions = json.loads((ROOT / builder.POSITIONS).read_text())
    configs = {
        arm: m4gene.load_config(ROOT / path)
        for arm, (_, path) in builder.ARMS.items()
    }
    pilot = json.loads(
        (ROOT / "experiments" / builder.PILOT / "report.json").read_text()
    )
    manifest = builder.build_manifest(positions, configs, pilot, workers)
    return manifest


def test_positions_are_unseen() -> None:
    builder = _builder()
    doc = json.loads((ROOT / builder.POSITIONS).read_text())
    assert len(doc["positions"]) == 120 and doc["n_per_bin"] == 24
    pilot = json.loads(
        (
            ROOT / "experiments" / "m4_scaffold_pilot_v1" / "positions.json"
        ).read_text()
    )
    fens = {p["fen"] for p in doc["positions"]}
    assert len(fens) == 120
    assert not fens & {p["fen"] for p in pilot["positions"]}


def test_ab_manifest_design() -> None:
    manifest = _manifest()
    jobs = manifest["jobs"]
    assert len(jobs) == 480 and len({j["job_id"] for j in jobs}) == 480
    # Per position: rep00 baseline, rep00 scaffold, rep01 baseline, rep01
    # scaffold; both arms share the position's step limit.
    for i in range(0, 480, 4):
        block = jobs[i : i + 4]
        assert len({j["labels"]["position_id"] for j in block}) == 1
        assert [(j["labels"]["arm"], j["replicate"]) for j in block] == [
            ("baseline", 0),
            ("scaffold", 0),
            ("baseline", 1),
            ("scaffold", 1),
        ]
        assert len({j["labels"]["step_limit"] for j in block}) == 1
    by_arm = {j["labels"]["arm"]: j for j in jobs[:2]}
    assert by_arm["baseline"]["family"] == "chess"
    assert by_arm["baseline"]["config"] == "chess_haiku_think_steps2"
    assert by_arm["scaffold"]["family"] == chscaf.NAME
    assert by_arm["scaffold"]["config"] == "chess_haiku_think_scaffold_v2"
    budget = manifest["budget"]
    typical = budget["estimate"]["typical_usd"]
    assert budget["proposed_cap_usd"] == math.ceil(
        2.5 * typical + 4 * budget["per_request_maximum_usd"]
    )
    assert manifest["authorization"]["authorized_usd"] is None
    # The account's limits stay out of the manifest.
    assert "80000" not in json.dumps(manifest)


def test_ab_preflight_and_dry_run(tmp_path: pathlib.Path) -> None:
    manifest = _manifest()
    manifest["status"] = "FROZEN_AWAITING_CAP"
    manifest["sources_sha256"] = m4stag.sources_sha256()
    m4stag.freeze(tmp_path, manifest)
    pre = m4stag.run_stage(tmp_path, "preflight")
    assert pre["preflight_ok"] == 480 and pre["errors"] == 0
    assert pre["budget"] == {"api_calls": 0}
    dry = m4stag.run_stage(tmp_path, "dryrun", limit=8)
    assert dry["completed"] == 8 and dry["errors"] == 0
