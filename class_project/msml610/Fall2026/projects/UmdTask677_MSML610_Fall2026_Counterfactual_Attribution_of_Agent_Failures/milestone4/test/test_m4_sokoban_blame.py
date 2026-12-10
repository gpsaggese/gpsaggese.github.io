"""
Stage 3.3's manifest: the frozen rule applied to 3.2's records, each decision
mapped to the checkpoint before its model call; no network.
"""

import collections
import functools
import importlib.util
import json
import pathlib
import sys
import tempfile
from typing import Any, Dict

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)
import m4_runtime.generic as m4gene  # noqa: E402,F401

import m4_runtime.stage as m4stag  # noqa: E402
import sokoban_lite.blame_selection as sokbls  # noqa: E402

SOURCE = m4offl.EXPERIMENTS / "m4_sokoban_runs_v1"
LOCAL = (SOURCE / "ledger.sqlite").exists() and (SOURCE / "store").exists()
pytestmark = pytest.mark.skipif(
    not LOCAL, reason="3.2's ledger and store are local only (not in git)"
)


def _builder() -> Any:
    path = ROOT / "scripts" / "build_m4_sokoban_blame_manifest.py"
    spec = importlib.util.spec_from_file_location("blame_builder", path)
    builder: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


@functools.lru_cache(maxsize=1)
def _manifest_json() -> str:
    return json.dumps(_builder().build(SOURCE))


def _manifest() -> Dict:
    return json.loads(_manifest_json())


def test_rule_gives_the_approved_selection() -> None:
    manifest = _manifest()
    jobs = manifest["jobs"]
    assert len(jobs) == 400 and len({j["job_id"] for j in jobs}) == 400
    assert manifest["design"]["games"] == 6
    assert manifest["design"]["decisions"] == 20
    per = collections.Counter((j["decision_id"], j["arm"]) for j in jobs)
    assert set(per.values()) == {10} and len(per) == 40
    # The pivot is always profiled and is each game's last decision.
    for g in manifest["selection"]["selected"]:
        assert g["decisions"][-1] == g["pivot_command"]
    assert sorted(manifest["store_seed"]["branches"]) == sorted(
        g["branch_id"] for g in manifest["selection"]["selected"]
    )


def test_order_is_replicate_by_replicate() -> None:
    jobs = _manifest()["jobs"]
    assert [j["replicate"] for j in jobs] == sorted(j["replicate"] for j in jobs)
    first = jobs[:40]
    assert [j["arm"] for j in first[:2]] == list(sokbls.ARMS)
    assert len({j["decision_id"] for j in first}) == 20


def test_checkpoints_sit_before_the_decision() -> None:
    builder = _builder()
    manifest = _manifest()
    family = m4stag.FAMILIES["sokoban_cap5"]()
    with tempfile.TemporaryDirectory() as tmp:
        copy = pathlib.Path(tmp) / "store"
        m4stag.seed_store(
            SOURCE / "store", copy, manifest["store_seed"]["branches"]
        )
        store = m4stag.open_store(copy)
        for job in manifest["jobs"][:40]:
            k = job["labels"]["decision"]
            before = store.snapshot(job["before_checkpoint"])
            state = store.get_blob("env", before["env_hash"])
            env = family.env_from_state(state)
            env.restore(state, before["env_hash"])
            assert len(env.game["commands"]) == k - 1
            assert before["step"] == job["labels"]["model_call_step"] - 1
            tape = store.read_tape(job["source_branch_id"])
            step = job["labels"]["model_call_step"]
            reply = [
                e
                for e in tape
                if e["kind"] == "model_call" and e["step"] == step
            ]
            assert (
                len(reply) == 1
                and "play move" in reply[0]["response"]["content"]
            )
        with pytest.raises(ValueError, match="no clean boundary"):
            # Decision 0 does not exist.
            g = manifest["selection"]["selected"][0]
            builder.decision_checkpoints(store, family, g["branch_id"], [0])


def test_cap_and_estimate() -> None:
    budget = _manifest()["budget"]
    est = budget["estimate"]
    assert est["low_usd"] < est["high_usd"] < est["bound_usd"]
    assert budget["workers"] == 4
    assert budget["proposed_cap_usd"] >= 1.25 * est["high_usd"] + 3.14
    assert _manifest()["authorization"]["authorized_usd"] is None


def test_blame_preflight_and_dry_run(tmp_path: pathlib.Path) -> None:
    manifest = _manifest()
    manifest["status"] = "FROZEN_AWAITING_CAP"
    manifest["sources_sha256"] = m4stag.sources_sha256()
    m4stag.freeze(tmp_path, manifest)
    pre = m4stag.run_stage(tmp_path, "preflight", limit=40)
    assert pre["preflight_ok"] == 40 and pre["errors"] == 0
    assert pre["budget"] == {"api_calls": 0}
    dry = m4stag.run_stage(tmp_path, "dryrun", limit=4)
    assert dry["completed"] == 4 and dry["errors"] == 0
    results = json.loads((tmp_path / "results_dryrun.json").read_text())
    forced = {r["arm"]: r["forced_replies"] for r in results}
    assert forced == {"keep_original_reply": 1, "redecide_reply": 0}
