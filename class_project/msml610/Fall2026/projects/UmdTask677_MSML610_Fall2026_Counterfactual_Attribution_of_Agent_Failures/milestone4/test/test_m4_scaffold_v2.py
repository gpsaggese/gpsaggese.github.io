"""
The 4a re-pilot (v2): its config, its manifest, and the rate-limit header
recorder; no network.
"""

import importlib.util
import json
import pathlib
import sys
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)
import m4_runtime.generic as m4gene  # noqa: E402

import m4_runtime.chess_family as m4chfa  # noqa: E402
import m4_runtime.ratelimit_log as m4rlog  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402

V1 = ROOT / "config" / "chess_haiku_think_scaffold.yaml"
V2 = ROOT / "config" / "chess_haiku_think_scaffold_v2.yaml"
m4chfa.use_tablebase()


# #############################################################################
# Rate-limit header recorder
# #############################################################################


class _Response:
    def __init__(self, headers: Dict[str, str]) -> None:
        self._hidden_params = {"additional_headers": headers}


HEADERS = {
    "llm_provider-anthropic-ratelimit-requests-limit": "4000",
    "llm_provider-anthropic-ratelimit-requests-remaining": "3999",
    "llm_provider-anthropic-ratelimit-output-tokens-limit": "800000",
    "llm_provider-anthropic-ratelimit-output-tokens-remaining": "790000",
    "llm_provider-anthropic-organization-id": "org-secret",
    "llm_provider-request-id": "req_1",
    "llm_provider-retry-after": "3",
}


def test_recorder_passes_through_and_keeps_only_rate_limits(
    tmp_path: pathlib.Path,
) -> None:
    calls: List[Dict] = []
    response = _Response(HEADERS)

    def completion(**kwargs: Any) -> _Response:
        calls.append(kwargs)
        return response

    path = tmp_path / m4rlog.FILE_NAME
    wrapped = m4rlog.RecordingCompletion(completion, path)
    assert wrapped(model="m", messages=[]) is response
    assert calls == [{"model": "m", "messages": []}]
    row = json.loads(path.read_text())
    assert row["model"] == "m"
    assert set(row["headers"]) == {
        k for k in HEADERS if "ratelimit" in k or "retry-after" in k
    }
    assert "org-secret" not in path.read_text()
    summary = m4rlog.summarize(path)
    assert summary["responses"] == 1
    assert summary["limits"][
        "llm_provider-anthropic-ratelimit-requests-limit"
    ] == ["4000"]
    assert (
        summary["lowest_remaining"][
            "llm_provider-anthropic-ratelimit-output-tokens-remaining"
        ]
        == 790000
    )


def test_recorder_never_stops_a_run(tmp_path: pathlib.Path) -> None:
    response = _Response(HEADERS)
    bad = tmp_path / "missing" / m4rlog.FILE_NAME
    wrapped = m4rlog.RecordingCompletion(lambda **_: response, bad)
    assert wrapped(model="m") is response
    plain = object()
    path = tmp_path / m4rlog.FILE_NAME
    assert m4rlog.RecordingCompletion(lambda **_: plain, path)() is plain
    assert not path.exists()


# #############################################################################
# Config and manifest
# #############################################################################


def test_v2_config_adds_one_line() -> None:
    v1 = m4gene.load_config(V1)
    v2 = m4gene.load_config(V2)
    assert {k for k in v1 if v1[k] != v2[k]} == {"name", "task_template"}
    added = [
        line
        for line in v2["task_template"].split("\n")
        if line not in v1["task_template"].split("\n")
    ]
    assert added == [
        "When the position is critical, use play replies <move> to check "
        "Black's possible replies before playing it."
    ]
    assert (
        v2["task_template"].replace(added[0] + "\n", "") == v1["task_template"]
    )


def _builder() -> Any:
    path = ROOT / "scripts" / "build_m4_scaffold_pilot_manifest.py"
    spec = importlib.util.spec_from_file_location("scaffold_builder", path)
    builder: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def _manifest(version: int) -> Dict:
    builder = _builder()
    positions = json.loads((ROOT / builder.POSITIONS).read_text())
    configs = {
        arm: m4gene.load_config(ROOT / p)
        for arm, (_, p) in builder.arms_for(version).items()
    }
    manifest = builder.build_manifest(positions, configs, version)
    return manifest


def test_version_1_still_builds_the_frozen_v1_design() -> None:
    frozen = json.loads(
        (
            ROOT
            / "experiments"
            / "m4_scaffold_pilot_v1"
            / "experiment_manifest.json"
        ).read_text()
    )
    built = _manifest(1)
    unfrozen = ("status", "sources_sha256", "authorization")
    assert {k: v for k, v in built.items() if k not in unfrozen} == {
        k: v for k, v in frozen.items() if k not in unfrozen
    }


def test_v2_manifest_design() -> None:
    v1, v2 = _manifest(1), _manifest(2)
    assert v2["stage"] == "m4_scaffold_pilot_v2"
    assert v2["tasks"] == v1["tasks"]
    for a, b in zip(v1["jobs"], v2["jobs"]):
        assert a["job_id"] == b["job_id"] and a["task"] == b["task"]
        assert a["labels"] == b["labels"]
        if b["labels"]["arm"] == "baseline":
            assert a == b
        else:
            assert b["config"] == "chess_haiku_think_scaffold_v2"
    assert "chess_haiku_think_scaffold" not in v2["configs"]
    assert v2["changes_from_v1"]["baseline"].startswith("unchanged")
    assert v2["authorization"]["authorized_usd"] is None


def test_v2_preflight_and_dry_run(tmp_path: pathlib.Path) -> None:
    manifest = _manifest(2)
    manifest["status"] = "FROZEN_AWAITING_CAP"
    manifest["sources_sha256"] = m4stag.sources_sha256()
    m4stag.freeze(tmp_path, manifest)
    pre = m4stag.run_stage(tmp_path, "preflight")
    assert pre["preflight_ok"] == 10 and pre["errors"] == 0
    assert pre["budget"] == {"api_calls": 0}
    dry = m4stag.run_stage(tmp_path, "dryrun")
    assert dry["completed"] == 10 and dry["errors"] == 0
