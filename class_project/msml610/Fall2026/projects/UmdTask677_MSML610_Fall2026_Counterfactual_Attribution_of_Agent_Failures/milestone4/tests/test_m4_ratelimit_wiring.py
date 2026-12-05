"""
The stage runner records the provider's rate-limit headers in live mode; no
network.
"""

import importlib.util
import json
import pathlib
import sys
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402,F401  (blocks the network first)
import m4_runtime.generic as m4gene  # noqa: E402,F401

import m4_runtime.ratelimit_log as m4rlog  # noqa: E402
import m4_runtime.stage as m4stag  # noqa: E402

HEADERS = {
    "llm_provider-anthropic-ratelimit-requests-limit": "50",
    "llm_provider-anthropic-ratelimit-requests-remaining": "49",
    "llm_provider-anthropic-organization-id": "org-secret",
}


def _stage_tests() -> Any:
    path = ROOT / "tests" / "test_m4_stage.py"
    spec = importlib.util.spec_from_file_location("stage_tests", path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _with_headers(*, model: str, messages: List[Dict], **kwargs: Any) -> Any:
    _ = messages, kwargs
    content = "THOUGHT: x.\n\n```mswea_bash_command\nplay move L\n```"
    response = m4stag.mock_response(model, content)
    response._hidden_params = {"additional_headers": dict(HEADERS)}
    return response


def test_recorder_is_pinned() -> None:
    assert "milestone4/m4_runtime/ratelimit_log.py" in m4stag.SOURCES


def test_live_run_records_rate_limit_headers(tmp_path: pathlib.Path) -> None:
    helpers = _stage_tests()
    m4stag.freeze(tmp_path, helpers._tiny_manifest(1))
    helpers._authorize(tmp_path, 3)
    summary = m4stag.run_stage(tmp_path, "live", completion=_with_headers)
    assert summary["completed"] == 1 and summary["errors"] == 0
    path = tmp_path / m4rlog.FILE_NAME
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows and len(rows) == summary["budget"]["requests"]
    assert all(set(r["headers"]) == set(list(HEADERS)[:2]) for r in rows)
    assert "org-secret" not in path.read_text()
