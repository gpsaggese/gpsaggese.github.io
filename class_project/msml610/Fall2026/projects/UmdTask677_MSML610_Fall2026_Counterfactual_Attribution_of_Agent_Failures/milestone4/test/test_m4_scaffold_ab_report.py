"""
Phase 4b's report: its statistics against published values, and the report
built from the 4a re-pilot's records as a stand-in; no network.
"""

import importlib.util
import pathlib
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m4_runtime.offline as m4offl  # noqa: E402

PILOT2 = m4offl.EXPERIMENTS / "m4_scaffold_pilot_v2"


def _report() -> Any:
    path = ROOT / "scripts" / "report_m4_scaffold_ab.py"
    spec = importlib.util.spec_from_file_location("ab_report", path)
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REPORT = _report()


def test_newcombe_matches_the_published_example() -> None:
    # Newcombe (1998), Statistics in Medicine 17, Table II, example (a):
    # 56/70 vs 48/80, method 10 gives [0.0524, 0.3339].
    low, high = REPORT.newcombe(56, 70, 48, 80)
    assert low == pytest.approx(0.0524, abs=5e-4)
    assert high == pytest.approx(0.3339, abs=5e-4)


def test_fisher_and_sign_test() -> None:
    # Lady tasting tea: [[3, 1], [1, 3]], two-sided p = 34/70.
    assert REPORT.fisher_two_sided(3, 1, 1, 3) == pytest.approx(34 / 70)
    assert REPORT.fisher_two_sided(5, 0, 5, 0) == pytest.approx(1.0)
    # 9 of 10 in one direction: 2 x 11 / 1024.
    assert REPORT.sign_test(9, 10) == pytest.approx(22 / 1024)
    assert REPORT.sign_test(0, 0) == 1.0
    assert REPORT.wilson(0, 0) == (0.0, 1.0)


def test_report_on_the_re_pilot(tmp_path: pathlib.Path) -> None:
    if not (PILOT2 / "ledger.sqlite").exists():
        pytest.skip("the re-pilot's ledger is local only (not in git)")
    report = REPORT.build_report(PILOT2)
    prim = report["primary"]
    assert prim["baseline"]["wins"] == 3 and prim["baseline"]["games"] == 5
    assert prim["scaffold"]["wins"] == 2 and prim["scaffold"]["games"] == 5
    assert prim["difference"]["scaffold_minus_baseline"] == pytest.approx(-0.2)
    assert report["f1_use"]["play_replies_commands"] == 0
    paired = report["paired_check"]
    assert paired["positions"] == 5
    assert paired["scaffold_better"] + paired["baseline_better"] == 1
    path = tmp_path / "REPORT.md"
    REPORT.write_markdown(report, path)
    text = path.read_text()
    assert "cannot be attributed to F1" in text
    assert "unused" in text and "Future Work" in text
