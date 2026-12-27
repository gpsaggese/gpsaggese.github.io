"""The offline V6.4 archive is independently checkable without a CLIP download."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v64_report import verify_archive


def test_v64_metrics():
    report = verify_archive(ROOT)
    assert report["forecast_rows"] == 21996
    assert report["metric_rows_verified"] == 882
    assert report["paired_point_estimates_verified"] > 0
