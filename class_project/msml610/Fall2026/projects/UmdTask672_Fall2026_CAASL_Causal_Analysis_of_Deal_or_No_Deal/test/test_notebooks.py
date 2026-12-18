"""Execute the human-review notebook on tiny inputs without notebook dependencies."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.load_zbw import ZBW_COLUMNS
from src.pipelines.evaluate_humans import load_config


@pytest.mark.parametrize("has_offers", [True, False])
def test_human_decision_notebook_smoke(tmp_path, monkeypatch, has_offers):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs/smoke.json")
    raw_path = tmp_path / "deal-data.txt"
    raw = pd.DataFrame(-999, index=range(3), columns=ZBW_COLUMNS).assign(
        year=2004, month=2, day=2, show_id=[4, 33, 219], series_id=2.,
        round=1, special_show=0, case_1=200000.,
        bank_offer=[1000000., 11876.74, 200.] if has_offers else -999,
        decision=1 if has_offers else -999,
    )
    raw.to_csv(raw_path, sep="\t", index=False, header=False)
    original = raw_path.read_bytes()
    config.update(raw_path=str(raw_path), output_dir=str(tmp_path / "unused-output"))
    config_path = tmp_path / "smoke.json"
    config_path.write_text(json.dumps(config))
    notebook_path = root / "notebooks/human_decision_evaluation.ipynb"
    notebook = json.loads(notebook_path.read_text())
    namespace = {"CONFIG_PATH": config_path}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code" and "parameters" not in cell["metadata"].get("tags", []):
            exec(compile("".join(cell["source"]), f"{notebook_path}:cell{index}", "exec"), namespace)

    e1_summary = namespace["decision_summary"]
    if has_offers:
        overall = e1_summary.loc[e1_summary["scope"].eq("overall")].iloc[0]
        assert overall["offers"] == 3
        assert overall["agree_deal_count"] == 2
        assert overall["agree_deal_tie_count"] == 1
        assert overall["reject_at_or_above_ev_count"] == 0
        assert overall["ev_agreement_rate"] == 2 / 3
        assert overall["always_no_deal_agreement_rate"] == 0.
        assert overall["accept_below_ev_count"] == 1
        assert overall["offer_weighted_disagreement_rate"] == 1 / 3
    else:
        assert e1_summary.empty
    sf = namespace["show_shortfalls"]
    assert len(sf) == (3 if has_offers else 0)
    assert sf["accepted"].all()
    shortfall_summary = namespace["shortfall_summary"]
    pooled_shortfalls = shortfall_summary.loc[shortfall_summary["group_by"].eq("all")]
    assert pooled_shortfalls["n"].tolist() == ([3, 2] if has_offers else [0, 0])
    assert pooled_shortfalls["never_accepting_shows"].eq(0).all()
    from src.pipelines.evaluate_humans import evaluate_tables

    pd.testing.assert_frame_equal(
        namespace["interval_summary"],
        evaluate_tables(namespace["validated_decisions"], namespace["resolved_config"])["summary"],
    )
    if not has_offers:
        assert namespace["interval_summary"][["estimate", "lower", "upper"]].isna().all().all()
        assert namespace["interval_summary"].reason.eq("n<min_group_n").all()
    counts_all = namespace["acceptance_counts_all"]
    counts_unflagged = namespace["acceptance_counts_excluding_flagged"]
    assert counts_all.index.name == "series_id"
    assert counts_all.columns.name == "round"
    assert counts_all.to_numpy().sum() == (3 if has_offers else 0)
    assert counts_unflagged.to_numpy().sum() == (2 if has_offers else 0)
    if has_offers:
        assert counts_all.loc[2., 1.] == 3
        assert counts_unflagged.loc[2., 1.] == 2
    else:
        assert counts_all.empty and counts_unflagged.empty
    assert len(namespace["shortfall_histogram"].axes) == 1
    assert len(namespace["shortfall_round_figure"].axes) == 1
    cell_ids = [cell["id"] for cell in notebook["cells"]]
    assert cell_ids.index("e1-by-round") < cell_ids.index("e1-pooled")
    assert namespace["decision_comparison"]["is_tie"].dtype == bool
    assert len(namespace["decision_figure"].axes) == 1
    summary = namespace["offer_ev_summary"]
    assert summary.loc[summary["scope"].eq("round"), "count"].sum() == (3 if has_offers else 0)
    assert summary.loc[summary["scope"].eq("series_round"), "count"].sum() == (3 if has_offers else 0)
    assert len(namespace["offer_ev_figure"].axes) == 1
    assert len(namespace["features"]) == (3 if has_offers else 0)
    assert namespace["validated_decisions"]["offer_above_board_max"].tolist() == ([True, False, False] if has_offers else [])
    assert namespace["exact_ties"]["show_id"].tolist() == ([33] if has_offers else [])
    assert len(namespace["anomaly_sources"]) == 3
    assert namespace["reconstruction_mismatches"].empty
    assert namespace["resolved_config"]["raw_path"] == str(raw_path)
    assert namespace["resolved_config"]["tol"] == config["tol"]
    assert namespace["stage_counts"]["rows"].tolist() == [3, 3, 3, 3, 3 if has_offers else 0]
    assert not namespace["run_dir"].exists()
    assert not Path(config["output_dir"]).exists()
    assert raw_path.read_bytes() == original
