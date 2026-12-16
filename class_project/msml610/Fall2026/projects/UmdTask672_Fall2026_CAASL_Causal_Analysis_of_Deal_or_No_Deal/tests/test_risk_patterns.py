import pandas as pd
import pytest
from src.pipelines.analyze_risk_patterns import analyze


def test_stage_and_ties(tmp_path):
    rows = []
    for show in (1, 2):
        for rnd in range(1, 7):
            actual = int(rnd == 6)
            for gamma in (-0.1, 0.0, 0.1):
                predicted = int(rnd >= (5 if gamma > 0 else 6))
                rows.append(dict(show_id=show, round=rnd, gamma=gamma,
                                 actual_deal=actual, predicted_deal=predicted,
                                 agreement=predicted == actual))
    path = tmp_path / "input.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    stage, by_show, best = analyze(path, tmp_path / "out")
    assert len(stage) == 9
    assert len(by_show) == 6
    assert (best.n_tied_gammas == 2).all()
    assert set(stage.stage) == {"early", "middle", "late"}
    assert (tmp_path / "out" / "risk_best_gamma_by_show.csv").exists()


def test_reject_inconsistent_actual(tmp_path):
    df = pd.DataFrame([dict(show_id=1, round=1, gamma=g, actual_deal=a,
                            predicted_deal=a, agreement=True)
                       for g, a in [(-0.1, 0), (0.1, 1)]])
    path = tmp_path / "input.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="differ"):
        analyze(path, tmp_path / "out")


def test_best_gamma_does_not_treat_a_lower_score_as_an_absolute_tie(tmp_path, monkeypatch):
    import src.pipelines.analyze_risk_patterns as module

    frame = pd.DataFrame({
        "show_id": [1] * 4, "round": [1, 1, 2, 2], "gamma": [0., .3, 0., .3],
        "actual_deal": [0, 0, 1, 1], "predicted_deal": [0, 1, 0, 1],
        "agreement": [True, False, False, True],
    })
    original_metrics = module.metrics

    def controlled_metrics(rows):
        return {**original_metrics(rows),
                "agreement_rate": .500004 if rows.gamma.eq(.3).all() else .5}

    monkeypatch.setattr(module, "metrics", controlled_metrics)
    path = tmp_path / "input.csv"
    frame.to_csv(path, index=False)
    _, _, best = module.analyze(path, tmp_path / "out")
    assert best.n_tied_gammas.tolist() == [1]
    assert best.best_gammas.tolist() == ["0.30"]


def test_cli_defaults_connect_and_report_written_file_count(tmp_path):
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import subprocess
    import sys
    from src.pipelines.evaluate_humans import resolve_config

    run = tmp_path / "run"
    run.mkdir()
    features = pd.DataFrame({
        "show_id": ["a", "a", "b", "b"], "round": [1, 2, 1, 2],
        "board_list": [[0, 100]] * 4, "board_ev": [50.] * 4,
        "bank_offer": [40., 60., 40., 60.], "decision": [0, 1, 0, 1],
    })
    features.to_csv(run / "features.csv", index=False)
    features[["show_id", "round"]].to_csv(run / "sample_ids.csv", index=False)
    pd.DataFrame([{"stage": "offers", "rows": 4, "shows": 2}]).to_csv(run / "stage_counts.csv", index=False)
    config = resolve_config({"seed": 42, "output_dir": "unused", "stages": ["prepare"], "tol": 1e-6})
    config_path = run / "config.json"
    config_path.write_text(json.dumps(config))
    (run / "manifest.json").write_text(json.dumps({
        "status": "complete", "stages": {"prepare": "complete"},
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": "error"}
    subprocess.run([sys.executable, "-m", "src.pipelines.evaluate_risk", "--run-dir", str(run)],
                   cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    result = subprocess.run([sys.executable, "-m", "src.pipelines.analyze_risk_patterns"],
                            cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    assert (tmp_path / "outputs/risk_baseline/risk_decisions.csv").exists()
    reported = re.search(r"Saved (\w+) CSV files", result.stdout)
    assert reported is not None
    reported_count = {"three": 3}[reported.group(1)]
    assert reported_count == len(list((tmp_path / "outputs/risk_patterns").glob("*.csv"))) == 3
