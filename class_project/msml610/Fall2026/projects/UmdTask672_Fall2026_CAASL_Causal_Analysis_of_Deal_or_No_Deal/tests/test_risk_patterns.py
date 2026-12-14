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
