import numpy as np
import pandas as pd
from src.pipelines.evaluate_smooth_round_gamma import prepare, choose_predictions, score, evaluate

def sample():
    rows=[]
    for show in range(1,11):
        for rnd in range(1,5):
            for gamma in [-.3, 0., .3]:
                rows.append(dict(show_id=show, round=rnd, gamma=gamma,
                                 actual_deal=int(rnd==4 and show%2==0),
                                 predicted_deal=int(gamma>.0 and rnd>=3)))
    return pd.DataFrame(rows)

def test_prepare_and_selection():
    df, gammas=prepare(sample())
    selected=choose_predictions(df, gammas, 0., .6)
    assert len(selected)==40
    assert selected.gamma.loc[selected["round"]==1].eq(0).all()
    assert selected.gamma.loc[selected["round"]==4].eq(.3).all()

def test_metrics():
    result=score([1,0,1,0], [1,0,0,1])
    assert result["balanced_accuracy"] == .5
    assert result["deal_f1"] == .5

def test_evaluate():
    df, gammas=prepare(sample())
    results, grid, selected=evaluate(df,gammas,"balanced_accuracy",42,.3,np.array([-.3,0,.3]))
    assert len(results)==3
    assert results.n_decisions.nunique()==1
    assert selected["train_shows"]+selected["test_shows"]==10

def test_duplicate_rejected():
    import pytest
    df=sample()
    with pytest.raises(ValueError,match="Duplicate"):
        prepare(pd.concat([df,df.iloc[:1]]))
