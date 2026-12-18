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
    df = df.assign(round_scaled=(df["round"] - 1) / 3)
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


def test_held_out_rounds_do_not_change_training_normalization_or_selection(monkeypatch):
    import src.pipelines.evaluate_smooth_round_gamma as module

    training_frames = []
    original_fit = module.fit

    def track(train, *args):
        training_frames.append(train.copy(deep=True))
        return original_fit(train, *args)

    monkeypatch.setattr(module, "fit", track)
    df, gammas = prepare(sample())
    slopes = np.array([-.6, -.3, 0., .3, .6])
    _, _, first_selection = evaluate(df, gammas, "balanced_accuracy", 42, .3, slopes)
    first_train = training_frames[-1]
    changed = sample()
    held_out = ~changed.show_id.isin(first_train.show_id.unique())
    changed.loc[held_out & changed["round"].eq(4), "round"] = 9
    changed, gammas = prepare(changed)
    _, _, second_selection = evaluate(changed, gammas, "balanced_accuracy", 42, .3, slopes)
    pd.testing.assert_frame_equal(first_train, training_frames[-1])
    assert first_selection == second_selection


def test_fit_does_not_treat_a_lower_score_as_an_absolute_tie(monkeypatch):
    import src.pipelines.evaluate_smooth_round_gamma as module

    train = pd.DataFrame({
        "show_id": [1, 1, 2, 2], "round": [1, 1, 1, 1], "round_scaled": [0.] * 4,
        "gamma": [0., .3, 0., .3], "actual_deal": [0, 0, 1, 1],
        "predicted_deal": [0, 1, 0, 1],
    })
    monkeypatch.setattr(module, "score", lambda y, pred: {
        "balanced_accuracy": .500004 if pred.sum() else .5,
    })
    winner, _ = module.fit(train, np.array([0., .3]), "balanced_accuracy", np.array([0.]))
    assert winner.intercept == .3
    assert winner.balanced_accuracy == .500004


def test_held_out_rounds_extrapolate_train_scale_then_clip_target_gamma(monkeypatch):
    import src.pipelines.evaluate_smooth_round_gamma as module

    ids = np.arange(1, 11)
    np.random.default_rng(42).shuffle(ids)
    held_out = set(ids[:3])
    frame = sample()
    test_mask = frame.show_id.isin(held_out)
    frame.loc[test_mask & frame["round"].eq(1), "round"] = 0
    frame.loc[test_mask & frame["round"].eq(4), "round"] = 7
    frame, gammas = prepare(frame)
    original_choose = module.choose_predictions
    observed = []

    def capture(data, grid, intercept, slope):
        chosen = original_choose(data, grid, intercept, slope)
        if set(data.show_id) == held_out and slope == .6:
            observed.append((data.copy(), chosen.copy()))
        return chosen

    monkeypatch.setattr(module, "choose_predictions", capture)
    monkeypatch.setattr(module, "fit", lambda *args: (
        pd.Series({"intercept": 0., "slope": .6}), pd.DataFrame()))
    evaluate(frame, gammas, "balanced_accuracy", 42, .3, np.array([.6]))
    data, chosen = observed[0]
    np.testing.assert_allclose(data.loc[data["round"].eq(0), "round_scaled"], -1/3)
    np.testing.assert_allclose(data.loc[data["round"].eq(7), "round_scaled"], 2.)
    assert chosen.loc[chosen["round"].eq(0), "gamma"].eq(-.3).all()
    assert chosen.loc[chosen["round"].eq(7), "gamma"].eq(.3).all()
