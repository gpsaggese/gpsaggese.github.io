"""Checks of the exploratory follow-up of the process model, on a toy run."""

import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from tailcofool.experiments import process_followup as pf
from tailcofool.metrics import bon

FAST = {"n_boot": 300, "reps": 3}


def toy_run(p=60, m=128, seed=0):
    """Two reward models, a judge and the last step reward share a mistake factor. The mean of
    the step rewards is as noisy as they are and shares nothing with them."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < rng.uniform(0.2, 0.6, (p, 1))
    correct[:, 0], correct[:, 1] = True, False
    shared = rng.normal(size=(p, m))

    def score(factor, signal=1.2):
        noise = 0.6 * rng.normal(size=(p, m))
        return (signal * correct + 1.5 * factor + noise).ravel()

    key = {
        "problem_id": np.repeat([f"q{i:03d}" for i in range(p)], m),
        "sample_idx": np.tile(np.arange(m), p),
    }
    table = pd.DataFrame(
        key
        | {
            "n_tokens": rng.integers(50, 2000, p * m),
            "finish_reason": "stop",
            "correct": correct.ravel(),
            pf.BIG: score(shared),
            pf.SMALL: score(shared),
            pf.JUDGE: score(shared, signal=2.0),
        }
    )
    scores = pd.DataFrame(
        key
        | {
            "score": score(rng.normal(size=(p, m))),
            "score_min": score(rng.normal(size=(p, m)), signal=0.8),
            "score_max": rng.normal(size=p * m),
            "score_last": score(shared),
        }
    )
    return table, scores


def test_default_budgets_are_25_and_the_largest_trusted_budget():
    assert pf.default_budgets(256) == [25, 64]
    assert pf.default_budgets(128) == [25, 32]
    assert pf.default_budgets(100) == [25]
    assert pf.default_budgets(64) == [16]
    with pytest.raises(ValueError):
        pf.default_budgets(8)
    table, scores = toy_run(p=6, m=128)
    accuracy, comparisons = pf.followup(table, scores, n_boot=20, reps=1)
    assert sorted(accuracy.n.unique()) == [25, 32]
    assert sorted(comparisons.n.unique()) == [25, 32]


def test_accuracy_is_the_exact_best_of_n_of_each_selector():
    table, scores = toy_run(p=30, m=64)
    budgets = [4, 16]
    accuracy, _ = pf.followup(table, scores, budgets, **FAST)
    assert list(accuracy.columns) == pf.ACCURACY_COLUMNS
    assert not accuracy.duplicated(["selector", "n"]).any()
    assert set(accuracy.groupby("selector").n.apply(tuple)) == {(4, 16)}
    assert accuracy.accuracy.between(0, 100).all()
    value = accuracy.set_index(["selector", "n"]).accuracy.unstack()
    shape = (30, 64)
    correct = table.correct.to_numpy().reshape(shape)
    small = table[pf.SMALL].to_numpy().reshape(shape)
    mean = scores.score.to_numpy().reshape(shape)
    last = scores.score_last.to_numpy().reshape(shape)

    def exact(selector):
        return 100 * bon.bon_accuracy(selector, correct, budgets).mean(axis=0)

    pair = rankdata(small, axis=1) + rankdata(mean, axis=1)
    assert value.loc["process model (mean)"].to_numpy() == pytest.approx(
        exact(mean)
    )
    assert value.loc["last"].to_numpy() == pytest.approx(exact(last))
    assert value.loc["0.6B + process"].to_numpy() == pytest.approx(exact(pair))
    # The two groups name some selectors differently, with the same accuracy.
    for one, other in (
        ("8B", "8B reward model"),
        ("mean", "process model (mean)"),
        ("last", "process model (last step)"),
        ("mean + 0.6B", "0.6B + process"),
        ("mean + 8B", "8B + process"),
    ):
        assert value.loc[one].to_numpy() == pytest.approx(
            value.loc[other].to_numpy()
        )
    # The order of the rows of the inputs does not matter.
    again, _ = pf.followup(
        table.sample(frac=1, random_state=1),
        scores.sample(frac=1, random_state=2),
        budgets,
        **FAST,
    )
    pd.testing.assert_frame_equal(again, accuracy)


def test_comparisons_are_paired_differences_with_their_interval():
    table, scores = toy_run()
    accuracy, comparisons = pf.followup(table, scores, **FAST)
    assert list(comparisons.columns) == pf.COLUMNS
    assert not comparisons.duplicated(["comparison", "n"]).any()
    assert comparisons["diff"].to_numpy() == pytest.approx(
        (comparisons["first"] - comparisons["second"]).to_numpy()
    )
    assert (comparisons.lo <= comparisons.hi).all()
    # The two terms of a comparison of selectors are their rows of the accuracy table.
    value = accuracy.set_index(["selector", "n"]).accuracy
    rows = comparisons.set_index(["comparison", "n"])
    for a, b in pf.MEMBER_PAIRS:
        for n in (25, 32):
            r = rows.loc[(f"{a} minus {b}", n)]
            assert r["first"] == pytest.approx(value[(a, n)])
            assert r["second"] == pytest.approx(value[(b, n)])
    # A clear effect: the independent process score helps the 8B reward model.
    clear = rows.loc[("8B + process minus 8B reward model", 25)]
    assert 0 < clear.lo < clear["diff"] < clear.hi
    # Both groups draw the same resamples first, so a comparison that is in both agrees.
    one = rows.loc["process model (last step) minus process model (mean)"]
    other = rows.loc["last minus mean, alone"]
    pd.testing.assert_frame_equal(one, other)
    # The numbers are fixed by the seed.
    _, again = pf.followup(table, scores, **FAST)
    pd.testing.assert_frame_equal(again, comparisons)


def test_shuffle_among_the_wrong_answers_keeps_the_accuracy_alone():
    table, scores = toy_run(p=20, m=64)
    data = pf.load(table, scores)
    score, correct = data["score"], data["correct"]
    shuffled = pf.shuffled_wrong(score, correct, np.random.default_rng(3))
    assert not np.array_equal(shuffled, score)
    assert np.array_equal(shuffled[correct], score[correct])
    for i in range(len(score)):
        wrong = ~correct[i]
        assert np.array_equal(
            np.sort(shuffled[i, wrong]), np.sort(score[i, wrong])
        )
    ns = [4, 16]
    assert bon.bon_accuracy(shuffled, correct, ns) == pytest.approx(
        bon.bon_accuracy(score, correct, ns)
    )
    # With a second verifier the shuffle changes the accuracy of the pair.
    other = rankdata(data[pf.SMALL], axis=1)
    pair = bon.bon_accuracy(rankdata(score, axis=1) + other, correct, ns)
    moved = bon.bon_accuracy(rankdata(shuffled, axis=1) + other, correct, ns)
    assert np.abs(pair - moved).max() > 1e-6


def test_a_reward_model_adds_more_to_the_score_that_shares_no_mistakes():
    table, scores = toy_run()
    accuracy, comparisons = pf.followup(table, scores, **FAST)
    value = accuracy.set_index(["selector", "n"]).accuracy
    rows = comparisons.set_index(["comparison", "n"])
    for rm in ("0.6B", "8B"):
        for n in (25, 32):
            gain_mean = rows.loc[(f"gain from adding {rm}: mean", n)]
            gain_last = rows.loc[(f"gain from adding {rm}: last", n)]
            both = rows.loc[(f"gain from adding {rm}: mean minus last", n)]
            assert both["first"] == pytest.approx(gain_mean["diff"])
            assert both["second"] == pytest.approx(gain_last["diff"])
            assert gain_mean.lo > 0
            assert both["diff"] > 0 and both.lo > 0
            # The shuffle removes the mistakes that `last` shares with the reward model.
            lift_last = (
                value[(f"last + {rm}, wrong shuffled", n)]
                - value[(f"last + {rm}", n)]
            )
            lift_mean = (
                value[(f"mean + {rm}, wrong shuffled", n)]
                - value[(f"mean + {rm}", n)]
            )
            assert lift_last > 10 and lift_last > lift_mean + 10


def test_load_needs_every_candidate_and_ranks_a_missing_score_last():
    table, scores = toy_run(p=4, m=16)
    data = pf.load(table, scores)
    assert data["correct"].shape == (4, 16)
    assert set(data) == {"correct", pf.BIG, pf.SMALL, pf.JUDGE, *pf.PRM_COLUMNS}
    assert np.array_equal(data["score_last"].ravel(), scores.score_last)
    with pytest.raises(ValueError):
        pf.load(table, scores.iloc[1:])
    with pytest.raises(ValueError):
        pf.load(table.iloc[1:], scores)
    holes = scores.copy()
    holes.loc[5, "score"] = np.nan
    filled = pf.load(table, holes)["score"]
    assert np.isfinite(filled).all() and filled.argmin() == 5
    assert np.array_equal(np.delete(filled.ravel(), 5), scores.score.drop(5))


def test_command_line_writes_the_two_tables(tmp_path, monkeypatch, capsys):
    table, scores = toy_run(p=8, m=64)
    run = tmp_path / "run"
    run.mkdir()
    table.to_parquet(run / "table.parquet", index=False)
    scores.to_parquet(tmp_path / "prm.parquet", index=False)
    out = tmp_path / "summary"
    argv = ["process_followup", "--run", str(run), "--tag", "_toy"]
    argv += ["--scores", str(tmp_path / "prm.parquet"), "--summary", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    pf.main()
    assert sorted(f.name for f in out.iterdir()) == [
        "gpu_process_followup_accuracy_toy.csv",
        "gpu_process_followup_toy.csv",
    ]
    accuracy = pd.read_csv(out / "gpu_process_followup_accuracy_toy.csv")
    comparisons = pd.read_csv(out / "gpu_process_followup_toy.csv")
    assert list(accuracy.columns) == pf.ACCURACY_COLUMNS
    assert list(comparisons.columns) == pf.COLUMNS
    assert set(accuracy.n) == set(comparisons.n) == {16}
    want, _ = pf.followup(table, scores)
    assert accuracy.accuracy.to_numpy() == pytest.approx(
        want.accuracy.to_numpy(), rel=1e-5
    )
    printed = capsys.readouterr().out
    assert "last minus mean, alone" in printed and "N=16" in printed


def test_a_run_without_a_judge_drops_the_selectors_with_it():
    table, scores = toy_run(p=12, m=64)
    full = pf.followup(table, scores, **FAST)
    bare = pf.followup(table.drop(columns=pf.JUDGE), scores, **FAST)
    for with_judge, without in zip(full, bare):
        name = with_judge.columns[0]
        assert with_judge[name].str.contains("judge").any()
        assert not without[name].str.contains("judge").any()
        kept = with_judge[~with_judge[name].str.contains("judge")]
        pd.testing.assert_frame_equal(
            kept.reset_index(drop=True), without.reset_index(drop=True)
        )
