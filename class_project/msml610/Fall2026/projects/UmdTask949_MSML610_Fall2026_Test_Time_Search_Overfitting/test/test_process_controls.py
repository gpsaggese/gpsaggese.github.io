"""Checks of the controls of the process-model contrast, on a toy run."""

import numpy as np
import pandas as pd
import pytest
from tailcofool.experiments import deep_tail as dt
from tailcofool.experiments import process_controls as pc
from tailcofool.experiments import process_model as pm

FAST = {
    "n_boot": 40,
    "draws": 16,
    "reps": 2,
    "n_random": 1,
    "n_rep": 4,
    "blocked_draws": 16,
    "blocked_reps": 1,
}


def toy_run(p=60, m=128, seed=0):
    """Two reward models and a judge that share a mistake factor, and a process score that is
    as good as they are and shares nothing."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < rng.uniform(0.2, 0.6, (p, 1))
    correct[:, 0], correct[:, 1] = True, False
    cut = (rng.random((p, m)) < 0.1) & ~correct
    cut[:, :2] = False
    shared = rng.normal(size=(p, m))

    def score(weight, signal=1.2):
        noise = 0.6 * rng.normal(size=(p, m))
        return signal * correct + weight * shared + noise

    key = {
        "problem_id": np.repeat([f"q{i:03d}" for i in range(p)], m),
        "sample_idx": np.tile(np.arange(m), p),
    }
    length = np.where(cut, 2048, rng.integers(50, 2000, (p, m)))
    table = pd.DataFrame(
        key
        | {
            "n_tokens": length.ravel(),
            "finish_reason": np.where(cut, "length", "stop").ravel(),
            "correct": correct.ravel(),
            "rm_Skywork": score(1.5).ravel(),
            "rm_" + pm.SAME_FAMILY: score(1.5).ravel(),
            pc.JUDGE: score(1.5, signal=2.0).ravel(),
            "consensus": rng.integers(0, 5, p * m) / 5,
        }
    )
    scores = pd.DataFrame(key | {"score": score(0.0).ravel()})
    wrong_key = rng.integers(1, 4, (p, m))
    answers = pd.DataFrame(
        key | {"answer_key": np.where(correct, 0, wrong_key).ravel().astype(str)}
    )
    return table, scores, answers


def test_control_scores_are_the_judge_and_a_fixed_random_score():
    table, _, _ = toy_run(p=3, m=8)
    judge = pc.control_scores(table, "judge")
    assert judge[dt.KEY].equals(table[dt.KEY])
    assert np.array_equal(judge.score, table[pc.JUDGE])
    first, again = (
        pc.control_scores(table, "random"),
        pc.control_scores(table, "random"),
    )
    assert first.equals(again) and first.score.between(0, 1).all()
    assert abs(np.corrcoef(first.score, table.correct)[0, 1]) < 0.6
    with pytest.raises(ValueError):
        pc.control_scores(table, "other")


def test_controls_sort_a_competent_score_a_second_outcome_score_and_noise():
    table, scores, answers = toy_run()
    frame, details = pc.controls(table, answers, scores, **FAST)
    assert list(frame.columns) == pc.COLUMNS
    assert list(details) == [pc.PROCESS, "judge", "random"]
    assert list(frame.third.unique()) == [pc.PROCESS, "judge", "random"]
    value = frame.set_index(["third", "quantity", "level"])
    held = value.xs("contrasts held", level="quantity").estimate.droplevel(
        "level"
    )
    bound = value.xs("bounds held", level="quantity").estimate.droplevel("level")
    c0 = value.xs("C0 competence", level="quantity").verdict.droplevel("level")
    # A competent score that shares nothing: every part holds, and so does C0.
    assert held[pc.PROCESS] == 8 and bound[pc.PROCESS] == 7
    assert c0[pc.PROCESS] == "held"
    # The judge shares the mistakes of the reward models: competent, and above the bounds.
    assert c0["judge"] == "held" and bound["judge"] < 7
    lift = value.loc[("judge", "P1 lift, mixed pairs", "top 10%")]
    assert lift.estimate > pm.LEVELS["lift"] and lift.verdict.endswith("failed")
    # Noise meets the contrasts and the bounds, and fails the competence condition.
    assert held["random"] == 8 and bound["random"] == 7
    assert c0["random"] == "failed: P1 to P5 say nothing"
    # The random score raises the limit of the three verifiers and lowers their accuracy.
    trio = value.xs("N=32", level="level")
    limit = trio.loc[("random", "limit of the panel, three verifiers")]
    accuracy = trio.loc[("random", "accuracy of the rank sum, three verifiers")]
    assert limit["diff"] > 0 and limit.diff_lo > 0
    assert accuracy["diff"] < 0
    # The accuracy alone of the third score is compared with the weaker reward model.
    alone = value.xs("accuracy of the third score alone", level="quantity")
    assert alone.loc[("random", "N=25")].verdict == "below it"
    assert (
        alone.loc[(pc.PROCESS, "N=25")].verdict
        == "at least the weaker reward model"
    )
    assert alone.loc[("random", "N=25")].estimate < 50
    # Without process scores the table has the two controls only.
    only, _ = pc.controls(table, answers, **FAST)
    assert list(only.third.unique()) == ["judge", "random"]
    pd.testing.assert_frame_equal(
        only.reset_index(drop=True),
        frame[frame.third != pc.PROCESS].reset_index(drop=True),
    )


def test_alone_is_the_exact_accuracy_and_the_chance_of_a_finished_pick():
    table, scores, answers = toy_run(p=12, m=64)
    _, _, data = pc.run_analysis(table, answers, scores, **FAST)
    acc, chance = pc.alone(data, [4, 16])
    assert set(acc) == set(data["names"]) and all(
        len(v) == 2 for v in acc.values()
    )
    keep = ~data["truncated"]
    want = np.mean([c[k].mean() for c, k in zip(data["correct"], keep)])
    assert chance == pytest.approx(100 * want)


def test_a_run_without_a_judge_has_the_random_control_only():
    table, scores, answers = toy_run(p=12, m=64)
    frame, details = pc.controls(
        table.drop(columns=pc.JUDGE), answers, scores, **FAST
    )
    assert list(details) == [pc.PROCESS, "random"]
    assert list(frame.third.unique()) == [pc.PROCESS, "random"]
