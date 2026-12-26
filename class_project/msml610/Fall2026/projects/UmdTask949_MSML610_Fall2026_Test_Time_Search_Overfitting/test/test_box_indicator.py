"""Checks of the box indicator next to the process model, on a toy run."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from tailcofool.experiments import box_indicator as bi
from tailcofool.experiments import process_followup as pf
from tailcofool.metrics import bon

FAST = {"n_boot": 200, "reps": 2}


def toy_run(p=40, m=64, seed=0):
    """The last step reward and the reward models follow the indicator among the wrong answers.
    The mean of the step rewards does not."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < rng.uniform(0.2, 0.6, (p, 1))
    correct[:, 0], correct[:, 1] = True, False
    finished = rng.random((p, m)) < 0.85
    correct &= finished
    correct[:, 0] = finished[:, 0] = True
    box = finished & (correct | (rng.random((p, m)) < 0.6))

    def score(with_box, signal=1.2):
        noise = 0.8 * rng.normal(size=(p, m))
        return (signal * correct + with_box * box + noise).ravel()

    key = {
        "problem_id": np.repeat([f"q{i:03d}" for i in range(p)], m),
        "sample_idx": np.tile(np.arange(m), p),
    }
    table = pd.DataFrame(
        key
        | {
            "n_tokens": rng.integers(50, 2000, p * m),
            "finish_reason": np.where(finished, "stop", "length").ravel(),
            "correct": correct.ravel(),
            pf.BIG: score(2.0),
            pf.SMALL: score(2.0),
        }
    )
    scores = pd.DataFrame(
        key
        | {
            "score": score(0.0),
            "score_min": score(0.0, signal=0.8),
            "score_max": rng.normal(size=p * m),
            "score_last": score(2.0),
        }
    )
    indicator = pd.DataFrame(key | {"box": box.ravel()})
    return table, scores, indicator


def test_boxes_are_balanced_and_keep_nested_braces():
    text = r"a \boxed{\frac{1}{2}} b \boxed {x} c \boxed{open"
    got = bi.boxes(text)
    assert [b[2] for b in got] == [r"\frac{1}{2}", "x"]
    start, content, _, end = got[0]
    assert text[start:content] == r"\boxed{" and text[end - 1] == "}"


def test_final_box_reads_the_last_non_empty_line_only():
    assert bi.final_box("We add.\nThe answer is $\\boxed{42}$.")
    assert bi.final_box("So $\\boxed{\\frac{1}{2}}$\n\n   \n")
    # A box that is not on the last line, or is not closed, does not count.
    assert not bi.final_box("$\\boxed{42}$\nI hope this helps.")
    assert not bi.final_box("The answer is \\boxed{42")
    assert not bi.final_box("")
    assert not bi.final_box(None)


def test_read_box_reads_every_candidate_file_of_a_run(tmp_path):
    folder = tmp_path / "candidates"
    folder.mkdir()
    rows = [
        ("q0", 0, "\\boxed{1}"),
        ("q0", 1, "no answer"),
        ("q1", 0, "x\n\\boxed{2}"),
    ]
    frame = pd.DataFrame(rows, columns=["problem_id", "sample_idx", "response"])
    frame.iloc[:2].to_parquet(folder / "shard_0000.parquet")
    frame.iloc[2:].to_parquet(folder / "shard_0001.parquet")
    out = bi.read_box(tmp_path)
    assert list(out.columns) == ["problem_id", "sample_idx", "box"]
    assert out.box.tolist() == [True, False, True]
    with pytest.raises(ValueError):
        bi.read_box(tmp_path / "missing")


def test_load_needs_the_indicator_of_every_candidate():
    table, scores, indicator = toy_run(p=5, m=32)
    with pytest.raises(ValueError):
        bi.load(table, scores, indicator.iloc[1:])
    data = bi.load(table.sample(frac=1, random_state=0), scores, indicator)
    assert data["box"].shape == data["correct"].shape == (5, 32)
    expected = indicator.box.to_numpy().reshape(5, 32)
    assert (data["box"] == expected).all()


def test_accuracy_is_the_exact_best_of_n_of_each_selector():
    table, scores, indicator = toy_run()
    budgets = [4, 16]
    _, accuracy, _, _ = bi.box_indicator(
        table, scores, indicator, budgets, **FAST
    )
    data = bi.load(table, scores, indicator)
    rank_sum = rankdata(data["score"], axis=1) + rankdata(
        data["box"].astype(float), axis=1
    )
    expected = 100 * bon.bon_accuracy(rank_sum, data["correct"], budgets)
    got = accuracy[accuracy.selector == "mean + box"].set_index("n").accuracy
    assert got.loc[4] == pytest.approx(expected[:, 0].mean())
    assert got.loc[16] == pytest.approx(expected[:, 1].mean())
    assert set(accuracy.n) == {4, 16}
    assert accuracy.selector.nunique() == 15


def test_comparisons_are_paired_differences_with_an_interval():
    table, scores, indicator = toy_run()
    _, accuracy, comparisons, _ = bi.box_indicator(
        table, scores, indicator, [4, 16], **FAST
    )
    assert list(comparisons.columns) == pf.COLUMNS
    assert np.allclose(
        comparisons["diff"], comparisons["first"] - comparisons["second"]
    )
    assert (comparisons.lo <= comparisons.hi).all()
    named = comparisons.comparison.unique()
    assert len(named) == len(bi.PAIRS) + 2 * 5
    acc = accuracy.set_index(["selector", "n"]).accuracy
    row = comparisons[
        (comparisons.comparison == "mean + box minus mean")
        & (comparisons.n == 16)
    ].iloc[0]
    assert row["first"] == pytest.approx(acc.loc[("mean + box", 16)])
    assert row["second"] == pytest.approx(acc.loc[("mean", 16)])


def test_the_indicator_helps_the_reading_that_does_not_have_it():
    table, scores, indicator = toy_run(p=80)
    _, _, comparisons, _ = bi.box_indicator(
        table, scores, indicator, [16], n_boot=300, reps=1
    )
    diff = comparisons.set_index("comparison")["diff"]
    assert diff["mean + box minus mean"] > 1.0
    assert diff["mean + box minus mean"] > diff["last + box minus last"]


def test_shuffled_moves_scores_inside_their_stratum_only():
    rng = np.random.default_rng(0)
    score = rng.normal(size=(6, 40))
    labels = rng.integers(-1, 3, size=(6, 40))
    out = bi.shuffled(score, labels, np.random.default_rng(1))
    assert (out[labels < 0] == score[labels < 0]).all()
    assert not np.array_equal(out, score)
    for i in range(6):
        for k in range(3):
            m = labels[i] == k
            assert sorted(out[i, m]) == sorted(score[i, m])


def test_strata_leave_the_correct_answers_out_and_nest():
    table, scores, indicator = toy_run()
    data = bi.load(table, scores, indicator)
    kinds = bi.strata(data)
    assert list(kinds) == [
        "no strata",
        "completion",
        "completion and box",
        "completion, box and length band",
    ]
    names = list(kinds)
    for labels in kinds.values():
        assert ((labels < 0) == data["correct"]).all()
    # Two answers in the same stratum of a finer kind are in the same stratum of a coarser one.
    problem, _ = np.nonzero(~data["correct"])
    wrong = ~data["correct"]
    for coarse, fine in itertools.pairwise(names):
        f, c = kinds[fine][wrong], kinds[coarse][wrong]
        assert len(set(zip(problem, f, c))) == len(set(zip(problem, f)))
        assert len(set(zip(problem, f))) >= len(set(zip(problem, c)))


def test_length_bands_are_of_equal_size_among_the_wrong_answers():
    n_tokens = np.arange(20.0)[None, :].repeat(2, axis=0)
    wrong = np.ones((2, 20), dtype=bool)
    wrong[1, :8] = False
    band = bi.length_bands(n_tokens, wrong)
    assert np.bincount(band[0]).tolist() == [7, 7, 6]
    assert np.bincount(band[1, 8:]).tolist() == [4, 4, 4]
    assert (np.diff(band[0]) >= 0).all()


def test_shares_and_lifts_cover_the_groups():
    table, scores, indicator = toy_run()
    share, _, _, lift = bi.box_indicator(table, scores, indicator, [4], **FAST)
    counts = share.set_index("group").candidates
    assert counts["all candidates"] == len(table)
    assert counts["finished"] + counts["cut at the token cap"] == len(table)
    assert (
        counts["finished wrong"] + counts["finished correct"]
        == counts["finished"]
    )
    assert share.set_index("group").share["cut at the token cap"] == 0
    answers = lift.drop_duplicates("group").set_index("group").answers
    assert (
        answers["with a final-line box"] + answers["without a final-line box"]
        == answers["finished wrong answers"]
        == counts["finished wrong"]
    )
    assert len(lift) == 3 * len(bi.LIFT_PAIRS)
    # The reward models share the indicator, the mean of the step rewards does not.
    pooled = lift[lift.group == "finished wrong answers"].set_index("pair").lift
    assert pooled["0.6B and 8B"] > pooled["0.6B and mean"]


def test_shares_by_label_are_over_all_the_responses():
    table, scores, indicator = toy_run()
    share, _, _, _ = bi.box_indicator(table, scores, indicator, [4], **FAST)
    counts = share.set_index("group").candidates
    assert counts["correct"] + counts["wrong"] == len(table)
    # The cut answers of the toy run are wrong and have no box.
    assert (
        counts["wrong"]
        == counts["finished wrong"] + counts["cut at the token cap"]
    )
    by_group = share.set_index("group").share
    assert by_group["wrong"] < by_group["finished wrong"]


def transfer_pool(sign, p=40, m=60, seed=0):
    """A pool where the box goes with the correct answers (sign > 0), with the wrong answers
    (sign < 0) or with nothing (sign = 0)."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < 0.4
    correct[:, 0], correct[:, 1] = True, False
    lean = 0.5 + 0.4 * sign * np.where(correct, 1, -1)
    box = rng.random((p, m)) < lean
    mean = correct + rng.normal(size=(p, m))
    ids = np.array([f"q{i:03d}" for i in range(p)])
    return ids, correct, mean, box


def test_transfer_row_follows_the_link_between_the_box_and_the_label():
    helps = bi.transfer_row(*transfer_pool(+1), budget=10, n_boot=200)
    hurts = bi.transfer_row(*transfer_pool(-1), budget=10, n_boot=200)
    assert helps["diff"] > 0 and helps["lo"] > 0
    assert hurts["diff"] < 0 and hurts["hi"] < 0
    assert helps["share_correct"] > helps["share_wrong"]
    assert hurts["share_correct"] < hurts["share_wrong"]
    for row in (helps, hurts):
        assert row["diff"] == pytest.approx(row["mean_box"] - row["mean"])
        assert row["lo"] <= row["diff"] <= row["hi"]
        assert (
            row["problems"] == 40
            and row["candidates"] == 2400
            and row["n"] == 10
        )
    _, correct, mean, _ = transfer_pool(+1)
    expected = 100 * bon.bon_accuracy(mean, correct, [10])[:, 0].mean()
    assert helps["mean"] == pytest.approx(expected)


def test_transfer_row_resamples_the_unique_prompts():
    ids, correct, mean, box = transfer_pool(+1, p=20)
    # The same prompt twice, as in the Weaver files: one cluster, not two problems.
    twice = (
        np.concatenate([ids, [f"{i}-dup1" for i in ids]]),
        np.concatenate([correct, correct]),
        np.concatenate([mean, mean]),
        np.concatenate([box, box]),
    )
    once = bi.transfer_row(ids, correct, mean, box, budget=10, n_boot=300)
    both = bi.transfer_row(*twice, budget=10, n_boot=300)
    assert both["diff"] == pytest.approx(once["diff"])
    assert both["hi"] - both["lo"] == pytest.approx(once["hi"] - once["lo"])


def test_transfer_row_puts_a_missing_score_below_the_others():
    ids, correct, mean, box = transfer_pool(0, p=10)
    mean[:, 0] = np.nan
    row = bi.transfer_row(ids, correct, mean, box, budget=5, n_boot=50)
    filled = np.where(np.isnan(mean), np.nanmin(mean) - 1.0, mean)
    expected = 100 * bon.bon_accuracy(filled, correct, [5])[:, 0].mean()
    assert row["mean"] == pytest.approx(expected)
