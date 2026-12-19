"""Checks of the correction check: the reference against enumeration, the draws, the sums."""

from itertools import combinations, permutations

import numpy as np
import pandas as pd
import pytest
from tailcofool.experiments import common
from tailcofool.experiments import correction as co
from tailcofool.experiments import step2_pairs as sp


def credit(score, correct):
    """Chance that a uniform choice among the top scores is a correct answer."""
    top = score == score.max()
    return (top & correct).sum() / top.sum()


@pytest.mark.parametrize(
    "m,n,levels", [(8, 3, 3), (9, 4, 2), (7, 5, 50), (6, 6, 2)]
)
def test_reference_matches_the_enumeration_with_ties(m, n, levels):
    rng = np.random.default_rng(3)
    for _ in range(8):
        score = rng.integers(levels, size=m)
        correct = rng.random(m) < 0.5
        got = co.reference(score, correct, n)
        c, w = score[correct], score[~correct]
        for k in range(n + 1):
            if k > len(c) or n - k > len(w):
                assert np.isnan(got[k])
                continue
            label = np.arange(n) < k
            values = [
                credit(np.array(x + y), label)
                for x in combinations(c, k)
                for y in combinations(w, n - k)
            ]
            np.testing.assert_allclose(got[k], np.mean(values), atol=1e-12)


def test_reference_is_the_mean_over_every_permutation_inside_the_classes():
    score = np.array([0, 2, 2, 1, 2, 3])
    correct = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    ref = co.reference(score, correct, 3)
    c, w = np.flatnonzero(correct), np.flatnonzero(~correct)
    for draw in combinations(range(6), 3):
        draw = list(draw)
        values = []
        for pc in permutations(c):
            for pw in permutations(w):
                moved = score.copy()
                moved[c], moved[w] = score[list(pc)], score[list(pw)]
                values.append(credit(moved[draw], correct[draw]))
        np.testing.assert_allclose(
            np.mean(values), ref[correct[draw].sum()], atol=1e-12
        )


def test_reference_depends_only_on_the_scores_of_each_class():
    rng = np.random.default_rng(5)
    correct = rng.random(40) < 0.4
    score = rng.integers(9, size=40)
    ref = co.reference(score, correct, 25)
    moved = np.take_along_axis(
        score[None], sp.permutations(correct[None], rng), axis=1
    )[0]
    assert not np.array_equal(moved, score)
    again = co.reference(moved, correct, 25)
    np.testing.assert_allclose(again, ref, equal_nan=True)
    k = np.arange(26)
    possible = (k <= correct.sum()) & (25 - k <= (~correct).sum())
    assert np.isfinite(ref[possible]).all()
    assert np.isnan(ref[~possible]).all()
    # Every correct answer above every wrong one: a correct answer of the draw wins.
    apart = co.reference(correct.astype(float), correct, 25)
    np.testing.assert_allclose(apart[possible], 1.0 * (k[possible] > 0))
    # Every wrong answer above every correct one: a wrong answer of the draw wins.
    np.testing.assert_allclose(
        co.reference(-correct.astype(float), correct, 25)[possible],
        1.0 * (k[possible] == 25),
    )
    # One score for all: the credit is the share of correct answers in the draw.
    np.testing.assert_allclose(
        co.reference(np.zeros(40), correct, 25)[possible], k[possible] / 25
    )


def test_subsets_replay_the_stream_of_the_pair_analysis():
    p, m, draws = 19, 30, 5
    rng = np.random.default_rng(sp.SEED)
    want = {}
    # The loop of `step2_pairs.picks`: every budget in turn, 8 problems at a time.
    for n in sp.NS:
        blocks = []
        for start in range(0, p, 8):
            row = np.arange(start, min(p, start + 8))[:, None, None]
            u = rng.random((len(row), draws, m))
            blocks.append(np.argpartition(u, n - 1, axis=2)[:, :, :n])
        want[n] = np.concatenate(blocks)
    for n in (4, 25):
        rows, idx = zip(*co.subsets(p, m, n, draws))
        np.testing.assert_array_equal(np.concatenate(rows), np.arange(p))
        np.testing.assert_array_equal(np.concatenate(idx), want[n])
    ordered = np.sort(want[25], axis=2)
    assert (ordered[:, :, 1:] > ordered[:, :, :-1]).all()
    with pytest.raises(ValueError):
        next(co.subsets(p, m, 10, draws))


def test_counts_match_a_plain_loop_over_the_draws():
    rng = np.random.default_rng(11)
    p, m, k, draws = 5, 30, 4, 6
    scores = rng.integers(6, size=(p, m, k)).astype(float)
    correct = rng.random((p, m)) < 0.4
    correct[0], correct[1] = False, True
    events, endorsed, corrected, expected = co.counts(
        scores, correct, draws=draws
    )
    want_events = np.zeros((p, k))
    want = np.zeros((3, p, k, k))
    for rows, idx in co.subsets(p, m, 25, draws):
        for i, of_problem in zip(rows, idx):
            ref = [
                co.reference(scores[i, :, v], correct[i], 25) for v in range(k)
            ]
            for draw in of_problem:
                y = correct[i, draw]
                if not y.any():
                    continue
                for a in range(k):
                    first = scores[i, draw, a]
                    top = first == first.max()
                    # The selector picks each of its top answers alike.
                    for pick in np.flatnonzero(top & ~y):
                        weight = 1 / top.sum()
                        want_events[i, a] += weight
                        for b in range(k):
                            second = scores[i, draw, b]
                            want[0, i, a, b] += weight * (
                                second[pick] > second[y].max()
                            )
                            want[1, i, a, b] += weight * credit(second, y)
                            want[2, i, a, b] += weight * ref[b][y.sum()]
    np.testing.assert_allclose(events, want_events, atol=1e-12)
    for got, expect in zip((endorsed, corrected, expected), want):
        np.testing.assert_allclose(got, expect, atol=1e-12)
    assert events[0].sum() == 0 and events[1].sum() == 0 and events.sum() > 0
    # An evaluator that endorses the wrong pick strictly picks no correct answer.
    assert (endorsed + corrected <= events[:, :, None] + 1e-12).all()


def test_a_copy_of_the_selector_never_corrects_it():
    rng = np.random.default_rng(2)
    one = rng.random((12, 40))
    scores = np.stack([one, one, rng.random((12, 40))], axis=2)
    correct = rng.random((12, 40)) < 0.3
    events, endorsed, corrected, expected = co.counts(scores, correct, draws=8)
    assert events[:, 0].sum() > 0
    np.testing.assert_allclose(corrected[:, 0, 1], 0)
    np.testing.assert_allclose(endorsed[:, 0, 1], events[:, 0])
    # The reference of the copy is above zero: the permutation breaks the copy.
    assert expected[:, 0, 1].sum() > 0
    np.testing.assert_allclose(expected[:, 0, 1], expected[:, 0, 0])


def test_summarize_averages_the_ordered_pairs_of_each_kind():
    rng = np.random.default_rng(8)
    p, k = 30, 5
    roles = np.array(["orm", "orm", "orm", "prm", "prm"])
    groups = np.r_[np.arange(25), np.arange(5)]
    events = rng.random((p, k)) + 0.5
    endorsed, corrected, expected = (
        rng.random((3, p, k, k)) * events[None, :, :, None] / 3
    )
    sums = (events, endorsed, corrected, expected)
    table = co.summarize("f", roles, groups, sums, draws=4, n_boot=200)
    table = table.set_index("kind")
    assert list(table.index) == ["orm-orm", "orm-prm", "prm-orm", "prm-prm"]
    assert list(table.pairs) == [6, 6, 6, 2]
    # Every problem has an event, and the last 5 problems repeat 5 prompts.
    assert list(table.prompts) == [25, 25, 25, 25]
    rate = corrected.sum(axis=0) / events.sum(axis=0)[:, None]
    np.testing.assert_allclose(
        table.corrected["orm-prm"], rate[:3, 3:].mean(), atol=1e-12
    )
    np.testing.assert_allclose(
        table.corrected["prm-prm"], (rate[3, 4] + rate[4, 3]) / 2, atol=1e-12
    )
    np.testing.assert_allclose(
        table.event_rate["prm-orm"], events[:, 3:].sum(axis=0).mean() / (p * 4)
    )
    np.testing.assert_allclose(
        table.gap_pp, 100 * (table.corrected - table.reference), atol=1e-12
    )
    assert (table.lo <= table.hi).all()
    assert ((table.lo < table.gap_pp) & (table.gap_pp < table.hi)).all()
    with pytest.raises(ValueError):
        co.summarize("f", roles, groups, (0 * events,) + sums[1:])


def test_check_replay_compares_with_the_strict_rule_at_25(tmp_path):
    table = pd.DataFrame(
        {
            "file": ["f", "f"],
            "kind": ["orm-orm", "prm-prm"],
            "pairs": [6, 2],
            "event_rate": [0.25, 0.125],
            "endorsed": [0.5, 0.25],
        }
    )
    old = table.rename(columns={"endorsed": "selected"})
    old = old.assign(n=25, tie="strict")
    other = old.assign(n=16, selected=0.9)
    loose = old.assign(tie="inclusive", selected=0.8)
    path = tmp_path / "pairs_endorsement.csv"
    pd.concat([other, old, loose]).to_csv(path, index=False)
    co.check_replay(table, path)
    for change in [{"selected": 0.51}, {"event_rate": 0.3}, {"pairs": 7}]:
        changed = pd.concat([other, old.assign(**change), loose])
        changed.to_csv(path, index=False)
        with pytest.raises(ValueError):
            co.check_replay(table, path)
    pd.concat([other, old.iloc[:1], loose]).to_csv(path, index=False)
    with pytest.raises(ValueError):
        co.check_replay(table, path)


def sums_of_six(rng, p=30):
    """Sums of the draws for 3 outcome and 3 process verifiers, as `counts` returns them."""
    events = rng.random((p, 6)) + 0.5
    endorsed, corrected, expected = (
        rng.random((3, p, 6, 6)) * events[None, :, :, None] / 3
    )
    return events, endorsed, corrected, expected


ROLES = np.array(["orm", "orm", "prm", "orm", "prm", "prm"])
NAMES = np.array(["a", "b", "z", "c", "x", "y"])


def test_contrast_takes_the_difference_inside_each_resample():
    rng = np.random.default_rng(4)
    groups = np.r_[np.arange(25), np.arange(5)]
    sums = sums_of_six(rng)
    events, _, corrected, expected = sums
    table = co.contrast("f", ROLES, NAMES, groups, sums, n_boot=200, seed=7)
    assert list(table.columns) == co.CONTRAST_COLUMNS
    assert list(table.selector) == ["orm"] * 7 + ["prm"]
    assert list(table.evaluators) == [
        "all",
        "x",
        "not x",
        "y",
        "not y",
        "z",
        "not z",
        "all",
    ]
    process = {"all": [2, 4, 5], "x": [4], "not x": [2, 5], "y": [5]}
    process |= {"not y": [2, 4], "z": [2], "not z": [4, 5]}
    weights = np.vstack([np.ones(30), common.prompt_weights(groups, 200, 7)])

    def gap(w, selector, evaluators):
        """Mean over the evaluators of observed minus reference, in points."""
        mass = w @ (corrected - expected)[:, selector, evaluators]
        return 100 * np.mean(mass / (w @ events[:, selector]))

    for row in table.itertuples():
        diffs, sides = [], []
        for w in weights:
            if row.selector == "orm":
                # An outcome selector: the two other outcome models, and the process
                # evaluators of the row.
                chosen = process[row.evaluators]
                pairs = [
                    (s, [e for e in (0, 1, 3) if e != s], chosen)
                    for s in (0, 1, 3)
                ]
            else:
                # A process selector: the three outcome models, and the two other
                # process models.
                pairs = [
                    (s, [0, 1, 3], [e for e in (2, 4, 5) if e != s])
                    for s in (2, 4, 5)
                ]
            outcome = np.mean([gap(w, s, o) for s, o, _ in pairs])
            chosen = np.mean([gap(w, s, q) for s, _, q in pairs])
            sides.append((outcome, chosen))
            diffs.append(chosen - outcome)
        np.testing.assert_allclose(
            [row.gap_orm, row.gap_prm, row.diff_pp],
            [*sides[0], diffs[0]],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            [row.lo, row.hi], np.percentile(diffs[1:], [2.5, 97.5]), atol=1e-10
        )
        assert row.lo < row.diff_pp < row.hi
    by = table[table.selector == "orm"].set_index("evaluators").diff_pp
    np.testing.assert_allclose(by[["x", "y", "z"]].mean(), by["all"], atol=1e-10)
    np.testing.assert_allclose(by["not x"], by[["y", "z"]].mean(), atol=1e-10)
    # The rows for all the evaluators repeat the gaps of the first table.
    first = co.summarize("f", ROLES, groups, sums, draws=4, n_boot=200, seed=7)
    co.check_contrast(first, table)
    first.loc[first.kind == "orm-prm", "gap_pp"] += 0.001
    with pytest.raises(ValueError):
        co.check_contrast(first, table)
    with pytest.raises(ValueError):
        co.contrast("f", ROLES, NAMES, groups, (0 * events,) + sums[1:])


def test_contrast_uses_the_same_resamples_for_the_two_kinds_of_evaluator():
    rng = np.random.default_rng(6)
    groups = np.arange(30)
    events, endorsed, corrected, expected = sums_of_six(rng)
    outcome = np.flatnonzero(ROLES == "orm")
    process = np.flatnonzero(ROLES == "prm")
    # On the events of each outcome selector, every process evaluator has the mean sums
    # of the other outcome evaluators, problem by problem.
    for s in outcome:
        others = outcome[outcome != s]
        for x in (corrected, expected):
            x[:, s, process] = x[:, s, others].mean(axis=1, keepdims=True)
    sums = (events, endorsed, corrected, expected)
    table = co.contrast("f", ROLES, NAMES, groups, sums, n_boot=200, seed=7)
    same = table[table.selector == "orm"]
    # The two gaps move together in every resample: the difference has no spread.
    np.testing.assert_allclose(same[["diff_pp", "lo", "hi"]], 0, atol=1e-10)
    np.testing.assert_allclose(same.gap_orm, same.gap_prm, atol=1e-10)
    first = co.summarize("f", ROLES, groups, sums, draws=4, n_boot=200, seed=7)
    first = first.set_index("kind")
    assert first.hi["orm-orm"] - first.lo["orm-orm"] > 0.1
    other = table[table.selector == "prm"].iloc[0]
    assert other.hi - other.lo > 0.1


def test_contrast_needs_evaluators_of_both_kinds():
    rng = np.random.default_rng(9)
    groups = np.arange(30)
    sums = sums_of_six(rng)
    roles = np.array(["orm", "orm", "orm", "orm", "orm", "prm"])
    table = co.contrast("f", roles, NAMES, groups, sums, n_boot=50)
    # One process model: it has no process evaluator, and no row is left without it.
    assert list(table.selector) == ["orm", "orm"]
    assert list(table.evaluators) == ["all", "y"]
    np.testing.assert_allclose(table.diff_pp[0], table.diff_pp[1])
    roles = np.full(6, "orm")
    alone = co.contrast("f", roles, NAMES, groups, sums, n_boot=50)
    assert alone.empty and list(alone.columns) == co.CONTRAST_COLUMNS
