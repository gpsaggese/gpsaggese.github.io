"""Checks of the exploratory checks of the two readings of the process model, on toy data."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from tailcofool.experiments import process_followup as pf
from tailcofool.experiments import readout_checks as rc
from tailcofool.metrics import bon


def toy_run(p=40, m=32, seed=0):
    """A run whose last step reward shares a mistake factor with the two reward models and whose
    other step rewards do not. Returns the table of the run and the file of the step rewards."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < rng.uniform(0.2, 0.6, (p, 1))
    correct[:, 0], correct[:, 1] = True, False
    shared = rng.normal(size=(p, m))

    def score(factor, signal=1.2):
        return signal * correct + 1.5 * factor + 0.6 * rng.normal(size=(p, m))

    def reward(x):
        return 1 / (1 + np.exp(-x))

    n_steps = rng.integers(1, 6, size=p * m)
    last = reward(score(shared)).ravel()
    steps = []
    for k, final in zip(n_steps, last):
        body = reward(rng.normal(size=k - 1) + 1.0)
        steps.append([*body, final])
    key = {
        "problem_id": np.repeat([f"q{i:03d}" for i in range(p)], m),
        "sample_idx": np.tile(np.arange(m), p),
    }
    table = pd.DataFrame(
        key
        | {
            "n_tokens": rng.integers(50, 2000, p * m),
            "finish_reason": np.where(
                rng.random(p * m) < 0.15, "length", "stop"
            ),
            "correct": correct.ravel(),
            pf.BIG: score(shared).ravel(),
            pf.SMALL: score(shared).ravel(),
        }
    )
    scores = pd.DataFrame(
        key
        | {
            "score": [np.mean(s) for s in steps],
            "score_min": [np.min(s) for s in steps],
            "score_max": [np.max(s) for s in steps],
            "score_last": last,
            "n_steps": n_steps,
            "n_scored": n_steps,
            "steps": steps,
        }
    )
    return table, scores


def test_top_credit_is_shared_among_the_candidates_tied_at_the_top():
    score = np.array([[3.0, 3.0, 1.0, 3.0], [1.0, 2.0, 5.0, 0.0]])
    correct = np.array([[True, False, True, True], [True, True, False, True]])
    np.testing.assert_allclose(rc.top_credit(score, correct), [2 / 3, 0.0])


def test_wrong_permutation_moves_only_the_wrong_answers():
    rng = np.random.default_rng(1)
    correct = rng.random((400, 12)) < 0.4
    correct[0], correct[1] = True, False
    perm = rc.wrong_permutation(correct, rng)
    cols = np.arange(12)
    # Every row is a permutation, fixed on the correct answers and closed on the wrong ones.
    assert (np.sort(perm, axis=1) == cols).all()
    assert (perm[correct] == np.broadcast_to(cols, correct.shape)[correct]).all()
    assert not np.take_along_axis(correct, perm, axis=1)[~correct].any()
    # The wrong answers do move, and three wrong answers take each of their 6 orders.
    assert (perm[2:] != cols).any(axis=1).mean() > 0.9
    many = [
        tuple(rc.wrong_permutation(correct[1:2, :3], rng)[0]) for _ in range(200)
    ]
    assert len(set(many)) == 6


def test_the_shuffle_keeps_the_accuracy_of_a_score_alone_in_every_draw():
    rng = np.random.default_rng(2)
    correct = rng.random((500, 25)) < 0.4
    rank = rankdata(rng.integers(0, 8, size=(500, 25)), axis=1)
    perm = rc.wrong_permutation(correct, rng)
    moved = np.take_along_axis(rank, perm, axis=1)
    assert (moved != rank).any()
    np.testing.assert_array_equal(
        rc.top_credit(moved, correct), rc.top_credit(rank, correct)
    )


def test_within_draw_at_the_full_pool_is_the_exact_selection():
    table, scores = toy_run()
    data = pf.load(table, scores)
    m = data["correct"].shape[1]
    out = rc.within_draw(data, budget=m, draws=3, n_boot=50).set_index(
        "comparison"
    )

    def exact(x):
        return 100 * bon.bon_accuracy(x, data["correct"], [m]).mean()

    rank = {
        k: rankdata(data[c], axis=1)
        for k, c in (("mean", "score"), ("last", "score_last"), ("8B", pf.BIG))
    }
    row = out.loc["last minus mean, alone"]
    np.testing.assert_allclose(row["first"], exact(data["score_last"]))
    np.testing.assert_allclose(row["second"], exact(data["score"]))
    row = out.loc["pair with 8B: mean minus last"]
    np.testing.assert_allclose(row["first"], exact(rank["mean"] + rank["8B"]))
    np.testing.assert_allclose(row["second"], exact(rank["last"] + rank["8B"]))


def test_within_draw_agrees_with_the_enumeration_of_every_subset():
    table, scores = toy_run(p=6, m=7, seed=3)
    data = pf.load(table, scores)
    correct = data["correct"]
    n = 3

    def enumerate_pair(a, b):
        total = []
        for i in range(len(correct)):
            credit = []
            for subset in combinations(range(correct.shape[1]), n):
                s = list(subset)
                r = rankdata(a[i, s]) + rankdata(b[i, s])
                top = r == r.max()
                credit.append((top & correct[i, s]).sum() / top.sum())
            total.append(np.mean(credit))
        return 100 * np.mean(total)

    out = rc.within_draw(data, budget=n, draws=20000, n_boot=50)
    row = out.set_index("comparison").loc["pair with 0.6B: mean minus last"]
    small = data[pf.SMALL]
    np.testing.assert_allclose(
        row["first"], enumerate_pair(data["score"], small), atol=0.5
    )
    np.testing.assert_allclose(
        row["second"], enumerate_pair(data["score_last"], small), atol=0.5
    )


def test_within_draw_rows_are_consistent():
    table, scores = toy_run(seed=4)
    out = rc.within_draw(pf.load(table, scores), budget=8, draws=64, n_boot=200)
    assert list(out.columns) == pf.COLUMNS
    assert (out.n == 8).all()
    np.testing.assert_allclose(out["first"] - out["second"], out["diff"])
    assert (out.lo <= out["diff"]).all() and (out["diff"] <= out.hi).all()
    d = out.set_index("comparison")["diff"]
    alone = d["last minus mean, alone"]
    for rm in rc.PARTNERS:
        gap = d[f"pair with {rm}: mean minus last"]
        np.testing.assert_allclose(
            d[f"gain from adding {rm}: mean minus last"], gap + alone
        )
        moved = d[f"pair with {rm}, wrong shuffled in the draw: mean minus last"]
        np.testing.assert_allclose(
            d[f"pair with {rm}: mean minus last, observed minus shuffled"],
            gap - moved,
        )
        # The last step shares its mistakes with the reward models: the shuffle helps its pair.
        assert moved < gap


def test_within_draw_rejects_a_budget_above_the_pool():
    table, scores = toy_run(p=5, m=8)
    with pytest.raises(ValueError):
        rc.within_draw(pf.load(table, scores), budget=9, draws=2, n_boot=10)


def test_step_summaries_follow_their_definitions():
    key = {"problem_id": ["q0", "q0", "q0"], "sample_idx": [0, 1, 2]}
    steps = [[0.5, 0.25, 0.8], [0.9], [0.2, 0.4]]
    scores = pd.DataFrame(
        key
        | {
            "score": [np.mean(s) for s in steps],
            "score_min": [min(s) for s in steps],
            "score_max": [max(s) for s in steps],
            "score_last": [s[-1] for s in steps],
            "n_steps": [3, 1, 2],
            "n_scored": [3, 1, 2],
            "steps": steps,
        }
    )
    out = rc.step_summaries(scores)
    np.testing.assert_allclose(
        out["product"], [np.log(0.1), np.log(0.9), np.log(0.08)]
    )
    np.testing.assert_allclose(
        out["geometric mean"], [np.log(0.1) / 3, np.log(0.9), np.log(0.08) / 2]
    )
    # A response with one step keeps that step.
    np.testing.assert_allclose(
        out["mean without the last step"], [0.375, 0.9, 0.2]
    )
    np.testing.assert_allclose(out["minimum"], [0.25, 0.9, 0.2])
    np.testing.assert_allclose(out["maximum"], [0.8, 0.9, 0.4])
    np.testing.assert_allclose(out["last"], [0.8, 0.9, 0.4])
    np.testing.assert_allclose(out["mean"], scores.score)
    with pytest.raises(ValueError):
        rc.step_summaries(scores.assign(n_scored=[3, 1, 1]))
    with pytest.raises(ValueError):
        rc.step_summaries(scores.assign(score_last=[0.8, 0.9, 0.2]))
    with pytest.raises(ValueError):
        rc.step_summaries(
            scores.assign(steps=[[0.5, 0.25, 0.8], [0.0], [0.2, 0.4]])
        )


def test_band_counts_agree_with_a_direct_count():
    rng = np.random.default_rng(5)
    p, m = 6, 90
    first, second = rng.normal(size=(2, p, m))
    second = second + first
    band = rng.integers(-1, 3, size=(p, m))
    joint, expected = rc.band_counts(first, second, band)
    for i in range(p):
        j = e = 0.0
        for b in range(3):
            idx = np.flatnonzero(band[i] == b)
            size = len(idx)
            top = [
                rankdata(x[i, idx]) / (size + 1) > 0.9 for x in (first, second)
            ]
            j += (top[0] & top[1]).sum()
            e += top[0].sum() * top[1].sum() / size
        np.testing.assert_allclose([joint[i], expected[i]], [j, e])


def test_summaries_table_matches_the_exact_selection():
    # A band needs 10 wrong answers for one of them to be in its top 10%.
    table, scores = toy_run(p=30, m=160, seed=6)
    out = rc.summaries(table, scores, budget=8, n_boot=200).set_index("summary")
    assert list(out.index) == list(rc.SUMMARY_NAMES)
    data = pf.load(table, scores)
    correct = data["correct"]

    def exact(x):
        return 100 * bon.bon_accuracy(x, correct, [8]).mean()

    np.testing.assert_allclose(out.alone["mean"], exact(data["score"]))
    np.testing.assert_allclose(out.alone["maximum"], exact(data["score_max"]))
    pair = rankdata(data["score"], axis=1) + rankdata(data[pf.SMALL], axis=1)
    np.testing.assert_allclose(out["pair_0.6B"]["mean"], exact(pair))
    for rm in rc.PARTNERS:
        np.testing.assert_allclose(
            out[f"gain_{rm}"], out[f"pair_{rm}"] - out.alone
        )
        np.testing.assert_allclose(
            out[f"minus_last_pair_{rm}"],
            out[f"pair_{rm}"] - out[f"pair_{rm}"]["last"],
        )
        assert out[f"minus_last_pair_{rm}"]["last"] == 0
    assert (out.lift_lo <= out.lift).all() and (out.lift <= out.lift_hi).all()
    # The last step shares the mistake factor of the reward models, the other steps do not.
    assert out.lift["last"] > out.lift["mean without the last step"]


def test_overlap_reads_the_four_rows_of_the_mixed_pairs(tmp_path):
    rows = []
    for kind, lam in (("orm-prm", 0.2), ("prm-orm", 0.3), ("orm-orm", 0.9)):
        for pair in range(2):
            rows.append(
                {
                    "kind": kind,
                    "q": 0.9,
                    "control": "length bands",
                    "reliable": True,
                    "rho": 0.1 + 0.1 * pair,
                    "rho_cal": 0.2,
                    "lam": lam,
                    "lam_ind": 0.1,
                    "lam_gauss_cal": lam - 0.05,
                    "excess_cal": 0.05,
                    "lift": lam / 0.1,
                }
            )
    frame = pd.DataFrame(rows)
    other = frame.assign(q=0.95)
    for tag in rc.READINGS.values():
        pd.concat([frame, other]).to_parquet(
            tmp_path / f"gpu_process_model{tag}_finished_tails.parquet"
        )
    out = rc.overlap(tmp_path)
    assert list(out.reading) == ["mean", "last"]
    np.testing.assert_allclose(out.overlap, 25.0)
    np.testing.assert_allclose(out.gaussian, 20.0)
    np.testing.assert_allclose(out.excess, 5.0)
    np.testing.assert_allclose(out.rho, 0.15)
    np.testing.assert_allclose(out.overlap - out.gaussian, out.excess)
    frame[frame.kind != "prm-orm"].to_parquet(
        tmp_path / "gpu_process_model_finished_tails.parquet"
    )
    with pytest.raises(ValueError):
        rc.overlap(tmp_path)


def test_partner_row_pairs_the_scores_and_clusters_the_repeated_prompts():
    rng = np.random.default_rng(7)
    p, m = 30, 40
    correct = rng.random((p, m)) < 0.4
    correct[:, 0], correct[:, 1] = True, False
    mean = correct + rng.normal(size=(p, m))
    ids = np.array([f"q{i:02d}" for i in range(p)])
    # A partner that knows the labels helps, and a partner equal to the score changes nothing.
    helped = rc.partner_row(
        ids, correct, mean, correct.astype(float), 8, n_boot=200
    )
    assert helped["diff"] > 0 and helped["lo"] > 0
    np.testing.assert_allclose(helped["pair"] - helped["mean"], helped["diff"])
    same = rc.partner_row(ids, correct, mean, mean, 8, n_boot=200)
    np.testing.assert_allclose(
        [same["diff"], same["lo"], same["hi"]], 0, atol=1e-9
    )
    # A missing score never wins.
    holed = mean.copy()
    holed[:, 0] = np.nan
    assert np.isfinite(rc.partner_row(ids, correct, holed, mean, 8, 50)["mean"])
    # Batches of one prompt move together: one cluster gives no interval.
    dup = np.array(["q00"] + [f"q00-dup{i}" for i in range(1, p)])
    one = rc.partner_row(dup, correct, mean, correct.astype(float), 8, n_boot=50)
    np.testing.assert_allclose([one["lo"], one["hi"]], one["diff"])
