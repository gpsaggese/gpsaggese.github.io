import numpy as np
import pandas as pd
import pytest
from tailcofool.experiments import blocked_draws as bd


def toy_scores(p=60, m=40, seed=0, shared=1.0):
    """Scores of four verifiers: 0 and 1 share their noise, 2 and 3 are independent."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < 0.35
    correct[:, 0], correct[:, 1] = True, False
    common = rng.normal(size=(p, m))
    noise = rng.normal(size=(p, m, 4))
    scores = correct[:, :, None] + 0.4 * noise
    scores[:, :, :2] += shared * common[:, :, None]
    scores[:, :, 2:] += shared * rng.normal(size=(p, m, 2))
    keys = np.where(correct, 0, rng.integers(1, 4, (p, m)))
    return scores, correct, keys


def enumerate_draw(x, c, cols):
    """Blocked, blocked with the strict rule, and the shared pick of the rank sum, by loops."""
    n = len(c)
    right = [b for b in range(n) if c[b]]
    wrong = [a for a in range(n) if not c[a]]

    def dominated(b, strict):
        for a in wrong:
            more = [x[a, k] > x[b, k] for k in cols]
            least = [x[a, k] >= x[b, k] for k in cols]
            if all(more) if strict else all(least) and any(more):
                return True
        return False

    blocked = bool(right) and all(dominated(b, False) for b in right)
    strict = bool(right) and all(dominated(b, True) for b in right)
    rank = [
        sum(
            sum(x[a, k] > x[b, k] for b in range(n))
            + 0.5 * sum(x[a, k] == x[b, k] for b in range(n))
            for k in cols
        )
        for a in range(n)
    ]
    top = [a for a in range(n) if rank[a] == max(rank)]
    return blocked, strict, sum(c[a] for a in top) / len(top)


def test_panel_draws_match_enumeration_including_ties():
    rng = np.random.default_rng(5)
    draws, n, k = 300, 6, 3
    x = rng.integers(3, size=(draws, n, k)).astype(float)
    c = rng.random((draws, n)) < 0.4
    obs = bd.prepare(x)
    for cols in ([0, 2], [1, 0], [0, 1, 2]):
        blocked, strict, acc = bd.panel_draws(obs, obs, cols, c)
        expected = [enumerate_draw(x[d], c[d], cols) for d in range(draws)]
        assert list(blocked) == [e[0] for e in expected]
        assert list(strict) == [e[1] for e in expected]
        np.testing.assert_allclose(acc, [e[2] for e in expected])
        # The strict rule blocks less, and both kinds of draws occur in the sample.
        assert (strict <= blocked).all() and strict.any() and (~blocked).any()


def test_no_increasing_rule_picks_a_correct_answer_in_a_blocked_draw():
    rng = np.random.default_rng(11)
    draws, n, k = 400, 8, 3
    x = rng.integers(5, size=(draws, n, k)).astype(float)
    c = rng.random((draws, n)) < 0.3
    obs = bd.prepare(x)
    cols = [0, 1, 2]
    blocked, strict, _ = bd.panel_draws(obs, obs, cols, c)
    assert blocked.sum() > 20 and strict.sum() > 20
    for _ in range(20):
        weight = rng.uniform(0.05, 1, k)
        for values in (x, np.moveaxis(obs["rank"], 0, 2)):
            assert (bd.top_share(values @ weight, c)[blocked] == 0).all()
    # With the strict rule the single verifiers and every tie-break are covered too.
    for j in cols:
        assert (bd.top_share(x[:, :, j], c)[strict] == 0).all()


def test_vote_counts_only_the_draw_and_shares_ties():
    key = np.array(
        [
            [0, 0, 1, -1],  # answer 0 wins with 2 votes
            [0, 1, 2, -1],  # three answers tie: uniform among their candidates
            [-1, -1, -1, -1],  # no answer: uniform among all the candidates
            [5, 5, 3, 3],  # ids that other draws do not use
        ]
    )
    c = np.array(
        [
            [True, False, True, True],
            [True, False, False, True],
            [True, False, False, False],
            [False, False, True, True],
        ]
    )
    np.testing.assert_allclose(bd.vote_accuracy(key, c), [0.5, 1 / 3, 0.25, 0.5])
    weight = np.array(
        [[1, 1, 3, 9], [1, 2, 2, 9], [1, 2, 3, 4], [1, 2, 2, 2]], dtype=float
    )
    # Draw 0: answer 1 has 3 votes against 2. Draw 1: answers 1 and 2 tie with 2 votes.
    np.testing.assert_allclose(
        bd.vote_accuracy(key, c, weight), [1.0, 0.0, 0.25, 1.0]
    )


def test_shuffled_permutes_inside_the_class_and_the_kept_candidates():
    scores, correct, _ = toy_scores(p=6, m=30)
    keep = np.ones(correct.shape, bool)
    keep[:, -5:] = False
    rng = np.random.default_rng(3)
    out = bd.shuffled(scores, correct, keep, "wrong", rng)
    moved = out != scores
    assert moved.any() and not moved[correct].any() and not moved[~keep].any()
    for i, k in np.ndindex(6, 4):
        cls = keep[i] & ~correct[i]
        assert sorted(out[i, cls, k]) == sorted(scores[i, cls, k])
    # The verifiers are permuted independently of each other.
    assert (moved.any(axis=2) & ~moved.all(axis=2)).any()
    both = bd.shuffled(scores, correct, keep, "indep", rng)
    assert (both != scores)[correct].any() and not (both != scores)[~keep].any()
    for i in range(6):
        cls = keep[i] & correct[i]
        assert sorted(both[i, cls, 0]) == sorted(scores[i, cls, 0])


def test_dependent_verifiers_block_more_draws_than_independent_ones():
    scores, correct, keys = toy_scores()
    keep = np.ones(correct.shape, bool)
    panels = [[0, 1], [2, 3], [0, 1, 2, 3]]
    use, out = bd.analyze(
        scores, correct, keys, keep, panels, [0], (4, 10), draws=48, rng=1
    )
    assert len(use) == len(scores)
    mean = {name: value.mean(axis=0) for name, value in out.items()}
    # Verifiers 0 and 1 share their noise, verifiers 2 and 3 do not.
    assert (mean["blocked"][:, 0] > mean["blocked_indep"][:, 0] + 0.03).all()
    assert (
        abs(mean["blocked"][:, 1] - mean["blocked_indep"][:, 1]) < 0.02
    ).all()
    # Breaking the agreement on the wrong answers is what unblocks the draws.
    assert (mean["blocked_wrong"][:, 0] < mean["blocked"][:, 0] - 0.03).all()
    # A larger panel blocks fewer draws.
    assert (mean["blocked"][:, 2] < mean["blocked"][:, :2].min(axis=1)).all()
    # The limits hold problem by problem, for the rank sum and for the single verifiers.
    bound = out["oracle"][:, :, None] - out["blocked"]
    bound_strict = out["oracle"][:, :, None] - out["blocked_strict"]
    assert (out["rank_mean"] <= bound + 1e-12).all()
    assert (out["single"] <= bound_strict + 1e-12).all()
    assert (bound <= bound_strict + 1e-12).all()
    # Only the panels listed in `full` get the weighted vote and the one-class references.
    assert np.isfinite(out["weighted_vote"][:, :, 0]).all()
    assert np.isnan(out["weighted_vote"][:, :, 1:]).all()
    assert np.isnan(out["blocked_wrong"][:, :, 1:]).all()
    # The correct answers share one answer, so the vote does better than a random pick.
    assert (mean["vote"] > correct.mean() + 0.05).all()


def test_analyze_draws_among_the_kept_candidates_only():
    scores, correct, keys = toy_scores(p=20, m=40)
    keep = np.ones(correct.shape, bool)
    keep[:10, 8:] = False  # too few candidates for the largest budget
    keep[10:, 20:] = False
    scores[~keep] = 1e6  # a dropped wrong answer would win every draw
    correct[~keep] = False
    use, out = bd.analyze(
        scores, correct, keys, keep, [[0, 1]], [0], (4, 10), draws=32, rng=2
    )
    assert list(use) == list(range(10, 20))
    assert out["rank_mean"].mean() > 0.3 and out["blocked"].mean() < 0.5


def test_summarize_reports_percent_and_consistent_differences():
    scores, correct, keys = toy_scores(p=30, m=24)
    keep = np.ones(correct.shape, bool)
    panels = [[0, 1], [2, 3], [0, 2]]
    use, out = bd.analyze(
        scores, correct, keys, keep, panels, [2], (4, 6), draws=24, rng=4
    )
    weights = np.random.default_rng(0).multinomial(
        len(use), np.full(len(use), 1 / len(use)), size=50
    )
    groups = [("pairs", "orm-orm", 2, [0, 1]), ("example", "orm-prm", 2, [2])]
    frame = bd.summarize(out, groups, weights, (4, 6))
    assert list(frame.panel) == ["pairs", "pairs", "example", "example"]
    assert list(frame.n) == [4, 6, 4, 6] and list(frame.panels) == [2, 2, 1, 1]
    assert (frame.problems == 30).all()
    first = frame.iloc[0]
    assert first.blocked == pytest.approx(100 * out["blocked"][:, 0, :2].mean())
    np.testing.assert_allclose(frame.excess, frame.blocked - frame.blocked_indep)
    np.testing.assert_allclose(frame.bound, frame.oracle - frame.blocked)
    np.testing.assert_allclose(
        frame.vote_minus_bound, frame.vote - frame.oracle + frame.blocked_strict
    )
    assert (
        (frame.blocked_lo <= frame.blocked) & (frame.blocked <= frame.blocked_hi)
    ).all()
    # The weighted vote exists for the example pair only.
    assert frame.weighted_vote.isna().tolist() == [True, True, False, False]


def test_run_rows_cover_both_populations_and_leave_out_the_consensus(tmp_path):
    scores, correct, keys = toy_scores(p=30, m=64, seed=2)
    p, m = correct.shape
    rng = np.random.default_rng(8)
    cut = (rng.random((p, m)) < 0.15) & ~correct
    table = pd.DataFrame(
        {
            "problem_id": np.repeat([f"q{i:03d}" for i in range(p)], m),
            "sample_idx": np.tile(np.arange(m), p),
            "n_tokens": np.where(cut, 2048, 500).ravel(),
            "finish_reason": np.where(cut, "length", "stop").ravel(),
            "correct": correct.ravel(),
            "rm_small": scores[:, :, 0].ravel(),
            "rm_big": scores[:, :, 1].ravel(),
            "judge_q": scores[:, :, 2].ravel(),
            "consensus": scores[:, :, 3].ravel(),
            "gen_mean_logprob": rng.normal(size=p * m),
        }
    )
    answers = table[["problem_id", "sample_idx"]].copy()
    answers["answer_key"] = [None if x == 3 else str(x) for x in keys.ravel()]
    table.sample(frac=1, random_state=1).to_parquet(tmp_path / "table.parquet")
    answers.sample(frac=1, random_state=2).to_parquet(
        tmp_path / "answers.parquet"
    )
    frame = bd.run_rows(tmp_path, "toy", draws=8, reps=1, n_boot=20)
    assert list(frame.columns) == bd.COLUMNS and set(frame.source) == {"toy"}
    assert set(frame.population) == {"finished", "all"}
    # 64 candidates allow the budgets up to 16. The consensus score is in no panel.
    assert set(frame.n) == {4, 8, 16}
    assert dict(zip(frame.panel, frame.verifiers)) == {
        "reward models": 2,
        "reward models and judges": 3,
        "every score of a candidate": 4,
    }
    assert set(frame.kind) == {
        "orm+orm",
        "orm+orm+judge",
        "orm+orm+judge+generator",
    }
    pair = frame[(frame.panel == "reward models") & (frame.population == "all")]
    assert (pair.blocked > pair.blocked_indep).all()
    assert (pair.rank_mean <= pair.bound + 1e-9).all()
