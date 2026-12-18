"""Checks of the contrast between the reward pair and the pairs with a process model."""

import numpy as np
import pandas as pd
import pytest
from tailcofool.experiments import blocked_draws as bd
from tailcofool.experiments import deep_tail as dt
from tailcofool.experiments import process_model as pm

SMALL = pm.SAME_FAMILY
FAST = {
    "n_boot": 40,
    "draws": 16,
    "reps": 2,
    "n_random": 1,
    "n_rep": 4,
    "blocked_draws": 16,
    "blocked_reps": 1,
}


def toy_run(p=60, m=128, seed=0, shared_prm=0.0):
    """Two reward models that share a mistake factor and a process model that shares
    `shared_prm` of it. Returns the table of the run, the file of the process scores and the
    answers."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < rng.uniform(0.2, 0.6, (p, 1))
    correct[:, 0], correct[:, 1] = True, False
    cut = (rng.random((p, m)) < 0.1) & ~correct
    cut[:, :2] = False
    shared = rng.normal(size=(p, m))

    def score(weight):
        return 1.2 * correct + weight * shared + 0.6 * rng.normal(size=(p, m))

    key = {
        "problem_id": np.repeat([f"q{i:03d}" for i in range(p)], m),
        "sample_idx": np.tile(np.arange(m), p),
    }
    table = pd.DataFrame(
        key
        | {
            "n_tokens": np.where(
                cut, 2048, rng.integers(50, 2000, (p, m))
            ).ravel(),
            "finish_reason": np.where(cut, "length", "stop").ravel(),
            "correct": correct.ravel(),
            "rm_Skywork": score(1.5).ravel(),
            "rm_" + SMALL: score(1.5).ravel(),
            "judge_q": score(0.0).ravel(),
            "consensus": rng.integers(0, 5, p * m) / 5,
            "gen_mean_logprob": rng.normal(size=p * m),
        }
    )
    prm = score(shared_prm)
    scores = pd.DataFrame(
        key
        | {
            "score": prm.ravel(),
            "score_min": (prm - 1).ravel(),
            "score_max": (prm + 1).ravel(),
            "score_last": rng.normal(size=p * m),
        }
    )
    wrong_key = rng.integers(1, 4, (p, m))
    answers = pd.DataFrame(
        key | {"answer_key": np.where(correct, 0, wrong_key).ravel().astype(str)}
    )
    return table, scores, answers


def toy_data(tmp_path, **kw):
    table, scores, answers = toy_run(**kw)
    path = tmp_path / "table.parquet"
    pm.add_scores(table, scores.sample(frac=1, random_state=1)).to_parquet(path)
    data = dt.load_table(path)
    keys = bd.answer_ids(
        answers.sort_values(dt.KEY).answer_key, data["correct"].shape
    )
    return data, keys


def test_add_scores_keeps_the_three_verifiers_and_needs_every_candidate(
    tmp_path,
):
    table, scores, _ = toy_run(p=4, m=8)
    out = pm.add_scores(table, scores)
    kept = [c for c in out.columns if c.startswith(("rm_", "prm_", "judge_"))]
    assert kept == ["rm_Skywork", "rm_" + SMALL, "prm_QwenPRM_avg"]
    assert "consensus" not in out and "gen_mean_logprob" not in out
    assert out[dt.KEY].equals(table[dt.KEY])
    assert np.array_equal(out.prm_QwenPRM_avg, scores.score)
    assert "prm_QwenPRM_min" in pm.add_scores(table, scores, "score_min")
    with pytest.raises(ValueError, match="one process score"):
        pm.add_scores(table, scores.iloc[1:])
    with pytest.raises(ValueError):
        pm.add_scores(table, pd.concat([scores, scores.iloc[:1]]))
    out.to_parquet(tmp_path / "t.parquet")
    data = dt.load_table(tmp_path / "t.parquet")
    assert list(data["roles"]) == ["orm", "orm", "prm"]
    assert pm.members(data) == ([0, 1], 2)
    assert pm.pair_label(data, 1) == SMALL + " + QwenPRM_avg"


def test_contrasts_give_the_group_means_and_the_paired_difference():
    frame = pd.DataFrame(
        {"n": [4, 4, 4, 8, 8, 8], "x": [1.0, 3.0, 10.0, 2.0, 4.0, 20.0]}
    )
    groups = {
        pm.REWARD: np.array([0, 0, 1, 0, 0, 1], bool),
        pm.MIXED: np.array([1, 1, 0, 1, 1, 0], bool),
        "empty": np.zeros(6, bool),
    }
    rng = np.random.default_rng(0)
    boot = frame.x.to_numpy() + rng.normal(size=(200, 6))
    rows = pm.contrasts(
        frame, boot, "x", groups, ["n"], lambda v: ("c", f"N={v[0]}")
    )
    got = pd.DataFrame(rows).set_index(["level", "group"])
    assert list(got.index) == [
        ("N=4", pm.REWARD),
        ("N=4", pm.MIXED),
        ("N=8", pm.REWARD),
        ("N=8", pm.MIXED),
    ]
    assert got.loc[("N=4", pm.MIXED), "estimate"] == 2.0
    assert got.loc[("N=4", pm.MIXED), "reward_pair"] == 10.0
    assert got.loc[("N=8", pm.MIXED), "diff"] == -17.0
    assert got.loc[("N=8", pm.MIXED), "pairs"] == 2
    lo, hi = dt.interval(boot[:, 3:5].mean(axis=1) - boot[:, 5])
    assert got.loc[("N=8", pm.MIXED), "diff_lo"] == pytest.approx(lo)
    assert got.loc[("N=8", pm.MIXED), "diff_hi"] == pytest.approx(hi)
    assert np.isnan(got.loc[("N=8", pm.REWARD), "diff"])


def test_independent_process_model_passes_and_a_shared_one_fails(tmp_path):
    data, keys = toy_data(tmp_path)
    tables, detail = pm.analyze(data, keys, **FAST)
    assert list(detail.columns) == pm.COLUMNS
    assert set(tables) == {
        f"{pop}_{x}"
        for pop in dt.POPULATIONS
        for x in ("tails", "picks", "shuffle")
    }
    top = pm.verdicts(detail, data)
    assert list(top.columns) == pm.VERDICTS
    # P1, 4 values of P2 (N = 25 and 32, two directions), P3, P4, P5.
    assert list(top.expectation) == [
        "P1",
        "P2",
        "P2",
        "P2",
        "P2",
        "P3",
        "P4",
        "P5",
    ]
    assert list(top.level[1:5]) == ["N=25", "N=25", "N=32", "N=32"]
    assert top.group.iloc[-1] == SMALL + " + QwenPRM_avg"
    assert (top.contrast == "held").all()
    assert (top.below_bound[:-1] == "held").all() and top.below_bound.iloc[
        -1
    ] == ""
    assert (top["diff"] < 0).all() and (top.estimate < top.reward_pair).all()
    # The process model evaluates in the rows of one direction and selects in the other.
    picks = tables["finished_picks"]
    groups = pm.ordered_groups(data, picks)
    assert set(picks.evaluator[groups[pm.EVALUATES]]) == {"QwenPRM_avg"}
    assert set(picks.selector[groups[pm.SELECTS]]) == {"QwenPRM_avg"}
    assert groups[pm.REWARD].sum() == groups[pm.EVALUATES].sum()
    # A process model with the mistake factor of the reward models fails the contrast.
    data, keys = toy_data(tmp_path, shared_prm=1.5)
    top = pm.verdicts(pm.analyze(data, keys, **FAST)[1], data)
    assert (top.contrast == "failed").all()
    assert (top.below_bound[:-1] == "failed").all()


def test_blocked_rows_match_the_blocked_draws_module(tmp_path):
    data, keys = toy_data(tmp_path, p=12, m=64)
    rows = pd.DataFrame(
        pm.blocked_rows(data, keys, "all", 1, (4, 16), 30, 16, 1)
    )
    rng = np.random.default_rng([pm.SEED, 1])
    keep = dt.population(data, "all")
    panels = [[0, 1], [0, 2], [1, 2], [0, 1, 2]]
    _, out = bd.analyze(
        data["scores"],
        data["correct"],
        keys,
        keep,
        panels,
        range(4),
        (4, 16),
        16,
        1,
        rng,
    )
    at = rows[(rows.level == "N=16") & (rows.readout == "blocked draws")]
    at = at.set_index("group").estimate
    assert at[pm.REWARD] == pytest.approx(100 * out["blocked"][:, 1, 0].mean())
    assert at[pm.MIXED] == pytest.approx(100 * out["blocked"][:, 1, 1:3].mean())
    assert at[pm.TRIO] == pytest.approx(100 * out["blocked"][:, 1, 3].mean())
    excess = rows[(rows.level == "N=16") & (rows.readout == "blocked excess")]
    excess = excess.set_index("group")
    want = 100 * (out["blocked"] - out["blocked_indep"])[:, 1, 1:3].mean()
    assert excess.estimate[pm.MIXED] == pytest.approx(want)
    assert excess["diff"][pm.MIXED] == pytest.approx(
        want - excess.estimate[pm.REWARD]
    )
    # More verifiers can only unblock a draw.
    assert at[pm.TRIO] <= at[pm.REWARD] + 1e-9


def test_unreliable_level_is_not_testable(tmp_path):
    data, keys = toy_data(tmp_path, p=12, m=64)
    _, detail = pm.analyze(data, keys, **FAST)
    lift = (detail.readout == "lift") & (detail.population == "finished")
    detail.loc[lift, "reliable"] = False
    top = pm.verdicts(detail, data).set_index("expectation")
    assert top.contrast["P1"] == top.below_bound["P1"] == "not testable"
    assert top.contrast["P5"] == "not testable"
    assert top.contrast["P4"] in ("held", "failed")
    with pytest.raises(ValueError, match="one row for P1"):
        pm.verdicts(detail[~lift], data)
