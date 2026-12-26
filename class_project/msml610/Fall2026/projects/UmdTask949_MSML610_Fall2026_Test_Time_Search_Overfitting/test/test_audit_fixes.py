"""Regression checks for the December review."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from tailcofool.experiments import common, h3_heldout, h4_subset
from tailcofool.experiments import h0_herding as h0
from tailcofool.experiments import h2_mechanism as h2
from tailcofool.experiments import h3_panels as h3


def test_prompt_grouping_and_nested_splits():
    ids = [f"q-{i}" for i in range(30)] + ["q-0-dup1", "q-0-dup2"]
    groups = common.prompt_groups(ids)
    np.testing.assert_array_equal(groups[-2:], [0, 0])
    order = np.unique(groups)
    small = common.calibration_mask(groups, order, 0.4)
    large = common.calibration_mask(groups, order, 0.6)
    assert small[-1] and small[-2] and (large | ~small).all()
    assert not set(groups[small]) & set(groups[~small])
    w = common.prompt_weights(groups, 100, 42)
    np.testing.assert_allclose(w.sum(axis=1), len(groups))
    np.testing.assert_array_equal(w[:, 0], w[:, -1])


def test_crossfit_never_learns_from_duplicate():
    a = np.array([1.0, 1.0, 0.0, 0.0])[:, None]
    held, _ = h0.crossfit_best_single(
        {"a": a, "b": 1 - a}, n_folds=2, groups=[0, 0, 1, 1]
    )
    assert (held == 0).all()


def test_exact_lift_and_prm_lineage():
    pairs = pd.DataFrame(
        {
            "file": ["toy"],
            "selector": ["EurusPRM1_avg"],
            "evaluator": ["EurusPRM2_avg"],
            "reliable": [True],
            "q": [0.9],
            "same_group": [False],
            "excess_matched": [0.03],
            "excess_cal": [0.02],
            "lift_adj": [99.0],
            "lift_ind": [2.5],
        }
    )
    features = h2.pair_features(common.load_metadata(), pairs)
    assert features.same_lineage.iloc[0]
    t = h2.contrasts_table(pairs, features, np.ones((8, 1)), 0.9)
    row = t[t.contrast.str.startswith("C2b ")].iloc[0]
    assert (row.mean_lift, row.mean_excess, row.mean_excess_cal) == (
        2.5,
        0.03,
        0.02,
    )


def test_atlas_requires_exact_quantile():
    with pytest.raises(ValueError):
        h2.draw_matrix(
            pd.DataFrame({"file": ["x"]}),
            {"x": {"qs": [0.75], "draws": np.ones(1)}},
            0.9,
        )


def test_small_pool_limit_counts_variants():
    rng = np.random.default_rng(13)
    pool = list("abcdef")
    groups = dict(zip(pool, pool))
    with pytest.raises(ValueError, match="57"):
        h3.random_panels(pool, groups, 500, rng)
    groups["b"] = "a"
    with pytest.raises(ValueError, match="14"):
        h3.random_panels(pool, groups, 15, rng, sizes=(2,))


def test_association_support_changes_with_draw_and_tail():
    rng = np.random.default_rng(22)
    pred = {
        k: rng.normal(size=100)
        for k in h3.HEADLINE + ("panel_joint_loglift_q90",)
    }
    y = rng.normal(size=100)
    pred[h3.TAIL_PRIMARY][:15] = -np.inf
    pred[h3.TAIL_SECONDARY][15:20] = np.nan
    pred["panel_joint_loglift_q90"][40:] = np.nan
    for first in (20, 35):
        pred[h3.TAIL_PRIMARY][:first] = np.nan
        features = h3.comparison_features(pred)
        corr = h3.spearman_rows(features, {"gain_best25": y})
        g = h3.GLOBAL_PRIMARY
        for k, ix in [
            (g, slice(first, None)),
            (h3.global_key("panel_joint_loglift_q90", g), slice(40)),
        ]:
            expected = spearmanr(pred[g][ix], y[ix]).statistic
            assert corr[k, "gain_best25"] == pytest.approx(expected)


def test_residual_rank_matches_scalar():
    rng = np.random.default_rng(1)
    y, x = rng.normal(size=(2, 100))
    ctrls = {k: rng.normal(size=100) for k in h3.CONTROLS}
    design = np.column_stack([np.ones(100), *ctrls.values()])
    expected = spearmanr(
        h3.residualize(x, design), h3.residualize(y, design)
    ).statistic
    got = h3.partial_spearman_rows({"x": x}, {"gain_best25": y}, ctrls)
    assert got["x", "gain_best25"] == pytest.approx(expected)


def test_hindsight_vs_calibration_reference():
    single = np.array([[1.0, 0.0], [0.0, 1.0]])
    quality, hindsight, chosen = h3_heldout.evaluate(
        np.ones((1, 2)), single, np.array([[0.4, 0.6]]), np.array([True, False])
    )
    np.testing.assert_array_equal(quality, [1.0, 0.0])
    np.testing.assert_allclose(hindsight, [-0.4])
    np.testing.assert_allclose(chosen, [0.6])


def test_subset_ties_share_credit():
    ans = h4_subset.winner_accuracy(np.array([[1, 2, 2]]), np.array([[1, 0, 1]]))
    np.testing.assert_allclose(ans, [0.5])


def test_reject_ragged_but_divisible_candidate_count():
    from tailcofool.data import weaver

    t = pd.DataFrame(
        {
            "problem_id": ["a", "b", "b", "b"],
            "problem_idx": [0, 1, 1, 1],
            "sample_idx": [0, 0, 1, 2],
            "correct": [1, 0, 1, 0],
            "s__a": [1.0, 0.0, 1.0, 0.0],
        }
    )
    with pytest.raises(ValueError, match="one row"):
        weaver.to_dense(t)


def test_loader_without_consensus_and_reject_missing_proxy(
    tmp_path, monkeypatch
):
    from tailcofool.data import harness_io

    rows = pd.DataFrame(
        {
            "problem_id": ["a", "a"],
            "sample_idx": [0, 1],
            "correct": [1, 0],
            "rm_Skywork": [1.0, np.nan],
        }
    )
    rows.to_parquet(tmp_path / "table.parquet")
    pd.DataFrame({"problem_id": ["a"], "question": ["?"]}).to_parquet(
        tmp_path / "problems.parquet"
    )
    table = harness_io.load_run(tmp_path)
    assert "s__Skywork" in table and "s__consensus" not in table
    table.to_parquet(tmp_path / "toy.parquet")
    monkeypatch.setattr(common, "CANONICAL", tmp_path)
    with pytest.raises(ValueError, match="Skywork"):
        common.load("toy")


def test_harness_stage_join_rejects_duplicate_and_replaced_keys():
    import runpy
    from pathlib import Path

    attach = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "harness/harness.py")
    )["attach_stage"]
    base = pd.DataFrame({"problem_id": ["a", "a"], "sample_idx": [0, 1]})
    with pytest.raises(ValueError, match="one row"):
        attach(base, base.iloc[[0, 0]], "judge")
    with pytest.raises(ValueError, match="mismatched"):
        attach(base, base.assign(sample_idx=[0, 2]), "judge")


def test_harness_mean_logprob_is_nan_for_missing_or_other_layouts():
    import runpy
    from pathlib import Path
    from types import SimpleNamespace as NS

    mean_logprob = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "harness/harness.py")
    )["mean_logprob"]
    lp = [{7: NS(logprob=-0.5)}, {9: NS(logprob=-1.5)}]
    assert mean_logprob(NS(token_ids=[7, 9], logprobs=lp)) == -1.0
    unusable = [
        NS(token_ids=[7, 9], logprobs=None),  # not requested
        NS(token_ids=[7, 8], logprobs=lp),  # sampled token not in the dict
        NS(token_ids=[7, 9], logprobs=[{7: -0.5}, {9: -1.5}]),  # plain floats
        NS(token_ids=[7, 9], logprobs=[None, {9: NS(logprob=-1.5)}]),
        NS(token_ids=[0, 5], logprobs=[[NS(logprob=-0.5)], []]),  # lists
        NS(token_ids=[7, 9]),  # no log-probability field at all
    ]
    for candidate in unusable:
        assert np.isnan(mean_logprob(candidate))


def test_harness_grader_ignores_bare_units_after_a_number():
    import runpy
    from pathlib import Path

    h = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "harness/harness.py")
    )
    strip, correct, key = h["strip_units"], h["is_correct"], h["answer_key"]
    kept = [
        "4",
        "2 pi",
        "4xy",
        "15/2 or 7.5",
        "2\\pi",
        "x = 3",
        "\\sqrt{3}",
        "6+2=8",
        "4 \\text{ inches}",
        "1 hour 30",
    ]
    assert [strip(a) for a in kept] == kept
    assert strip("4 inches/second") == "4"
    assert strip("12 square units.") == "12"
    assert strip("5 cm^2") == "5"
    assert strip("3/2 cups") == "3/2"
    # The pilot case: Llama writes the unit without \text{}.
    assert correct("4 inches/second", "4", "math500")
    assert correct("3/2 cups", "\\frac{3}{2}", "math500")
    assert not correct("4 inches/second", "5", "math500")
    assert not correct("7 cm^2", "2", "math500")
    assert not correct("2 pi", "2", "math500")
    assert not correct("4xy", "4", "math500")
    assert not correct("15/2 or 7.5", "\\frac{3}{2}", "math500")
    assert not correct("1 hour 30 minutes", "30", "math500")
    assert key("4 inches/second", "math500") == key("4", "math500") == "4"
    assert key("\\sqrt{3}", "math500") == "\\sqrt{3}"


def test_harness_grader_keeps_a_number_too_long_for_a_float_as_text():
    import runpy
    from pathlib import Path

    h = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "harness/harness.py")
    )
    number, key, correct = h["number_key"], h["answer_key"], h["is_correct"]
    huge = "9" * 400
    # The grade stage of the replication run stopped on such an answer.
    for text in (huge, "-" + huge, huge + ".5", f"{huge}/{huge}", f"1/{huge}"):
        assert number(text, strict=True) is None
        assert number(f"about {text}", strict=False) is None
    assert number(f"\\frac{{{huge}}}{{3}}", strict=True) is None
    assert number(f"\\${huge[:330]},000", strict=True) is None
    # Its key is its own text: it agrees with itself and with no other answer.
    assert key(huge, "math500") == huge
    assert key(huge, "math500") != key("9" * 399, "math500")
    assert key(f"1/{huge}", "math500") != key("0", "math500")
    assert key(f"{huge} units", "math500") == f"{huge}units"
    assert key(huge, "gsm8k") is None
    assert not correct(huge, "4", "math500")
    assert not correct(f"{huge} units", "4", "math500")
    assert not correct(huge, "4", "gsm8k")
    # Numbers that fit are read as before.
    assert number("1" + "0" * 300, strict=True) == str(round(1e300))
    assert number("\\$1,000.00", strict=True) == "1000"
    assert number("\\frac{1}{2}", strict=True) == "0.5"
    assert number("3/0", strict=True) is None
