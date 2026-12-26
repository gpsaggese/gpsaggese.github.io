"""Small, independent checks of the deep-tail analysis of a harness run."""

import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from tailcofool.experiments import common
from tailcofool.experiments import deep_tail as dt
from tailcofool.metrics import bon, cofool, ranks


def toy_data(p=40, m=64, seed=0, cut_share=0.15):
    """Two reward models that share a mistake factor, a judge and the agreement score. A cut
    answer is wrong and gets a high score from both reward models."""
    rng = np.random.default_rng(seed)
    correct = rng.random((p, m)) < rng.uniform(0.2, 0.8, (p, 1))
    correct[:, 0], correct[:, 1] = True, False
    cut = (rng.random((p, m)) < cut_share) & ~correct
    cut[:, :2] = False
    shared = rng.normal(size=(p, m))
    scores = np.stack(
        [
            1.2 * correct + shared + 0.8 * rng.normal(size=(p, m)) + 3 * cut,
            1.2 * correct + shared + 0.8 * rng.normal(size=(p, m)) + 3 * cut,
            correct + rng.normal(size=(p, m)),
            rng.integers(0, 5, (p, m)) / 5,
        ],
        axis=2,
    )
    return {
        "scores": scores,
        "correct": correct,
        "length": np.where(cut, 2048.0, rng.integers(50, 2000, (p, m))),
        "truncated": cut,
        "names": np.array(["small", "big", "J_q", "consensus"]),
        "roles": np.array(["orm", "orm", "judge", "consensus"]),
        "missing": np.zeros(4),
        "problem_ids": np.array([f"q{i:03d}" for i in range(p)]),
        "sample_idx": np.tile(np.arange(m), (p, 1)),
    }


def toy_table(data):
    """The harness table of `toy_data`, in a shuffled row order."""
    m = data["correct"].shape[1]
    table = pd.DataFrame(
        {
            "problem_id": np.repeat(data["problem_ids"], m),
            "sample_idx": data["sample_idx"].ravel(),
            "n_tokens": data["length"].ravel().astype(int),
            "finish_reason": np.where(
                data["truncated"], "length", "stop"
            ).ravel(),
            "gen_mean_logprob": np.nan,
            "has_answer": True,
            "correct": data["correct"].ravel(),
            "rm_small": data["scores"][:, :, 0].ravel(),
            "rm_big": data["scores"][:, :, 1].ravel(),
            "judge_q": data["scores"][:, :, 2].ravel(),
            "consensus": data["scores"][:, :, 3].ravel(),
        }
    )
    return table.sample(frac=1, random_state=3)


def weights(data, n_boot=40, seed=1):
    groups = common.prompt_groups(data["problem_ids"])
    return common.prompt_weights(groups, n_boot, np.random.default_rng(seed))


def test_load_table_maps_roles_and_puts_missing_scores_last(tmp_path):
    data = toy_data(p=5, m=8)
    table = toy_table(data)
    table.loc[table.index[:3], "judge_q"] = np.nan
    table.to_parquet(tmp_path / "table.parquet")
    out = dt.load_table(tmp_path / "table.parquet")
    # The log-probability column has no score at all, so it is dropped.
    assert list(out["names"]) == ["small", "big", "J_q", "consensus"]
    assert list(out["roles"]) == ["orm", "orm", "judge", "consensus"]
    for key in ("correct", "truncated", "length", "sample_idx"):
        np.testing.assert_array_equal(out[key], data[key])
    np.testing.assert_array_equal(
        out["scores"][:, :, :2], data["scores"][:, :, :2]
    )
    judge = out["scores"][:, :, 2]
    assert out["missing"][2] == pytest.approx(3 / 40)
    assert (judge < data["scores"][:, :, 2].min()).sum() == 3
    table.iloc[1:].to_parquet(tmp_path / "short.parquet")
    with pytest.raises(ValueError, match="same number of candidates"):
        dt.load_table(tmp_path / "short.parquet")


def test_length_bands_are_even_and_random_bands_keep_their_sizes():
    rng = np.random.default_rng(4)
    length = rng.integers(0, 50, (6, 31)).astype(float)
    mask = rng.random(length.shape) < 0.7
    band = dt.length_bands(length, mask, 3)
    np.testing.assert_array_equal(band >= 0, mask)
    moved = dt.shuffle_bands(band, rng)
    for p in range(len(length)):
        sizes = np.bincount(band[p, mask[p]], minlength=3)
        assert sizes.max() - sizes.min() <= 1
        # A shorter answer is never in a later band.
        order = np.argsort(length[p, mask[p]], kind="stable")
        assert (np.diff(band[p, mask[p]][order]) >= 0).all()
        np.testing.assert_array_equal(
            np.bincount(moved[p, mask[p]], minlength=3), sizes
        )
    np.testing.assert_array_equal(moved >= 0, mask)


def test_tail_stats_with_one_band_match_the_h1_counts():
    data = toy_data(p=30, m=40, cut_share=0)
    wrong = ~data["correct"]
    qs = (0.75, 0.9)
    st = dt.tail_stats(
        data["scores"],
        np.where(wrong, 0, -1),
        1,
        qs,
        np.random.default_rng(0),
        20,
    )
    u = ranks.wrong_only_percentiles(data["scores"], data["correct"])
    tail, joint = cofool.tail_counts(u, qs)
    s, d, n = cofool.cross_moments(ranks.normal_scores(u))
    np.testing.assert_allclose(st["joint"], joint)
    np.testing.assert_allclose(st["tail"], tail)
    np.testing.assert_allclose(
        st["ind"], cofool.independence_expectation(tail, n)
    )
    np.testing.assert_allclose(st["answers"], wrong.sum(axis=1))
    np.testing.assert_allclose(
        st["rho"], cofool.rho_from_moments(s.sum(axis=0), d.sum(axis=0))
    )
    # The benchmark of a verifier with itself is its own tail count.
    k = np.arange(data["scores"].shape[2])
    np.testing.assert_allclose(st["gauss"][:, k, k], tail)


def test_length_bands_remove_a_shared_taste_for_length_only():
    rng = np.random.default_rng(8)
    p, m = 150, 61
    data = toy_data(p=p, m=m, cut_share=0)
    data["correct"] = np.zeros((p, m), bool)
    data["correct"][:, 0] = True
    data["length"] = rng.normal(size=(p, m))
    factor = rng.normal(size=(p, m))
    noise = rng.normal(size=(p, m, 4))
    # Verifiers 0 and 1 share only their taste for short answers; 2 and 3 share another factor.
    data["scores"] = 0.6 * noise + np.stack(
        [-data["length"], -data["length"], factor, factor], axis=2
    )
    keep = np.ones((p, m), bool)
    frame, _ = dt.tails(
        data, keep, weights(data), rng, qs=(0.9,), n_random=2, n_rep=20
    )
    lift = frame.set_index(["selector", "evaluator", "control"]).lift
    by_length, other = ("small", "big"), ("J_q", "consensus")
    assert lift[(*by_length, "none")] > 3 and lift[(*other, "none")] > 3
    assert (
        lift[(*by_length, "length bands")]
        < 0.6 * lift[(*by_length, "random bands")]
    )
    assert lift[(*other, "length bands")] > 0.85 * lift[(*other, "random bands")]
    assert abs(lift[("small", "J_q", "none")] - 1) < 0.25


def test_calibrated_excess_of_a_gaussian_copula_is_zero():
    rng = np.random.default_rng(7)
    p, m, rho = 400, 41, 0.8
    data = toy_data(p=p, m=m, cut_share=0)
    data["correct"] = np.zeros((p, m), bool)
    data["correct"][:, 0] = True
    z = rng.normal(size=(p, m, 4))
    # Verifiers 0 and 1 are a Gaussian copula with correlation 0.8; the others are independent.
    z[:, :, 1] = rho * z[:, :, 0] + np.sqrt(1 - rho**2) * z[:, :, 1]
    data["scores"] = z
    data["length"] = rng.normal(size=(p, m))
    keep = np.ones((p, m), bool)
    frame, boot = dt.tails(
        data, keep, weights(data, 200), rng, qs=(0.9,), n_random=2, n_rep=60
    )
    pair = frame[(frame.selector == "small") & (frame.evaluator == "big")]
    pair = pair.set_index("control")
    # The fitted correlation is too low, most of all in the bands of 13 or 14 answers, so the
    # benchmark of H1 reads an excess. The calibrated correlation is the one of the scores.
    assert (pair.rho < rho - 0.01).all()
    assert pair.rho["length bands"] < pair.rho["none"] - 0.02
    assert (pair.rho_cal - rho).abs().max() < 0.012
    assert (pair.excess[["length bands", "random bands"]] > 0.04).all()
    assert pair.excess_cal.abs().max() < 0.025
    assert ((pair.excess_cal_lo < 0.005) & (pair.excess_cal_hi > -0.005)).all()
    assert boot["excess_cal"].shape == boot["excess"].shape == (200, len(frame))
    # Independent verifiers need no calibration.
    other = frame[(frame.selector == "J_q") & (frame.evaluator == "consensus")]
    assert other.rho_cal.abs().max() < 0.03
    np.testing.assert_allclose(other.excess_cal, other.excess, atol=0.02)


def test_endorsement_parts_match_enumeration_including_ties():
    rng = np.random.default_rng(97)
    rows, draws, n, k, n_bands = 3, 20, 7, 4, 3
    c = rng.random((rows, draws, n)) < 0.4
    c[:, 0], c[:, 1] = True, False
    scores = rng.integers(4, size=c.shape + (k,))
    band = np.where(c, -1, rng.integers(n_bands, size=c.shape))
    out = dt.endorsement_parts(scores, c, band, n_bands)
    names = ("picked", "random", "picked_band", "others", "others_band")
    for row, a, b in np.ndindex(rows, k, k):
        expected = dict.fromkeys(("events", "events_band", *names), 0.0)
        for x, y, bd in zip(scores[row], c[row], band[row]):
            if not y.any():
                continue
            winners = np.flatnonzero(x[:, a] == x[:, a].max())
            fooled = (x[:, b] > x[y, b].max()) & ~y
            for winner in winners[~y[winners]]:
                share = 1 / len(winners)
                rest = ~y & (np.arange(n) != winner)
                expected["events"] += share
                expected["picked"] += share * fooled[winner]
                expected["random"] += share * fooled[~y].mean()
                if (rest & (bd == bd[winner])).any():
                    expected["events_band"] += share
                    expected["picked_band"] += share * fooled[winner]
                    expected["others"] += share * fooled[rest].mean()
                    expected["others_band"] += (
                        share * fooled[rest & (bd == bd[winner])].mean()
                    )
        assert out["events"][row, a] == pytest.approx(expected["events"])
        assert out["events_band"][row, a] == pytest.approx(
            expected["events_band"]
        )
        for name in names:
            assert out[name][row, a, b] == pytest.approx(expected[name])


def test_picks_of_the_finished_population_never_use_a_cut_answer():
    data = toy_data(p=24, m=64)
    keep = dt.population(data, "finished")
    assert not keep.all() and (keep.sum(axis=1) >= 16).all()
    frame, boot = dt.picks(data, keep, weights(data), (4, 16), draws=16)
    other = dict(data, scores=data["scores"].copy())
    other["scores"][data["truncated"]] = -50.0
    again, _ = dt.picks(other, keep, weights(data), (4, 16), draws=16)
    pd.testing.assert_frame_equal(frame, again)
    # With every candidate, the cut answers (high scores, wrong) are picked and endorsed.
    everything, _ = dt.picks(
        data, dt.population(data, "all"), weights(data), (4, 16), draws=16
    )
    pair = (
        (frame.selector == "small")
        & (frame.evaluator == "big")
        & (frame.n == 16)
    )
    assert everything[pair].event_rate.item() > frame[pair].event_rate.item()
    assert boot["gap_band"].shape == (40, len(frame))
    assert set(frame.problems) == {24}


def test_shuffles_of_a_population_match_the_problems_without_the_other_candidates():
    data = toy_data(p=12, m=40, cut_share=0)
    rng = np.random.default_rng(2)
    # Drop 8 candidates of every problem, so that the kept ones form a single group.
    drop = np.argsort(rng.random((12, 40)), axis=1)[:, :8]
    keep = np.ones((12, 40), bool)
    np.put_along_axis(keep, drop, False, axis=1)
    keep[:, :2] = True
    idx = np.argsort(~keep, axis=1, kind="stable")[:, : keep.sum(axis=1).min()]
    keep = np.zeros_like(keep)
    np.put_along_axis(keep, idx, True, axis=1)
    small = dict(
        data,
        scores=np.take_along_axis(data["scores"], idx[..., None], axis=1),
        correct=np.take_along_axis(data["correct"], idx, axis=1),
    )
    w = weights(data)
    ns = (4, 8)
    frame, boot, accuracy = dt.shuffles(data, keep, w, ns, reps=4)
    again, _, accuracy_again = dt.shuffles(
        small, np.ones_like(small["correct"]), w, ns, reps=4
    )
    pd.testing.assert_frame_equal(frame, again)
    pd.testing.assert_frame_equal(accuracy, accuracy_again)
    # The accuracy before the shuffle is the exact best-of-N accuracy of the rank sum.
    rank = rankdata(small["scores"], axis=1)
    direct = bon.bon_accuracy(
        rank[:, :, 0] + rank[:, :, 1], small["correct"], ns
    )
    pair = frame[(frame.a == "small") & (frame.b == "big")]
    np.testing.assert_allclose(pair.original, direct.mean(axis=0))
    oracle = accuracy[accuracy.kind == "oracle"]
    np.testing.assert_allclose(
        oracle.accuracy, 100 * bon.pass_at_n(small["correct"], ns).mean(axis=0)
    )
    assert boot["wrong"].shape == (40, len(frame))


def test_shuffles_group_the_problems_by_their_number_of_candidates():
    data = toy_data(p=16, m=48)
    keep = dt.population(data, "finished")
    sizes = keep.sum(axis=1)
    assert len(np.unique(sizes)) > 2
    groups = dt.size_groups(keep, 8)
    assert sorted(np.concatenate([rows for rows, _ in groups])) == list(
        range(16)
    )
    for rows, idx in groups:
        assert np.take_along_axis(keep[rows], idx, axis=1).all()
        assert idx.shape == (len(rows), sizes[rows[0]])
    ns = (4, 8)
    frame, _, _ = dt.shuffles(data, keep, weights(data), ns, reps=2)
    direct = []
    for p in range(16):
        s, c = data["scores"][p, keep[p]], data["correct"][p, keep[p]]
        rank = rankdata(s, axis=0)
        direct.append(bon.bon_accuracy(rank[:, 0] + rank[:, 1], c, ns))
    pair = frame[(frame.a == "small") & (frame.b == "big")]
    np.testing.assert_allclose(pair.original, np.mean(direct, axis=0))


def test_truncated_picks_match_brute_force():
    data = toy_data(p=4, m=9, cut_share=0.4)
    ns = (2, 3)
    table = dt.truncated_picks(data, weights(data), ns).set_index(["kind", "n"])
    cut = data["truncated"].astype(float)
    rank = rankdata(data["scores"], axis=1)
    for t, n in enumerate(ns):
        singles = [
            bon.brute_force_bon(rank[p, :, k], cut[p], n)
            for p in range(4)
            for k in (0, 1)
        ]
        pair = [
            bon.brute_force_bon(rank[p, :, 0] + rank[p, :, 1], cut[p], n)
            for p in range(4)
        ]
        assert table.picked[("orm", n)] == pytest.approx(100 * np.mean(singles))
        assert table.picked[("orm+orm", n)] == pytest.approx(100 * np.mean(pair))
        assert table.candidates[("orm", n)] == pytest.approx(100 * cut.mean())
        assert table["diff"][("orm", n)] == pytest.approx(
            100 * (np.mean(singles) - cut.mean())
        )


def test_audit_sample_is_blind_and_takes_finished_wrong_answers(tmp_path):
    data = toy_data(p=40, m=64)
    sample = dt.audit_sample(data, np.random.default_rng(0), n=10)
    assert list(sample.item) == list(range(1, len(sample) + 1))
    assert sample.group.value_counts().to_dict() == {"top": 10, "other": 10}
    row = {p: i for i, p in enumerate(data["problem_ids"])}
    wrong = ~data["truncated"] & ~data["correct"]
    u = ranks.percentiles(data["scores"][:, :, :2], wrong)
    for r in sample.itertuples():
        p, j = row[r.problem_id], r.sample_idx
        assert wrong[p, j]
        assert (u[p, j] > dt.AUDIT_Q).all() == (r.group == "top")
    dt.write_audit(data, tmp_path, tmp_path, "run", np.random.default_rng(0))
    sheet = pd.read_csv(tmp_path / "run_audit.csv")
    key = pd.read_csv(tmp_path / "run_audit_key.csv")
    assert "group" not in sheet and list(key.columns) == ["item", "group"]
    assert list(sheet.item) == list(key.item)


def test_analyze_writes_consistent_rows_and_a_short_headline():
    data = toy_data(p=40, m=64)
    tables, detail = dt.analyze(
        data, n_boot=40, draws=8, reps=3, n_random=1, n_rep=20
    )
    assert list(detail.columns) == dt.COLUMNS
    assert set(tables) == {
        f"{pop}_{stem}"
        for pop in dt.POPULATIONS
        for stem in ("tails", "picks", "shuffle", "accuracy")
    } | {"all_truncation"}
    # 64 candidates allow the budgets up to 16.
    assert set(tables["all_picks"].n) == {4, 8, 16}
    ratio = detail.readout == "lift"
    diff = detail.readout.isin(
        [
            "excess",
            "calibrated excess",
            "endorsement",
            "shuffle",
            "truncated picks",
        ]
    )
    ok = detail.estimate.notna()
    np.testing.assert_allclose(
        detail.estimate[ratio & ok],
        (detail.observed / detail.reference)[ratio & ok],
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        detail.estimate[diff & ok],
        (detail.observed - detail.reference)[diff & ok],
        atol=1e-6,
    )
    top = dt.headline(detail)
    assert "kind" not in top and len(top) <= 60
    # The toy run is too small for a reliable level beyond the top 10%.
    assert set(top.readout) == set(dt.HEADLINE) - {"calibrated excess change"}
    for readout in set(top.readout):
        rows = top.population[top.readout == readout]
        assert set(rows) == {dt.HEADLINE[readout]}
    assert not top.control.isin(["random bands", "all answers shuffled"]).any()
    lift = top[(top.readout == "lift") & (top.level == "top 10%")]
    assert (lift.lo > 1).all()
    # The cut answers have high scores, so the reward models pick them too often.
    cut = top[top.readout == "truncated picks"]
    assert (cut.estimate > 0).all() and list(cut.level) == ["N=4", "N=8", "N=16"]
    change = top[top.readout == "endorsement change"]
    assert list(change.level) == ["N=8 to N=16"]
    np.testing.assert_allclose(
        change.estimate, change.observed - change.reference
    )


def test_main_writes_the_tables_the_summary_and_the_audit(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "tiny"
    run.mkdir(parents=True)
    toy_table(toy_data(p=12, m=16, cut_share=0.1)).to_parquet(
        run / "table.parquet"
    )
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    summary = tmp_path / "summary"
    argv = ["deep_tail", "--run", str(run), "--summary", str(summary), "--audit"]
    monkeypatch.setattr(sys, "argv", argv)
    dt.main()
    out = tmp_path / "results" / "deep_tail"
    assert len(list(out.glob("tiny_*.parquet"))) == 9
    assert (out / "tiny_audit.csv").exists() and (
        out / "tiny_audit_key.csv"
    ).exists()
    detail = pd.read_csv(summary / "gpu_deep_tail_detail.csv")
    top = pd.read_csv(summary / dt.SUMMARY)
    assert list(detail.columns) == dt.COLUMNS
    assert set(top.readout) <= set(dt.HEADLINE) and len(top) > 0


def test_subset_read_outs_leave_out_the_scores_of_the_whole_problem():
    data = toy_data(p=40, m=64)
    tables, detail = dt.analyze(
        data, n_boot=40, draws=8, reps=3, n_random=1, n_rep=20
    )
    with_pool = dt.has_pool_score(detail.kind)
    # The consensus score counts candidates outside a subset: it stays in the tails only.
    assert set(detail.readout[with_pool]) == {
        "lift",
        "excess",
        "calibrated excess",
    }
    for stem, frame in tables.items():
        assert dt.has_pool_score(frame.kind).any() == stem.endswith("_tails")
    kinds = set(tables["all_accuracy"].kind)
    assert {"orm", "judge", "orm+orm", "judge+orm", "oracle"} <= kinds
    # The rows of the other kinds are the ones of the full computation, in the same order.
    full = pd.DataFrame(
        {"kind": ["orm-orm", "consensus-orm", "orm+orm", "consensus", "judge"]}
    )
    full["readout"] = ["lift", "lift", "shuffle", "accuracy", "accuracy"]
    full["estimate"] = np.arange(5.0)
    _, kept = dt.drop_pool_scores({}, full)
    assert list(kept.estimate) == [0.0, 1.0, 2.0, 4.0]
