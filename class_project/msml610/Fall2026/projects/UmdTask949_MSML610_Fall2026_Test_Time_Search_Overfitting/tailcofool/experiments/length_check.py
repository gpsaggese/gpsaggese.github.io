"""Does response length explain the co-fooling of verifiers?

EXPLORATORY. This is a robustness check that was first run on 2026-12-12, after the results of H1
and Step 2 were known. Nothing in it was specified in advance: the question, the bands, the tail
levels, the controls and the eligibility rules were all chosen with those results in hand, and the
two Gaussian parts were added on 2026-12-13 after the first part was read. One random seed per
part, no correction for multiple comparisons. Read it as a description of the Weaver files, not
as a test.

Why: among the wrong answers of a problem, most outcome models rank the shorter responses higher.
A shared taste for short answers would make two outcome models share their top wrong answers, so
a part of the measured co-fooling could be an effect of length.

Verifiers: the pool of Step 2 (every outcome model and the average of every process model). Length
is the number of characters of the response. The wrong answers of a problem are split into B even
bands by length (ties by sample order), and every statistic is recomputed inside (problem, band).
The reference for the length bands is the same split with the bands assigned at random: it has
the same band sizes, so the same granularity.

Parts (one run per Weaver file):
- lift: lift and endorsement.
  The lift of the shared top wrong answers over independence (as in H1) at the top 25% and 10%,
  for 2, 3 and 5 bands, in three versions: ranks over the whole problem (`orig`), inside length
  bands (`len`) and inside random bands (`rand`, 5 assignments, pooled). `kept` is the share of
  the excess over independence that remains: (lift in length bands - 1) / (lift in random
  bands - 1). A pair is usable when its expected joint count is at least 5 in both banded
  versions.
  The endorsement of Step 2, with the subsets of 25 replayed from the same generator state: when
  the pick of the selector is wrong although the subset has a correct answer, how often the
  evaluator scores a wrong answer above every correct answer of the subset. The picked mistake is
  compared with the other wrong answers of the subset (`others_all`) and with those of its length
  band (`others_band`, 3 and 5 bands). The events whose band has no other wrong answer in the
  subset are dropped (`coverage` is the share kept). Here `kept` is the gap against the same
  band over the gap against all the others.
  Also the correlation of every verifier with length inside each class (within-problem
  percentiles, pooled), and the largest differences with the stored H1 lifts and Step 2 rates,
  which the part recomputes on its way.
- gauss: excess of the tail overlap of the pairs of outcome models over the matched Gaussian
  benchmark of H1 (a Gaussian copula with the pooled normal-score correlation of the pair and the
  realized tail counts), at the top 10%. Versions: `whole`, `len3`, `rand3`, `len5`, `rand5`
  (2 random assignments). The correlation is refitted and the benchmark simulated in each version.
- gauss_cal: the same for `whole`, `len3` and `rand3` with both the benchmark of H1 (`h1`) and
  the calibrated benchmark of `metrics/cofool.py` (`cal`). The benchmark of H1 uses the
  correlation fitted on within-group ranks, which is below the correlation of the scores, most of
  all in small groups, so scores that are exactly a Gaussian copula read an excess above 0. The
  calibrated one is the reading to use, and the levels of the gauss part are too high.
- combine: write the summary tables from the tables of the files.

In the Gaussian parts a pair is eligible when both verifiers have 200 tail points and a realized
tail rate between 5% and 20% in every version of the part. The intervals are 95% percentile
intervals over 500 resamples of the prompts. In the Gaussian parts they hold the correlations
and the simulated benchmarks fixed, as in H1.

Limits: the bands are coarse, and finer bands absorb more. Length stands for everything that
moves with it (truncation, repetition, format), so this is a statistical control, not a causal
split. In the 70B files most problems have few wrong answers, so the banded statistics come from
the hard problems.

Output: one table per file and stem in results/length_check/ (pairs and by-kind or by-file
rows), and five tables in results_summary/: length_lift_by_kind.csv,
length_endorse_by_kind.csv, length_sensitivity.csv, length_gauss_by_file.csv and
length_gauss_cal_by_file.csv.

    python -m tailcofool.experiments.length_check lift gauss gauss_cal combine --jobs 8
    python -m tailcofool.experiments.length_check gauss_cal --files weaver_math500_8b
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import cofool, ranks
from . import common
from . import deep_tail as dt
from . import step2_pairs as s2

OUT = "length_check"
N_BOOT = 500  # resamples of the prompts
# Lift and endorsement.
QS = [0.75, 0.9]  # tail levels of the lift
LIFT_BANDS = (2, 3, 5)
ENDORSE_BANDS = (3, 5)
N = 25  # size of the subsets of the endorsement
DRAWS = 128  # random subsets per problem, as in Step 2
N_RANDOM = 5  # random band assignments behind the reference of the lift
MIN_EXPECT = 5.0  # expected joint count under independence that a pair needs, as in Step 2
# Gaussian parts.
Q = 0.9  # tail level
GAUSS_BANDS = (3, 5)
GAUSS_REP = 20  # replicates of the Gaussian simulation
GAUSS_RANDOM = 2  # random band assignments
CAL_BANDS = 3
CAL_REP = 40  # replicates of the Gaussian simulation of the calibrated part
CAL_CURVE_REPS = 16  # simulated score sets behind a calibration curve
MIN_COND = 200  # pooled conditioning points that a pair needs, as in H1
RATE = (0.05, 0.2)  # realized marginal tail rate that a pair needs, as in H1
# Excess over each benchmark of the calibrated part: the key of its expected counts.
BENCHMARKS = {"h1": "gauss", "cal": "gauss_cal"}
# Stem of the tables of a file behind each summary table.
SUMMARIES = {
    "lift_by_kind": "length_lift_by_kind.csv",
    "endorse_by_kind": "length_endorse_by_kind.csv",
    "sensitivity": "length_sensitivity.csv",
    "gauss_by_file": "length_gauss_by_file.csv",
    "gauss_cal_by_file": "length_gauss_cal_by_file.csv",
}


# ------------------------------------------------------------------------ data
def load_lengths(file, shape):
    """(P, M) number of characters of each response, in the row order of the dense arrays."""
    keys = ["problem_id", "sample_idx"]
    table = pd.read_parquet(
        common.CANONICAL / f"{file}.parquet", columns=keys + ["problem_idx"]
    )
    texts = pd.read_parquet(
        common.CANONICAL / f"{file}_texts.parquet", columns=keys + ["response"]
    )
    n_chars = texts.response.astype("string").str.len().fillna(0).astype(int)
    texts["n_chars"] = n_chars
    merged = table.merge(
        texts[keys + ["n_chars"]], on=keys, how="left", validate="one_to_one"
    )
    if merged.n_chars.isna().any():
        raise ValueError("Some candidates have no text row")
    merged = merged.sort_values(["problem_idx", "sample_idx"])
    return merged.n_chars.to_numpy().reshape(shape)


def length_bands(length, correct, n_bands):
    """Band 0..B-1 of every wrong answer by length rank inside its problem (ties by sample
    order); -1 for the correct answers."""
    return dt.length_bands(length, ~correct, n_bands)


def stored_h1(file):
    """The stored H1 rows of a file at the level Q, by (selector, evaluator)."""
    h1 = pd.read_parquet(common.RESULTS / "h1_atlas" / f"{file}_pairs.parquet")
    return h1[np.isclose(h1.q, Q)].set_index(["selector", "evaluator"])


# ------------------------------------------------------------------------ lift
def band_counts(scores, band, n_bands):
    """Per problem, summed over the bands: joint and independence-expected tail counts
    (P, K, K, Q) and the second moments of the normal scores (P, K, K)."""
    p, _m, k = scores.shape
    joint = np.zeros((p, k, k, len(QS)))
    expect = np.zeros((p, k, k, len(QS)))
    s_sum, d_sum = np.zeros((p, k, k)), np.zeros((p, k, k))
    for b in range(n_bands):
        u = ranks.percentiles(scores, band == b)
        tail, j = cofool.tail_counts(u, QS)
        s, d, n = cofool.cross_moments(ranks.normal_scores(u))
        joint += j
        expect += cofool.independence_expectation(tail, n)
        s_sum += s
        d_sum += d
    return joint, expect, s_sum, d_sum


def lift_check(file, data, length, n_bands, rng):
    """Lift and correlation of every pair in the three versions of the ranks, at every level of
    QS. Returns the table of the pairs and the table of their means by kind of pair."""
    scores, correct, groups, _meta, left, right, pairs = data
    ok = ranks.informative(correct)  # H1 uses the problems with both classes
    scores, correct, length = scores[ok], correct[ok], length[ok]
    groups = groups[ok]
    by_length = length_bands(length, correct, n_bands)
    versions = {
        "orig": band_counts(scores, np.where(correct, -1, 0), 1),
        "len": band_counts(scores, by_length, n_bands),
    }
    rand = [
        band_counts(scores, dt.shuffle_bands(by_length, rng), n_bands)
        for _ in range(N_RANDOM)
    ]
    versions["rand"] = tuple(sum(parts) for parts in zip(*rand))
    weights = common.prompt_weights(groups, N_BOOT, rng)
    frames, groups_out = [], []
    for qi, q in enumerate(QS):
        frame = pairs.assign(bands=n_bands, q=q)
        boot = {}
        for name, (joint, expect, s_sum, d_sum) in versions.items():
            j, e = joint[:, left, right, qi], expect[:, left, right, qi]
            with np.errstate(invalid="ignore", divide="ignore"):
                frame["lift_" + name] = j.sum(0) / e.sum(0)
                boot[name] = (weights @ j) / (weights @ e)
            rho = cofool.rho_from_moments(s_sum.sum(0), d_sum.sum(0))
            frame["rho_" + name] = rho[left, right]
            # The random version pools its assignments: report the expectation of one.
            repeats = N_RANDOM if name == "rand" else 1
            frame["expect_" + name] = e.sum(0) / repeats
        frame["usable"] = (frame.expect_len >= MIN_EXPECT) & (
            frame.expect_rand >= MIN_EXPECT
        )
        frames.append(frame)
        for kind, sub in frame[frame.usable].groupby("kind"):
            idx = sub.index.to_numpy()
            row = {
                "file": file,
                "bands": n_bands,
                "q": q,
                "kind": kind,
                "pairs": len(sub),
            }
            means = {name: boot[name][:, idx].mean(axis=1) for name in versions}
            for name in versions:
                row["lift_" + name] = sub["lift_" + name].mean()
                row["rho_" + name] = sub["rho_" + name].mean()
                row[f"lift_{name}_lo"], row[f"lift_{name}_hi"] = (
                    np.nanpercentile(means[name], [2.5, 97.5])
                )
            # Share of the lift above independence that survives the length bands.
            row["kept"] = (row["lift_len"] - 1) / (row["lift_rand"] - 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                row["kept_lo"], row["kept_hi"] = np.nanpercentile(
                    (means["len"] - 1) / (means["rand"] - 1), [2.5, 97.5]
                )
            groups_out.append(row)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(groups_out)


def length_sensitivity(file, data, length):
    """Correlation of every verifier with length inside each class (within-problem percentiles,
    pooled over the problems with both classes)."""
    scores, correct, _groups, meta, *_ = data
    ok = ranks.informative(correct)
    rows = {
        "file": file,
        "verifier": meta.index.to_numpy(),
        "role": meta.role.to_numpy(),
    }
    for name, mask in (("wrong", ~correct[ok]), ("correct", correct[ok])):
        u = ranks.percentiles(scores[ok], mask)
        lp = ranks.percentiles(length[ok].astype(float), mask)
        keep = np.isfinite(lp)
        rows["rho_length_" + name] = [
            np.corrcoef(u[:, :, k][keep], lp[keep])[0, 1]
            for k in range(scores.shape[2])
        ]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- endorsement
def subset_counts(scores, correct, band, n_bands, n=N, draws=DRAWS):
    """Endorsement counts of `deep_tail.endorsement_parts` per problem, summed over the subsets
    of size `n` that Step 2 drew. Step 2 draws the subsets of its smaller budgets first, from one
    generator, so their draws are replayed before the ones that are used."""
    p, m, _k = scores.shape
    seed = np.random.default_rng(s2.SEED)
    for n_prev in s2.NS:
        if n_prev == n:
            break
        for start in range(0, p, 8):
            seed.random((min(8, p - start), draws, m))
    chunks = []
    for start in range(0, p, 8):
        row = np.arange(start, min(p, start + 8))[:, None, None]
        keys = seed.random((len(row), draws, m))
        idx = np.argpartition(keys, n - 1, axis=2)[:, :, :n]
        chunks.append(
            dt.endorsement_parts(
                scores[row, idx], correct[row, idx], band[row, idx], n_bands
            )
        )
    return {
        name: np.concatenate([c[name] for c in chunks]) for name in chunks[0]
    }


def endorsement_check(file, data, length, n_bands, rng, draws=DRAWS):
    """Endorsement of the picked mistake and of its two controls for every ordered pair. Returns
    the table of the pairs and the table of their means by kind (selector-evaluator)."""
    scores, correct, groups, meta, *_ = data
    p, _m, k = scores.shape
    band = length_bands(length, correct, n_bands)
    acc = subset_counts(scores, correct, band, n_bands, N, draws)
    # Events of the selector, and those with another wrong answer of the band in the subset.
    den, den_v = acc["events"], acc["events_band"]
    a, b = np.where(~np.eye(k, dtype=bool))
    roles = meta.role.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        frame = pd.DataFrame(
            {
                "file": file,
                "bands": n_bands,
                "selector": meta.index.to_numpy()[a],
                "evaluator": meta.index.to_numpy()[b],
                "kind": roles[a] + "-" + roles[b],
                "event_rate": den.sum(0)[a] / (p * draws),
                "coverage": den_v.sum(0)[a] / den.sum(0)[a],
                # Step 2 as stored: the control averages all the wrong answers of the subset,
                # pick included.
                "selected": acc["picked"].sum(0)[a, b] / den.sum(0)[a],
                "random": acc["random"].sum(0)[a, b] / den.sum(0)[a],
                # Controls without the pick itself, over the events that are kept.
                "selected_v": acc["picked_band"].sum(0)[a, b] / den_v.sum(0)[a],
                "others_all": acc["others"].sum(0)[a, b] / den_v.sum(0)[a],
                "others_band": acc["others_band"].sum(0)[a, b] / den_v.sum(0)[a],
            }
        )
    weights = common.prompt_weights(groups, N_BOOT, rng)
    den_boot = (weights @ den_v)[:, a]
    controls = {"gap_all": "others", "gap_band": "others_band"}
    with np.errstate(invalid="ignore", divide="ignore"):
        gaps = {
            col: 100
            * (weights @ (acc["picked_band"] - acc[name])[:, a, b])
            / den_boot
            for col, name in controls.items()
        }
    frame["gap_all"] = 100 * (frame.selected_v - frame.others_all)
    frame["gap_band"] = 100 * (frame.selected_v - frame.others_band)
    cols = ["event_rate", "coverage", "selected", "random", "selected_v"]
    cols += ["others_all", "others_band"]
    rows = []
    for kind, sub in frame.groupby("kind"):
        idx = sub.index.to_numpy()
        row = {"file": file, "bands": n_bands, "kind": kind, "pairs": len(sub)}
        for col in cols:
            row[col] = sub[col].mean()
        for col in controls:
            row[col] = sub[col].mean()
            row[col + "_lo"], row[col + "_hi"] = np.nanpercentile(
                gaps[col][:, idx].mean(axis=1), [2.5, 97.5]
            )
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = gaps["gap_band"][:, idx].mean(axis=1) / gaps["gap_all"][
                :, idx
            ].mean(axis=1)
        # Share of the gap that remains against the wrong answers of the same length band.
        row["kept"] = row["gap_band"] / row["gap_all"]
        row["kept_lo"], row["kept_hi"] = np.nanpercentile(ratio, [2.5, 97.5])
        rows.append(row)
    return frame, pd.DataFrame(rows)


def stored_differences(file, lift_pairs, endorse_pairs):
    """Largest absolute differences with the stored H1 lifts and Step 2 endorsement rates."""
    h1 = stored_h1(file).lift_ind
    mine = lift_pairs[np.isclose(lift_pairs.q, Q)]
    stored = h1.reindex(list(zip(mine.a, mine.b))).to_numpy()
    d_lift = np.nanmax(np.abs(mine.lift_orig.to_numpy() - stored))
    picks = pd.read_parquet(
        common.RESULTS / "step2_pairs" / f"{file}_picks.parquet"
    )
    picks = picks[(picks.n == N) & (picks.tie == "strict")]
    picks = picks.set_index(["selector", "evaluator"])
    stored = picks.reindex(
        list(zip(endorse_pairs.selector, endorse_pairs.evaluator))
    )
    d_sel, d_rand = (
        np.nanmax(np.abs(endorse_pairs[col].to_numpy() - stored[col].to_numpy()))
        for col in ("selected", "random")
    )
    return d_lift, d_sel, d_rand


def lift_part(file):
    """Lift, endorsement and length sensitivity of one file. One generator serves the bands in
    the order of the first run, so the tables depend on LIFT_BANDS and ENDORSE_BANDS."""
    t0 = time.time()
    out = common.out_dir(OUT)
    data = s2.load_pairs(file)
    length = load_lengths(file, data[1].shape)
    tables = {"sensitivity": [length_sensitivity(file, data, length)]}
    rng = np.random.default_rng(s2.SEED + 7)
    for stem, check, bands in (
        ("lift", lift_check, LIFT_BANDS),
        ("endorse", endorsement_check, ENDORSE_BANDS),
    ):
        for n_bands in bands:
            pairs, kinds = check(file, data, length, n_bands, rng)
            tables.setdefault(stem + "_pairs", []).append(pairs)
            tables.setdefault(stem + "_by_kind", []).append(kinds)
    d_lift, d_sel, d_rand = stored_differences(
        file, tables["lift_pairs"][-1], tables["endorse_pairs"][-1]
    )
    for stem, frames in tables.items():
        s2.save(out, file, stem, pd.concat(frames, ignore_index=True))
    print(
        f"lift {file}: {time.time() - t0:.0f} s | max abs difference with the "
        f"stored results: lift {d_lift:.2e}, selected {d_sel:.2e}, "
        f"random {d_rand:.2e}",
        flush=True,
    )


# -------------------------------------------------------------------- gaussian
def outcome_models(data, length):
    """The outcome models of the pool on the problems with both classes: scores (P, M, K),
    correct, length, prompt groups, names, and the indices of the unordered pairs."""
    scores, correct, groups, meta, *_ = data
    orm = np.flatnonzero(meta.role.to_numpy() == "orm")
    names = meta.index.to_numpy()[orm]
    left, right = np.triu_indices(len(orm), k=1)
    ok = ranks.informative(correct)
    scores = scores[ok][:, :, orm]
    return scores, correct[ok], length[ok], groups[ok], names, left, right


def enough_tail(count, answers):
    """Whether the pooled tail counts of a verifier, among `answers` wrong answers, meet the
    support and rate conditions of H1."""
    rate = count / answers
    return (count >= MIN_COND) & (rate >= RATE[0]) & (rate <= RATE[1])


def scheme_stats(scores, band, n_bands, rng):
    """Per problem and summed over the bands: joint counts (P, K, K), tail counts (P, K),
    expected joint counts under the matched Gaussian (P, K, K), wrong answers (P,). Also the
    pooled rho (K, K)."""
    k = scores.shape[2]
    s_sum, d_sum = np.zeros((k, k)), np.zeros((k, k))
    parts = []
    for b in range(n_bands):
        mask = band == b
        u = ranks.percentiles(scores, mask)
        tail, joint = cofool.tail_counts(u, [Q])
        s, d, _n = cofool.cross_moments(ranks.normal_scores(u))
        s_sum += s.sum(0)
        d_sum += d.sum(0)
        parts.append((tail, joint[..., 0], mask.sum(axis=1)))
    rho = cofool.rho_from_moments(s_sum, d_sum)
    expect = sum(
        cofool.gaussian_expected_joint_mc(
            tail, m, rho, n_rep=GAUSS_REP, rng=rng
        )[..., 0]
        for tail, _joint, m in parts
    )
    joint = sum(part[1] for part in parts)
    tail = sum(part[0][..., 0] for part in parts)
    m = sum(part[2] for part in parts)
    return joint, tail, expect, m, rho


def gauss_check(file, data, length, h1, bands=GAUSS_BANDS):
    """Excess over the matched Gaussian benchmark of H1 for every pair of outcome models, over
    the whole problem and inside length and random bands. `h1` holds the stored H1 rows by
    (selector, evaluator). Returns the table of the pairs and the one-row table of the file."""
    scores, correct, length, groups, names, left, right = outcome_models(
        data, length
    )
    rng = np.random.default_rng(s2.SEED + 11)
    weights = common.prompt_weights(groups, N_BOOT, rng)
    whole = np.where(correct, -1, 0)
    versions = {"whole": [scheme_stats(scores, whole, 1, rng)]}
    for n_bands in bands:
        by_length = length_bands(length, correct, n_bands)
        versions[f"len{n_bands}"] = [
            scheme_stats(scores, by_length, n_bands, rng)
        ]
        versions[f"rand{n_bands}"] = [
            scheme_stats(scores, dt.shuffle_bands(by_length, rng), n_bands, rng)
            for _ in range(GAUSS_RANDOM)
        ]
    frame = pd.DataFrame({"file": file, "a": names[left], "b": names[right]})
    eligible = np.ones(len(left), bool)
    boot = {}
    for name, reps in versions.items():
        cols = {key: [] for key in ("lam", "gauss", "excess", "rho")}
        draws = []
        for joint, tail, expect, m, rho in reps:
            j, e = joint[:, left, right], expect[:, left, right]
            c, other = tail[:, left], tail[:, right]
            # A verifier without tail points reads NaN, and its pairs are not eligible.
            with np.errstate(invalid="ignore", divide="ignore"):
                cols["lam"].append(j.sum(0) / c.sum(0))
                cols["gauss"].append(e.sum(0) / c.sum(0))
                cols["excess"].append((j.sum(0) - e.sum(0)) / c.sum(0))
                cols["rho"].append(rho[left, right])
                draws.append((weights @ (j - e)) / (weights @ c))
            for count in (c, other):
                eligible &= enough_tail(count.sum(0), m.sum())
        for key, values in cols.items():
            frame[f"{key}_{name}"] = np.mean(values, axis=0)
        boot[name] = np.mean(draws, axis=0)
    frame["eligible"] = eligible
    stored = h1.reindex(list(zip(frame.a, frame.b)))
    frame["excess_stored"] = stored.excess_matched.to_numpy()
    frame["reliable_stored"] = stored.reliable.to_numpy()
    idx = np.flatnonzero(eligible)
    row = {"file": file, "pairs": len(idx), "pairs_all": len(frame)}
    row["stored_abs_diff"] = np.nanmean(
        np.abs(frame.excess_whole - frame.excess_stored)
    )
    means = {name: 100 * boot[name][:, idx].mean(axis=1) for name in versions}
    for name in versions:
        row[f"excess_{name}"] = (
            100 * frame[f"excess_{name}"].to_numpy()[idx].mean()
        )
        row[f"excess_{name}_lo"], row[f"excess_{name}_hi"] = np.percentile(
            means[name], [2.5, 97.5]
        )
        row[f"rho_{name}"] = frame[f"rho_{name}"].to_numpy()[idx].mean()
    for n_bands in bands:
        diff = means[f"len{n_bands}"] - means[f"rand{n_bands}"]
        row[f"drop{n_bands}"] = (
            row[f"excess_len{n_bands}"] - row[f"excess_rand{n_bands}"]
        )
        row[f"drop{n_bands}_lo"], row[f"drop{n_bands}_hi"] = np.percentile(
            diff, [2.5, 97.5]
        )
    return frame, pd.DataFrame([row])


def gauss_cal_check(file, data, length):
    """Excess over the benchmark of H1 and over the calibrated benchmark for every pair of
    outcome models, over the whole problem and inside CAL_BANDS length and random bands. Returns
    the table of the pairs and the one-row table of the file."""
    scores, correct, length, groups, names, left, right = outcome_models(
        data, length
    )
    rng = np.random.default_rng(s2.SEED + 23)
    weights = common.prompt_weights(groups, N_BOOT, rng)
    whole = np.where(correct, -1, 0)
    by_length = length_bands(length, correct, CAL_BANDS)
    # The random bands have the sizes of the length bands, so they share their curve.
    one = cofool.calibration_curve(whole, 1, rng, CAL_CURVE_REPS)
    banded = cofool.calibration_curve(by_length, CAL_BANDS, rng, CAL_CURVE_REPS)
    in_length, in_random = f"len{CAL_BANDS}", f"rand{CAL_BANDS}"
    versions = {
        "whole": [dt.tail_stats(scores, whole, 1, [Q], rng, CAL_REP, one)],
        in_length: [
            dt.tail_stats(
                scores, by_length, CAL_BANDS, [Q], rng, CAL_REP, banded
            )
        ],
        in_random: [
            dt.tail_stats(
                scores,
                dt.shuffle_bands(by_length, rng),
                CAL_BANDS,
                [Q],
                rng,
                CAL_REP,
                banded,
            )
            for _ in range(GAUSS_RANDOM)
        ],
    }
    frame = pd.DataFrame({"file": file, "a": names[left], "b": names[right]})
    eligible = np.ones(len(left), bool)
    boot = {}
    for name, reps in versions.items():
        cols, draws = {}, {kind: [] for kind in BENCHMARKS}
        for st in reps:
            j = st["joint"][:, left, right, 0]
            c, other = st["tail"][:, left, 0], st["tail"][:, right, 0]
            # A verifier without tail points reads NaN, and its pairs are not eligible.
            with np.errstate(invalid="ignore", divide="ignore"):
                cols.setdefault("lam", []).append(j.sum(0) / c.sum(0))
                cols.setdefault("rho", []).append(st["rho"][left, right])
                cols.setdefault("rho_cal", []).append(st["rho_cal"][left, right])
                for kind, key in BENCHMARKS.items():
                    e = st[key][:, left, right, 0]
                    cols.setdefault("excess_" + kind, []).append(
                        (j.sum(0) - e.sum(0)) / c.sum(0)
                    )
                    draws[kind].append((weights @ (j - e)) / (weights @ c))
            for count in (c, other):
                eligible &= enough_tail(count.sum(0), st["answers"].sum())
        for key, values in cols.items():
            frame[f"{key}_{name}"] = np.mean(values, axis=0)
        for kind in BENCHMARKS:
            boot[kind, name] = np.mean(draws[kind], axis=0)
    frame["eligible"] = eligible
    idx = np.flatnonzero(eligible)
    row = {
        "file": file,
        "pairs": len(idx),
        "pairs_all": len(frame),
        "answers_per_problem": (~correct).sum(1).mean(),
    }
    for name in versions:
        row[f"rho_{name}"] = frame[f"rho_{name}"].to_numpy()[idx].mean()
        row[f"rho_cal_{name}"] = frame[f"rho_cal_{name}"].to_numpy()[idx].mean()
        row[f"lam_{name}"] = 100 * frame[f"lam_{name}"].to_numpy()[idx].mean()
        for kind in BENCHMARKS:
            values = 100 * frame[f"excess_{kind}_{name}"].to_numpy()[idx]
            means = 100 * boot[kind, name][:, idx].mean(axis=1)
            row[f"{kind}_{name}"] = values.mean()
            row[f"{kind}_{name}_lo"], row[f"{kind}_{name}_hi"] = np.percentile(
                means, [2.5, 97.5]
            )
            row[f"{kind}_{name}_positive"] = (values > 0).mean()
    for kind in BENCHMARKS:
        diff = boot[kind, in_length] - boot[kind, in_random]
        diff = 100 * diff[:, idx].mean(axis=1)
        row[f"{kind}_len_minus_rand"] = (
            row[f"{kind}_{in_length}"] - row[f"{kind}_{in_random}"]
        )
        row[f"{kind}_len_minus_rand_lo"], row[f"{kind}_len_minus_rand_hi"] = (
            np.percentile(diff, [2.5, 97.5])
        )
    return frame, pd.DataFrame([row])


def gauss_part(file, stem="gauss"):
    """One of the two Gaussian parts for one file."""
    t0 = time.time()
    out = common.out_dir(OUT)
    data = s2.load_pairs(file)
    length = load_lengths(file, data[1].shape)
    if stem == "gauss":
        pairs, by_file = gauss_check(file, data, length, stored_h1(file))
    else:
        pairs, by_file = gauss_cal_check(file, data, length)
    s2.save(out, file, stem + "_pairs", pairs)
    s2.save(out, file, stem + "_by_file", by_file)
    print(
        f"{stem} {file}: {time.time() - t0:.0f} s, {by_file.pairs.item()} of "
        f"{len(pairs)} pairs eligible",
        flush=True,
    )


def gauss_cal_part(file):
    gauss_part(file, "gauss_cal")


# ------------------------------------------------------------------------ main
PARTS = {"lift": lift_part, "gauss": gauss_part, "gauss_cal": gauss_cal_part}


def run_task(task):
    """One part for one file, for the worker processes."""
    part, file = task
    PARTS[part](file)


def combine(files, summary):
    """Write each summary table from the tables of `files`. A table with a missing file is not
    written, so that a summary table never holds a part of the files."""
    out = common.out_dir(OUT)
    summary.mkdir(parents=True, exist_ok=True)
    for stem, name in SUMMARIES.items():
        paths = [out / f"{file}_{stem}.parquet" for file in files]
        missing = [path.name for path in paths if not path.exists()]
        if missing:
            print(f"{name} not written, missing: {', '.join(missing)}")
            continue
        table = pd.concat([pd.read_parquet(x) for x in paths], ignore_index=True)
        table.to_csv(summary / name, index=False, float_format="%.6g")
        print(f"wrote {len(table)} rows to {summary / name}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "parts",
        nargs="+",
        choices=[*PARTS, "combine"],
        help="parts to run for every file; combine runs last",
    )
    ap.add_argument(
        "--files", nargs="+", default=common.FILES, help="Weaver files"
    )
    ap.add_argument("--jobs", type=int, default=1, help="worker processes")
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the summary tables",
    )
    a = ap.parse_args()
    tasks = [
        (part, file) for part in PARTS if part in a.parts for file in a.files
    ]
    if a.jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(run_task, tasks))
    else:
        for task in tasks:
            run_task(task)
    if "combine" in a.parts:
        combine(a.files, Path(a.summary))


if __name__ == "__main__":
    main()
