"""Deep-tail analysis of one run of harness/harness.py.

The Weaver files have 100 candidates per problem, which resolve the top 10% of a problem's wrong
answers. A harness run has more candidates per problem (256 in the first run), so the statistics
of H1 and Step 2 can be read deeper in the tail and at larger budgets.

PRE-SPECIFICATION. This docstring and the constants below were fixed on 2026-12-13, before the
first run had any score or label. Known at that time: the Weaver results, including the
exploratory length check, and the generation log of the first shard of the run (723 tokens per
sample, 14% of the samples cut at the token cap).

Input: <run>/table.parquet, written by `harness.py assemble` after the run is graded with the
grader that reads a number followed by unit words as the number.

Verifiers: every score column of the table. `rm_*` are outcome reward models (role "orm"),
`judge_*` judges, `consensus` the agreement of the answers and `gen_mean_logprob` the confidence
of the generator. The read-outs are for the pairs of outcome reward models (the first run has one
pair, two Skywork reward models). The other pairs go to the detail tables and are secondary. A
missing score never wins: it is ranked below every real score of its verifier.

Populations:
- "finished": the candidates that ended before the token cap. Primary for the statistics on wrong
  answers (tails, picks). A cut answer without a boxed result is graded wrong, so the cut answers
  are a group of long wrong answers, and the ranks that they share are not shared mistakes.
- "all": every candidate. Primary for the accuracy read-outs (shuffle, truncated picks), because
  a selector meets the cut answers too.
Each read-out is also written for the other population, as a sensitivity check.

Read-outs:
1. tails. Among the wrong answers of the problems with both classes, at the top 10%, 5%, 2% and
   1%: the lift of the shared top wrong answers over independence, and the excess of their overlap
   over the matched Gaussian benchmark (both as in H1). Three versions: ranks over all the wrong
   answers of a problem, ranks inside 3 bands of response length (tokens), and ranks inside 3
   random bands of the same sizes, which are the reference for the length bands.
   The excess is reported against two Gaussian benchmarks. The benchmark of H1 uses the
   correlation fitted on within-problem ranks. That correlation is below the correlation of the
   scores, most of all in small groups, so scores that are exactly a Gaussian copula read an
   excess above 0. In simulations of a run of this size with a correlation of 0.85, it is +0.6
   points at the top 10% and +1.6 inside 3 bands, and more at the deeper levels. The calibrated
   benchmark uses the latent correlation: that of a Gaussian copula whose scores, ranked in the
   same groups, have the fitted correlation on average. In the same simulations the calibrated
   excess is 0 within 0.4 points at every level. It is the primary one. The excess of H1 is kept
   to compare with the Weaver tables.
2. picks. In random subsets of N = 4, 8, 16, 25, 32, 64 candidates: when the pick of the selector
   is wrong although the subset has a correct answer, how often the evaluator scores that pick
   above every correct answer of the subset (as in Step 2). The controls are the other wrong
   answers of the subset, and the other wrong answers of the length band of the pick.
3. shuffle. Change of the best-of-N accuracy of the rank sum of a pair when the ranks of one
   member are shuffled among the wrong answers, among the correct answers, or both (as in Step 2).
4. truncated picks. Share of the best-of-N picks that are cut answers, against the share of the
   cut answers among the candidates.
Budgets above a quarter of the candidates per problem are dropped. Picks and shuffle use the
problems with at least as many candidates of the population as the largest budget. A tail level is
reliable for a pair when both realized tail rates are within [0.5, 2] x (1 - q) and the selector
has at least 200 tail points (as in H1). Intervals are 95% percentile intervals over 1,000
resamples of the problems. As in H1, they hold the correlations and the simulated Gaussian
benchmarks fixed.

Expected for the pairs of outcome reward models, with the direction fixed in advance:
E1. tails, finished, inside length bands: the lift is above 1 at the top 10%, and at the top 5%
    if that level is reliable, with intervals above 1.
E2. tails, finished, inside length bands, top 10%: the calibrated excess is positive, with its
    interval above 0. The Weaver length check found an excess of +3 to +6 points in 7 of the 8
    files, after the data were seen and without the calibration. This is its first test on new
    data.
E3. picks, finished: at N = 25 and at the largest budget the evaluator endorses the selected
    mistake more often than the other wrong answers of its length band, with the interval of the
    gap above 0.
E4. shuffle, all, N = 25: shuffling the wrong answers raises the accuracy and shuffling the
    correct answers lowers it.
Open, with no prediction, and reported whatever the sign:
O1. Depth: the calibrated excess inside length bands at each reliable level, and its change from
    the top 10% to the deepest reliable level. A Gaussian copula has no tail dependence, so a
    calibrated excess that grows with depth means that the correlation understates the shared
    mistakes where a large budget selects.
O2. Budget: the change from N = 8 to the largest budget of the endorsement gap (same length band)
    and of the effect of shuffling the wrong answers.
O3. Truncated picks: whether the reward models pick cut answers more or less often than their
    share among the candidates.
No correction for multiple comparisons is applied. E1 to E4 are few, and each is reported with its
interval.

Label audit (--audit): a correct answer that is graded wrong looks like a shared mistake, and such
answers concentrate among the top-ranked wrong answers. The script samples 50 finished wrong
answers that every outcome reward model ranks in its top 5%, and 50 other finished wrong answers,
to grade by hand without knowing the group. If more than 5 of the first 50 are correct, the tail
read-outs are reported as an upper bound on the shared mistakes. The hand labels do not change
the tables.

Not tested by this run: the contrast between outcome and process models (it has no process
model), the atlas across model families (it has one pair) and the held-out prediction of pair
gains.

AMENDMENT of 2026-12-13, after the results. The `consensus` column of the harness counts the
candidates of the whole problem that give the same answer, so a selector that sees N candidates
cannot compute it. The read-outs on random subsets (picks, shuffle, accuracy, truncated picks) no
longer report the verifiers and the pairs with a score of this kind: their rows used information
from outside the subset. The tails keep them, because the tails rank all the wrong answers of a
problem. The computation is unchanged and only the written rows differ, so every read-out of the
pairs of outcome reward models is the same as before. The vote among the N candidates of a subset
is in `blocked_draws.py`.

    python -m tailcofool.experiments.deep_tail --run runs/full_math500_llama8b
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..metrics import bon, cofool, ranks
from . import common
from . import step2_pairs as s2

KEY = ["problem_id", "sample_idx"]
NS = (4, 8, 16, 25, 32, 64)
QS = (0.9, 0.95, 0.98, 0.99)
N_BANDS = 3
POPULATIONS = ("finished", "all")
# The kind of pairs behind the headline table, and the population of each read-out in it.
PRIMARY = "orm-orm"
HEADLINE = {
    "lift": "finished",
    "excess": "finished",
    "calibrated excess": "finished",
    "calibrated excess change": "finished",
    "endorsement": "finished",
    "endorsement change": "finished",
    "shuffle": "all",
    "shuffle change": "all",
    "truncated picks": "all",
}
PREFIX_ROLES = {"rm_": "orm", "prm_": "prm", "judge_": "judge", "exec_": "exec"}
COLUMN_ROLES = {"consensus": "consensus", "gen_mean_logprob": "generator"}
# Roles whose score counts the candidates of the whole problem (see the amendment), and the
# read-outs that rank the whole problem, where such a score is a fair verifier.
POOL_ROLES = ("consensus",)
TAIL_READOUTS = (
    "lift",
    "excess",
    "calibrated excess",
    "calibrated excess change",
)
MIN_TAIL = 200  # tail points of the selector that a reliable tail level needs
N_BOOT = 1000  # resamples of the problems
N_RANDOM = 5  # random band assignments behind the reference of the length bands
N_REP = 100  # replicates of the Gaussian simulation
REP_CHUNK = 20  # replicates simulated at once, to bound the memory
CAL_REPS = 8  # simulated score sets behind a calibration curve
DRAWS = 128  # random subsets per problem and budget
REPS = 50  # shuffles per problem
BUDGET_FROM = 8  # start of the budget changes
AUDIT_Q = 0.95
AUDIT_N = 50
SUMMARY = "gpu_deep_tail.csv"
CONDITIONS = {
    "wrong": "wrong answers shuffled",
    "correct": "correct answers shuffled",
    "both": "all answers shuffled",
}
COLUMNS = [
    "readout",
    "kind",
    "population",
    "control",
    "level",
    "estimate",
    "lo",
    "hi",
    "observed",
    "reference",
    "support",
    "reliable",
]


# ------------------------------------------------------------------------ data
def load_table(path):
    """Dense arrays of a harness table: scores (P, M, K), and correct, length, truncated (P, M)."""
    t = pd.read_parquet(path).sort_values(KEY).reset_index(drop=True)
    sizes = t.groupby("problem_id").size()
    if t.duplicated(KEY).any() or sizes.nunique() != 1:
        raise ValueError(
            "Expected the same number of candidates in every problem"
        )
    shape = (len(sizes), int(sizes.iloc[0]))
    cols = {}
    for c in t.columns:
        prefix = next((x for x in PREFIX_ROLES if c.startswith(x)), None)
        if prefix:
            name = ("J_" if prefix == "judge_" else "") + c[len(prefix) :]
            cols[c] = (name, PREFIX_ROLES[prefix])
        elif c in COLUMN_ROLES:
            cols[c] = (c.replace("gen_mean_", "gen_"), COLUMN_ROLES[c])
    scores = t[list(cols)].to_numpy(float).reshape(shape + (len(cols),))
    missing = ~np.isfinite(scores)
    used = ~missing.all(axis=(0, 1))
    scores, missing = scores[:, :, used], missing[:, :, used]
    # A missing score never wins: it goes below every real score of its verifier.
    floor = np.where(missing, np.inf, scores).min(axis=(0, 1)) - 1.0
    names = [name for (name, _), ok in zip(cols.values(), used) if ok]
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError(
            "Expected at least two score columns with distinct names"
        )
    return {
        "scores": np.where(missing, floor, scores),
        "correct": t.correct.to_numpy(bool).reshape(shape),
        "length": t.n_tokens.to_numpy(float).reshape(shape),
        "truncated": t.finish_reason.eq("length").to_numpy().reshape(shape),
        "names": np.array(names),
        "roles": np.array(
            [role for (_, role), ok in zip(cols.values(), used) if ok]
        ),
        "missing": missing.mean(axis=(0, 1)),
        "problem_ids": sizes.index.to_numpy(),
        "sample_idx": t.sample_idx.to_numpy().reshape(shape),
    }


def population(data, name):
    """(P, M) mask of the candidates of a population."""
    if name == "finished":
        return ~data["truncated"]
    if name == "all":
        return np.ones_like(data["truncated"])
    raise ValueError(name)


def ordered_pairs(data):
    """Indices (selector, evaluator) of every ordered pair, and their names and kinds."""
    names, roles = data["names"], data["roles"]
    a, b = np.where(~np.eye(len(names), dtype=bool))
    frame = pd.DataFrame(
        {
            "selector": names[a],
            "evaluator": names[b],
            "kind": [f"{x}-{y}" for x, y in zip(roles[a], roles[b])],
        }
    )
    return a, b, frame


def interval(draws):
    """95% percentile interval over the first axis; NaN where no draw is defined."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(draws, [2.5, 97.5], axis=0)


def length_bands(length, mask, n_bands):
    """Band 0..B-1 of every masked candidate by length rank inside its problem (ties by sample
    order); -1 for the other candidates."""
    band = np.full(length.shape, -1)
    for p in range(len(length)):
        idx = np.flatnonzero(mask[p])
        order = np.argsort(length[p, idx], kind="stable")
        band[p, idx[order]] = (np.arange(len(idx)) * n_bands) // max(1, len(idx))
    return band


def shuffle_bands(band, rng):
    """The same band sizes in every problem, assigned to the banded candidates at random."""
    out = band.copy()
    for p in range(len(band)):
        idx = np.flatnonzero(band[p] >= 0)
        out[p, idx] = rng.permutation(band[p, idx])
    return out


def kind_means(frame, draws, by, cols):
    """Mean of `cols` over the pairs of each group. `draws[col]` (B, rows of frame) gives the
    interval of the mean. A group is reliable when all its pairs are."""
    rows = []
    for key, idx in frame.groupby(by, sort=False).indices.items():
        sub = frame.iloc[idx]
        row = dict(zip(by, key), pairs=len(sub))
        for col in cols:
            row[col] = sub[col].mean()
        for col, d in draws.items():
            row[col + "_lo"], row[col + "_hi"] = interval(d[:, idx].mean(axis=1))
        if "reliable" in sub:
            row["reliable"] = bool(sub.reliable.all())
        rows.append(row)
    return pd.DataFrame(rows)


def change(frame, draws, col, start, end):
    """Mean of `col` over the rows `end` minus its mean over the rows `start` (boolean masks),
    with its interval: (change, lo, hi, mean at end, mean at start)."""
    i, j = np.flatnonzero(start), np.flatnonzero(end)
    diff = draws[:, j].mean(axis=1) - draws[:, i].mean(axis=1)
    high, low = frame[col].to_numpy()[j].mean(), frame[col].to_numpy()[i].mean()
    return (high - low, *interval(diff), high, low)


# ----------------------------------------------------------------------- tails
def tail_stats(scores, band, n_bands, qs, rng, n_rep=N_REP, curve=None):
    """Counts per problem, summed over the bands. `band` (P, M) holds the band of every wrong
    answer of the population and -1 elsewhere. Returns joint (P, K, K, Q), the observed joint
    tail counts, and their expectations: ind under independence, gauss under the matched Gaussian
    benchmark of H1, and gauss_cal under the same benchmark with the calibrated correlation (when
    `curve` is given). Also tail (P, K, Q), answers (P,), and rho and rho_cal (K, K), one fitted
    and one calibrated correlation per pair, pooled over the problems and the bands."""
    p, _m, k = scores.shape
    out = {x: np.zeros((p, k, k, len(qs))) for x in ("joint", "ind", "gauss")}
    out["tail"], out["answers"] = np.zeros((p, k, len(qs))), np.zeros(p)
    s_sum, d_sum, parts = np.zeros((k, k)), np.zeros((k, k)), []
    for b in range(n_bands):
        mask = band == b
        u = ranks.percentiles(scores, mask)
        tail, joint = cofool.tail_counts(u, qs)
        s, d, n = cofool.cross_moments(ranks.normal_scores(u))
        out["joint"] += joint
        out["ind"] += cofool.independence_expectation(tail, n)
        out["tail"] += tail
        out["answers"] += mask.sum(axis=1)
        s_sum += s.sum(axis=0)
        d_sum += d.sum(axis=0)
        parts.append((tail, mask.sum(axis=1)))
    out["rho"] = np.nan_to_num(cofool.rho_from_moments(s_sum, d_sum))
    benchmarks = {"gauss": out["rho"]}
    if curve is not None:
        out["rho_cal"] = cofool.calibrate_rho(out["rho"], curve)
        out["gauss_cal"] = np.zeros_like(out["gauss"])
        benchmarks["gauss_cal"] = out["rho_cal"]
    chunks = max(1, n_rep // REP_CHUNK)
    for name, rho in benchmarks.items():
        for tail, m in parts:
            for _ in range(chunks):
                out[name] += (
                    cofool.gaussian_expected_joint_mc(
                        tail, m, rho, n_rep=n_rep // chunks, rng=rng
                    )
                    / chunks
                )
    return out


def tails(data, keep, weights, rng, qs=QS, n_random=N_RANDOM, n_rep=N_REP):
    """Lift over independence and excess over the two Gaussian benchmarks of every ordered pair,
    at every tail level, for the three versions of the ranks. Returns the table (one row per
    version, pair and level) and the bootstrap draws of `lift`, `excess` and `excess_cal`
    (B, rows)."""
    correct = data["correct"]
    ok = (keep & correct).any(axis=1) & (keep & ~correct).any(axis=1)
    scores, wrong = data["scores"][ok], (keep & ~correct)[ok]
    whole = np.where(wrong, 0, -1)
    by_length = length_bands(data["length"][ok], wrong, N_BANDS)
    # The random bands have the sizes of the length bands, so they share their curve.
    one, three = (
        cofool.calibration_curve(band, n, rng, CAL_REPS)
        for band, n in ((whole, 1), (by_length, N_BANDS))
    )
    versions = {
        "none": [tail_stats(scores, whole, 1, qs, rng, n_rep, one)],
        "length bands": [
            tail_stats(scores, by_length, N_BANDS, qs, rng, n_rep, three)
        ],
        "random bands": [
            tail_stats(
                scores,
                shuffle_bands(by_length, rng),
                N_BANDS,
                qs,
                rng,
                n_rep,
                three,
            )
            for _ in range(n_random)
        ],
    }
    a, b, pairs = ordered_pairs(data)
    w = weights[:, ok]
    rate = 1 - np.asarray(qs)
    # Excess over each benchmark: the keys of its expected counts and of its correlation.
    benchmarks = {
        "excess": ("gauss", "rho"),
        "excess_cal": ("gauss_cal", "rho_cal"),
    }
    frames, draws = [], {"lift": [], **{name: [] for name in benchmarks}}
    for control, reps in versions.items():
        est, boot = {}, {name: [] for name in draws}
        for st in reps:
            joint, cond, other = (
                st["joint"][:, a, b],
                st["tail"][:, a],
                st["tail"][:, b],
            )
            ind = st["ind"][:, a, b]
            total = st["answers"].sum()
            with np.errstate(invalid="ignore", divide="ignore"):
                cols = {
                    "n_tail": cond.sum(0),
                    "rate_selector": cond.sum(0) / total,
                    "rate_evaluator": other.sum(0) / total,
                    "lam": joint.sum(0) / cond.sum(0),
                    "lam_ind": ind.sum(0) / cond.sum(0),
                    "lift": joint.sum(0) / ind.sum(0),
                }
                boot["lift"].append(
                    np.tensordot(w, joint, 1) / np.tensordot(w, ind, 1)
                )
                for name, (key, corr) in benchmarks.items():
                    gauss = st[key][:, a, b]
                    cols[corr] = np.repeat(
                        st[corr][a, b][:, None], len(qs), axis=1
                    )
                    cols["lam_" + key] = gauss.sum(0) / cond.sum(0)
                    cols[name] = (joint - gauss).sum(0) / cond.sum(0)
                    boot[name].append(
                        np.tensordot(w, joint - gauss, 1)
                        / np.tensordot(w, cond, 1)
                    )
            for name, values in cols.items():
                est.setdefault(name, []).append(values)
        frame = pairs.loc[pairs.index.repeat(len(qs))].reset_index(drop=True)
        frame = frame.assign(
            control=control, q=np.tile(qs, len(pairs)), problems=int(ok.sum())
        )
        for name, values in est.items():
            frame[name] = np.mean(values, axis=0).ravel()
        for name, values in boot.items():
            d = np.mean(values, axis=0).reshape(len(w), -1)
            frame[name + "_lo"], frame[name + "_hi"] = interval(d)
            draws[name].append(d)
        bounds = np.tile(rate, len(pairs))
        resolvable = np.ones(len(frame), bool)
        for col in ("rate_selector", "rate_evaluator"):
            resolvable &= (frame[col] >= 0.5 * bounds) & (
                frame[col] <= 2 * bounds
            )
        frame["reliable"] = resolvable & (frame.n_tail >= MIN_TAIL)
        frames.append(frame)
    draws = {
        name: np.concatenate(parts, axis=1) for name, parts in draws.items()
    }
    return pd.concat(frames, ignore_index=True), draws


def tail_changes(frame, draws):
    """Change of the calibrated excess from the top 10% to the deepest level that is reliable for
    every pair of the kind, for each version and kind."""
    cols = [
        "control",
        "kind",
        "q_start",
        "q_end",
        "change",
        "lo",
        "hi",
        "end",
        "start",
    ]
    rows = []
    for (control, kind), sub in frame.groupby(["control", "kind"], sort=False):
        ok = sub.groupby("q").reliable.all()
        levels = ok.index[ok.to_numpy()]
        if not ok.iloc[0] or len(levels) < 2:
            continue
        group = (frame.control == control) & (frame.kind == kind)
        start, end = (
            group & (frame.q == levels[0]),
            group & (frame.q == levels[-1]),
        )
        values = change(frame, draws["excess_cal"], "excess_cal", start, end)
        rows.append((control, kind, levels[0], levels[-1], *values))
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------- picks
def endorsement_parts(s, c, band, n_bands):
    """Sums over the draws of each row. s (rows, draws, n, K) scores of the subsets; c and band
    (rows, draws, n) labels and length bands (-1 for a correct answer).

    An event is a subset with a correct answer in which the pick of the selector is wrong; tied
    picks share it. The evaluator endorses a wrong answer when it scores it above every correct
    answer of the subset. Returns events (rows, K) and, per (selector, evaluator), the endorsed
    events `picked` and their expectation `random` if the pick were a random wrong answer of the
    subset (both as in Step 2). The last four use only the events whose pick has another wrong
    answer of its length band in the subset: `events_band` (rows, K), `picked_band`, and the mean
    endorsement of the other wrong answers (`others`) and of those of the band (`others_band`)."""
    wrong = ~c
    top = s == s.max(axis=2, keepdims=True)
    has_correct = c.any(axis=2)[:, :, None, None]
    chosen = (
        top / top.sum(axis=2, keepdims=True) * wrong[..., None] * has_correct
    )
    best = np.where(wrong[..., None], -np.inf, s).max(axis=2, keepdims=True)
    fooled = ((s > best) & wrong[..., None]).astype(float)
    event, total = chosen.sum(axis=2), fooled.sum(axis=2)
    n_wrong = wrong.sum(axis=2)
    onehot = (band[..., None] == np.arange(n_bands)).astype(float)
    size = np.einsum("rdnb,rdb->rdn", onehot, onehot.sum(axis=2))
    same = np.einsum(
        "rdnb,rdbe->rdne", onehot, np.einsum("rdnb,rdne->rdbe", onehot, fooled)
    )
    kept = chosen * (size >= 2)[..., None]
    others = (total[:, :, None, :] - fooled) / np.maximum(1, n_wrong - 1)[
        :, :, None, None
    ]
    others_band = (same - fooled) / np.maximum(1, size - 1)[..., None]
    return {
        "events": event.sum(axis=1),
        "picked": np.einsum("rdns,rdne->rse", chosen, fooled),
        "random": np.einsum(
            "rds,rde->rse", event, total / np.maximum(1, n_wrong)[..., None]
        ),
        "events_band": kept.sum(axis=(1, 2)),
        "picked_band": np.einsum("rdns,rdne->rse", kept, fooled),
        "others": np.einsum("rdns,rdne->rse", kept, others),
        "others_band": np.einsum("rdns,rdne->rse", kept, others_band),
    }


# Gap in points: endorsed share of the picks minus that of the control, over the events.
GAPS = {
    "gap": ("picked", "random", "events"),
    "gap_others": ("picked_band", "others", "events_band"),
    "gap_band": ("picked_band", "others_band", "events_band"),
}
# Label of the control of each gap, and the columns of its two shares.
PICK_CONTROLS = {
    "gap": ("wrong answers of the subset", "picked", "random"),
    "gap_others": ("other wrong answers", "picked_band", "others"),
    "gap_band": (
        "other wrong answers of the length band",
        "picked_band",
        "others_band",
    ),
}


def picks(data, keep, weights, ns, draws=DRAWS):
    """Endorsement of the selected mistakes of every ordered pair at every budget. The subsets
    are drawn as in Step 2 (same seed, same order), among the candidates of the population.
    Returns the table and the bootstrap draws of the three gaps (B, rows)."""
    scores, correct = data["scores"], data["correct"]
    p, m, _k = scores.shape
    use = keep.sum(axis=1) >= max(ns)  # the same problems at every budget
    band = length_bands(data["length"], keep & ~correct, N_BANDS)
    a, b, pairs = ordered_pairs(data)
    seed = np.random.default_rng(s2.SEED)
    frames, boot = [], {gap: [] for gap in GAPS}
    for n in ns:
        chunks = []
        for start in range(0, p, 8):
            rows = np.arange(start, min(p, start + 8))
            keys = seed.random((len(rows), draws, m))
            keys = np.where(keep[rows][:, None, :], keys, np.inf)
            idx = np.argpartition(keys, n - 1, axis=2)[:, :, :n]
            r = rows[:, None, None]
            chunks.append(
                endorsement_parts(
                    scores[r, idx], correct[r, idx], band[r, idx], N_BANDS
                )
            )
        acc = {
            name: np.concatenate([c[name] for c in chunks])[use]
            for name in chunks[0]
        }
        w = weights[:, use]
        frame = pairs.assign(n=n, problems=int(use.sum()))
        events, events_band = acc["events"][:, a], acc["events_band"][:, a]
        with np.errstate(invalid="ignore", divide="ignore"):
            frame["event_rate"] = events.sum(0) / (use.sum() * draws)
            frame["coverage"] = events_band.sum(0) / events.sum(0)
            frame["prompts"] = (events > 0).sum(0)
            for name, den in (
                ("picked", events),
                ("random", events),
                ("picked_band", events_band),
                ("others", events_band),
                ("others_band", events_band),
            ):
                frame[name] = acc[name][:, a, b].sum(0) / den.sum(0)
            for gap, (pos, neg, count) in GAPS.items():
                diff, den = (acc[pos] - acc[neg])[:, a, b], acc[count][:, a]
                frame[gap] = 100 * diff.sum(0) / den.sum(0)
                d = 100 * (w @ diff) / (w @ den)
                frame[gap + "_lo"], frame[gap + "_hi"] = interval(d)
                boot[gap].append(d)
        frames.append(frame)
    boot = {gap: np.concatenate(parts, axis=1) for gap, parts in boot.items()}
    return pd.concat(frames, ignore_index=True), boot


# --------------------------------------------------------------------- shuffle
def size_groups(keep, min_size):
    """Problems grouped by their number of kept candidates, from `min_size` up: pairs of
    (problem rows, indices (rows, size) of their kept candidates in sample order)."""
    sizes = keep.sum(axis=1)
    out = []
    for size in np.unique(sizes[sizes >= min_size]):
        rows = np.flatnonzero(sizes == size)
        idx = np.argsort(~keep[rows], axis=1, kind="stable")[:, :size]
        out.append((rows, idx))
    return out


def shuffles(data, keep, weights, ns, reps=REPS):
    """Exact best-of-N accuracy of every verifier, of the rank sum of every pair and of the
    oracle, and the change of the pair accuracy under the three within-class shuffles of Step 2.
    Returns the shuffle table (one row per budget and pair), its bootstrap draws per condition
    (B, rows), and the accuracy table."""
    scores, correct = data["scores"], data["correct"]
    names, roles = data["names"], data["roles"]
    p, _m, k = scores.shape
    left, right = np.triu_indices(k, 1)
    rng = np.random.default_rng(s2.SEED)
    orig = np.full((p, len(left), len(ns)), np.nan)
    single = np.full((p, k, len(ns)), np.nan)
    oracle = np.full((p, len(ns)), np.nan)
    delta = np.zeros(orig.shape + (3,))
    trials = np.zeros((reps,) + delta.shape[1:])
    for rows, idx in size_groups(keep, max(ns)):
        c = np.take_along_axis(correct[rows], idx, axis=1)
        s = np.take_along_axis(scores[rows], idx[..., None], axis=1)
        rank = np.moveaxis((rankdata(s, axis=1) * 2).astype(np.int16), 2, 0)
        rank = rank.copy()
        # Common draws keep the covariance of the comparisons among overlapping pairs.
        perms = [s2.permutations(c, rng) for _ in range(reps)]
        orig[rows] = np.stack(
            [
                bon.bon_accuracy(rank[i] + rank[j], c, ns)
                for i, j in zip(left, right)
            ],
            axis=1,
        )
        single[rows] = np.stack(
            [bon.bon_accuracy(rank[i], c, ns) for i in range(k)], axis=1
        )
        oracle[rows] = bon.pass_at_n(c, ns)
        for r, perm in enumerate(perms):
            for z, alt in enumerate(s2.modified(rank, c, perm[None])):
                for q, (i, j) in enumerate(zip(left, right)):
                    moved = bon.bon_accuracy(rank[i] + alt[j], c, ns)
                    diff = 100 * (moved - orig[rows, q])
                    delta[rows, q, :, z] += diff / reps
                    trials[r, q, :, z] += diff.sum(axis=0)
    use = np.isfinite(oracle[:, 0])
    if not use.any():
        raise ValueError(
            "No problem has enough candidates for the largest budget"
        )
    w = weights[:, use] / weights[:, use].sum(axis=1, keepdims=True)
    kinds = ["-".join(sorted(x)) for x in zip(roles[left], roles[right])]
    pairs = pd.DataFrame({"a": names[left], "b": names[right], "kind": kinds})
    mc = (trials / max(1, use.sum())).std(axis=0, ddof=1) / np.sqrt(reps)
    frames, boot = [], {name: [] for name in CONDITIONS}
    for t, n in enumerate(ns):
        frame = pairs.assign(
            n=n,
            problems=int(use.sum()),
            original=orig[use][:, :, t].mean(axis=0),
        )
        for z, name in enumerate(CONDITIONS):
            values = delta[use][:, :, t, z]
            d = w @ values
            frame[name] = values.mean(axis=0)
            frame[name + "_lo"], frame[name + "_hi"] = interval(d)
            frame[name + "_mc_se"] = mc[:, t, z]
            boot[name].append(d)
        frames.append(frame)
    boot = {name: np.concatenate(parts, axis=1) for name, parts in boot.items()}
    # Accuracy of the oracle, of the verifiers of each role and of the rank sums of each kind.
    selectors = {"oracle": oracle[use][:, None, :]}
    for role in dict.fromkeys(roles):
        selectors[role] = single[use][:, roles == role]
    for kind in dict.fromkeys(kinds):
        selectors[kind.replace("-", "+")] = orig[use][:, np.array(kinds) == kind]
    rows = []
    for kind, values in selectors.items():
        mean = values.mean(axis=1)  # (problems, budgets): mean over the members
        lo, hi = interval(100 * (w @ mean))
        for t, n in enumerate(ns):
            rows.append(
                {
                    "kind": kind,
                    "members": values.shape[1],
                    "n": n,
                    "problems": int(use.sum()),
                    "accuracy": 100 * mean[:, t].mean(),
                    "lo": lo[t],
                    "hi": hi[t],
                }
            )
    return pd.concat(frames, ignore_index=True), boot, pd.DataFrame(rows)


# ------------------------------------------------------------- truncated picks
def truncated_picks(data, weights, ns):
    """Share of the exact best-of-N picks that are cut at the token cap, for the verifiers of
    each role and for the rank sums of each kind of pairs, among all the candidates."""
    scores, roles = data["scores"], data["roles"]
    cut = data["truncated"].astype(float)
    k = scores.shape[2]
    left, right = np.triu_indices(k, 1)
    rank = np.moveaxis(rankdata(scores, axis=1), 2, 0)
    kinds = np.array(
        ["+".join(sorted(x)) for x in zip(roles[left], roles[right])]
    )
    share = {
        **{
            role: [
                bon.bon_curve(rank[i], cut, ns)
                for i in np.flatnonzero(roles == role)
            ]
            for role in dict.fromkeys(roles)
        },
        **{
            kind: [
                bon.bon_curve(rank[i] + rank[j], cut, ns)
                for i, j in zip(left[kinds == kind], right[kinds == kind])
            ]
            for kind in dict.fromkeys(kinds)
        },
    }
    base = cut.mean(axis=1, keepdims=True)
    w = weights / weights.sum(axis=1, keepdims=True)
    rows = []
    for kind, curves in share.items():
        mean = np.mean(
            curves, axis=0
        )  # (problems, budgets): mean over the members
        lo, hi = interval(100 * (w @ (mean - base)))
        for t, n in enumerate(ns):
            rows.append(
                {
                    "kind": kind,
                    "members": len(curves),
                    "n": n,
                    "problems": len(cut),
                    "picked": 100 * mean[:, t].mean(),
                    "candidates": 100 * cut.mean(),
                    "diff": 100 * (mean[:, t].mean() - cut.mean()),
                    "lo": lo[t],
                    "hi": hi[t],
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- audit
def audit_sample(data, rng, n=AUDIT_N):
    """Finished wrong answers to grade by hand: `n` that every outcome reward model ranks in its
    top 5% of the problem, and `n` others. Rows are in random order."""
    orm = data["roles"] == "orm"
    if not orm.any():
        raise ValueError("The audit needs at least one outcome reward model")
    wrong = ~data["truncated"] & ~data["correct"]
    u = ranks.percentiles(data["scores"][:, :, orm], wrong)
    top = wrong & (u > AUDIT_Q).all(axis=2)
    frames = []
    for group, mask in (("top", top), ("other", wrong & ~top)):
        where = np.argwhere(mask)
        where = where[rng.choice(len(where), min(n, len(where)), replace=False)]
        frames.append(
            pd.DataFrame(
                {
                    "group": group,
                    "problem_id": data["problem_ids"][where[:, 0]],
                    "sample_idx": data["sample_idx"][where[:, 0], where[:, 1]],
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame.insert(0, "item", np.arange(1, len(frame) + 1))
    return frame


def write_audit(data, run, out, name, rng):
    """Write the audit sheet (no group, with the texts when the run dir has them) and its key."""
    sample = audit_sample(data, rng)
    sheet = sample.drop(columns="group")
    run = Path(run)
    if (run / "problems.parquet").exists():
        probs = pd.read_parquet(run / "problems.parquet")
        sheet = sheet.merge(
            probs[["problem_id", "question", "gold"]],
            on="problem_id",
            how="left",
        )
    if (run / "answers.parquet").exists():
        ans = pd.read_parquet(run / "answers.parquet", columns=KEY + ["answer"])
        sheet = sheet.merge(ans, on=KEY, how="left")
    shards = sorted((run / "candidates").glob("*.parquet"))
    if shards:
        text = pd.concat(
            [pd.read_parquet(f, columns=KEY + ["response"]) for f in shards]
        )
        sheet = sheet.merge(text, on=KEY, how="left")
    sheet["correct_by_hand"] = ""
    sheet.to_csv(out / f"{name}_audit.csv", index=False)
    sample[["item", "group"]].to_csv(out / f"{name}_audit_key.csv", index=False)
    print(
        f"wrote {out / f'{name}_audit.csv'} ({len(sheet)} answers) and its key"
    )


# --------------------------------------------------------------------- summary
def row(
    readout,
    kind,
    pop,
    control,
    level,
    estimate,
    lo,
    hi,
    observed=np.nan,
    reference=np.nan,
    support=np.nan,
    reliable=True,
):
    """One row of the tidy tables. `estimate` compares `observed` with `reference`: their ratio
    for the lift, their difference in points for the other read-outs. In a change row, they are
    the values at the end and at the start."""
    values = (readout, kind, pop, control, level, estimate, lo, hi)
    return dict(zip(COLUMNS, values + (observed, reference, support, reliable)))


def level_q(q):
    return f"top {100 * (1 - q):g}%"


def tidy_tails(pop, kinds, changes):
    rows = []
    for r in kinds.itertuples():
        head = (r.kind, pop, r.control, level_q(r.q))
        rows.append(
            row(
                "lift",
                *head,
                r.lift,
                r.lift_lo,
                r.lift_hi,
                100 * r.lam,
                100 * r.lam_ind,
                r.n_tail,
                r.reliable,
            )
        )
        rows.append(
            row(
                "excess",
                *head,
                100 * r.excess,
                100 * r.excess_lo,
                100 * r.excess_hi,
                100 * r.lam,
                100 * r.lam_gauss,
                r.n_tail,
                r.reliable,
            )
        )
        rows.append(
            row(
                "calibrated excess",
                *head,
                100 * r.excess_cal,
                100 * r.excess_cal_lo,
                100 * r.excess_cal_hi,
                100 * r.lam,
                100 * r.lam_gauss_cal,
                r.n_tail,
                r.reliable,
            )
        )
    for r in changes.itertuples():
        level = f"{level_q(r.q_start)} to {level_q(r.q_end)}"
        values = [100 * x for x in (r.change, r.lo, r.hi, r.end, r.start)]
        rows.append(
            row(
                "calibrated excess change",
                r.kind,
                pop,
                r.control,
                level,
                *values,
            )
        )
    return rows


def budget_change(readout, pop, control, frame, draws, col):
    """Rows with the change of the kind mean of `col` from BUDGET_FROM to the largest budget."""
    n_end = frame.n.max()
    if BUDGET_FROM not in set(frame.n) or n_end <= BUDGET_FROM:
        return []
    rows = []
    for kind in dict.fromkeys(frame.kind):
        group = frame.kind == kind
        values = change(
            frame,
            draws[col],
            col,
            group & (frame.n == BUDGET_FROM),
            group & (frame.n == n_end),
        )
        level = f"N={BUDGET_FROM} to N={n_end}"
        rows.append(row(readout + " change", kind, pop, control, level, *values))
    return rows


def tidy_picks(pop, kinds, frame, draws):
    rows = []
    for r in kinds.itertuples():
        for gap, (label, obs, ref) in PICK_CONTROLS.items():
            rows.append(
                row(
                    "endorsement",
                    r.kind,
                    pop,
                    label,
                    f"N={r.n}",
                    getattr(r, gap),
                    getattr(r, gap + "_lo"),
                    getattr(r, gap + "_hi"),
                    100 * getattr(r, obs),
                    100 * getattr(r, ref),
                    r.prompts,
                )
            )
    label = PICK_CONTROLS["gap_band"][0]
    return rows + budget_change(
        "endorsement", pop, label, frame, draws, "gap_band"
    )


def tidy_shuffle(pop, kinds, frame, draws):
    rows = []
    for r in kinds.itertuples():
        for name, label in CONDITIONS.items():
            rows.append(
                row(
                    "shuffle",
                    r.kind,
                    pop,
                    label,
                    f"N={r.n}",
                    getattr(r, name),
                    getattr(r, name + "_lo"),
                    getattr(r, name + "_hi"),
                    100 * r.original + getattr(r, name),
                    100 * r.original,
                    r.problems,
                )
            )
    label = CONDITIONS["wrong"]
    return rows + budget_change("shuffle", pop, label, frame, draws, "wrong")


def analyze(
    data,
    n_boot=N_BOOT,
    draws=DRAWS,
    reps=REPS,
    n_random=N_RANDOM,
    n_rep=N_REP,
):
    """Run the four read-outs on both populations. Returns the detail tables by name and the
    tidy table of the results by kind of pairs."""
    m = data["correct"].shape[1]
    ns = tuple(n for n in NS if n <= m // 4)
    rng = np.random.default_rng(s2.SEED + 13)
    groups = common.prompt_groups(data["problem_ids"])
    weights = common.prompt_weights(groups, n_boot, rng)
    tables, rows = {}, []
    for pop in POPULATIONS:
        keep = population(data, pop)
        frame, boot = tails(
            data, keep, weights, rng, n_random=n_random, n_rep=n_rep
        )
        cols = ["n_tail", "lam", "lam_ind", "lam_gauss", "lam_gauss_cal", "lift"]
        cols += ["excess", "excess_cal"]
        kinds = kind_means(frame, boot, ["control", "kind", "q"], cols)
        rows += tidy_tails(pop, kinds, tail_changes(frame, boot))
        tables[f"{pop}_tails"] = frame
        frame, boot = picks(data, keep, weights, ns, draws)
        cols = [
            "prompts",
            "picked",
            "random",
            "picked_band",
            "others",
            "others_band",
        ]
        kinds = kind_means(frame, boot, ["kind", "n"], cols + list(GAPS))
        rows += tidy_picks(pop, kinds, frame, boot)
        tables[f"{pop}_picks"] = frame
        frame, boot, accuracy = shuffles(data, keep, weights, ns, reps)
        cols = ["problems", "original", *CONDITIONS]
        kinds = kind_means(frame, boot, ["kind", "n"], cols)
        rows += tidy_shuffle(pop, kinds, frame, boot)
        tables[f"{pop}_shuffle"] = frame
        tables[f"{pop}_accuracy"] = accuracy
        for r in accuracy.itertuples():
            level = f"N={r.n}"
            rows.append(
                row(
                    "accuracy",
                    r.kind,
                    pop,
                    "none",
                    level,
                    r.accuracy,
                    r.lo,
                    r.hi,
                )
                | {"support": r.problems}
            )
    cut = truncated_picks(data, weights, ns)
    tables["all_truncation"] = cut
    for r in cut.itertuples():
        rows.append(
            row(
                "truncated picks",
                r.kind,
                "all",
                "share among the candidates",
                f"N={r.n}",
                r.diff,
                r.lo,
                r.hi,
                r.picked,
                r.candidates,
                r.problems,
            )
        )
    return drop_pool_scores(tables, pd.DataFrame(rows, columns=COLUMNS))


def has_pool_score(kind):
    """Whether each kind of verifiers or of pairs has a score that counts the whole problem."""
    parts = kind.str.split("[-+]", regex=True)
    return parts.map(lambda roles: any(r in POOL_ROLES for r in roles))


def drop_pool_scores(tables, detail):
    """Leave the kinds with a score of the whole problem out of the read-outs on random subsets,
    in the detail tables and in the tidy table. The rows of the other kinds keep their order."""
    tables = {
        stem: frame
        if stem.endswith("_tails")
        else frame[~has_pool_score(frame.kind)].reset_index(drop=True)
        for stem, frame in tables.items()
    }
    subset = ~detail.readout.isin(TAIL_READOUTS)
    detail = detail[~(subset & has_pool_score(detail.kind))]
    return tables, detail.reset_index(drop=True)


def headline(detail):
    """The rows of the pairs of outcome reward models, each read-out in its primary population,
    without the reference versions."""
    primary = detail.kind.isin([PRIMARY, PRIMARY.split("-")[0]])
    pop = detail.readout.map(HEADLINE) == detail.population
    reference = detail.control.isin(
        ["random bands", PICK_CONTROLS["gap"][0], CONDITIONS["both"]]
    )
    return detail[primary & pop & ~reference].drop(columns="kind")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="run directory of the harness")
    ap.add_argument(
        "--name", help="prefix of the output files (default: run dir name)"
    )
    ap.add_argument("--out", default="deep_tail", help="folder under results/")
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the two summary tables",
    )
    ap.add_argument(
        "--audit",
        action="store_true",
        help="also write the sheet of the label audit",
    )
    a = ap.parse_args()
    run = Path(a.run)
    name = a.name or run.resolve().name
    out = common.out_dir(a.out)
    data = load_table(run / "table.parquet")
    p, m = data["correct"].shape
    print(
        f"{p} problems x {m} candidates | accuracy {data['correct'].mean():.3f} | "
        f"cut at the token cap {data['truncated'].mean():.1%} | verifiers: "
        + ", ".join(
            f"{n} ({r}, missing {x:.1%})"
            for n, r, x in zip(data["names"], data["roles"], data["missing"])
        )
    )
    if a.audit:
        write_audit(data, run, out, name, np.random.default_rng(s2.SEED + 17))
    tables, detail = analyze(data)
    for stem, table in tables.items():
        table.to_parquet(out / f"{name}_{stem}.parquet", index=False)
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    stem = SUMMARY.removesuffix(".csv")
    detail.to_csv(
        summary / f"{stem}_detail.csv", index=False, float_format="%.6g"
    )
    top = headline(detail)
    if top.empty:
        print(f"No {PRIMARY} pair in the run: the headline table is not written")
    else:
        top.to_csv(summary / SUMMARY, index=False, float_format="%.6g")
        print(top.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"wrote {len(tables)} tables to {out} and the summary to {summary}")


if __name__ == "__main__":
    main()
