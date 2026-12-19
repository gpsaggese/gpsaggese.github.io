"""Blocked draws: the draws of N candidates where no weighting of a panel of verifiers can pick a
correct answer.

EXPLORATORY. This analysis was added on 2026-12-13, after the results of H1, of Step 2 and of the
deep-tail run were known. Nothing here was specified in advance, and no interval is corrected for
the comparisons that were tried.

Definitions. A draw is a random subset of N candidates of a problem. Inside a draw, a wrong answer
DOMINATES a correct answer when its score is at least as high on every verifier of the panel and
higher on at least one. A draw is BLOCKED when it has a correct answer and every correct answer is
dominated by a wrong answer of the draw. Different wrong answers may dominate different correct
answers.

Why it matters. Take a selector that ranks the candidates by a function of the scores of the panel
that increases with each score: a mean of the scores, or of their ranks inside the draw, with
positive weights. In a blocked draw every correct answer is ranked below the wrong answer that
dominates it, so the pick is wrong. `bound = oracle - blocked` is therefore an upper limit of the
accuracy of all these selectors, where `oracle` is the share of the draws with a correct answer.
The strict version counts a correct answer as lost only when a wrong answer is higher on EVERY
verifier. It also covers the selectors that may ignore a verifier (weights that can be zero, a
single verifier of the panel) and every way of breaking ties: `bound_strict = oracle -
blocked_strict`. The endorsement of Step 2 is a special case: when the evaluator scores the
selected mistake above every correct answer, that single wrong answer blocks the draw for the
pair.
The limits say nothing on a selector that uses other information, such as the identity of the
answers (a vote) or another verifier. They need the labels, so they describe a panel and do not
select anything.

Read-outs, in percent of the draws, for each source, population, panel and budget N:
- `oracle`, `blocked`, `blocked_strict`, `bound`, `bound_strict`: as above.
- `rank_mean`: accuracy of the sum of the ranks of the panel inside the draw. `single`: mean
  accuracy of its members.
- `blocked_wrong`, `blocked_correct`, `blocked_indep`, `rank_mean_indep`: the same after the scores
  of every member but the first are shuffled inside each problem, among the wrong answers, among
  the correct answers, or both. After both shuffles the members are independent inside each class
  and each keeps its scores of the class. `excess = blocked - blocked_indep` is the share of
  blocked draws that the dependence between the members adds.
- `vote`: accuracy of the most frequent answer among the N candidates of the draw. It counts only
  the draw, unlike the `consensus` column of the harness. `weighted_vote`: each candidate votes
  for its answer with the sum of its ranks on the panel. `vote_minus_bound = vote - bound_strict`.
In a vote the candidates without an answer abstain, the pick is uniform among the candidates of
the winning answers, and a draw without any answer picks at random. The grade is the one of the
picked candidate.

Panels:
- Weaver files, verifiers of Step 2, N = 4, 8, 16, 25: every pair, averaged by kind of pair; the
  two example pairs of the notebook; all the outcome models; all the verifiers.
- A harness run, budgets of the deep-tail analysis: the outcome reward models; with the judges;
  with every other score that is computed on a candidate alone. Both populations of the deep-tail
  analysis are reported. The cut answers stay in "all", because a selector meets them too.

Intervals are 95% percentile intervals over 1,000 resamples of the problems. They hold the draws
and the shuffles fixed.

    python -m tailcofool.experiments.blocked_draws --run runs/full_math500_llama8b --jobs 8
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import common
from . import deep_tail as dt
from . import step2_pairs as s2

SEED = s2.SEED + 29
DRAWS = 128  # random subsets per problem, nested across the budgets
REPS = 2  # shuffles of the scores behind each reference
N_BOOT = 1000  # resamples of the problems
CONDITIONS = ("wrong", "correct", "indep")
CLASSES = {"wrong": (False,), "correct": (True,), "indep": (False, True)}
EXAMPLES = (("Skywork", "QRM"), ("Skywork", "QwenPRM_avg"))
RUN_STREAM = (
    1000  # random stream of a harness run; a Weaver file uses its position
)
OUT = "blocked_draws"
SUMMARY = "blocked_draws.csv"
PANEL_STATS = (
    "blocked",
    "blocked_strict",
    "blocked_wrong",
    "blocked_correct",
    "blocked_indep",
    "rank_mean",
    "rank_mean_indep",
    "single",
    "weighted_vote",
)
# Differences that get an interval: name -> (minuend, subtrahends).
DERIVED = {
    "excess": ("blocked", ("blocked_indep",)),
    "bound": ("oracle", ("blocked",)),
    "bound_strict": ("oracle", ("blocked_strict",)),
    "vote_minus_bound": ("vote", ("oracle", "-blocked_strict")),
}
WITH_INTERVAL = ("blocked", "excess", "vote_minus_bound")
COLUMNS = [
    "source",
    "population",
    "panel",
    "kind",
    "verifiers",
    "panels",
    "n",
    "problems",
    "oracle",
    "blocked",
    "blocked_lo",
    "blocked_hi",
    "blocked_strict",
    "blocked_wrong",
    "blocked_correct",
    "blocked_indep",
    "excess",
    "excess_lo",
    "excess_hi",
    "bound",
    "bound_strict",
    "rank_mean",
    "rank_mean_indep",
    "single",
    "vote",
    "weighted_vote",
    "vote_minus_bound",
    "vote_minus_bound_lo",
    "vote_minus_bound_hi",
]


# ----------------------------------------------------------------------- draws
def answer_ids(keys, shape):
    """Integer id of each answer inside its problem, -1 without an answer. `keys` is in the row
    order of the (problems, candidates) arrays."""
    keys = np.asarray(keys, dtype=object).reshape(shape)
    return np.stack([pd.factorize(row, use_na_sentinel=True)[0] for row in keys])


def shuffled(scores, correct, keep, condition, rng):
    """Copy of the scores (P, M, K) where each verifier is permuted, independently of the others,
    among the kept wrong answers, the kept correct answers, or both, of each problem."""
    out = scores.copy()
    k = scores.shape[2]
    for i in range(scores.shape[0]):
        for cls in CLASSES[condition]:
            idx = np.flatnonzero(keep[i] & (correct[i] == cls))
            if len(idx) > 1:
                perm = rng.permuted(np.tile(idx, (k, 1)), axis=1)
                out[i, idx] = scores[i, perm.T, np.arange(k)]
    return out


def prepare(x):
    """Comparisons (K, D, N, N) and ranks (K, D, N) of the candidates of each draw on each
    verifier, from the scores x (D, N, K). `ge[k, d, a, b]`: a scores at least as high as b."""
    xt = np.ascontiguousarray(np.moveaxis(x, 2, 0))
    a, b = xt[:, :, :, None], xt[:, :, None, :]
    return {"ge": a >= b, "gt": a > b, "rank": rankdata(xt, axis=2)}


def top_share(score, c):
    """Share of correct answers among the top candidates of each draw: a tie shares the pick."""
    top = score == score.max(axis=1, keepdims=True)
    return (top & c).sum(axis=1) / top.sum(axis=1)


def panel_draws(obs, var, cols, c):
    """Outcome of each draw (D,) for a panel: blocked, blocked with the strict rule, and the share
    of correct answers among the top candidates of the rank sum. The first member is read from
    `obs` and the others from `var`, which is `obs` itself for the observed scores."""
    first, rest = cols[0], cols[1:]
    ge, rank = obs["ge"][first].copy(), obs["rank"][first].copy()
    any_gt, all_gt = obs["gt"][first].copy(), obs["gt"][first].copy()
    for j in rest:
        ge &= var["ge"][j]
        any_gt |= var["gt"][j]
        all_gt &= var["gt"][j]
        rank += var["rank"][j]
    wrong = ~c[
        :, :, None
    ]  # the candidate on the first axis is the one that dominates
    dominated = (ge & any_gt & wrong).any(axis=1)
    beaten = (all_gt & wrong).any(axis=1)
    has = c.any(axis=1)
    blocked = has & ~(c & ~dominated).any(axis=1)
    strict = has & ~(c & ~beaten).any(axis=1)
    return blocked, strict, top_share(rank, c)


def vote_accuracy(key, c, weight=None):
    """Share of correct picks (D,) of the vote inside each draw. `key` (D, N) has the answer ids,
    -1 for a candidate without an answer. Each candidate gives its answer one vote, or `weight`
    (D, N) votes. The pick is uniform among the candidates of the winning answers, and among all
    the candidates when the draw has no answer."""
    n_keys = int(key.max()) + 1
    if n_keys <= 0:
        return c.mean(axis=1)
    onehot = key[:, :, None] == np.arange(n_keys)
    votes = onehot if weight is None else onehot * weight[:, :, None]
    total = votes.sum(axis=1)
    present = onehot.any(axis=1)
    best = np.where(present, total, -np.inf).max(axis=1, keepdims=True)
    winner = present & (total == best)
    chosen = (onehot & winner[:, None, :]).any(axis=2)
    count = chosen.sum(axis=1)
    return np.where(
        count > 0,
        (chosen & c).sum(axis=1) / np.maximum(count, 1),
        c.mean(axis=1),
    )


def analyze(
    scores,
    correct,
    keys,
    keep,
    panels,
    full,
    ns,
    draws=DRAWS,
    reps=REPS,
    rng=None,
):
    """Means over the draws of every statistic, per problem. `panels` are lists of verifier
    indices; the panels listed in `full` also get the weighted vote and the references with one
    class shuffled. Uses the problems with at least max(ns) kept candidates.
    Returns their indices and a dict: `oracle` and `vote` (problems, budgets), and the names of
    PANEL_STATS (problems, budgets, panels), NaN where a statistic is not computed."""
    rng = np.random.default_rng(rng)
    m = scores.shape[1]
    use = np.flatnonzero(keep.sum(axis=1) >= max(ns))
    copies = {
        cond: [shuffled(scores, correct, keep, cond, rng) for _ in range(reps)]
        for cond in CONDITIONS
    }
    shape = (len(use), len(ns), len(panels))
    out = {name: np.full(shape, np.nan) for name in PANEL_STATS}
    out |= {name: np.full(shape[:2], np.nan) for name in ("oracle", "vote")}
    full = set(full)
    members = sorted({k for cols in panels for k in cols})
    for row, i in enumerate(use):
        # The kept candidates come first, in a random order: a budget takes the first N.
        order = np.argsort(rng.random((draws, m)) + 2.0 * ~keep[i], axis=1)
        for t, n in enumerate(ns):
            idx = order[:, :n]
            c, key = correct[i][idx], keys[i][idx]
            obs = prepare(scores[i][idx])
            out["oracle"][row, t] = c.any(axis=1).mean()
            out["vote"][row, t] = vote_accuracy(key, c).mean()
            single = {k: top_share(obs["rank"][k], c).mean() for k in members}
            for j, cols in enumerate(panels):
                blocked, strict, acc = panel_draws(obs, obs, cols, c)
                out["blocked"][row, t, j] = blocked.mean()
                out["blocked_strict"][row, t, j] = strict.mean()
                out["rank_mean"][row, t, j] = acc.mean()
                out["single"][row, t, j] = np.mean([single[k] for k in cols])
                if j in full:
                    weight = obs["rank"][list(cols)].sum(axis=0)
                    voted = vote_accuracy(key, c, weight)
                    out["weighted_vote"][row, t, j] = voted.mean()
            for cond in CONDITIONS:
                js = [
                    j for j in range(len(panels)) if cond == "indep" or j in full
                ]
                blocked_sum, acc_sum = np.zeros(len(js)), np.zeros(len(js))
                for copy in copies[cond]:
                    var = prepare(copy[i][idx])
                    for x, j in enumerate(js):
                        blocked, _, acc = panel_draws(obs, var, panels[j], c)
                        blocked_sum[x] += blocked.mean()
                        acc_sum[x] += acc.mean()
                out[f"blocked_{cond}"][row, t, js] = blocked_sum / reps
                if cond == "indep":
                    out["rank_mean_indep"][row, t, js] = acc_sum / reps
    return use, out


# --------------------------------------------------------------------- tables
def panel_mean(values, js):
    """Mean over the panels of a group, per problem and budget; NaN when none has the value."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values[:, :, js], axis=2)


def summarize(out, groups, weights, ns):
    """One row per group of panels and budget, in percent of the draws. `groups` are tuples
    (panel label, kind, number of verifiers of a panel, panel indices), and `weights` the
    bootstrap weights (B, problems)."""
    w = weights / weights.sum(axis=1, keepdims=True)
    rows = []
    for label, kind, size, js in groups:
        v = {name: panel_mean(out[name], js) for name in PANEL_STATS}
        v |= {"oracle": out["oracle"], "vote": out["vote"]}
        for name, (plus, minus) in DERIVED.items():
            v[name] = v[plus].copy()
            for term in minus:
                sign = 1.0 if term.startswith("-") else -1.0
                v[name] = v[name] + sign * v[term.lstrip("-")]
        for t, n in enumerate(ns):
            row = {
                "panel": label,
                "kind": kind,
                "verifiers": size,
                "panels": len(js),
                "n": n,
                "problems": len(w[0]),
            }
            for name, value in v.items():
                row[name] = 100 * value[:, t].mean()
            for name in WITH_INTERVAL:
                lo, hi = dt.interval(100 * (w @ v[name][:, t]))
                row[f"{name}_lo"], row[f"{name}_hi"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


def weaver_rows(file, draws=DRAWS, reps=REPS, n_boot=N_BOOT):
    """Rows of one Weaver file: the pairs of the Step 2 verifiers by kind, the example pairs, and
    the two large panels."""
    scores, correct, prompt, meta, left, right, pairs = s2.load_pairs(file)
    names, roles = list(meta.index), meta.role.to_numpy()
    table = pd.read_parquet(
        common.CANONICAL / f"{file}.parquet",
        columns=["problem_idx", "sample_idx", "answer_key"],
    ).sort_values(["problem_idx", "sample_idx"])
    keys = answer_ids(table.answer_key, correct.shape)
    panels = [[int(a), int(b)] for a, b in zip(left, right)]
    groups = [
        (f"{kind} pairs", kind, 2, list(np.flatnonzero(pairs.kind == kind)))
        for kind in dict.fromkeys(pairs.kind)
    ]
    full = []
    large = {
        "all outcome models": [int(k) for k in np.flatnonzero(roles == "orm")],
        "all verifiers": list(range(len(names))),
    }
    named = {
        f"{a} + {b}": [names.index(a), names.index(b)]
        for a, b in EXAMPLES
        if a in names and b in names
    } | {label: cols for label, cols in large.items() if len(cols) > 2}
    for label, cols in named.items():
        kind = "-".join(roles[cols]) if len(cols) == 2 else label
        kind = "orm-prm" if kind == "prm-orm" else kind
        groups.append((label, kind, len(cols), [len(panels)]))
        full.append(len(panels))
        panels.append(cols)
    keep = np.ones(correct.shape, bool)
    rng = np.random.default_rng([SEED, common.FILES.index(file)])
    use, out = analyze(
        scores, correct, keys, keep, panels, full, s2.NS, draws, reps, rng
    )
    weights = common.prompt_weights(prompt[use], n_boot, rng)
    frame = summarize(out, groups, weights, s2.NS)
    frame.insert(0, "population", "all")
    frame.insert(0, "source", file)
    return frame[COLUMNS]


def run_panels(names, roles):
    """Panels of a harness run: the outcome reward models, then with the judges, then with every
    other score that is computed on a candidate alone."""
    orm = [int(k) for k in np.flatnonzero(roles == "orm")]
    judge = [int(k) for k in np.flatnonzero(roles == "judge")]
    own = [int(k) for k in np.flatnonzero(~np.isin(roles, dt.POOL_ROLES))]
    rest = [k for k in own if k not in orm + judge]
    panels = {"reward models": orm}
    if judge:
        panels["reward models and judges"] = orm + judge
    if rest:
        panels["every score of a candidate"] = orm + judge + rest
    if len(orm) < 2:
        raise ValueError(f"Expected two outcome reward models among {names}")
    return panels


def run_rows(run, name=None, draws=DRAWS, reps=REPS, n_boot=N_BOOT):
    """Rows of one harness run, for the two populations of the deep-tail analysis."""
    run = Path(run)
    data = dt.load_table(run / "table.parquet")
    correct = data["correct"]
    answers = pd.read_parquet(
        run / "answers.parquet", columns=[*dt.KEY, "answer_key"]
    ).sort_values(dt.KEY)
    if len(answers) != correct.size:
        raise ValueError("Expected one answer per row of the table")
    keys = answer_ids(answers.answer_key, correct.shape)
    named = run_panels(data["names"], data["roles"])
    panels = list(named.values())
    groups = [
        (label, "+".join(data["roles"][cols]), len(cols), [j])
        for j, (label, cols) in enumerate(named.items())
    ]
    ns = tuple(n for n in dt.NS if n <= correct.shape[1] // 4)
    prompt = common.prompt_groups(data["problem_ids"])
    frames = []
    for pop in dt.POPULATIONS:
        rng = np.random.default_rng([SEED, RUN_STREAM])
        keep = dt.population(data, pop)
        use, out = analyze(
            data["scores"],
            correct,
            keys,
            keep,
            panels,
            range(len(panels)),
            ns,
            draws,
            reps,
            rng,
        )
        weights = common.prompt_weights(prompt[use], n_boot, rng)
        frame = summarize(out, groups, weights, ns)
        frame.insert(0, "population", pop)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame.insert(0, "source", name or run.resolve().name)
    return frame[COLUMNS]


def task_rows(task):
    """Rows of one source, for the worker processes."""
    kind, source, name = task
    if kind == "weaver":
        return weaver_rows(source)
    return run_rows(source, name)


def collect(out):
    """The tables of every source that has been computed, Weaver files first."""
    order = {f"{file}.parquet": i for i, file in enumerate(common.FILES)}
    paths = sorted(
        out.glob("*.parquet"),
        key=lambda x: (order.get(x.name, len(order)), x.name),
    )
    return pd.concat([pd.read_parquet(x) for x in paths], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--files", nargs="*", default=common.FILES, help="Weaver files"
    )
    ap.add_argument("--run", help="run directory of the harness")
    ap.add_argument("--name", help="name of the run (default: run dir name)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes")
    ap.add_argument(
        "--summary",
        default=str(common.ROOT / "results_summary"),
        help="folder of the summary table",
    )
    a = ap.parse_args()
    out = common.out_dir(OUT)
    tasks = [("weaver", file, None) for file in a.files]
    if a.run:
        tasks.append(("run", a.run, a.name))
    with ProcessPoolExecutor(max_workers=max(a.jobs, 1)) as pool:
        for task, frame in zip(tasks, pool.map(task_rows, tasks)):
            source = frame.source.iloc[0]
            frame.to_parquet(out / f"{source}.parquet", index=False)
            print(f"{task[0]} {source}: {len(frame)} rows")
    table = collect(out)
    summary = Path(a.summary)
    summary.mkdir(parents=True, exist_ok=True)
    table.to_csv(summary / SUMMARY, index=False, float_format="%.6g")
    top = table[table.n == table.groupby("source").n.transform("max")]
    cols = ["source", "population", "panel", "n", "oracle", "blocked"]
    cols += ["blocked_indep", "rank_mean", "vote"]
    print(top[cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"wrote {len(table)} rows to {summary / SUMMARY}")


if __name__ == "__main__":
    main()
