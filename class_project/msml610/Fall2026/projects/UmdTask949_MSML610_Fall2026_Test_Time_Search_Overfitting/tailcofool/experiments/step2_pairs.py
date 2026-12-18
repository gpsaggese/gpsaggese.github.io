"""Selection, within-class permutations and held-out prediction for verifier pairs."""

import argparse
import ctypes
import functools
import operator
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..metrics import bon, cofool, ranks
from . import common, h2_mechanism, h4_selection

NS = (4, 8, 16, 25)
CONDITIONS = ("wrong", "correct", "both")
SEED = 949


def load_pairs(file):
    d = common.load(file)
    pool = h4_selection.pool_indices(d["names"], d["meta"])
    meta = d["meta"].iloc[pool].copy()
    if not meta.group.is_unique:
        raise ValueError("Expected one channel per group")
    names = meta.index.to_numpy()
    roles = meta.role.to_numpy()
    roots = np.array(
        [
            h2_mechanism.lineage_root(r.group, r.rm_parent)
            for r in meta.itertuples()
        ]
    )
    left, right = np.triu_indices(len(pool), k=1)
    kind = np.where(
        roles[left] == roles[right], roles[left] + "-" + roles[right], "orm-prm"
    )
    pairs = pd.DataFrame(
        {
            "file": file,
            "a": names[left],
            "b": names[right],
            "kind": kind,
            "root_a": roots[left],
            "root_b": roots[right],
        }
    )
    scores = d["S"][:, :, pool]
    groups = common.prompt_groups(d["problem_ids"])
    return scores, d["correct"], groups, meta, left, right, pairs


class Curve:
    """Optional counting sort for large runs. Standard Python estimator is the reference."""

    def __init__(self, m, native=False):
        self.m = m
        self.cdf = np.vstack(
            [np.zeros(len(NS)), bon.subset_weights(m, NS).cumsum(axis=1).T]
        ).copy(order="C")
        self.fn = None
        if native:
            with tempfile.TemporaryDirectory() as tmp:
                lib = Path(tmp) / "curve.so"
                src = Path(__file__).with_name("_rank_curve.c")
                subprocess.run(
                    [
                        "cc",
                        "-std=c99",
                        "-O3",
                        "-shared",
                        "-fPIC",
                        str(src),
                        "-o",
                        str(lib),
                    ],
                    check=True,
                )
                self.fn = ctypes.CDLL(str(lib)).rank_curve
                ptr = np.ctypeslib.ndpointer
                self.fn.argtypes = [ctypes.c_int] * 3 + [
                    ptr(t, flags="C_CONTIGUOUS")
                    for t in (np.int16, np.uint8, np.float64, np.float64)
                ]
                self.fn.restype = ctypes.c_int

    def __call__(self, score, correct):
        if (
            score.shape != correct.shape
            or score.ndim != 2
            or score.shape[1] != self.m
        ):
            raise ValueError("Expected aligned score and label matrices")
        if self.fn is None:
            return bon.bon_accuracy(score, correct, NS)
        if score.dtype != np.int16 or self.m > 8191:
            raise ValueError("Native path expects doubled integer midrank sums")
        out = np.zeros((len(score), len(NS)))
        status = self.fn(
            len(score),
            self.m,
            len(NS),
            np.ascontiguousarray(score),
            np.ascontiguousarray(correct, dtype=np.uint8),
            self.cdf,
            out,
        )
        if status:
            raise ValueError(f"Counting sort returned error {status}")
        return out


def permutations(c, rng):
    """Uniformly permute each class separately. Both partial moves share this draw."""
    order = np.argsort(c, axis=1, kind="stable")
    slots = np.argsort(order, axis=1)
    perm = np.argsort(c + rng.random(c.shape), axis=1)
    return np.take_along_axis(perm, slots, axis=1)


def modified(b, c, perm):
    moved = np.take_along_axis(b, perm, axis=-1)
    return np.where(c, b, moved), np.where(c, moved, b), moved


def intervals(w, values):
    flat = values.reshape(w.shape[1], -1)
    return np.percentile(w @ flat, [2.5, 97.5], axis=0).reshape(
        (2,) + values.shape[1:]
    )


def shuffle(file, data, w, out, reps=50, native=False):
    scores, c, _groups, _meta, left, right, pairs = data
    _p, m = c.shape
    rng = np.random.default_rng(SEED)
    rank = np.moveaxis(
        (rankdata(scores, axis=1) * 2).astype(np.int16), 2, 0
    ).copy()
    curve = Curve(m, native)
    # Common draws preserve the covariance of comparisons among overlapping pairs.
    perms = [permutations(c, rng) for _ in range(reps)]
    orig = np.stack(
        [curve(rank[i] + rank[j], c) for i, j in zip(left, right)], axis=1
    )
    delta = np.zeros(orig.shape + (3,))
    trials = np.empty((reps,) + delta.shape[1:])
    for r, perm in enumerate(perms):
        for z, b in enumerate(modified(rank, c, perm[None])):
            for k, (i, j) in enumerate(zip(left, right)):
                change = 100 * (curve(rank[i] + b[j], c) - orig[:, k])
                delta[:, k, :, z] += change / reps
                trials[r, k, :, z] = change.mean(axis=0)
    group_rows = []
    for kind, sub in pairs.groupby("kind"):
        ix = sub.index.to_numpy()
        avg = delta[:, ix].mean(axis=1)
        lo, hi = intervals(w, avg)
        mc = trials[:, ix].mean(axis=1).std(axis=0, ddof=1) / np.sqrt(reps)
        for t, n in enumerate(NS):
            effects = delta[:, ix, t].mean(axis=0)
            row = {
                "file": file,
                "kind": kind,
                "n": n,
                "pairs": len(ix),
                "original": orig[:, ix, t].mean(),
                "opposing": int(
                    ((effects[:, 0] > 0) & (effects[:, 1] < 0)).sum()
                ),
            }
            for z, name in enumerate(CONDITIONS):
                row.update(
                    {
                        name: avg[:, t, z].mean(),
                        name + "_lo": lo[t, z],
                        name + "_hi": hi[t, z],
                        name + "_mc_se": mc[t, z],
                    }
                )
            group_rows.append(row)
    lo, hi = intervals(w, delta)
    mc = trials.std(axis=0, ddof=1) / np.sqrt(reps)
    frames = []
    for t, n in enumerate(NS):
        frame = pairs.assign(n=n, original=orig[:, :, t].mean(axis=0))
        for z, name in enumerate(CONDITIONS):
            frame[name] = delta[:, :, t, z].mean(axis=0)
            frame[name + "_lo"] = lo[:, t, z]
            frame[name + "_hi"] = hi[:, t, z]
            frame[name + "_mc_se"] = mc[:, t, z]
        frames.append(frame)
    save(out, file, "shuffle", pd.concat(frames))
    save(out, file, "shuffle_groups", pd.DataFrame(group_rows))
    return orig[:, :, -1]


def save(out, file, stem, df):
    df.to_parquet(out / f"{file}_{stem}.parquet", index=False)


def endorsements(s, c):
    """Batch x draws x candidate x verifier. Integrate selector ties and random controls exactly."""
    wrong = ~c[..., None]
    top = s == s.max(axis=2, keepdims=True)
    chosen = (
        (top / top.sum(axis=2, keepdims=True))
        * wrong
        * c.any(axis=2)[:, :, None, None]
    )
    event = chosen.sum(axis=2)
    best = np.where(wrong, -np.inf, s).max(axis=2, keepdims=True)
    batch, _draws, _n, k = s.shape
    result = [event.sum(axis=1)]
    for endorsed in (s > best, s >= best):
        fooled = (endorsed & wrong).astype(float)
        ctrl = fooled.sum(axis=2) / np.maximum(1, wrong.sum(axis=2))
        picked = chosen.reshape(batch, -1, k).transpose(
            0, 2, 1
        ) @ fooled.reshape(batch, -1, k)
        random = event.transpose(0, 2, 1) @ ctrl
        result.extend([picked, random])
    return result


def local_changes(s, c, left, right, rng):
    """One independent permutation of each class per sampled subset of 25."""
    b, r, m, k = s.shape
    ranked = (2 * rankdata(s, axis=2)).astype(np.int16).reshape(-1, m, k)
    y = c.reshape(-1, m)
    perm = permutations(y, rng)
    moved = np.take_along_axis(ranked, perm[..., None], axis=1)
    acc = []
    for alt in (
        ranked,
        np.where(y[..., None], ranked, moved),
        np.where(y[..., None], moved, ranked),
        moved,
    ):
        # Put candidates last to reduce across contiguous memory.
        score = (ranked[:, :, left] + alt[:, :, right]).transpose(2, 0, 1)
        top = score == score.max(axis=2, keepdims=True)
        hits = (top & y).sum(axis=2) / top.sum(axis=2)
        acc.append(hits.reshape(len(left), b, r).transpose(1, 2, 0))
    return np.stack(acc, axis=-1)


def picks(file, data, w, out, draws=128):
    scores, c, groups, meta, left, right, pairs = data
    p, m, k = scores.shape
    a, b = np.where(~np.eye(k, dtype=bool))
    roles = meta.role.to_numpy()
    directed = pd.DataFrame(
        {
            "file": file,
            "selector": meta.index.to_numpy()[a],
            "evaluator": meta.index.to_numpy()[b],
            "kind": roles[a] + "-" + roles[b],
        }
    )
    frames, summaries = [], []
    seed, local_seed = (
        np.random.default_rng(SEED),
        np.random.default_rng(SEED + 2),
    )
    for n in NS:
        chunks = []
        local_means = []
        mc = np.zeros((draws, len(left), 4))
        for start in range(0, p, 8):
            row = np.arange(start, min(p, start + 8))[:, None, None]
            idx = np.argpartition(
                seed.random((len(row), draws, m)), n - 1, axis=2
            )[:, :, :n]
            s, labels = scores[row, idx], c[row, idx]
            chunks.append(endorsements(s, labels))
            if n == 25:
                local = local_changes(s, labels, left, right, local_seed)
                mc += local.sum(axis=0) / p
                local_means.append(local.mean(axis=1))
        if n == 25:
            avg = np.concatenate(local_means)
            changes = 100 * (avg[:, :, 1:] - avg[:, :, :1])
            lo, hi = intervals(w, changes)
            se = (
                100
                * (mc[:, :, 1:] - mc[:, :, :1]).std(axis=0, ddof=1)
                / np.sqrt(draws)
            )
            frame = pairs.assign(n=n, original=avg[:, :, 0].mean(axis=0))
            for z, name in enumerate(CONDITIONS):
                frame[name] = changes[:, :, z].mean(axis=0)
                frame[name + "_lo"], frame[name + "_hi"] = lo[:, z], hi[:, z]
                frame[name + "_mc_se"] = se[:, z]
            save(out, file, "subset", frame)
        count, sel, ctrl, sel_ge, ctrl_ge = [
            np.concatenate(block) for block in zip(*chunks)
        ]
        support = np.zeros((groups.max() + 1, k))
        np.add.at(support, groups, count)
        den = count.sum(axis=0)[a]
        eligible = (support > 0).sum(axis=0)[a]
        base = directed.assign(
            n=n,
            event_rate=den / (p * draws),
            prompts=eligible,
            low_support=eligible < 20,
        )
        den_boot = (w @ count)[:, a]
        for tie, pos, neg in [
            ("strict", sel, ctrl),
            ("inclusive", sel_ge, ctrl_ge),
        ]:
            num, ref = pos[:, a, b], neg[:, a, b]
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = 100 * (w @ (num - ref)) / den_boot
                gap = 100 * (num - ref).sum(axis=0) / den
                lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
                frame = base.assign(
                    tie=tie,
                    selected=num.sum(axis=0) / den,
                    random=ref.sum(axis=0) / den,
                    gap_pp=gap,
                    lo=lo,
                    hi=hi,
                )
            frames.append(frame)
            for kind, sub in frame.groupby("kind"):
                idx = sub.index.to_numpy()
                lower, upper = np.nanpercentile(
                    boot[:, idx].mean(axis=1), [2.5, 97.5]
                )
                summaries.append(
                    {
                        "file": file,
                        "n": n,
                        "tie": tie,
                        "kind": kind,
                        "pairs": len(sub),
                        "low_support": int(sub.low_support.sum()),
                        "event_rate": sub.event_rate.mean(),
                        "selected": sub.selected.mean(),
                        "random": sub.random.mean(),
                        "gap_pp": sub.gap_pp.mean(),
                        "lo": lower,
                        "hi": upper,
                        "positive": int((sub.gap_pp > 0).sum()),
                    }
                )
    save(out, file, "picks", pd.concat(frames))
    save(out, file, "pick_groups", pd.DataFrame(summaries))


CONTROLS = [
    "member_mean",
    "member_gap",
    "mixed",
    "both_prm",
    "same_lineage",
    "rho_all",
    "rho_wrong",
    "rho_correct",
]
MODELS = {
    "base": [],
    "wrong": ["wrong_upper"],
    "correct": ["correct_upper"],
    "both": ["wrong_upper", "correct_upper"],
    "lower": ["wrong_lower", "correct_lower"],
    "wrong_low": ["wrong_upper", "correct_lower"],
    "gauss": ["wrong_gauss", "correct_gauss"],
    "wrong_gauss": ["wrong_upper", "correct_gauss"],
}


def problem_stats(scores, labels, left, right):
    """Per-row statistics. No observation is shared across calibration, fit and evaluation folds."""
    full = rankdata(scores, axis=1)
    single = np.stack(
        [
            bon.bon_accuracy(col, labels, [25])[:, 0]
            for col in scores.transpose(2, 0, 1)
        ],
        axis=1,
    )
    acc = np.stack(
        [
            bon.bon_accuracy(full[:, :, i] + full[:, :, j], labels, [25])[:, 0]
            for i, j in zip(left, right)
        ],
        axis=1,
    )

    def moments(z):
        z = np.nan_to_num(z)
        return (z.transpose(0, 2, 1) @ z)[:, left, right], (z**2).sum(axis=1)

    features = {"all": moments(full - (full.shape[1] + 1) / 2)}
    info = ranks.informative(labels)
    for name, ok in [("wrong", ~labels), ("correct", labels)]:
        mask = ok & info[:, None]
        u = ranks.percentiles(scores, mask)
        z = ranks.normal_scores(u)
        # Center per row to account for ties on the normal-score scale.
        m = mask.sum(axis=1)
        center = np.nansum(z, axis=1) / np.maximum(m[:, None], 1)
        features[name] = moments(z - center[:, None, :])
        for side, hits in [("upper", u > 0.75), ("lower", u < 0.25)]:
            x = hits.astype(float)
            joint = (x.transpose(0, 2, 1) @ x)[:, left, right]
            counts = x.sum(axis=1)
            features[name + "_" + side] = joint, counts, m
    return single, acc, features


def class_lift(stats, mask, left, right, rho=None):
    joint, counts, m = (v[mask] for v in stats)
    a, b = counts[:, left], counts[:, right]
    n = np.maximum(m[:, None], 1)
    expected = (a * b / n).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lift = joint.sum(axis=0) / expected
    if rho is None:
        return lift, expected, None
    # Continuous copula approximation at each row's realized tail rates.
    # Zero margins have exactly zero intersection probability.
    from scipy.special import ndtri

    h = -ndtri(np.clip(a / n, 1e-12, 1 - 1e-12))
    k = -ndtri(np.clip(b / n, 1e-12, 1 - 1e-12))
    prob = cofool.gaussian_upper_orthant(rho[None, :], h, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        gauss = np.where((a * b) > 0, n * prob, 0).sum(axis=0) / expected
    return lift, expected, gauss


def calibration_frame(pairs, left, right, stats, mask):
    single, _, features = stats
    quality = single[mask].mean(axis=0)
    a, b = quality[left], quality[right]
    frame = pairs.assign(
        member_mean=(a + b) / 2,
        member_gap=np.abs(a - b),
        mixed=(pairs.kind == "orm-prm").astype(float),
        both_prm=(pairs.kind == "prm-prm").astype(float),
        same_lineage=(pairs.root_a == pairs.root_b).astype(float),
    )
    for name in ("all", "wrong", "correct"):
        xy, xx = features[name]
        sums = xx[mask].sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = xy[mask].sum(axis=0) / np.sqrt(sums[left] * sums[right])
        frame["rho_" + name] = rho
        if name == "all":
            continue
        for side in ("upper", "lower"):
            key = name + "_" + side
            lift, expected, gauss = class_lift(
                features[key],
                mask,
                left,
                right,
                rho if side == "upper" else None,
            )
            frame[key] = lift
            frame[key + "_expected"] = expected
            if gauss is not None:
                frame[name + "_gauss"] = gauss
    fields = CONTROLS + sorted(
        set(functools.reduce(operator.iadd, MODELS.values(), []))
    )
    eligible = np.isfinite(frame[fields]).all(axis=1) & (
        frame.filter(regex="_expected$") >= 5
    ).all(axis=1)
    frame["eligible"] = eligible
    return frame, np.where(a >= b, left, right)


def ridge(X, y, train, test):
    """Train-only scaling. Fixed unit penalty, intercept free."""
    mean = X[train].mean(axis=0)
    sd = X[train].std(axis=0)
    x = (X - mean) / np.where(sd > 1e-10, sd, 1)
    yt = y[train]
    beta = np.linalg.solve(
        x[train].T @ x[train] + np.eye(x.shape[1]), x[train].T @ (yt - yt.mean())
    )
    return yt.mean() + x[test] @ beta


def split_masks(groups, repeat):
    folds = np.array_split(
        np.random.default_rng(SEED + repeat).permutation(np.unique(groups)), 3
    )
    flags = [np.isin(groups, ids) for ids in folds]
    for i in range(3):
        yield flags[i], flags[(i + 1) % 3], flags[(i + 2) % 3]


def lineage_folds(frame):
    a, b = frame.root_a.to_numpy(), frame.root_b.to_numpy()
    for root in np.union1d(a, b):
        incident = (a == root) | (b == root)
        yield root, ~incident, incident


def predict(file, data, out):
    scores, labels, groups, meta, left, right, pairs = data
    stats = problem_stats(scores, labels, left, right)
    single, acc, _ = stats
    heldout, lineage, coverage = [], [], []
    for repeat in range(5):
        for fold, (cal, fit, test) in enumerate(split_masks(groups, repeat)):
            frame, best = calibration_frame(pairs, left, right, stats, cal)
            frame["chosen"] = meta.index.to_numpy()[best]
            frame["gain_cal"] = 100 * (acc[cal] - single[cal][:, best]).mean(
                axis=0
            )
            frame["gain_fit"] = 100 * (acc[fit] - single[fit][:, best]).mean(
                axis=0
            )
            frame["gain_test"] = 100 * (acc[test] - single[test][:, best]).mean(
                axis=0
            )
            frame["ae_direct"] = np.abs(frame.gain_test - frame.gain_cal)
            frame["repeat"], frame["fold"] = repeat, fold
            coverage.append(
                {
                    "file": file,
                    "repeat": repeat,
                    "fold": fold,
                    "total": len(frame),
                    "eligible": int(frame.eligible.sum()),
                    "calibration": int(cal.sum()),
                    "fit": int(fit.sum()),
                    "test": int(test.sum()),
                }
            )
            frame = frame[frame.eligible].copy()
            target = frame.gain_fit.to_numpy()
            pred = np.zeros((len(frame), len(MODELS)))
            count = np.zeros(len(frame))
            matrices = [
                frame[CONTROLS + cols].to_numpy(float)
                for cols in MODELS.values()
            ]
            for root, train, evaluate in lineage_folds(frame):
                if train.sum() < 2:
                    raise ValueError(
                        "Insufficient training pairs for held-out lineage"
                    )
                values = np.column_stack(
                    [ridge(x, target, train, evaluate) for x in matrices]
                )
                pred[evaluate] += values
                count[evaluate] += 1
                errors = np.abs(
                    values - frame.gain_test.to_numpy()[evaluate, None]
                )
                lineage.append(
                    dict(
                        file=file,
                        repeat=repeat,
                        fold=fold,
                        root=root,
                        train=train.sum(),
                        pairs=evaluate.sum(),
                        **dict(zip(MODELS, errors.mean(axis=0))),
                    )
                )
            if not np.all(count > 0):
                raise ValueError("Missing held-out predictions")
            for key, values in zip(MODELS, (pred / count[:, None]).T):
                frame["pred_" + key] = values
                frame["ae_" + key] = np.abs(values - frame.gain_test)
            heldout.append(frame)
    save(out, file, "predictions", pd.concat(heldout))
    save(out, file, "lineages", pd.DataFrame(lineage))
    save(out, file, "coverage", pd.DataFrame(coverage))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--file", nargs="+", choices=common.FILES, default=common.FILES
    )
    ap.add_argument(
        "--native",
        action="store_true",
        help="Compile optional counting sort using cc",
    )
    ap.add_argument("--out", default="step2_pairs")
    ap.add_argument(
        "--stage", choices=["all", "shuffle", "picks", "predict"], default="all"
    )
    args = ap.parse_args()
    out = common.out_dir(args.out)
    for file in args.file:
        data = load_pairs(file)
        groups = data[2]
        w = common.prompt_weights(groups, 1000, SEED + 1) / len(groups)
        if args.stage in ("all", "shuffle"):
            shuffle(file, data, w, out, native=args.native)
        if args.stage in ("all", "picks"):
            picks(file, data, w, out)
        if args.stage in ("all", "predict"):
            predict(file, data, out)
        print(file, args.stage, flush=True)


if __name__ == "__main__":
    main()
