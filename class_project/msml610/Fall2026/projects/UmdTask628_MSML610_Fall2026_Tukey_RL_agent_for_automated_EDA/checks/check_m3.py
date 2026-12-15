"""
Recompute the Milestone 3 headline and the decoder-only control from the
stored files, independently of the project's own analysis code.

What it checks:
- B1: from `results/m3/confirmatory.primary_per_seed.json` alone (5 trained
  seeds and the scripted rule on the same 600 sealed graphs of `T_main`), the
  mean score and mean target SHD of each side, their difference, the
  difference per seed, and a 95% bootstrap interval of the score difference
  (resample the 5 seeds with replacement, then the 600 graphs with
  replacement, 10,000 times; 2.5th and 97.5th percentiles)
- B1: the same quantities stored in `primary` of
  `results/m3/confirmatory.json`, and the numbers the README, the progress
  log and the example notebook print for them
- B2: in `results/m3/dev_bd.json` (decoder-only control) that `score_diff`
  equals `policy_score - reference_score` and the mean of
  `per_seed_score_diff`; its interval and the full recipe's
  (`results/m3/dev_main.json`) against the README and the progress log.
  The two development files store no per-graph values, so their intervals
  are read, not recomputed

Nothing is trained or evaluated; no sealed set is loaded. Only `json`, `os`,
`re` and `numpy` are used; nothing is imported from the project.

Run from the project folder, inside the project container:
> ./docker_cmd.sh "cd /git_root/$(git rev-parse --show-prefix) && \
    python checks/check_m3.py"

The expected values are the numbers the README states in "Preliminary
Results" (the two scores, their difference and interval, the target SHD, the
decoder-only control and the full recipe) and the difference of each seed,
recomputed from the same file on Nov 21, 2026. The last line says how many
of them were not reproduced.
"""

import json
import os
import re

import numpy as np

# The project folder is the parent of `checks/`.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Bootstrap settings: 10,000 resamples, fixed seed so a rerun prints the same.
N_BOOT = 10_000
BOOT_SEED = 628
# The stated values are rounded to 3 decimals (scores) or 2 (SHD).
TOL_SCORE = 0.0005
TOL_SHD = 0.005
# Bootstrap ends may differ from the stored ones by the resampling noise.
TOL_CI = 0.003
TOL_CI_SHD = 0.03
# Stored floats against a recomputation from the same per-seed values.
TOL_EXACT = 1e-9

# (group, passed) of every check, for the summary at the end.
_RESULTS = []


# #############################################################################
# Helpers
# #############################################################################


def _path(rel):
    return os.path.join(PROJECT_DIR, rel)


def _load(rel):
    with open(_path(rel)) as f:
        return json.load(f)


def _record(group, what, mine, expected, tol):
    """
    Compare one value and remember the outcome.

    :param group: which list the check belongs to, for the summary
    :param what: a short label printed in front of the values
    :param mine: the value this script computed or read
    :param expected: the value it is compared against
    :param tol: the largest accepted absolute difference
    :return: whether the two values agree
    """
    ok = abs(mine - expected) <= tol
    _RESULTS.append((group, ok))
    tag = "ok" if ok else "MISMATCH"
    print(
        f"  [{tag}] {what}: mine {mine:+.6f}, "
        f"expected {expected:+.6f} (tolerance {tol:g})"
    )
    return ok


def _record_flag(group, what, ok, detail=""):
    """
    Remember a check whose outcome is true or false.
    """
    _RESULTS.append((group, bool(ok)))
    tag = "ok" if ok else "MISMATCH"
    suffix = f": {detail}" if detail else ""
    print(f"  [{tag}] {what}{suffix}")
    return ok


def _normalized_text(rel):
    """
    Read a text file with whitespace collapsed to single spaces.

    In a `.py` notebook twin the comment markers at the start of each line
    are dropped first, so that a sentence wrapped over lines can be searched.
    """
    with open(_path(rel)) as f:
        lines = f.read().splitlines()
    if rel.endswith(".py"):
        # Drop a leading `#` and the one space after it.
        lines = [re.sub(r"^\s*#\s?", "", line) for line in lines]
    return re.sub(r"\s+", " ", " ".join(lines))


def _text_has(rel, phrase):
    ok = phrase in _normalized_text(rel)
    return _record_flag("text", f"{rel} says '{phrase}'", ok)


def _signed(x, nd=3):
    """
    Format a number with its sign, as the docs do: '+0.138', '-0.275'.
    """
    return f"{x:+.{nd}f}"


def _bootstrap_diff(policy, reference, n_boot, rng):
    """
    Bootstrap the mean policy-minus-reference difference.

    Each resample draws the seeds with replacement and the graphs with
    replacement; the same graphs are used for every drawn seed and for the
    reference, so the comparison stays paired by graph.

    :param policy: array (n_seeds, n_graphs)
    :param reference: array (n_graphs,)
    :param n_boot: number of resamples
    :param rng: numpy random generator
    :return: array (n_boot,) of resampled mean differences
    """
    n_seeds, n_graphs = policy.shape
    diff = policy - reference[None, :]
    # How often each seed and each graph is drawn in each resample.
    seed_p = np.full(n_seeds, 1 / n_seeds)
    graph_p = np.full(n_graphs, 1 / n_graphs)
    seed_counts = rng.multinomial(n_seeds, seed_p, size=n_boot)
    graph_counts = rng.multinomial(n_graphs, graph_p, size=n_boot)
    # The mean over the drawn (seed, graph) cells is a weighted sum of the
    # cells, with weights seed count x graph count.
    total = np.einsum("bs,sg,bg->b", seed_counts, diff, graph_counts)
    return total / (n_seeds * n_graphs)


# #############################################################################
# B1: the primary comparison
# #############################################################################


def _check_primary():
    print("B1. Milestone 3 primary result, from the per-seed file")
    per_seed = _load("results/m3/confirmatory.primary_per_seed.json")
    print(
        f"  set {per_seed['set']}, arm {per_seed['arm']}, reference "
        f"{per_seed['reference']['method']}, "
        f"{len(per_seed['policy'])} seeds, {len(per_seed['seeds'])} graphs"
    )
    seeds = per_seed["policy"]
    policy = np.array([s["score"] for s in seeds], dtype=float)
    policy_shd = np.array([s["shd_target"] for s in seeds], dtype=float)
    ref_scores = per_seed["reference"]["score"]
    reference = np.array(ref_scores, dtype=float)
    ref_shds = per_seed["reference"]["shd_target"]
    reference_shd = np.array(ref_shds, dtype=float)
    assert policy.shape == (5, 600), policy.shape
    assert reference.shape == (600,), reference.shape
    # Means over all seeds and graphs.
    pol, ref = policy.mean(), reference.mean()
    diff = pol - ref
    pol_shd, ref_shd = policy_shd.mean(), reference_shd.mean()
    per_seed_diff = policy.mean(axis=1) - ref
    per_seed_shd_diff = policy_shd.mean(axis=1) - ref_shd
    # The intervals, from one generator so a rerun prints the same.
    rng = np.random.default_rng(BOOT_SEED)
    boot = _bootstrap_diff(policy, reference, N_BOOT, rng)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    boot_shd = _bootstrap_diff(policy_shd, reference_shd, N_BOOT, rng)
    shd_lo, shd_hi = np.percentile(boot_shd, [2.5, 97.5])
    n_pos = int((per_seed_diff > 0).sum())
    print(
        f"  policy score {pol:.6f}, rule score {ref:.6f}, difference {diff:+.6f}"
    )
    print(
        f"  95% interval of the difference [{lo:+.6f}, {hi:+.6f}] "
        f"({N_BOOT} resamples)"
    )
    print(f"  target SHD: policy {pol_shd:.4f}, rule {ref_shd:.4f}")
    seed_txt = ", ".join(_signed(d, 4) for d in per_seed_diff)
    print(f"  difference per seed: {seed_txt}")
    print(f"  seeds with a positive score difference: {n_pos} of 5")
    shd_txt = ", ".join(_signed(d, 4) for d in per_seed_shd_diff)
    print(f"  (extra) SHD difference per seed: {shd_txt}")
    print(
        "  (extra) 95% interval of the SHD difference "
        f"[{shd_lo:+.4f}, {shd_hi:+.4f}]"
    )
    # The values the README states, and each seed's difference of Nov 21.
    print(" Against the expected values (README; per seed: Nov 21, 2026)")
    g = "expected"
    _record(g, "policy score", pol, -0.275, TOL_SCORE)
    _record(g, "rule score", ref, -0.413, TOL_SCORE)
    _record(g, "difference", diff, 0.138, TOL_SCORE)
    _record(g, "interval low", lo, 0.125, TOL_CI)
    _record(g, "interval high", hi, 0.151, TOL_CI)
    _record(g, "policy target SHD", pol_shd, 4.25, TOL_SHD)
    _record(g, "rule target SHD", ref_shd, 5.86, TOL_SHD)
    for i, expected in enumerate([0.134, 0.138, 0.139, 0.141, 0.138]):
        what = f"difference of seed {i}"
        _record(g, what, per_seed_diff[i], expected, TOL_SCORE)
    _record_flag(g, "all 5 seeds positive", n_pos == 5, f"{n_pos} of 5")
    # The stored primary result.
    print(" Against `primary` in results/m3/confirmatory.json")
    stored = _load("results/m3/confirmatory.json")["primary"]
    g = "stored"
    sizes = (stored["n_seeds"], stored["n_graphs"])
    _record_flag(
        g, "n_seeds and n_graphs", sizes == (5, 600), f"{sizes[0]}, {sizes[1]}"
    )
    _record(g, "policy_score", pol, stored["policy_score"], TOL_EXACT)
    _record(g, "reference_score", ref, stored["reference_score"], TOL_EXACT)
    _record(g, "score_diff", diff, stored["score_diff"], TOL_EXACT)
    s_lo, s_hi = stored["score_diff_ci"]
    _record(g, "score_diff_ci low", lo, s_lo, TOL_CI)
    _record(g, "score_diff_ci high", hi, s_hi, TOL_CI)
    stored_pol_shd = stored["policy_shd_target"]
    stored_ref_shd = stored["reference_shd_target"]
    _record(g, "policy_shd_target", pol_shd, stored_pol_shd, TOL_EXACT)
    _record(g, "reference_shd_target", ref_shd, stored_ref_shd, TOL_EXACT)
    shd_diff = pol_shd - ref_shd
    _record(g, "shd_diff", shd_diff, stored["shd_diff"], TOL_EXACT)
    stored_shd_lo, stored_shd_hi = stored["shd_diff_ci"]
    _record(g, "shd_diff_ci low", shd_lo, stored_shd_lo, TOL_CI_SHD)
    _record(g, "shd_diff_ci high", shd_hi, stored_shd_hi, TOL_CI_SHD)
    for i in range(5):
        stored_diff = stored["per_seed_score_diff"][i]
        stored_shd = stored["per_seed_shd_diff"][i]
        what = f"per_seed_score_diff[{i}]"
        _record(g, what, per_seed_diff[i], stored_diff, TOL_EXACT)
        what = f"per_seed_shd_diff[{i}]"
        _record(g, what, per_seed_shd_diff[i], stored_shd, TOL_EXACT)
    # A seed is favourable on both when it gains on the score and loses SHD.
    good = (per_seed_diff > 0) & (per_seed_shd_diff < 0)
    favourable = int(good.sum())
    stored_fav = stored["seeds_favourable_on_both"]
    _record_flag(
        g,
        "seeds_favourable_on_both",
        favourable == stored_fav,
        f"mine {favourable}, stored {stored_fav}",
    )
    pol_calls = np.mean([s["calls"] for s in seeds])
    ref_calls = np.mean(per_seed["reference"]["calls"])
    _record(g, "policy_calls", pol_calls, stored["policy_calls"], TOL_EXACT)
    stored_calls = stored["reference_calls"]
    _record(g, "reference_calls", ref_calls, stored_calls, TOL_EXACT)
    # The sentences that print the result, rounded as the docs round them.
    print(" Against the text (stored values, rounded as the docs round them)")
    p_txt = f"{stored['policy_score']:.3f}"
    r_txt = f"{stored['reference_score']:.3f}"
    d_txt = _signed(stored["score_diff"])
    ci_txt = f"[{s_lo:.3f}, {s_hi:.3f}]"
    shd_p_txt = f"{stored_pol_shd:.2f}"
    shd_r_txt = f"{stored_ref_shd:.2f}"
    _text_has(
        "README.md",
        f"score {p_txt} vs {r_txt} ({d_txt}, 95% CI {ci_txt}); "
        f"structural distance {shd_p_txt} vs {shd_r_txt}",
    )
    _text_has(
        "docs/07-progress.md",
        f"{p_txt} vs {r_txt}, {d_txt} {ci_txt}; SHD {shd_p_txt} vs {shd_r_txt}",
    )
    _text_has(
        "tukey.example.py",
        f"the policy scores {p_txt} against the rule's {r_txt} "
        f"({d_txt}, interval {ci_txt}) with SHD {shd_p_txt} against "
        f"{shd_r_txt} ({stored['shd_diff']:+.2f}), all 5 seeds favourable",
    )


# #############################################################################
# B2: the decoder-only control
# #############################################################################


def _check_decoder_only():
    print()
    print("B2. Decoder-only control, results/m3/dev_bd.json")
    bd = _load("results/m3/dev_bd.json")
    main = _load("results/m3/dev_main.json")
    print(
        f"  {bd['n_seeds']} seeds, {bd['n_graphs']} graphs, reference "
        f"{bd['reference']}; score_diff {bd['score_diff']:+.6f} "
        f"{bd['score_diff_ci']}"
    )
    # Internal consistency of the two development files.
    g = "stored"
    for name, res in (("dev_bd", bd), ("dev_main", main)):
        _record(
            g,
            f"{name} score_diff = policy_score - reference_score",
            res["policy_score"] - res["reference_score"],
            res["score_diff"],
            TOL_EXACT,
        )
        _record(
            g,
            f"{name} score_diff = mean of per_seed_score_diff",
            float(np.mean(res["per_seed_score_diff"])),
            res["score_diff"],
            TOL_EXACT,
        )
    # The two development runs use the same 600 validation graphs; the
    # rule's mean on them is a property of the graphs, so it must agree.
    _record(
        g,
        "same rule score in dev_bd and dev_main",
        bd["reference_score"],
        main["reference_score"],
        TOL_EXACT,
    )
    n_pos = sum(d > 0 for d in bd["per_seed_score_diff"])
    n_seeds = len(bd["per_seed_score_diff"])
    print(f"  dev_bd seeds with a positive difference: {n_pos} of {n_seeds}")
    # The development results the README states.
    print(" Against the expected values (README, Preliminary Results)")
    g = "expected"
    b_lo, b_hi = bd["score_diff_ci"]
    m_lo, m_hi = main["score_diff_ci"]
    _record(g, "decoder-only difference", bd["score_diff"], 0.137, TOL_SCORE)
    _record(g, "decoder-only interval low", b_lo, 0.124, TOL_SCORE)
    _record(g, "decoder-only interval high", b_hi, 0.150, TOL_SCORE)
    what = "full recipe difference (dev_main)"
    _record(g, what, main["score_diff"], 0.141, TOL_SCORE)
    # The sentences that print the result.
    print(" Against the text")
    bd_txt = f"{_signed(bd['score_diff'])} [{b_lo:.3f}, {b_hi:.3f}]"
    main_txt = f"{_signed(main['score_diff'])} [{m_lo:.3f}, {m_hi:.3f}]"
    _text_has(
        "README.md",
        f"{bd_txt} over the rule, against {main_txt} for the full recipe",
    )
    _text_has(
        "docs/07-progress.md",
        f"{bd_txt} over the rule on the same 600 validation graphs, "
        f"against {main_txt} for the full recipe",
    )
    _text_has("tukey.example.py", f"it reaches {_signed(bd['score_diff'])}")
    _text_has(
        "tukey.example.py",
        f"against {_signed(main['score_diff'])} for the main recipe",
    )


# #############################################################################
# Main
# #############################################################################


def _main():
    _check_primary()
    _check_decoder_only()
    print()
    groups = {
        "expected": "expected values (README; per seed: Nov 21, 2026)",
        "stored": "stored values (confirmatory, dev_bd, dev_main)",
        "text": "sentences of the README, progress log and notebook",
    }
    for key, label in groups.items():
        outcomes = [ok for grp, ok in _RESULTS if grp == key]
        n_bad = outcomes.count(False)
        print(f"{label}: {n_bad} of {len(outcomes)} not reproduced")
    expected = [ok for grp, ok in _RESULTS if grp == "expected"]
    n_bad = expected.count(False)
    print(f"Expected values not reproduced: {n_bad} of {len(expected)}")


if __name__ == "__main__":
    _main()
