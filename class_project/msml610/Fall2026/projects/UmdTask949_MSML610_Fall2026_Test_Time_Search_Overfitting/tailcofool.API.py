# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Can more attempts make an AI less accurate?
#
# - An AI student can try a problem 100 times. A teacher has to hand in just one
#   solution. How many attempts would you pay for?
# - The pedagogical arc of the `tailcofool` API
#   - Give two of five simulated teachers the same blind spot
#   - Check whether we can detect it from their grades
#   - Pair up the teachers and move grades between answers to see what changes
# - Run the cells in order on a CPU. The simulation has a fixed seed and needs no
#   downloads
#   - Run through Cell 1.3 in JupyterLab for the live slider. The saved view shows
#     the starting point
#   - Expand folded headings for calculations and source links
#   - See [the example notebook](tailcofool.example.ipynb) for real scores

# %%
# %load_ext autoreload
# %autoreload 2

import logging
import warnings

import numpy as np
import pandas as pd
import tailcofool.aggregators as taggreg
import tailcofool.metrics.bon as tmbon
import tailcofool.metrics.cofool as tmcofool
import tailcofool.metrics.ranks as tmranks

# %%
import tailcofool_utils as utils

import helpers.hnotebook as hnotebook

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## Library Overview
#
# - **What problem it solves**
#   - A generator writes $N$ solutions. A verifier grades each one. Choosing the
#     highest grade is called **best-of-N selection**
#   - The answer key lets us separate two questions. Did the student get it right
#     anywhere? Did the teacher find it?
# - **Key abstraction**
#   - `scores[problem, answer, teacher]` holds the grades
#   - `correct[problem, answer]` holds the answer key, shared by all teachers
# - **Mental model**
#
# | Function | Question | Result |
# | :--- | :--- | :--- |
# | `ranks.percentiles` | Where does each answer rank? | Comparable grades |
# | `bon.pass_at_n` | Was a right answer available? | Chance of success with a perfect teacher |
# | `bon.bon_accuracy` | Did our teacher pick one? | Chance of a correct pick |
# | `ranks.wrong_only_percentiles` | Which mistakes look convincing? | Ranks among mistakes |
# | `cofool.tail_counts` | How often do shortlists overlap? | Counts per problem |
# | `cofool.pair_atlas` | Is the overlap surprising? | Comparisons for each pair |
# | `aggregators.rank_mean` | What would a team choose? | One combined score per answer |
#
# - **Key classes**
#   - The package uses functions on arrays. No model object or training setup is
#     required
#   - The first three modules live in `tailcofool.metrics`. Team rules live in
#     `tailcofool.aggregators`

# %% [markdown]
# # Part 1: How many attempts would you buy?
#
# - Imagine a teacher who loves a long string of equations, even when the
#   arithmetic is wrong
# - A larger pile gives the student more chances to get it right. It also gives
#   the teacher more chances to see something impressive and wrong

# %% [markdown]
# ## Cell 1.1: Meet the five teachers
#
# - We simulate 200 problems with 100 answers each. Every answer has a 40% chance
#   of being correct
# - A right answer earns one extra point. Random grading errors make the choice
#   imperfect
#
# | Teacher | What we put in the simulation |
# | :--- | :--- |
# | `base` | Ordinary random grading errors |
# | `shared_noise` | Similar errors to `base` (correlation 0.8) |
# | `independent` | Equally noisy grades with independent errors |
# | `trap_a` and `trap_b` | Both add 2.5 points to the same randomly flagged 8% of mistakes, on average |
#
# - The equations are a story. A random flag creates the blind spot here
# - **Predict** whether you can spot the two vulnerable teachers from their
#   average grades alone

# %%
# Build the scores, the labels, and the names of the verifiers.
scores, correct, names = utils.api_cell1_1_make_scores()
print("scores.shape=", scores.shape)
print("correct.shape=", correct.shape)
print("names=", names)
# Outcome: 200 problems, 100 candidates per problem, 5 verifiers.

# %%
# Compare the mean score of the correct and of the wrong answers.
mean_scores = pd.DataFrame(
    {
        "correct answers": scores[correct].mean(axis=0),
        "wrong answers": scores[~correct].mean(axis=0),
    },
    index=names,
)
display(mean_scores.round(2))
# Outcome: every teacher gives correct answers a higher mean score.

# %% [markdown]
# - Even the two vulnerable teachers look capable on average. Watch what happens
#   when we pick only their single highest grade

# %% [markdown]
# ## Cell 1.2: How do you compare a grade out of 10 with one out of 100?
#
# - Compare each solution with the other attempts at the same problem
#   - A teacher's favorite receives the highest percentile regardless of the units
#   - With $M$ answers we divide the rank, counting up from the lowest score, by
#     $M+1$. Ties share their average rank

# %%
# Convert the scores into within-problem percentiles.
pct = tmranks.percentiles(scores)
print("pct.shape=", pct.shape)
print("pct.min()=", round(float(pct.min()), 4))
print("pct.max()=", round(float(pct.max()), 4))
# Outcome: the percentiles go from 1/101 to 100/101 for every verifier.

# %% [markdown]
# ## Cell 1.3: Could you make the student look worse by giving them more tries?
#
# **Goal**
# - Give `base` and `trap_a` the same pool of solutions. A draw is a random set of
#   attempts from this pool
# - **Predict** what happens to each teacher if the student gets 100 attempts
#   instead of eight

# %% [markdown]
# **Description**
# - Inputs
#   - `scores` and `correct` come from Cell 1.1
#   - `N` sets how many attempts the teacher sees, from 1 to 100
#
# - Panels
#   - `Simulation` compares a perfect teacher with Base and Trap A
#   - `Comments` gives the share of draws where Trap A misses a right answer

# %%
# Change the number of solutions the teacher sees.
display(utils.api_cell1_3_try_budget(scores, correct, figsize=(10.5, 3.1)))
# Outcome: the gap measures how often a right answer gets discarded.

# %% [markdown]
# **Guided usage**
# - Set `N` to 1
#   - All three rows agree. A teacher with only one option has no choice
# - Compare 8 with 100
#   - Trap A falls from about 59% to 29% while Base rises from 72% to 86%
#   - A correct solution is available almost every time at both budgets
# - Try 25. The cost of extra attempts depends on who chooses the winner

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### How the demonstration works

# %% [markdown]
# **Implementation** `api_cell1_3_try_budget(scores, correct, figsize)`
# - `pass_at_n` counts the chance that at least one solution is right
# - `bon_accuracy` averages the winner's correctness over all subsets of size $N$.
#   Subtracting it from availability gives the missed share of all draws

# %%
# Inspect the function behind the activity.
utils.print_obj_info(utils.api_cell1_3_try_budget)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ### Check all five teachers
#
# - Each row below uses the same budget for every teacher
# - `pass@N` is the best any selector could do given those answers. Read 0.4 as
#   40%
# - These are exact averages for this finite pool of answers. A new pool could
#   give a different curve

# %%
# Compute the accuracy of each verifier on a grid of sample counts.
ns = [1, 2, 4, 8, 16, 25, 50, 100]
acc_df = pd.DataFrame(
    {
        name: tmbon.bon_accuracy(scores[:, :, k], correct, ns).mean(axis=0)
        for k, name in enumerate(names)
    },
    index=pd.Index(ns, name="N"),
)
# Add the probability that a correct answer is among the samples.
acc_df["pass@N"] = tmbon.pass_at_n(correct, ns).mean(axis=0)
display(acc_df.round(3))
# Outcome: one row per budget, including the perfect selector.

# %% [markdown]
# ## Cell 1.4: Where does each teacher peak?
#
# **Goal**
# - Look for the point where extra attempts start to hurt. Is that point the same
#   for everyone?

# %% [markdown]
# **Description**
# - Inputs
#   - `acc_df` holds the accuracy of every teacher at each budget in Cell 1.3
#
# - Panels
#   - `Best-of-N accuracy` marks the best tested budget for each teacher with a
#     star. The dotted line shows availability

# %%
# Plot the accuracy of each verifier against the sample count.
utils.api_cell1_4_plot_bon_curves(acc_df)
# Outcome: each star marks a best budget on the tested grid.

# %% [markdown]
# **Guided usage**
# - Trace the two trap curves to the right of their stars at eight attempts
#   - More chances to produce a high-scoring mistake make both curves fall
# - Follow the other three curves to 100
#   - Each improves. Eight is the peak for these particular traps on this grid.
#     The best budget can change with the grader
# - Ask whether the two vulnerable teachers are fooled by the very same answers.
#   Accuracy alone cannot tell us

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### How the figure works

# %% [markdown]
# **Implementation** `api_cell1_4_plot_bon_curves(acc_df, oracle_col, figsize)`
# - `sns.lineplot` draws each teacher's accuracy against the sample count
# - The function marks each maximum and draws the oracle as a dotted line

# %%
# Show the interface of the plotting function.
utils.print_obj_info(utils.api_cell1_4_plot_bon_curves)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# # Part 2: Do the teachers fall for the same mistakes?
#
# - Two teachers might each miss half the problems. They might miss the same half
#   or different halves
# - We can look even closer. For a single problem, which wrong solutions would
#   each teacher put on the shortlist?

# %% [markdown]
# ## Cell 2.1: Remove the right answers for a moment
#
# - Imagine a pile containing only wrong solutions. A high grade now identifies a
#   convincing mistake
# - Keep problems with both right and wrong answers. Rank the mistakes separately
#   for each teacher
#   - `NaN` marks the right answers we set aside. We still use them to measure
#     accuracy later

# %%
# Keep the problems that have both correct and wrong answers.
is_informative = tmranks.informative(correct)
print("is_informative.sum()=", is_informative.sum())
# Rank the scores among the wrong answers of each problem.
wrong_pct = tmranks.wrong_only_percentiles(
    scores[is_informative], correct[is_informative]
)
print("wrong_pct.shape=", wrong_pct.shape)
print("share of NaN=", round(float(np.isnan(wrong_pct).mean()), 3))
# Outcome: all 200 problems contain both kinds of answers.

# %% [markdown]
# ## Cell 2.2: What would two independent shortlists share?
#
# - Suppose each teacher circles 10 of 100 mistakes. With independent lists, each
#   of the first teacher's 10 has a one-in-ten chance of appearing on the second
#   list
#   - Expect one shared mistake on average. Six shared mistakes would give a
#     **lift** of six
# - The highest-graded mistakes form the **upper tail**. When both teachers favor
#   the same mistakes, we call it **co-fooling**. We compare the top 10% here
# - **Predict** which pair shares more favorites, the generally similar teachers
#   or the two with the same trap

# %%
# Count the wrong answers in the top 10% of each verifier and of each pair.
tail, joint = tmcofool.tail_counts(wrong_pct, qs=[0.9])
print("tail.shape=", tail.shape)
print("joint.shape=", joint.shape)
# Outcome: one count per problem and verifier, and one per problem and pair.

# %%
# Count the wrong answers scored by both verifiers of a pair.
_, _, n_both = tmcofool.cross_moments(tmranks.normal_scores(wrong_pct))
# Compute the joint count expected under independent rankings.
expected = tmcofool.independence_expectation(tail, n_both)
# Divide the observed joint count by the expected one.
lift = joint.sum(axis=0)[:, :, 0] / expected.sum(axis=0)[:, :, 0]
lift_df = pd.DataFrame(lift, index=names, columns=names)
display(lift_df.round(2))
# Outcome: each off-diagonal entry compares two different teachers.

# %% [markdown]
# - Read across the `base` row. The independent teacher is near one, but
#   `shared_noise` is near six
# - The trap pair shares about five times the chance level. The generally similar
#   pair shares even more. Which observation is more surprising?

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### How the chance baseline handles different class sizes

# %% [markdown]
# - With $m$ mistakes and two lists of sizes $a$ and $b$, the expected overlap is
#   $ab/m$
# - Add the observed counts across problems and divide by the sum of their
#   expected counts. This respects rounding on short lists
# - The diagonal compares a teacher with itself. It gives the identical-list
#   reference

# %% [markdown]
# ## Cell 2.3: Which pair shares more mistakes than its grading habits predict?
#
# - Two teachers who agree on almost every grade will naturally circle many of the
#   same mistakes
# - Make a reference pair with similar overall agreement, using a statistical
#   model called a **Gaussian copula**
# - Look at `lam`, the fraction of the first shortlist shared by the second.
#   Compare it with `lam_gauss_matched`, the reference prediction

# %%
# Compute the statistics of every ordered pair at the 90% level.
atlas = tmcofool.pair_atlas(
    wrong_pct, names, qs=[0.9], n_boot=200, rng=np.random.default_rng(0)
)
print("atlas.shape=", atlas.shape)
# Outcome: one row per ordered pair of verifiers.

# %%
# Show 3 pairs: shared noise, independent noise, and shared blind spot.
columns = [
    "selector",
    "evaluator",
    "lam",
    "lift_ind",
    "rho_z",
    "lam_gauss_matched",
    "excess_matched",
    "excess_matched_lo",
    "excess_matched_hi",
]
shown_pairs = ["base, shared_noise", "base, independent", "trap_a, trap_b"]
is_shown = (atlas["selector"] + ", " + atlas["evaluator"]).isin(shown_pairs)
display(atlas.loc[is_shown, columns].round(3))
# Outcome: the excess is the observed overlap minus the benchmark.

# %% [markdown]
# - For the generally similar teachers the model predicts 53% overlap. We see
#   about 54%
# - For the trap pair it predicts 16%. We see 45%
#   - The trap pair has the smaller lift, yet it stands out much more once we
#     account for ordinary similarity
# - We know the source here because we put the trap in. In real data an excess by
#   itself cannot identify its cause

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### How to read the remaining columns

# %% [markdown]
# - `rho_z` is the correlation after converting the wrong-answer ranks to normal
#   scores
# - The simulation matches this correlation and the list sizes for each problem
# - `excess_matched_lo` and `excess_matched_hi` bound a 95% interval. We resample
#   whole problems 200 times so grades for the same problem stay together

# %% [markdown]
# # Part 3: Will hiring a second teacher help?
#
# - Put teachers on a team, also called an **ensemble**. Test the team on problems
#   it has never used to learn how to combine grades

# %% [markdown]
# ## Cell 3.1: Who should have the most influence?
#
# - Start with the three teachers without traps. Set aside 50 problems with answer
#   keys to learn weights
# - Try four rules on the same grades
#
# | Rule | How it selects a solution |
# | :--- | :--- |
# | `rank_mean` | Take the highest average percentile |
# | `rank_min` | For each answer, take its lowest percentile. Pick the highest of those minimums |
# | `z_mean` | Average scores after putting teachers on comparable scales |
# | `logreg` | Learn how to weight the grades using the 50 answer keys |

# %%
# Use the 3 verifiers without a trap as the panel.
panel = scores[:, :, :3]
# Label the first 50 problems for calibration.
is_calib = np.arange(len(correct)) < 50
# Compute the score of each aggregator for every candidate.
aggregates = {
    "rank_mean": taggreg.rank_mean(panel),
    "rank_min": taggreg.rank_min(panel),
    "z_mean": taggreg.z_mean(panel),
}
# Hide the notice of scikit-learn 1.10 about the argument `C`, which
# `logreg()` still uses.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    aggregates["logreg"] = taggreg.logreg(panel, correct, is_calib)
print("aggregates['rank_mean'].shape=", aggregates["rank_mean"].shape)
# Outcome: each aggregate has one score per problem and candidate.

# %% [markdown]
# ## Cell 3.2: Does the team beat its strongest member?
#
# - Test all seven selectors on the other 150 problems. The learned rule has never
#   seen these answer keys
# - Compare the best individual row with the four team rows at $N=25$

# %%
# Add the 3 members of the panel as reference selectors.
selectors = {name: scores[:, :, k] for k, name in enumerate(names[:3])}
selectors = selectors | aggregates
# Compute the best-of-N accuracy on the problems not used for calibration.
panel_acc = pd.DataFrame(
    {
        name: tmbon.bon_accuracy(selector, correct, [1, 25])[~is_calib].mean(
            axis=0
        )
        for name, selector in selectors.items()
    },
    index=["N=1", "N=25"],
).T
display(panel_acc.round(3))
# Outcome: every team rule beats the best member on this simulation.

# %% [markdown]
# - The strongest individual gets about 84% right. The teams reach about 92% to
#   93%
# - Did the teams benefit from agreeing on good answers or from disagreeing on bad
#   ones? We can change each separately

# %% [markdown]
# ## Cell 3.3: Can we move grades without making a teacher smarter?
#
# - Imagine writing each grade on a sticky note. Move only the second teacher's
#   notes within the same problem
#   - Swap notes between wrong solutions, between correct solutions, or within
#     both groups separately
#   - No grade ever crosses the line between right and wrong
# - **Predict** how the second teacher's accuracy alone will change when we
#   average over every possible set of 25 answers

# %%
# Shuffle the percentiles of `shared_noise` inside each class.
shuffled = utils.api_cell3_3_shuffle_within_class(
    pct[:, :, 1], correct, np.random.default_rng(0)
)
versions = {"original": pct[:, :, 1]} | shuffled
# Compute the accuracy of the verifier alone at N = 25 for each version.
alone = pd.DataFrame(
    {
        "accuracy at N=25": [
            tmbon.bon_accuracy(version, correct, [25]).mean()
            for version in versions.values()
        ]
    },
    index=list(versions),
)
display(alone.round(4))
# Outcome: compare the four rows before evaluating the team.

# %% [markdown]
# - All four rows give 82.99%. Each group still has the same collection of grades.
#   The winning answer can change in a particular draw, but the teacher's average
#   accuracy over all draws stays fixed

# %% [markdown]
# ## Cell 3.4: Which team benefits from moving the sticky notes?
#
# - Combine two teachers by averaging their percentile ranks. Repeat the random
#   swaps 20 times
# - `original` is accuracy in percent. The three other columns are changes in
#   percentage points. Positive means the team improved
# - Look at the independent pair first. How much agreement is there to break?

# %%
# Measure the 3 shuffles on 3 pairs of verifiers.
pairs = [("base", "shared_noise"), ("base", "independent"), ("trap_a", "trap_b")]
effects = {
    f"{name_a} + {name_b}": utils.api_cell3_4_shuffle_effects(
        scores[:, :, names.index(name_a)],
        scores[:, :, names.index(name_b)],
        correct,
    )
    for name_a, name_b in pairs
}
effects_df = pd.DataFrame(effects).T
display(effects_df.round(2))
# Outcome: compare each intervention with the original team.

# %% [markdown]
# - The independent pair changes by less than a point. Breaking agreement on
#   mistakes gives the trap pair a 31-point boost
# - For the generally similar teachers, separating their favorite correct answers
#   costs about 17 points
#   - Moving both groups can change which candidate wins again. The two separate
#     effects need not add up
# - We used the answer key to move the notes. The real-data notebook lets you move
#   them yourself in Cell 3.1

# %% [markdown]
# ## Summary: The Mental Model
#
# - More tries can expose a teacher's blind spot even while the student produces
#   more correct answers
# - A second opinion can help when it catches a mistake that would otherwise win.
#   Compare the shortlists to find shared risks
# - The same teachers can reinforce each other's good judgments and bad ones. The
#   shuffle lets us study both
# - [Try the real data](tailcofool.example.ipynb). Start with the five-answer
#   puzzle and look for these patterns in actual scores
