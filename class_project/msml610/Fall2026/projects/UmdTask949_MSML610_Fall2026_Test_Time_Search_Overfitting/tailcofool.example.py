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
# # When the first AI gets fooled, what does the second AI do?
#
# - Your AI student writes five solutions. Your teacher picks a convincing
#   mistake. Would you trust a second teacher to catch it?
# - The pedagogical arc of *Verifier Co-Fooling Under Test-Time Search*
#   - Choose a teammate in a puzzle, then see how real AI graders behave
#   - Move grades like sticky notes to separate two kinds of agreement
#   - Test whether knowing the shared mistakes helps us choose a team
#   - Keep one teacher fixed and change how we read its grades on new problems
# - Run all cells in order on a CPU. The notebook reads saved experiments from
#   `results_summary/` and downloads nothing
#   - Choose **Run All Cells** in JupyterLab for live controls. The saved figures
#     and explanations also work on their own
#   - Expand the folded headings for methods and extra checks. Run All still
#     evaluates those cells
#   - Cell numbers match the function names in `tailcofool_utils.py`. Numbers 4.2
#     to 4.4 and 5.7 are unused
#   - For a short tour follow the puzzle in 1.1, the second opinions in 1.3 and
#     1.4, the swaps in 3.1, the benchmark in 3.3 and the final test in 5.10 to
#     5.12
#   - [The API notebook](tailcofool.API.ipynb) lets you build a classroom with
#     known blind spots

# %%
# %load_ext autoreload
# %autoreload 2

import logging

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
# ### Who is in the classroom?
#
# | Classroom | Research term | What it does |
# | :--- | :--- | :--- |
# | Student | Generator | Writes possible solutions, called candidates |
# | Teacher | Verifier | Gives each candidate a score |
# | Teacher with one overall grade | Outcome reward model (ORM) | Reads the full response and returns one score |
# | Teacher with a grade per step | Process reward model (PRM) | Scores the steps as it reads the response |
# | Team | Ensemble | Combines grades to pick one candidate |
# | Answer key | Ground truth | Lets us check the pick after the fact |

# %% [markdown]
# # Part 1: The correct answer was there all along
#
# - Imagine three teachers. Each one picks a wrong answer when working alone. Can
#   two of them get it right together?

# %% [markdown]
# ## Cell 1.1: Who would you pair with A?
#
# **Goal**
# - Start with an invented puzzle. Rank 1 is a teacher's favorite. Add two ranks
#   for each solution and choose the **lowest** total
# - Look at each teacher's second choice before you decide. Would you hire B or C?

# %% [markdown]
# **Description**
# - Inputs
#   - `Rankings` resets the puzzle. Choose `A + B` or `A + C` to combine grades
#
# - Panels
#   - `Classroom puzzle` shows the answer key, the three rankings and the total
#   - `Comments` explains the selected pair's choice

# %%
# Choose a partner for A in the five-answer puzzle.
display(utils.ex_cell1_1_pick_partner(figsize=(10.5, 3.1)))
# Outcome: the highlighted row is the pair's choice.

# %% [markdown]
# **Guided usage**
# - Choose `A + B`
#   - Both put answer 3 first. Nothing beats a total of two. Both fall for the
#     same mistake, an example of **co-fooling**
# - Choose `A + C`
#   - They disagree about the best mistake. Each puts answer 1 second, so it wins
#     with four. It is correct
# - Return to `Rankings`. All three still have the same individual score, zero out
#   of one. Their partnerships differ

# %% [markdown]
# ### How the demonstration works

# %% [markdown]
# **Implementation** `ex_cell1_1_pick_partner(figsize)`
# - The helper adds the selected rank columns from the blog example
# - `idxmin` finds the winning row. The answer key only checks it afterward

# %%
# Inspect the function behind the activity.
utils.print_obj_info(utils.ex_cell1_1_pick_partner)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ### Where the real grades come from
#
# - The Weaver team (Saad-Falcon et al., 2025) released 100 answers per problem on
#   MATH-500, GPQA, MMLU and MMLU-Pro. Two sizes of Llama 3.1 answered each
#   benchmark, giving eight files
#   - The 8B student has 13 graders. The 70B student has 21
#   - A process teacher's overall grade here is the average step score, unless
#     stated otherwise
# - The puzzle calls first place 1. The package gives first place the highest
#   percentile. In both cases a solution near the top of both lists has an
#   advantage

# %%
# Load the tables written by `tailcofool.experiments.summary`.
tables = utils.ex_cell1_1_load_summary()
display(utils.ex_cell1_1_describe_summary(tables))
# Outcome: the 12 tables below supply the first four parts.

# %% [markdown]
# ## Cell 1.2: How often do we throw away a right answer?
#
# - Give the student 25 tries and let one teacher pick the highest grade. This is
#   **best-of-25 selection**
# - Start with the first row. Compare the teacher with an **oracle** that always
#   finds a right answer if one is present
#   - We choose the best teacher on other problems in the same file. This keeps
#     the answer keys for this test out of the choice
#   - The first sample gives the starting accuracy. Majority vote takes the most
#     frequent answer across all 100 candidates here, so it has a larger budget

# %%
# Show the accuracy without selection, with selection, and of the oracle.
display(utils.ex_cell1_2_setting_table(tables))
# Outcome: compare the last two columns on MATH-500 8B.

# %% [markdown]
# - Imagine 100 rounds. In about 95 the student has a right answer in the pile. In
#   about 75 the teacher finds one
# - Roughly 20 opportunities slip away. If a second teacher could catch these
#   mistakes, we could improve without asking the student for a single extra
#   solution

# %% [markdown]
# ## Cell 1.3: Would a second teacher catch the mistake?
#
# **Goal**
# - Look only at rounds where Skywork chose a wrong answer despite having a
#   correct one available
# - A second teacher **endorses** the mistake if it ranks that mistake above every
#   right answer in the round
# - Would the same teacher be this impressed by an ordinary wrong answer?

# %% [markdown]
# **Description**
# - Inputs
#   - `tables` supplies the saved comparisons for MATH-500 8B
#   - `selector` is Skywork, the first teacher, choosing among 25 answers
#
# - Panels
#   - `Endorsement rates` compares the selected mistake (dark) with a random
#     mistake in the same draw (light). Read the two bars for each teacher
#     together

# %%
# Plot the endorsement of the mistakes picked by `Skywork`.
utils.ex_cell1_3_plot_endorsement(tables, "Skywork")
# Outcome: each pair of bars represents one second opinion.

# %% [markdown]
# **Guided usage**
# - Find QRM, another outcome teacher
#   - It endorses 82% of Skywork's picks in these rounds, against about 24% for a
#     random mistake
# - Find `QwenPRM_avg`, a process teacher
#   - Its two bars are much closer, about 6% and 9%
#   - Rejecting one mistake still leaves open the possibility of picking a
#     different wrong answer
# - Look for GPM. This outcome teacher rarely endorses the selected mistake. One
#   pair cannot speak for a whole group

# %% [markdown]
# ### How the figure works

# %% [markdown]
# **Implementation** `ex_cell1_3_plot_endorsement(tables, selector, tie, figsize)`
# - The helper filters the saved draws by the first teacher and the tie rule
# - It draws the two endorsement rates for each remaining teacher

# %%
# Show the interface of the plotting function.
utils.print_obj_info(utils.ex_cell1_3_plot_endorsement)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ## Cell 1.4: Does the pattern survive a change of teacher and subject?
#
# - Give each verifier a turn as the first teacher. Compare each ordered pair with
#   its own random-mistake baseline
# - Average within each file, then across the eight files. Read the first two
#   columns together

# %%
# Average the endorsement rates by the kinds of the 2 verifiers.
display(utils.ex_cell1_4_endorsement_by_kind(tables))
# Outcome: the gap compares selected mistakes with random ones.

# %% [markdown]
# - For two outcome teachers, about half the selected mistakes get endorsed,
#   against about a fifth of random mistakes
# - With a process teacher on either side the gap is about four percentage points
# - Would the second teacher actually **correct** the first? In an exploratory
#   check in Table 2 of the paper, the second outcome teacher working alone picked
#   a right answer in only 28.2% of the first row's cases. It could still choose a
#   different mistake
# - Do their rankings show a shared weakness even before anyone picks a winner?

# %% [markdown]
# # Part 2: Which teachers share their favorite mistakes?
#
# - Put aside the right answers. Give two teachers 100 mistakes and have each
#   circle ten. On average, two independent lists share one
# - If six mistakes appear on both lists, the **lift** is six. The top slice of
#   each ranking is its **tail**
# - We calculate the expected count for each problem using its actual number of
#   mistakes and shortlist sizes. Problems with too few mistakes cannot contribute
#   to a top-10% list

# %% [markdown]
# ## Cell 2.1: How similar are the teachers overall and at the top?
#
# **Goal**
# - A teacher who agrees with you on almost every grade will probably agree on
#   your favorites too
# - Look for pairs that agree especially often about the most convincing mistakes

# %% [markdown]
# **Description**
# - Inputs
#   - `tables` contains pair results from all eight files
#   - `q` is 0.9, giving the top 10% of mistakes for each teacher
#
# - Panels
#   - `Llama 3.1 8B` and `Llama 3.1 70B` each show four benchmarks
#   - One dot is one pair on one file. Right means more similar grades on
#     mistakes. Up means more shared favorites relative to chance
#   - The black line is independence. The dotted curve is a model for ordinary
#     similarity, examined in Part 3

# %%
# Plot the lift over independence against the correlation of each pair.
utils.ex_cell2_1_plot_lift_vs_correlation(tables)
# Outcome: the two panels separate the two student models.

# %% [markdown]
# **Guided usage**
# - Start at the black line. A lift of one is what independent shortlists would
#   give on average
# - Follow the outcome pairs toward the upper right in both panels
#   - Many share mistakes. Some pairs involving GPM or LDLRewardGemma27B sit at
#     the opposite extreme
# - Find the mixed pairs. Many lie closer to independence. The next table checks
#   how consistent that is

# %% [markdown]
# ### How the figure works

# %% [markdown]
# **Implementation** `ex_cell2_1_plot_lift_vs_correlation(tables, q, figsize)`
# - The helper keeps reliable pairs with enough observations in the tail
# - It plots lift on a log scale and uses `cofool.gaussian_lambda` for the
#   reference curve

# %%
# Show the interface of the plotting function.
utils.print_obj_info(utils.ex_cell2_1_plot_lift_vs_correlation)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ## Cell 2.2: Is one benchmark driving the result?
#
# - Compare the first two columns within each row. The median describes a typical
#   pair in that file
# - Treat the last column cautiously. Only three process teachers give just three
#   process pairs per file

# %%
# Compute the median lift over independence at the top 10%.
display(utils.ex_cell2_2_lift_by_kind(tables))
# Outcome: compare the medians with one, the chance baseline.

# %% [markdown]
# - The typical outcome pair shares about three to seven times as many top
#   mistakes as chance predicts. The mixed pairs range from 0.8 to 1.5 times
#   chance
# - The process teachers also differ in training and model family. The gap cannot
#   be attributed to step-by-step grading alone

# %% [markdown]
# # Part 3: When does agreement help, and when does it hurt?
#
# - A second teacher can reinforce a good solution or a convincing mistake
# - To separate those effects, imagine that every grade is written on a sticky
#   note. What happens if we move the notes around?

# %% [markdown]
# ## Cell 3.1: What if the teachers stopped liking the same mistake?
#
# **Goal**
# - Try four invented solutions, two right and two wrong. Here we add **grades**,
#   so the highest total wins
# - Move only B's notes, always between solutions of the same kind. Can you change
#   the team's pick while keeping both teachers individually wrong?

# %% [markdown]
# **Description**
# - Inputs
#   - `Original` resets the grades. Swap B's notes on `Wrong only`, `Correct only`
#     or `Both` groups separately
#
# - Panels
#   - `Sticky notes` shows each move. Add the columns `A` and `B now` to get the
#     new total
#   - `Comments` reports both individual choices and the team winner

# %%
# Move B's grades within each group of answers.
display(utils.ex_cell3_1_swap_notes(figsize=(10.5, 3.1)))
# Outcome: the team can change its pick while both teachers miss.

# %% [markdown]
# **Guided usage**
# - Compare `Original` with `Wrong only`
#   - Wrong 1 starts with 18. Move B's nine to Wrong 2 and the two mistakes get 12
#     and 11. Right 1 wins with 16
# - Switch from `Wrong only` to `Both`
#   - The teachers now split their support for Right 1 too. A mistake wins again
# - Try `Correct only`. The shared favorite mistake keeps both nines

# %% [markdown]
# ### How the demonstration works

# %% [markdown]
# **Implementation** `ex_cell3_1_swap_notes(figsize)`
# - A fixed swap makes each move visible. No grade moves between right and wrong
#   groups
# - The helper recomputes totals and uses `idxmax` to identify the winner

# %%
# Inspect the function behind the activity.
utils.print_obj_info(utils.ex_cell3_1_swap_notes)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ### Repeat the experiment on actual verifier rankings
#
# **Goal**
# - The classroom example uses one deliberate swap. In real draws, randomly
#   reassign one teacher's ranks within each group on the same problem
# - This preserves that teacher's accuracy averaged over all possible draws. The
#   pair can still gain or lose
# - **Predict** whether separating the teachers everywhere will help as much as
#   separating them only on mistakes

# %% [markdown]
# **Description**
# - Inputs
#   - `tables` contains results for teams that average ranks over 25 answers
#   - `kind` selects pairs of outcome models
#
# - Panels
#   - `Change of accuracy` shows percentage points gained or lost after a shuffle.
#     Zero is the original team's accuracy
#   - The thin bars show 95% intervals from resampling whole problems. A range
#     that crosses zero leaves the direction uncertain

# %%
# Plot the change of accuracy of the ensembles after each shuffle.
utils.ex_cell3_1_plot_shuffle_effects(tables)
# Outcome: compare all three changes against the same original team.

# %% [markdown]
# **Guided usage**
# - Read the green bars. Shuffling mistakes helps on all eight files, by 4.52
#   percentage points on average
# - Read the red bars. Shuffling correct answers hurts on all eight, by 5.73
#   points on average
# - Check the gray bars. Shuffling both gives just +0.15 points on average. Each
#   shuffle can change the winner, so the changes need not add up
# - The shuffle uses an answer key. It breaks agreement about many properties at
#   once and cannot identify the cause

# %% [markdown]
# ### How the figure works

# %% [markdown]
# **Implementation** `ex_cell3_1_plot_shuffle_effects(tables, kind, figsize)`
# - The helper averages the changes across pairs per file
# - It draws the three interventions beside one another with their intervals

# %%
# Show the interface of the plotting function.
utils.print_obj_info(utils.ex_cell3_1_plot_shuffle_effects)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ## Cell 3.2: Could ordinary similarity produce the same pattern?
#
# - Give simulated teachers correlated grading noise but no extra bonus for any
#   particular mistake
# - Increase their similarity from zero to 0.9. Check the signs in `wrong` and
#   `correct`

# %%
# Apply the shuffles to simulated pairs with 4 levels of correlation.
display(utils.ex_cell3_2_simulate_gaussian_shuffle([0.0, 0.3, 0.6, 0.9]))
# Outcome: the opposite signs appear even without a special trap.

# %% [markdown]
# - At 0.6 we already see a gain of about seven points and a loss of about nine.
#   Opposite signs alone cannot establish an unusual shared blind spot

# %% [markdown]
# ## Cell 3.3: How much overlap would ordinary similarity predict?
#
# - Imagine creating an artificial pair that agrees about as often as the real
#   pair across **all** wrong answers
# - Use a statistical model called a **Gaussian copula** to predict how often
#   their favorite mistakes would overlap
# - Compare `lambda`, the fraction of one shortlist shared by the other, with
#   `lambda Gaussian`, the benchmark prediction

# %%
# Average the overlap, its Gaussian benchmark, and the excess by kind of pair.
display(utils.ex_cell3_3_gaussian_control(tables))
# Outcome: excess is observed overlap minus predicted overlap.

# %% [markdown]
# - For outcome pairs, the benchmark predicts about 32% overlap and we see about
#   35%. It reproduces about 92% of the observed average
# - The average hides differences. Some pairs share many more favorites than
#   predicted. Others share fewer
# - The benchmark gives a comparison at a similar level of overall agreement. It
#   cannot tell us why two models agree

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### How the benchmark handles small groups of mistakes

# %% [markdown]
# - Within each problem, convert the ranks to normal scores and estimate the
#   correlation. Short lists can bias the estimate downward
# - Calibrate the simulation to reproduce that estimate on equally sized problems
#   and match the shortlist counts
# - Compare observed and simulated overlap. The last two columns count pairs whose
#   95% interval for the difference lies entirely above or below zero

# %% [markdown]
# # Part 4: Can we use this to build a better team?
#
# - Knowing which mistakes teachers share might explain their results. Can it also
#   tell us whom to hire?
# - We need answer keys to identify mistakes. Give competing methods the same
#   access to those keys

# %% [markdown]
# ## Cell 4.1: Why not ask every teacher?
#
# - Try averaging the ranks from all outcome teachers. Then include the process
#   teachers too
# - Compare these teams with the strongest individual teacher selected on other
#   problems. A negative number in the last column favors the individual

# %%
# Show the accuracy at N = 25 of the best single verifier and of 2 ensembles.
display(utils.ex_cell4_1_herding_table(tables))
# Outcome: look for exceptions in the final column.

# %% [markdown]
# - The full team trails on seven of eight files. The interval excludes zero in
#   six of those seven. MMLU-Pro 8B is the clear exception in the other direction
# - The team has more opinions, but giving every opinion equal weight can hurt

# %% [markdown]
# ## Cell 4.5: Can we predict what a partner will add?
#
# - Suppose you have enough graded examples to run a small trial before choosing a
#   team
# - Predict how many points a pair will gain over its better member on unseen
#   problems
#   - Start with individual accuracy, model background and correlations. Add
#     shared top mistakes, then agreement on correct answers
#   - Alternatively, just try the pair on the labeled problems and use its
#     measured gain
# - Read the last row. A smaller forecasting error is better

# %%
# Show the held-out error of each forecast of the gain of a pair.
display(utils.ex_cell4_5_prediction_table(tables))
# Outcome: the unit is the average absolute error in percentage points.

# %% [markdown]
# - Adding both kinds of overlap lowers the average error from 1.43 to 1.31
#   points. A direct trial gets it down to 0.88
# - Shared mistakes help describe teams. For a hiring decision with answer keys,
#   try the partnership directly
# - Suppose you already hired both teachers. Could you fix every mistake by
#   changing their influence?

# %% [markdown]
# ## Cell 4.6: Can any weighting rescue the correct answer?
#
# **Goal**
# - Try to get the right answer to win by changing only how much each teacher
#   counts. The grades in this classroom example are invented

# %% [markdown]
# **Description**
# - Inputs
#   - `A (%)` sets A's share of the grade from 0 to 100. B gets the rest
#
# - Panels
#   - `Blocked draw` shows the two teachers' grades and their weighted average
#   - `Comments` shows the weights and the margin over the right answer

# %%
# Change the influence of teacher A.
display(utils.ex_cell4_6_try_weights(figsize=(10.5, 3.1)))
# Outcome: check which solution wins at both endpoints.

# %% [markdown]
# **Guided usage**
# - Try 0%, 50% and 100%
#   - The right solution gets 8, 7.5 and 7. Wrong 1 gets 9 every time
# - Try to close the gap. Both teachers prefer the same mistake, so changing their
#   influence cannot reverse this choice

# %% [markdown]
# ### How the demonstration works

# %% [markdown]
# **Implementation** `ex_cell4_6_try_weights(figsize)`
# - Multiply each grade by its teacher's share and add the two contributions
# - Find the highest combined grade and subtract the right answer's grade

# %%
# Inspect the function behind the activity.
utils.print_obj_info(utils.ex_cell4_6_try_weights)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ### How often are real pairs blocked?
#
# - A **draw** is one set of sampled answers. It is **blocked** if it contains a
#   right solution and every right solution is dominated by at least one mistake
#   - A mistake dominates a right answer if it scores at least as high on both and
#     strictly higher on one or both
#   - Different mistakes can block different right solutions
# - Any positively weighted sum of the two scores or their ranks fails on such
#   draws. An unblocked draw still might be hard to solve
# - This is an exploratory check added after seeing the earlier results. Compare
#   the actual pairs with the shuffle inside both groups from Cell 3.1

# %%
# Load the blocked draws, and average them by kind of pair with 25 samples.
blocked_draws = utils.ex_cell4_6_load_blocked_draws()
display(utils.ex_cell4_6_blocked_by_kind(blocked_draws))
# Outcome: each percentage uses all draws as its denominator.

# %% [markdown]
# - Outcome pairs are blocked on 17.5% of draws, against 13.1% after shuffling.
#   That is about four more blocked rounds per hundred
# - For mixed pairs the two numbers are close. Another way out might be to use
#   information beyond the two grades

# %% [markdown]
# # Part 5: Would the results hold on 192,000 new solutions?
#
# - We ran Llama 3.1 8B on two disjoint sets of 500 math problems. We generated
#   many more solutions per problem than we would ask a teacher to compare in one
#   round
#
# | Run | Answers per problem | Total | Question |
# | :--- | ---: | ---: | :--- |
# | MATH-500 | 256 | 128,000 | Do rare mistakes fool both teachers? |
# | Other MATH problems | 128 | 64,000 | Does a change in grading still matter on fresh problems? |
#
# - Cells 5.1 to 5.9 use the first run and two Skywork outcome teachers, 0.6B and
#   8B. The numbers refer to their sizes
# - Cells 5.10 to 5.12 introduce a process teacher and test a discovery on the
#   second run
# - The GPU work is already done. Here we read the saved tables so everyone can
#   inspect the same evidence

# %% [markdown]
# ## Cell 5.1: Optional check on the size of the pile
#
# - If a problem has 50 mistakes, the top 10% has room for five of them. How many
#   fit into the top 1%?

# %%
# Count the wrong answers of one problem beyond 3 tail levels.
display(utils.ex_cell5_1_tail_resolution([5, 25, 50, 80, 500, 1000]))
# Outcome: the table shows the nominal size of each shortlist.

# %% [markdown]
# - Half an answer cannot make a shortlist. Deeper comparisons need more
#   solutions, and even then some problems have too few mistakes

# %% [markdown]
# ## Cell 5.2: Which solutions belong in the comparison?
#
# - About 18% of the first run hit the 2,048-token limit. Most stop before a final
#   answer. Both teachers tend to rank them low
# - When measuring favorite mistakes, compare finished answers so both teachers
#   rejecting unfinished work cannot explain the result
# - When measuring selection accuracy, keep the whole pool. A real selector sees
#   unfinished work too

# %%
# Load the results of the GPU experiment, or its plan when it has not run.
gpu_results = utils.ex_cell5_2_load_gpu_results()
display(utils.ex_cell5_2_describe_gpu_results(gpu_results))
# Outcome: check the candidates column before comparing experiments.

# %% [markdown]
# ## Cell 5.3: Could a mistake in the answer key fool us?
#
# - Imagine the grader rejects a correct solution and both teachers recognize it.
#   We would count a shared mistake unfairly
# - An AI assistant regraded 100 finished answers marked wrong, without seeing
#   their group
#   - 50 were in both teachers' top 5% of mistakes. The other 50 were comparison
#     cases
#   - The author checked 14 by hand, including the two borderline cases

# %%
# Count the grades of the sampled wrong answers by group.
display(utils.ex_cell5_3_gpu_audit_table())
# Outcome: look for a yes in the first row.

# %% [markdown]
# - The second grading found no correct answers among these 50 shared favorites.
#   The paper reports one among the 50 in the replication. The labels can still be
#   wrong

# %% [markdown]
# ## Cell 5.4: Do the rarest mistakes fool both teachers?
#
# - Make the shortlist progressively smaller, from the top 10% of mistakes to the
#   top 1%
# - Compare two baselines from Part 3. Does overlap beat chance? Does it also beat
#   the model matched for overall similarity?
# - Repeat within three length bands to check whether the teachers just prefer
#   similarly sized answers. Use rows marked reliable

# %%
# Show the overlap of the top wrong answers against the 2 benchmarks.
display(utils.ex_cell5_4_gpu_tail_table(gpu_results))
# Outcome: compare the overlap, independence and Gaussian columns.

# %% [markdown]
# - The shortlist gets much harder to share by chance. Among the top 1%, about one
#   in five favorites is shared. That is about **28 times chance**
#   - Actual overlap falls as we narrow the list. Lift rises because the chance
#     baseline falls faster
# - At the top 10%, matching on length leaves lift near six. Length alone does not
#   account for the overlap here
# - The matched model actually predicts **more** overlap than we see. That goes
#   against our prediction

# %% [markdown]
# ## Cell 5.5: Would the second teacher back the selected mistake?
#
# - Return to the second-opinion question in Cell 1.3. Compare a chosen mistake
#   with other mistakes of similar length from the same draw
# - Read across the row for 25 samples. How often does each beat every available
#   right answer according to the other teacher?

# %%
# Show the endorsement of the selected mistakes for 4 to 64 samples.
display(utils.ex_cell5_5_gpu_endorsement_table(gpu_results))
# Outcome: the last column compares the pick with similar-length mistakes.

# %% [markdown]
# - The other teacher endorses roughly 62% of selected mistakes and 20% of
#   comparable ones. The gap remains near 42 points at 64 samples

# %% [markdown]
# ## Cell 5.6: Does asking for more tries raise the cost of shared mistakes?
#
# - Repeat the sticky-note experiment with more attempts. Look first at the
#   original team's accuracy, then at the changes after moving grades
# - Does a larger shuffle effect mean the original team got worse?

# %%
# Show the change of accuracy after each shuffle for 4 to 64 samples.
display(utils.ex_cell5_6_gpu_shuffle_table(gpu_results))
# Outcome: read the original accuracy separately from the changes.

# %% [markdown]
# - With eight attempts, shuffling mistakes adds 5.5 points. With 64 it adds 13.1.
#   Separating grades on correct answers also costs more
# - Yet the team's actual accuracy **rises** from 54.4% to 59.2%. Here the shuffle
#   gap grows while search still helps
# - The API classroom showed that accuracy *can* fall. This pair gives us no
#   evidence of a peak at eight attempts

# %% [markdown]
# ## Cell 5.8: Which of our four predictions held?
#
# - We recorded four expectations in `tailcofool/experiments/deep_tail.py` before
#   seeing these scores. Some involve two checks, giving seven rows
# - Each check needs its 95% interval on the predicted side of the baseline. Find
#   the row marked `no`

# %%
# Check each expected result against its interval.
display(utils.ex_cell5_8_gpu_expectations_table(gpu_results))
# Outcome: count predictions separately from the individual checks.

# %% [markdown]
# - Three predictions held. The pair shared more mistakes than chance, endorsed
#   each other's picks and showed opposite shuffle effects
# - The remaining prediction missed. Even after matching length, overlap fell
#   below the Gaussian prediction. Beating chance is a much weaker claim

# %% [markdown]
# ## Cell 5.9: How much room is there to improve by changing weights?
#
# - Repeat the exploratory blocked-draw count from Cell 4.6. Focus on 64 attempts
# - Subtract the blocked share from the share with a correct answer. This gives an
#   upper bound for positive combinations of the two grades
# - Compare that bound with averaging ranks, voting and giving more votes to
#   higher-ranked solutions

# %%
# Show the blocked draws and the accuracy of 3 selectors for 4 to 64 samples.
display(utils.ex_cell5_9_gpu_blocked_table(blocked_draws))
# Outcome: compare all methods using the same number of candidates.

# %% [markdown]
# - In about 86 of 100 draws, the pile contains a right answer. In about 20 of the
#   100, the two teachers block every right answer
# - That leaves a ceiling near 67%. The actual rank average reaches 59.2%. A
#   weighted vote reaches 65.0% using information about repeated answers too
# - To get past this pair's limit, we need another source of information. What if
#   the next teacher checks every step?

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### What the additional panel columns count

# %% [markdown]
# - `if independent` uses the shuffle within both answer groups
# - `with the judge` adds an AI judge. `with every score` also adds the
#   generator's confidence
# - Both columns report blocked shares. A smaller blocked share alone cannot
#   guarantee a successful selection rule

# %% [markdown]
# ## Cell 5.10: Could a random teacher pass our tests?
#
# - The process teacher, Qwen2.5-Math-PRM-7B, graded the same 128,000 solutions.
#   We averaged its step scores and paired it with each outcome teacher
# - Before scoring, we predicted eight comparisons with the outcome pair and set
#   seven upper bounds on shared behavior
#   - A comparison asks if the number goes down. A bound asks if it goes down far
#     enough
#
# | First run | Outcome pair | With process teacher | Preset bound |
# | :--- | ---: | ---: | :--- |
# | P1. Top 10% lift, length matched | 5.68 | 1.68 | Below 2.5, passed |
# | P3. Shuffle mistakes at 25, points | +9.93 | +2.34 | Below 2, failed |
#
# - Now replace the process teacher with random grades. Could a teacher who knows
#   nothing do even better on these tests?
# - We also require **competence** (`C0`). Working alone, a new teacher must at
#   least match the weaker outcome teacher at 25 and 64 attempts. At 25 the target
#   is 53.6%

# %%
# Compare the process model with a random score on the same candidates.
display(utils.ex_cell5_10_process_controls())
# Outcome: read the bounds column before checking competence.

# %% [markdown]
# - The random teacher passes all seven bounds, one more than the process teacher.
#   Both pass all eight comparisons
# - Now check accuracy. Random grades reach 37.7% at 25 attempts. The process
#   teacher reaches 62.9% and passes the competence check
# - A teacher who guesses can avoid sharing mistakes. A useful partner must also
#   be able to recognize a right solution

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### Where to check the predictions

# %% [markdown]
# - The specification is in `tailcofool/experiments/process_model.py`. The
#   estimates are in `results_summary/gpu_process_model.csv`
# - The totals include both budgets. The shuffle effect of 2.34 remains a failed
#   bound even though the direction was right

# %% [markdown]
# ## Cell 5.11: Can the same teacher become a different teammate?
#
# **Goal**
# - Keep the teacher and every step grade fixed. Change only the way we turn four
#   grades into one
# - In this invented example one solution is consistently strong. The other
#   finishes brilliantly. Which would you choose?

# %% [markdown]
# **Description**
# - Inputs
#   - `Mean` averages the four grades. `Last step` uses only the final grade
#
# - Panels
#   - `Illustration` shows two solutions with the same grades in both views
#   - `Comments` identifies the winner and its grade

# %%
# Read each solution's fixed step scores in two ways.
display(utils.ex_cell5_11_try_readings(figsize=(10.5, 3.1)))
# Outcome: watch the highlighted row when you change the rule.

# %% [markdown]
# **Guided usage**
# - Start with `Mean`. A wins with 8.25 against 5.75
# - Choose `Last step`. B wins with 10 against 7. We have changed a decision
#   without changing any grades

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### How the demonstration works

# %% [markdown]
# **Implementation** `ex_cell5_11_try_readings(figsize)`
# - The helper takes a row average or selects the final column
# - The higher score wins. No answer key is needed to illustrate a change of pick

# %%
# Inspect the function behind the activity.
utils.print_obj_info(utils.ex_cell5_11_try_readings)
# Outcome: the signature and a link when Git is available.

# %% [markdown]
# ### Would the finding hold on 500 new problems?
#
# - On the first run we explored four ways to read the grades. The last step
#   looked stronger alone, but the mean gained more from a teammate
# - We wrote down predictions before drawing 500 different MATH problems. Llama
#   produced 128 answers each. The comparisons below use sets of 25
#   - A step here is a non-empty line. The process model sees the preceding work
#     when grading the last step. Both readings reuse the same grades
# - **Read one column at a time**
#   - Compare `mean` (average step grade) and `last` (final step grade). Which
#     rule looks stronger `alone`?
#   - Now look at `with 8B` and `gain`. Which rule gets more from the same
#     teammate? A gain of 1 pp means one additional correct pick per 100 rounds on
#     average
#   - `lift` measures shared top mistakes averaged across both partners, using
#     finished answers of similar length

# %%
# Keep the full precision for Cell 5.12, and round only the displayed table.
readings = utils.ex_cell5_11_readout_table()
display(readings.round(2))
# Outcome: compare mean and last down each column.

# %% [markdown]
# - The last step is 0.55 points ahead alone. The interval includes zero, so the
#   predicted individual advantage did **not** replicate clearly
# - The last step shares more top mistakes, as predicted. Its lift is 2.85 versus
#   1.76
# - Adding the larger teacher changes the mean by +0.65 points and the last step
#   by -1.63. The first change alone is uncertain. How different are the two
#   changes?

# %% [markdown]
# ## Cell 5.12: Who benefited more, and who finished ahead?
#
# - Alice improves from 70 to 80 after tutoring. Bob goes from 85 to 90. Bob
#   finishes ahead, but Alice gains twice as much
# - Ask those two questions of the same teams at 25 attempts
#   - **Difference in gains** compares how much the partner adds to each reading.
#     We predicted the direction for both partners
#   - **Final accuracy gap** compares where the teams finish. We did not predict
#     this gap in advance
# - The table uses the larger, 8B partner. Positive numbers favor the mean. Both
#   differences are in percentage points

# %%
# Compare both quantities for the 8B reward model at N = 25.
display(utils.ex_cell5_12_gain_comparison(readings))
# Outcome: the two comparisons use the same problems in each resample.

# %% [markdown]
# - **Who benefited more?** The mean gained 2.28 points more from the partner.
#   Subtracting a loss of 1.63 from a gain of 0.65 gives 2.28
# - **Who finished ahead?** The team using the mean finished 1.73 points ahead. It
#   had started 0.55 points behind
# - Both intervals are above zero. The evidence is clearer for the difference in
#   gains than for the +0.65 gain taken by itself

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### How to check the uncertainty

# %% [markdown]
# - Resample entire problems, keeping the two readings together. The 95% intervals
#   measure variation across problems in this pool
# - The helper checks both differences against the saved paired comparisons in
#   `results_summary/fresh/gpu_process_followup.csv`
# - See Table 3, row A3, for the predicted direction and Figure 1, panel B, for
#   the final gap in the paper

# %% [markdown]
# # Part 6: Would you trust the second opinion?
#
# - Return to the puzzle. A and C both chose a mistake alone. Their shared second
#   choice carried the team
# - **Look at which mistakes the teachers share**
#   - Outcome teachers often endorsed each other's mistakes. Much of the overlap
#     matched ordinary grading similarity. The excess varied across pairs
#   - Mixed pairs usually shared fewer mistakes. Training and model families also
#     differ. We cannot attribute the gap to the scoring method alone
# - **Test whether the partner actually helps**
#   - Random grades shared few mistakes too. With answer keys, a direct trial
#     predicted team gains better than our overlap statistics
#   - The shuffle uses labels. It cannot choose a search budget for an unlabeled
#     problem or identify the cause of shared preferences
# - **Check how you read the grades**
#   - On new problems both outcome partners added more to the mean than to the
#     last step. The predicted standalone advantage of the last step remained
#     uncertain
#   - Shuffling grades on mistakes reversed which team won. In a follow-up the
#     reversal was unclear when swaps preserved whether each solution finished and
#     whether its last line had a boxed answer
#   - The replication used one generator, one process teacher and two related
#     outcome teachers on math problems. New tasks and models remain open
#     questions
# - **Further reading**
#   - Brown and Kuncheva (2010), "Good" and "Bad" Diversity in Majority Vote
#     Ensembles, on the two sides of agreement
#   - Saad-Falcon et al. (2025), Shrinking the Generation-Verification Gap with
#     Weak Verifiers, for the Weaver scores
#   - [Project README](README.md) for reproduction instructions
#   - [The blog](tailcofool.blog.md) for the original five-answer puzzle
