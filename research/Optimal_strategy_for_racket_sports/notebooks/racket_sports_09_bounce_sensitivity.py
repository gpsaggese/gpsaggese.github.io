# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The Bounce: Does "Aim for the Middle" Survive It?
#
# - This notebook asks whether the main result of the Milestone 2 model, that the
#   best return is the middle of player 1's half, survives 2 things that the model
#   leaves out (#1235)
#   - Player 1 can play the return after its bounce
#   - Player 2 hits the serve after its bounce, from near the baseline
# - It is a sensitivity study of the model before #1251, `serve_landing` in
#   `racket_config.yaml`, called the current model or today's below
#   - Its case `contact` at `v_p` = 3 m/s is the model `pong`, the default since then
# - The pedagogical arc:
#   - What is added to the model, and the check that nothing changes without it
#   - The results at realistic values, and which addition matters more
#   - Where to aim instead
#   - A sweep of the time after the bounce, for the smallest time that matters
#   - The answer, and its limits

# %%
# %load_ext autoreload
# %autoreload 2

import logging

# Outcome: edited modules reload on the next run, and `logging` is imported.
# %%
import helpers.hnotebook as hnotebook

from research.Optimal_strategy_for_racket_sports.notebooks import (
    racket_sports_09_bounce_sensitivity_utils as utils,
)

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print

# Outcome: the utils are loaded as `utils`, and their logs print here.

# %% [markdown]
# # Part 1: The Model With a Bounce

# %% [markdown]
# ## Cell 1.1: What Is Added
#
# - **Player 1 after the bounce**
#   - The ball lands at $(X, Y)$ after $T$ seconds, and goes on in the same
#     direction at $c \, v_b$
#   - Player 1 can meet it at any point of that path, up to $t_b$ seconds after the
#     landing
#   - They reach the point where the ball is $s$ seconds after the landing if its
#     distance is at most $v_p \max(0, T + s - t_r)$
#   - $t_b = 0$ is the current model
# - **Player 2's contact point**
#   - The serve goes on past its bounce, on the line from the server through
#     $(x_1, y_1)$, and player 2 hits it at a chosen distance from the net
#   - By default they hit it at $(x_1, y_1)$, as in the current model
# - **Names of the targets**, never to be mixed up
#   - `center`: the exact center of player 1's half
#   - `middle`: the 2 grid cells that touch the center
#   - `line`: the best target on the center line at any depth, also very close to
#     the net

# %%
# Show the settings of one run: the current model, with the bounce off.
print("settings=", utils.get_bounce_settings("Tennis"))
# Outcome: the defaults of notebook 05, no contact point, and `c`, `e`, and `h`.

# %% [markdown]
# ## Cell 1.2: Without the Bounce Nothing Changes
#
# **Goal**
# - Check that $t_b = 0$ with the default contact point gives the current maps

# %%
# Compare the maps with those of notebook 01, for every serve and speed.
checks = utils.check_current_model()
display(checks)
# Outcome: the largest difference is exactly 0 in both sports.

# %% [markdown]
# ## Cell 1.3: Realistic Values and Their Sources
#
# - **Time after the bounce**: $t_b = e \, (T + 2 h / (g T))$, the time to the
#   second bounce
#   - A ball hit at the height $h$ that lands after $T$ seconds comes down at
#     $g T / 2 + h / T$, and leaves the court at $e$ times that speed
#   - It is computed for each sample from its own flight time $T$
#   - Playing the ball right up to the second bounce is an **upper bound** on player
#     1's reach, so every result is also shown with half of that time
# - Only pages that we opened are cited; everything else is an assumption
#
# | Value | Tennis | Pickleball |
# |-------|--------|------------|
# | $e$, vertical speed kept by the bounce | 0.75, hard court [1] | 0.64, assumption |
# | $c$, horizontal speed kept by the bounce | 0.6, assumption | 0.6, assumption |
# | $h$, height of player 2's contact | 1 m, assumption | 1 m, assumption |
# | Player 2's contact point | 1 m behind the baseline [2] | 0.9 m (3 feet) behind it [3] |
# | $v_p$ = 1.5 m/s | the model `serve_landing` | the model `serve_landing` |
# | $v_p$ = 3 and 5 m/s | assumptions, see below | assumptions, no source |
#
# - [1] [Cross (2008)](https://physicstoday.aip.org/quick-study/tennis-physics-anyone):
#   about 0.75 on a hard court, 0.6 to 0.75 on grass, 0.85 on clay
# - [2] [Kovalchik and Albert (2022)](https://arxiv.org/pdf/2202.00583), professional men,
#   first serves on hard court: in 3 of their 6 return patterns the most probable depth
#   is 0 to 1 m behind the baseline on wide serves, and 1 to 2 m on serves down the T; the
#   other patterns are more spread out
# - [3] [The Dink](https://www.thedinkpickleball.com/pickleball-deep-serve-defense-how-to-beat-deep-servers/):
#   3 to 4 feet, where to stand before the serve; it is coaching advice, not data
# - **Speed of player 1**
#   - $v_p$ is constant from the end of the reaction, with no acceleration phase, so
#     it is the average speed of a short run from a standstill
#   - No source gives that average, so 3 and 5 m/s are assumptions
#   - Peak speeds in tennis bracket them: 4.4 m/s for players of about 13 years, by
#     GPS ([Hoppe et al. 2014](https://doi.org/10.1123/pes.2013-0195), abstract),
#     and at most 23.58 km/h, or 6.55 m/s, for professional men
#     ([ATP 2023](https://www.atptour.com/en/news/physicality-index-detailed-explainer-2023))
#   - An average is below the peak, so 5 m/s is a very fast player 1
# - **Two-bounce rule in pickleball**
#   - After the serve and its return, "the serving side must allow the ball to bounce
#     before making their first return":
#     [2026 USA Pickleball Official Rulebook](https://pickleballcanada.org/wp-content/uploads/2026/11/2026-Official-Rulebook-EN-1.pdf),
#     "Unique Features", page 1, and Rule 10.A.2, page 26
#   - So in pickleball the bounce is required and not an option: player 1 can only play
#     the return after it
#   - Rule 10.B sets the limit on $t_b$: "a player must return the ball before a second
#     bounce"
#   - Both sports have the same model here, so no number depends on the two-bounce rule

# %% [markdown]
# # Part 2: Results at Realistic Values

# %%
# Run the 6 cases for both sports, the 9 deuce serves, and the 3 speeds.
cases = utils.run_cases()
print("cases.shape=", cases.shape)
# Outcome: one row per sport, serve, speed, and case.

# %% [markdown]
# ## Cell 2.1: The Maps in Tennis
#
# **Goal**
# - See where the best region goes with each addition, for one serve

# %% [markdown]
# **Description**
# - Colors: `P(winner)` of each target, from 0 (red) to 1 (green)
# - Framed cells: the best region, within 2 standard errors of the highest cell
# - X: the center of the half; blue: player 1; dotted: 3 m from the net

# %%
# Plot the maps of tennis at the default speed of player 1.
_ = utils.plot_case_maps("Tennis", 1.5)
# Outcome: the bounce opens a red lane between the landing point and player 1.

# %% [markdown]
# **Reading the output**
# - Without a bounce the best region is a block around the center
#   - Moving the contact point alone barely changes it
# - With the bounce, a ball to the center runs on toward player 1, who picks it up
#   behind the landing point
# - The best region moves to the side away from player 2: cross-court

# %% [markdown]
# ## Cell 2.2: The Maps in Pickleball
#
# **Goal**
# - See the same for pickleball, against a player 1 at 3 m/s

# %%
# Plot the maps of pickleball with a faster player 1.
_ = utils.plot_case_maps("Pickleball", 3.0)
# Outcome: the center is out of the best region even without the bounce.

# %% [markdown]
# **Reading the output**
# - The court is short and the ball is slow, so player 1 reaches much more
# - The best region has cells within 3 m of the net in every panel
#   - The model has no net, so how short to aim cannot be read from these maps

# %% [markdown]
# ## Cell 2.3: The Middle Against the Best Target
#
# **Goal**
# - Count for how many serves the middle is still among the best targets, and how
#   much it loses

# %% [markdown]
# **Description**
# - Medians over the 9 serves, except the counts, which start with `n_`
# - `n_middle_best`: serves where the middle is in the best region
# - `region_dist_m`, `best_dist_m`: from the center to the nearest cell of the best
#   region, and to its highest cell
# - `best_p`, `center_p`: `P(winner)` of the highest cell and of the exact center,
#   with the range of `center_p` over the serves; `loss_points` is their difference,
#   in points of 0.01
# - `line_p`, `line_y`: the best target on the center line at any depth, which is not
#   the middle
# - `n_near_net`: serves whose best region has a cell within 3 m of the net; the
#   `far` columns leave those cells out

# %%
# Summarize the cases over the serves.
summary = utils.summarize_cases(cases)
display(summary.drop(columns="n_serves").round(3))
# Outcome: with both additions, `n_middle_best` is 0 except for one tie at 0.

# %% [markdown]
# **Reading the output**
# - Today's model
#   - Tennis: the middle is best for all 9 serves, at every speed
#   - Pickleball: it is best for 6 of 9 serves at 1.5 m/s, and for none at 3 m/s,
#     where the center already loses 3.9 points
# - With both additions the middle is not among the best targets for any serve, even
#   with half of the time to the second bounce
#   - Tennis at 1.5 m/s: the center has 0.45 with half of the time and 0.32 with
#     all of it, against 1.00 for the best target
#   - Pickleball at 1.5 m/s: 0.31 and 0.05, against 0.97
# - In tennis the loss depends a lot on the serve: from 0.22 to 0.86 at the center, at
#   1.5 m/s with half of the time
#   - After a wide serve the return to the center crosses the court and runs away from
#     player 1; after a serve down the T it runs straight at them
# - Leaving out the cells near the net does not bring the middle back
# - The `line` is not the middle: in tennis at 1.5 m/s a short ball on the center line,
#   2.8 m from the net, still has 0.99 with half of the time
#   - It is within 3 m of the net, where the missing net flatters the model, and it has
#     0.82 with all of the time
# - Pickleball at 5 m/s with all of the time: nothing wins, and every target ties at
#   about 0
#   - The counts of 3 and 9 there are those ties, not a return of the middle

# %% [markdown]
# ## Cell 2.4: The Center Against the Best Target at Each Speed
#
# **Goal**
# - Check that the result does not come from a slow player 1

# %% [markdown]
# **Description**
# - Median `P(winner)` over the 9 serves, of the exact center and of the highest cell of
#   the grid, from the table above
# - One table per speed of player 1

# %%
# Show the default speed of the model.
display(utils.make_center_best_table(summary, 1.5).round(2))
# Outcome: the best target wins almost always, in every case.

# %%
# Show the same at 3 m/s.
display(utils.make_center_best_table(summary, 3.0).round(2))
# Outcome: the center has about 0.04 in both sports, with half of the time.

# %%
# Show the same at 5 m/s.
display(utils.make_center_best_table(summary, 5.0).round(2))
# Outcome: the center is at about 0, and in pickleball so is the best target.

# %% [markdown]
# **Reading the output**
# - **1.5 m/s is not realistic**: the best target wins almost always, with 0.97 to 1.00
#   in every case
#   - It is about walking pace, so player 1 hardly defends
#   - Read that table as the gap between the center and the best target, not as the
#     share of the points that player 2 wins
# - The result does not come from the slow player 1: at 3 and 5 m/s the center falls
#   further
# - A faster player 1 brings down the best target in pickleball only: with both additions
#   and half of the time, to 0.80 at 3 m/s and 0.37 at 5 m/s
#   - In tennis it still has 0.92 or more at 5 m/s, so the speed alone does not make
#     tennis realistic; the other limits that favor player 2 are in Cell 4.1

# %% [markdown]
# ## Cell 2.5: Which Addition Matters More
#
# **Goal**
# - Split the change of `P(winner)` into the contact point alone, the bounce alone,
#   and both together

# %% [markdown]
# **Description**
# - Changes from the current model in points of 0.01, medians over the 9 serves, with
#   the same samples in every case
# - `interaction`: what both together change beyond the sum of the 2

# %%
# Split the changes, with half of the time to the second bounce.
display(utils.summarize_effects(cases, "half").round(1))
# Outcome: the bounce alone costs the center much more than the contact point.

# %%
# Split the changes, with all of the time to the second bounce.
display(utils.summarize_effects(cases, "full").round(1))
# Outcome: the upper bound; the order of the 2 additions is the same.

# %% [markdown]
# **Reading the output**
# - **Contact point alone**: small in tennis, at most 0.6 points at the center; in
#   pickleball 1.1, 11.9, and 34.5 points at 1.5, 3, and 5 m/s
# - **Bounce alone**: 15 to 88 points at the center with half of the time, and 28 to
#   98 with all of it
# - **Both**: 55 to 100 points
#   - In tennis they reinforce each other: at 1.5 m/s with half of the time the contact
#     point costs nothing alone, the bounce 15 points, and both 55
#   - The longer flight gives player 1 the time to get to the path of the ball
#   - In pickleball the interaction can be positive at 3 and 5 m/s, only because the
#     center is already close to 0 with the bounce alone

# %% [markdown]
# ## Cell 2.6: Where to Aim Instead
#
# **Goal**
# - Find the best target once the cells within 3 m of the net are left out

# %%
# Summarize the best targets with both additions.
display(utils.summarize_best_targets(cases).round(2))
# Outcome: cross-court for all 9 serves, wherever a return can win.

# %% [markdown]
# **Reading the output**
# - The best target is cross-court for every serve: the side away from player 2,
#   where the ball runs away from player 1
#   - The exception is pickleball at 5 m/s with all of the time, where every target
#     ties at 0
# - It is wide, but not on the line
#   - Tennis: 2.1 m from the center line, half way to the sideline, and up to 2.9 m
#     against a faster player 1, 1.2 m inside the sideline
#   - Pickleball: 2.0 m from the center line at 1.5 m/s, 1.0 m inside the sideline,
#     and 2.7 m against a faster player 1, only 0.3 m inside it
# - The depth is not advice: `from_net_m` often stops at the first row allowed, since
#   without a net shorter always looks better

# %% [markdown]
# ## Cell 2.7: One Assumption at a Time
#
# **Goal**
# - See whether the result depends on the values without a source

# %% [markdown]
# **Description**
# - Both additions with half of the time to the second bounce, the more cautious case
# - $e$ from 0.6 to 0.85 is grass to clay in tennis, and an assumption in pickleball
# - `n_middle_best`: serves out of 9 where the middle is in the best region

# %%
# Change one assumption at a time.
variants = utils.run_variants()
display(utils.summarize_variants(variants).round(1))
# Outcome: the middle is never best, whatever the assumption.

# %% [markdown]
# **Reading the output**
# - The middle is out of the best region for all 9 serves in every row
# - The size of the loss does depend on the assumptions
#   - In tennis the smallest is 19 points, at 1.5 m/s with a ball that keeps only 40%
#     of its speed: it takes longer to run on to player 1
#   - In pickleball it is also 19 points, at 5 m/s with $e = 0.85$, where the best
#     target hardly wins either

# %% [markdown]
# # Part 3: Sweep of the Time After the Bounce

# %% [markdown]
# ## Cell 3.1: `P(winner)` Against the Time
#
# **Goal**
# - See how fast the center loses, and whether the realistic times are past that point

# %% [markdown]
# **Description**
# - A fixed $t_b$ from 0 to 1 s, the same for every sample
# - 864 runs: every contact point at $c = 0.6$, and every $c$ from 0.4 to 0.9 at
#   today's and at the realistic contact point

# %%
# Run the sweep, which takes most of the time of the notebook.
specs = utils.make_sweep_specs()
sweep = utils.run_t_b_sweep(specs)
print("sweep.shape=", sweep.shape)
# Outcome: one row per run and time.

# %%
# Plot the best cell and the center against the time.
_ = utils.plot_t_b_sweep(sweep, cases)
# Outcome: the center drops before the gray band of the realistic times.

# %% [markdown]
# **Reading the output**
# - The center falls mostly between 0.1 and 0.5 s, and is almost flat after that:
#   player 1 either crosses the path of the ball early or never does
#   - So for the center the exact $t_b$ matters little above 0.5 s
# - The best cell in tennis hardly moves: there is always a side that player 1 cannot
#   reach
# - In pickleball a fast player 1 brings down the best cell too

# %% [markdown]
# ## Cell 3.2: The Smallest Time That Matters
#
# **Goal**
# - Find the smallest $t_b$ at which the middle leaves the best region

# %% [markdown]
# **Description**
# - Ranges over the 9 serves, in seconds, in steps of 0.05 s
# - Rows: distance of player 2's contact point from the net in meters; columns: $v_p$

# %%
# Find the thresholds of every run.
thresholds = utils.find_middle_thresholds(sweep)
is_base = thresholds["c"] == utils.BOUNCE_SPEED_RATIO
display(
    utils.summarize_thresholds(thresholds[is_base], "t_b_leave", "contact_y")
)
# Outcome: at most 0.30 s in tennis and 0.05 s in pickleball.

# %%
# The same, leaving out the cells within 3 m of the net.
display(
    utils.summarize_thresholds(thresholds[is_base], "t_b_leave_far", "contact_y")
)
# Outcome: the same thresholds, so the missing net does not decide them.

# %%
# The time at which the center loses more than 5 points to the best cell.
display(
    utils.summarize_thresholds(
        thresholds[is_base], "t_b_large_loss", "contact_y"
    )
)
# Outcome: later than leaving the best region, by up to about 0.15 s.

# %% [markdown]
# **Reading the output**
# - Tennis: the middle leaves at 0.15 to 0.30 s at 1.5 m/s with today's contact point,
#   and at 0.15 s from the baseline
#   - Half of the realistic time is about 0.34 to 0.39 s, already past every threshold
# - Pickleball: it leaves at 0 to 0.05 s at 1.5 m/s, and is out from the start at 3
#   and 5 m/s
# - A cell can leave the best region with a small loss, so the third table asks for 5
#   points: still at most 0.35 s, except for 2 wide serves in tennis at 1.5 m/s with
#   today's contact point, where the center never loses that much

# %% [markdown]
# ## Cell 3.3: The Speed After the Bounce
#
# **Goal**
# - See how the threshold depends on $c$, which has no source

# %%
# Show the thresholds for each `c`, with today's contact point.
is_today = thresholds["contact_y"] == 0
display(utils.summarize_thresholds(thresholds[is_today], "t_b_leave", "c"))
# Outcome: a slower ball after the bounce moves the threshold by about 0.1 s.

# %% [markdown]
# **Reading the output**
# - Tennis at 1.5 m/s: 0.25 to 0.40 s for $c = 0.4$, and 0.15 to 0.20 s for $c = 0.9$
#   - A slower ball takes longer to run on to player 1
# - With $c = 0.4$ and today's contact point, half of the realistic time (about 0.35 s)
#   falls inside the range, so this is where the middle is the closest to surviving

# %%
# Show that corner: tennis, 1.5 m/s, `c` = 0.4, half of the time to the second bounce.
slow_cases = utils.run_cases([1.5], c=0.4)
is_tennis = slow_cases["sport"] == "Tennis"
for case in ("bounce_half", "both_half"):
    rows = slow_cases[is_tennis & (slow_cases["case"] == case)]
    print(
        f"{case}: n_middle_best=",
        rows["is_middle_best"].sum(),
        "loss_points=",
        rows["loss_points"].round(1).tolist(),
    )
# Outcome: 1 of 9 serves with today's contact point, and none from the baseline.

# %% [markdown]
# **Reading the output**
# - Without the contact point behind the baseline, the middle is still best for 1 serve,
#   the short wide one, and loses less than 5 points for all of them
# - With it, the middle is out for all 9 serves: here the contact point decides

# %% [markdown]
# ## Cell 3.4: Does the Middle Come Back?
#
# **Goal**
# - Check that the middle does not return to the best region at a longer time

# %%
# Find the runs where the middle is best again, and how much a return wins there.
comebacks = thresholds[thresholds["comes_back"]]
print("n_comebacks=", len(comebacks), "of", len(thresholds))
print("sports and speeds=", set(zip(comebacks["sport"], comebacks["v_p"])))
print("highest best_p=", comebacks["comes_back_best_p"].max())
# Outcome: only pickleball at 5 m/s, where no target wins more than 0.0006.

# %% [markdown]
# **Reading the output**
# - The middle only comes back when player 1 reaches everything and all the targets tie
#   at 0
#   - There the model has nothing to say: the question becomes which target prepares
#     the next shot, as in the multi-shot model of #1232

# %% [markdown]
# ## Cell 3.5: Other Random Numbers
#
# **Goal**
# - Check that the thresholds do not come from the seed

# %%
# Repeat the main runs with seed 2.
seeds = utils.compare_seeds(specs, thresholds, 2)
moves_s = (seeds["t_b_leave_seed"] - seeds["t_b_leave"]).abs()
print("n_same=", (moves_s < 1e-9).sum(), "of", len(seeds))
print("largest move in s=", round(moves_s.max(), 2))
# Outcome: most thresholds are the same, and none moves by more than 0.1 s.

# %% [markdown]
# # Part 4: The Answer

# %% [markdown]
# ## Cell 4.1: Limits
#
# - **They make player 1 reach too much**
#   - Player 1 can play the ball up to the second bounce; half of the time is shown for
#     this reason
#   - $v_p$ has no acceleration phase
#   - Nothing stops player 1 behind the baseline: there is no fence
# - **They make player 2 win too much**
#   - The model has no net, so short targets look better than they are; best regions
#     within 3 m of the net are flagged
# - **They can go either way**
#   - Player 1 starts from the center of the baseline, and does not anticipate
#   - No drag and no spin; topspin would change both $e$ and $c$
#   - $c$, $h$, $e$ in pickleball, and $v_p$ = 3 and 5 m/s are assumptions
#   - The spread of the return does not depend on where player 2 hits it
#   - Only deuce serves; the ad side is the mirror image

# %% [markdown]
# ## Cell 4.2: Does "Aim for the Middle" Hold?
#
# No, in neither sport: at realistic values the middle is not among the best targets
# for any of the 9 serves, except where every target ties at about 0 (pickleball,
# player 1 at 5 m/s, all of the time to the second bounce). In tennis, with player 2
# hitting from 1 m behind the baseline and player 1 at 1.5 m/s, `P(winner)` at the
# center of the half is 0.45 if player 1 can use half of the time to the second
# bounce (0.22 to 0.86, depending on the serve), and 0.32 if they can use all of it,
# which is an upper bound on their reach; the best target still has 1.00. In
# pickleball the same numbers are 0.31 and 0.05, against 0.97, and at 3 m/s the
# middle is not the best target even in today's model. At 1.5 m/s, about walking
# pace, the best target wins almost always, which is not realistic, but a faster
# player 1 only makes the center worse: at 3 m/s with half of the time it has about
# 0.04 in both sports, against 1.00 and 0.80 for the best target. The bounce is what
# breaks the result: in tennis, at 1.5 m/s with half of the time, the contact point
# alone costs the center nothing, the bounce alone 0.15, and both together 0.55,
# because the longer flight gives player 1 the time to reach the path of the ball.
# The better advice is to aim cross-court, away from player 1, and inside the
# sideline: in tennis about half way between the center line and the sideline (2.1 m
# from the center line, and up to 2.9 m against a faster player 1), and in
# pickleball about 1 m inside the sideline (2.0 m from the center line, and closer
# to the sideline against a faster player 1). So "not at the lines" survives in
# tennis, and "the middle" does not. How deep to aim stays open, because the model
# has no net, and against a very fast player 1 in pickleball (5 m/s) almost no
# return wins outright, so only a multi-shot model can rank the targets there.
