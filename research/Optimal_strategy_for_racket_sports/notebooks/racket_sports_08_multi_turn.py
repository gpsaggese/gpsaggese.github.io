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
# # Where to Aim over Several Shots
#
# - This notebook asks where to aim when the point can go on: a target that wins the
#   most now can also open the court for the opponent, in tennis and pickleball
#   (#1232)
# - The pedagogical arc:
#   - The rally: the Milestone 2 shot, repeated with the players trading places
#   - Two checks: one shot is Milestone 2, and the grid of positions is fine enough
#   - The exact solution, between a lower and an upper bound
#   - Where the best target of one shot is not the best target of the rally, and what
#     it loses
#   - The assumptions, the questions for GP, and the design of the RL check
# - **All the results here are results of the no-bounce model**
#   - The point ends at the first bounce, unless the opponent is already there
#   - Real players also take the ball after the bounce, so these results can change
#     with another reach rule

# %%
# %load_ext autoreload
# %autoreload 2

import logging

# Outcome: edited modules reload on the next run, and `logging` is imported.
# %%
import helpers.hnotebook as hnotebook

from research.Optimal_strategy_for_racket_sports.notebooks import (
    racket_sports_08_multi_turn_utils as utils,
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
# # Part 0: How Much to Run

# %% [markdown]
# ## Cell 0.1: Reduced or Full Run
#
# - The reduced run takes about a minute, on one core
#   - Coarse grids, 4 x 8 cells in tennis and 4 x 5 in pickleball, and 1100 samples
#     per target
#   - The cells are not the ones of the full run, so the 2 runs do not compare cell
#     by cell
# - The full run takes about an hour
#   - The Milestone 2 grids, 10 x 15 cells in tennis and 9 x 10 in pickleball
#   - 5000 samples per target for the defaults, and 2000 for the slow ball corner
# - Both use seed 1, the seed of Milestone 2
# - The numbers quoted in the markdown of this notebook are from the full run, and
#   the saved outputs from the reduced one

# %%
# Set to `True` for the full run.
RUN_FULL_SIMS = False
config = utils.get_experiment_config(RUN_FULL_SIMS)
print("RUN_FULL_SIMS=", RUN_FULL_SIMS)
print("config=", config)
# Outcome: the reduced configuration, unless `RUN_FULL_SIMS` is changed.

# %% [markdown]
# # Part 1: The Rally

# %% [markdown]
# ## Cell 1.1: States, Targets, and Transitions
#
# - **State**: where the hitter hits from, and where the opponent stands
#   - The hitter is at the center of a target cell of the other half
#   - The opponent is at a corner of the cells, or between corners by interpolation
#     - The center of the baseline is a corner, and half a cell from any center
# - **Action**: the target cell, at a fixed ball speed
# - **Transition**: the ball lands around the target with the spread of Milestone 2
#   - Out: the hitter loses the point
#   - In and not reached before the first bounce: the hitter wins the point
#   - In and reached: the opponent hits next from the cell where the ball landed,
#     while the hitter runs toward the center of their baseline
# - **Value**: the probability that the hitter wins the point within $H$ shots, when
#   both players aim as well as possible
#   $$V_H(s) = \max_a E[win + reached \cdot (1 - V_{H-1}(s'))], \quad V_0 = 1$$
#   - $V_0 = 1$ belongs to the player who reached the ball after the last shot: the
#     last hitter did not win, so $V_1$ is the $P(winner)$ of Milestone 2
#   - With $V_0 = 0$ a reached ball would count as won, and $V_1$ would be $P(in)$
# - The landing points, the flight times, and the reach are the functions of notebook
#   01, and the same draws serve every state and every $H$
# - **Reach rule**: a function that `run_scenarios()` takes as `reach_rule`, so it
#   can be changed without changing the solver
#   - The only one so far is `NO_BOUNCE_RULE`, the rule of Milestone 2, and it labels
#     every table and figure

# %% [markdown]
# ## Cell 1.2: One Shot Is Milestone 2
#
# **Goal**
# - Check that $H = 1$ gives the Milestone 2 map, before trusting any longer rally

# %% [markdown]
# **Description**
# - The default deuce serve of notebook 05, on the Milestone 2 grid with 5000 samples
#   per target, in both runs
# - `max_abs_diff_p_winner`: the largest difference over the targets
#   - The 2 maps use the same draws, so they must be equal, not only close

# %%
# Compare `H = 1` with the Milestone 2 map, for each sport.
one_shot_checks = utils.check_one_shot(config)
display(one_shot_checks)
# Outcome: no difference in `P(winner)`, in both sports.

# %% [markdown]
# # Part 2: The Exact Solution

# %% [markdown]
# ## Cell 2.1: Backward Induction Between Two Bounds
#
# **Goal**
# - Solve the rally with no limit on the shots, and know how far the answer can be
#   from it

# %% [markdown]
# **Description**
# - $V_0 = 1$ is above any value, and each step turns an upper bound into a lower one
#   - An odd $H$ gives a lower bound: a rally still open is lost by the first hitter
#   - An even $H$ gives an upper bound: a rally still open is won by them
# - The induction stops at the first odd $H$ where the 2 bounds are within 0.01 in
#   every state, or at $H = 20$
# - The scenarios
#   - `defaults`: the Milestone 2 defaults, with the ball at $v_0$
#   - `slow_ball_corner`: the slow ball and the fast player of notebook 05, 5 m/s and
#     6 m/s
#     - A corner case, not a realistic setting: both are at the end of the sliders,
#       and the players run faster than the ball flies

# %%
# Solve every scenario for each sport.
results = utils.run_scenarios(config)
print("len(results)=", len(results))
# Outcome: one solved rally per scenario and sport.

# %%
# Show the `H` reached and the largest gap between the 2 bounds.
display(utils.summarize_convergence(results))
# Outcome: `is_converged` is True where the bounds met the tolerance.

# %%
# Plot the gap between consecutive bounds against `H`.
_ = utils.plot_convergence(results, config.gap_tol)
# Outcome: the defaults close at once, and the corner slowly.

# %% [markdown]
# **Reading the output** (no-bounce model)
# - `defaults`: the bounds meet at $H = 3$
#   - The largest gap is 0 in tennis and $7 \cdot 10^{-7}$ in pickleball
#   - Almost no ball is reached before its first bounce, so almost no rally gets to a
#     second shot, and there is nothing left to solve
# - `slow_ball_corner` in pickleball: $H = 11$, with a largest gap of 0.005
# - `slow_ball_corner` in tennis: it did not converge by the cap of $H = 20$
#   - The largest gap is 0.054, and it is 0.01 or more in 58% of the states, so the
#     values are known to about 5 points
#   - The gap falls by about 11% per shot, so 0.01 would need $H$ of about 35
#   - The targets are steadier than the values: 99.5% of the states have a target
#     that is the best under both bounds
#   - It converges at $H = 19$ on the coarse grid of the reduced run

# %% [markdown]
# ## Cell 2.2: Error of the Grid of Positions
#
# **Goal**
# - Check the values that the induction reads between the positions of the grid

# %% [markdown]
# **Description**
# - Random states with the opponent anywhere on their half, at the last $H$
#   - `error`: the interpolated value against a direct computation at the exact
#     position of the opponent
#   - `cell_error`: the same, with the hitter also anywhere in their cell instead of
#     at its center

# %%
# Compare the grid with direct computations, for each scenario and sport.
for (scenario, sport_name), result in results.items():
    grid_checks = utils.check_interpolation(result, config.n_check_points, 1)
    print("scenario=", scenario, "sport_name=", sport_name)
    display(grid_checks[["error", "cell_error"]].agg(["mean", "max"]).round(4))
# Outcome: the mean and the largest errors, as probabilities.

# %% [markdown]
# **Reading the output** (no-bounce model)
# - `defaults`: the largest error is 0 in tennis and 0.005 in pickleball
# - `slow_ball_corner`
#   - `error`: at most 0.026 in tennis and 0.032 in pickleball, 0.002 on average
#   - `cell_error`: at most 0.10 in tennis and 0.13 in pickleball, 0.010 and 0.015
#     on average
# - So in the corner the bounds are exact for the grid, not for the court: a single
#   state can be off by more than the tolerance of 0.01, and a loss of a few points
#   there is not a result

# %% [markdown]
# # Part 3: One Shot Against the Rally

# %% [markdown]
# ## Cell 3.1: Where the One-Shot Target Is Not the Best
#
# **Goal**
# - Count the states where the best target of one shot is not the best target of the
#   rally, and measure what it loses there

# %% [markdown]
# **Description**
# - The one-shot target is the middle of the best region of $H = 1$, the star of
#   Milestone 2
# - A target is **robustly best** if it is in the best region (within 2 standard
#   errors of the highest) under both bounds
# - The loss is what the hitter gives up by aiming there now, and then playing the
#   rally as well as possible, in points of $P(win)$
# - Columns
#   - `pct_no_winner`: states where one shot never wins, so all its targets tie
#   - `pct_not_robust`: states where the one-shot target is not robustly best
#   - `pct_tie_not_robust`: states where no target tied with it is either
#   - `max_loss_points`, `max_tie_loss_points`: the largest loss of the one-shot
#     target, and of the best of the targets tied with it
#   - `median_move_m`: how far the target moves, where it is not robustly best
#   - `pct_near_net`: states whose robust region comes within 3 m of the net
#   - `pct_lost_near_net`: among the states of `pct_tie_not_robust`, the ones whose
#     one-shot target is within 3 m of the net
# - The ad side is the mirror image of the deuce side, so it needs no run

# %%
# Compare the one-shot target with the rally, over all the states and after a serve.
display(utils.summarize_results(results).round(2))
# Outcome: 2 rows per scenario and sport.

# %% [markdown]
# **Reading the output** (no-bounce model)
# - `defaults`: these rows do not test whether planning ahead matters
#   - The first hitter almost always wins: the median $V_1$ is 1.000 in tennis and
#     0.998 in pickleball
#   - The probable cause is the reach rule, which ends the point at the first bounce:
#     without a second shot, one shot and the rally are the same problem
#   - So the zeros of these rows are not a result about tennis or pickleball
# - `slow_ball_corner`: it is not robustly best in 58.8% of the states in tennis and
#   59.1% in pickleball
#   - Many are ties: one shot never wins in 36.9% and 24.6% of the states, and then
#     its target is arbitrary
#   - With the ties excluded, 20.2% and 28.4% are left
#   - The largest loss is 45.5 points in tennis and 41.5 in pickleball, 45.5 and 40.3
#     with the ties excluded
#   - After a deuce serve: none of the 40 states in tennis, and 14 of 28 in
#     pickleball, with a loss of up to 34.3 points
# - **Caution**: `pct_lost_near_net` is 100% in both sports
#   - Wherever one shot and the rally disagree, ties excluded, one shot aims next to
#     the net, at a median of 0.4 m in tennis and 0.3 m in pickleball
#   - The model has no net, so it overrates these drop shots: the corner shows how a
#     one-shot target can lose, not how much it would lose on a real court

# %% [markdown]
# ## Cell 3.2: Best Targets on the Same Court
#
# **Goal**
# - See the best targets of one shot and of the rally for the return of the default
#   deuce serve

# %% [markdown]
# **Description**
# - The fill and the star are the best region of one shot and its middle
# - The outline and the diamond are the robust region of the rally and its middle
# - The title flags the tennis regions within 3 m of the net: the model has no net,
#   so it does not see the balls that would hit it

# %%
# Plot the best targets for the return of the default deuce serve.
_ = utils.plot_best_targets(results)
# Outcome: the 2 regions of each panel, on the same court.

# %%
# Plot them where the one-shot target loses the most, for the slow ball corner.
corner_results = {
    key: result
    for key, result in results.items()
    if key[0] == "slow_ball_corner"
}
_ = utils.plot_best_targets(
    corner_results, use_largest_loss=True, figsize=(9.0, 8.0)
)
# Outcome: the target of the rally is far from the one of one shot.

# %% [markdown]
# **Reading the output** (no-bounce model)
# - Return of the default deuce serve
#   - `defaults`: the 2 regions are the same problem solved twice, since almost no
#     rally gets to a second shot
#   - `slow_ball_corner`: the one-shot target is inside the region of the rally,
#     which has one more cell; in tennis it is about 2 m from the net, so it is
#     flagged
# - Where the one-shot target loses the most, with the hitter near their baseline
#   - One shot aims next to the net for a rare winner, 4% of the time in tennis and
#     6% in pickleball
#   - The rally aims deep and central, 9.9 m from the net in tennis and 5.0 m in
#     pickleball: it gives up the rare winner to keep the ball in
#   - The hitter then wins the point 46% to 52% of the time in tennis, and 47% in
#     pickleball

# %% [markdown]
# ## Cell 3.3: Maps of What the One-Shot Target Loses
#
# **Goal**
# - See from which positions the later shots matter

# %% [markdown]
# **Description**
# - By hitter position: the opponent is at the center of their baseline
# - By opponent position: the hitter returns the default deuce serve
# - The best of the targets tied with the one-shot target, so a tie of one shot does
#   not count as a loss

# %%
# Plot the loss in the defaults.
_ = utils.plot_loss_maps(results, "defaults", column="tie_loss_points")
# Outcome: empty maps, since almost no rally gets to a second shot.

# %%
# Plot the loss in the slow ball corner.
_ = utils.plot_loss_maps(results, "slow_ball_corner", column="tie_loss_points")
# Outcome: the loss is concentrated in a few positions.

# %% [markdown]
# **Reading the output** (no-bounce model)
# - `defaults`: the maps are empty because the point ends at the first bounce, so
#   they say nothing about planning ahead
# - `slow_ball_corner`, by hitter position: the loss is at the back of the court
#   - Tennis: from 9.1 m of the net, up to 41.5 points at 10.7 m; at 11.5 m one shot
#     never wins, so all its targets tie
#   - Pickleball: from 4.4 m of the net, up to 34.6 points at 6.4 m
# - `slow_ball_corner`, by opponent position: the loss is a ring around the spot in
#   front of the hitter
#   - Inside, the opponent reaches everything, and all the targets of one shot tie
#   - Outside, the winner is likely, and one shot and the rally agree
#   - On the ring a winner is possible but unlikely, and one shot goes for it: up to
#     42.7 points in tennis and 38.0 in pickleball

# %% [markdown]
# # Part 4: Summary and Next Step

# %% [markdown]
# ## Cell 4.1: Summary
#
# - All of this is for the no-bounce model
# - One shot of the rally is Milestone 2, with no difference in $P(winner)$
# - The defaults do not answer the question of this notebook: the point ends at the
#   first bounce, so almost no rally gets to a second shot
# - In the slow ball corner planning ahead changes the target, where a winner is
#   possible but unlikely
#   - One shot goes for it next to the net, and the rally keeps the ball in, deep and
#     central
#   - This happens from the back of the court when the opponent is at their baseline,
#     and on the return of serve when the opponent is closer
# - Limits of the corner result
#   - It is not a realistic setting
#   - The model has no net, and every disagreement is about a target next to it
#   - In tennis the values are known to about 5 points, since $H = 20$ is not enough
#   - The grid adds an error of up to 13 points in a single state

# %% [markdown]
# ## Cell 4.2: Assumptions and Questions for GP
#
# - Assumptions of the rally, none of them measured
#   - **Recovery**: after a shot the hitter runs to the center of their baseline at
#     $v_p$, with no reaction delay, and stops there
#   - The opponent stands still for $t_r$, then runs to the ball, as in Milestone 2
#   - A player who reaches the ball returns it with the same spread, however far they
#     ran (#786)
#   - They hit from the center of the cell where the ball landed
#   - The ball speed is fixed, and there is no net
#   - **No bounce**: the opponent must be at the landing point when the ball lands
#     (GP on #690, for one shot)
# - Questions
#   - Bounce: for rallies, can the opponent take the ball after the first bounce, and
#     until when: the second bounce, or the back of the court?
#     - This opens again the decision of #690 to ignore the bounce
#     - It also needs a rule for where and when they hit: here they hit from the
#       landing cell, at the time of the bounce
#   - Net: every disagreement of the corner is about a target next to the net; do we
#     want a net in the model before we read these results?
#   - Recovery: the center of the baseline, or the bisector of the angles that the
#     opponent can play?
#   - Is $v_p = 1.5$ m/s too slow for a study of rallies?
#   - Horizon: is $H = 20$ enough for the tennis corner, given that its targets are
#     already stable, or do we want the values to 0.01 too?

# %% [markdown]
# ## Cell 4.3: Design of the RL Check
#
# - Not built: it comes after GP sees the exact results
# - **Goal** (P10): PPO against the exact opponent finds the targets of Part 3 from
#   the reward only
# - **Env**: a Gymnasium env whose episode is one point, after `ReturnEnv` of
#   notebook 06
#   - Observation: the hitter and the opponent, 4 floats, seen from the hitter, and
#     rescaled to $[-1, 1]$ for the agent
#   - Action: `Discrete`, one per target cell
#   - `reset()`: the agent returns a deuce serve, or starts from a random state, so
#     that it sees the states where the targets differ
#   - `step()`: one landing point for the agent, and if it is reached, one for the
#     opponent, who plays the exact best target of their state
#     - The episode ends when a ball is out or not reached
#     - Otherwise the next observation is the next shot of the agent
#   - Reward: 1 when the agent wins the point, else 0, with no discount
#   - Limit: `truncated` after 50 shots, since 20 are not enough in the tennis
#     corner
# - **Same game**: the env plays on the grid of this notebook, with the interpolation
#   as a random move to one of the 4 nearest corners, so its exact value is known
# - **Checks**, in this order
#   - `check_env()`, then the env against `compute_state_map()` with $H = 1$
#   - The exact policy in the env wins between the 2 bounds, within 2 standard errors
#   - PPO, with a pass rule written before the run: its expected regret against the
#     exact values, and its greedy target in the robust region
# - **Which scenario**: one where rallies last; with the no-bounce model that is only
#   the slow ball corner, so the reach rule comes first
# - **Limit**: the opponent uses the exact solution, so this checks the agent only;
#   self-play would find both players from the reward, and is a later step
