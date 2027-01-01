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
# # Which Variables Matter: Sensitivity of the Winner Probability
#
# - This notebook keeps the Milestone 2 model with all its variables and asks which
#   of them change the probability of a winner, for tennis and pickleball (#694,
#   #789)
#   - The defaults are those of the model of `racket_config.yaml`: `pong`, where
#     player 1 runs at 3 m/s and player 2 hits from behind the baseline
# - The pedagogical arc:
#   - One setting at a time, around the defaults and around a fast player 1
#   - The corners of the settings, and the best serve for player 1
#   - What player 2 loses by aiming at the middle of the half, and how the best
#     target moves as their error grows
#   - The speed ratio $v_p / v_b$ with no reaction time, and what a realistic
#     reaction time changes
#   - A summary of which variables matter and which do not

# %%
# %load_ext autoreload
# %autoreload 2

import dataclasses
import logging

# Outcome: edited modules reload on the next run, and `dataclasses` and `logging`
# are imported.
# %%
import helpers.hnotebook as hnotebook

from research.Optimal_strategy_for_racket_sports.notebooks import (
    racket_sports_05_variable_sensitivity_utils as utils,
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
# ## Cell 0.1: Reduced or Full Runs
#
# - The reduced runs take a few minutes, on one core
#   - Fewer sweep values, one serve side, a 1 m serve grid, and 2000 samples per
#     target
#   - In the error sweep of Cell 1.6, 4 factors instead of 9 and one seed
#   - The cells of each map are the same as in the full runs, so a reduced result
#     compares cell by cell with a full one
# - The full runs take about 12 minutes, most of them for the error sweep
#   - The default grid and 5000 samples per target of Cell 2.1 of notebook 01
#   - 200,000 samples per target in the error sweep
#   - Seed 1, so each map repeats exactly from its settings string
# - The numbers quoted in the markdown of this notebook are from the full runs of the
#   model `pong`, which is also the model of the paper

# %%
# Set to `True` for the full runs.
RUN_FULL_SIMS = False
config = utils.get_experiment_config(RUN_FULL_SIMS)
print("RUN_FULL_SIMS=", RUN_FULL_SIMS)
print("config=", config)
if RUN_FULL_SIMS:
    # Fail now, and not after the long run, if there is nowhere to save the data.
    figure_data_dir = utils.get_figure_data_dir()
# Outcome: the reduced configuration, unless `RUN_FULL_SIMS` is changed.

# %% [markdown]
# # Part 1: One Setting at a Time

# %% [markdown]
# ## Cell 1.1: Sweeps Around the Defaults
#
# **Goal**
# - See how far each setting moves the winner probability when the others stay at
#   their defaults

# %% [markdown]
# **Description**
# - Settings
#   - `ball_speed`: from 5 m/s to the sport's fastest ball
#   - `v_p`: speed of player 1, from 0 to 6 m/s
#   - `t_r`: reaction time of player 1, from 0 to 1 s
#   - `std_x2`, `std_y2`: spread of the return, from 0.1 to 3 m
# - Panels, one row per setting
#   - `highest P(winner)`: the highest cell of the map, with a 2 SE band
#   - `best region`: the fraction of cells within 2 SE of the highest
#   - `best region centroid y`: where the region sits; more negative is deeper
# - Every map of a sweep uses the same seed, so a change between 2 values comes
#   from the setting and not from sampling noise

# %%
# Run the sweeps around the defaults and around a fast player 1.
sweeps = utils.run_all_sweeps(config)
print("sweeps.shape=", sweeps.shape)
# Outcome: one row per map, with its settings string in the `settings` column.

# %%
# Plot the sweeps around the defaults.
_ = utils.plot_sweeps(sweeps, "sweep_defaults")
# Outcome: the 2 spreads and a slow ball pull the highest `P(winner)` far from 1.

# %% [markdown]
# **Reading the output**
# - A slow ball costs player 2 winners even at the default `v_p`
#   - At 5 m/s the highest $P(winner)$ falls to 0.871 in tennis and 0.666 in
#     pickleball
#   - The fastest ball gives 1.000 and 0.997
# - A faster player 1 costs winners in pickleball: from 0.998 to 0.868 over the `v_p`
#   sweep, and nothing in tennis
# - The best region shrinks and moves toward the net as `v_p` rises: from 42 to 12
#   cells in tennis, and from 10 to 1 in pickleball
# - Saturation: the highest $P(winner)$ is 1.000 for many tennis settings
#   - It cannot rank those settings, so read the mean over the half as well

# %% [markdown]
# ## Cell 1.2: Sweeps Around a Fast Player 1
#
# **Goal**
# - See whether the settings that do not matter at the defaults start to matter
#   when player 1 is fast

# %% [markdown]
# **Description**
# - The same sweeps and panels as Cell 1.1, with `v_p` = 6 m/s, the slider maximum
#   - It is a fast player 1, not a measured value: the paper's references give 0.55
#     to 1.9 m/s around the split step, and no peak speed

# %%
# Plot the sweeps around a fast player 1.
_ = utils.plot_sweeps(sweeps, "sweep_fast_p1")
# Outcome: the ball speed now matters a lot in both sports.

# %% [markdown]
# **Reading the output**
# - A slow ball is what lets a fast player 1 get to the returns
#   - At 5 m/s both sports are a tie at 0: player 1 reaches every return in time, so
#     no target is the best, and the best region is the whole half
#   - Tennis is back at 0.927 with 10 m/s, and pickleball at 0.868 only with its
#     default ball, 12 m/s
# - Reaction time matters more than at the defaults: in pickleball the highest
#   $P(winner)$ goes from 0.721 with no reaction time to 0.997 with 1 s
#   - The distance lost while reacting is $v_p t_r$, so 1.2 m at 6 m/s and 0.2 s

# %% [markdown]
# ## Cell 1.3: Maps Along the `v_p` Sweep
#
# **Goal**
# - See where the reach of player 1 removes winners on the court, as `v_p` rises

# %% [markdown]
# **Description**
# - One map per value of `v_p`, cropped to player 1's half, all else at the defaults
#   - The outline is the best region, and the star its middle
#   - A map where every target is at 0 has neither: a tie at 0

# %%
# Plot the maps along the `v_p` sweep, for each sport.
for sport_name in config.sports:
    map_config = utils.get_default_map_config(
        sport_name, n_samples=config.n_samples
    )
    v_ps = [0.0, 1.5, 3.0, 4.0, 6.0]
    _ = utils.plot_montage(
        [dataclasses.replace(map_config, v_p=v_p) for v_p in v_ps],
        [f"v_p = {v_p:g}" for v_p in v_ps],
        f"{sport_name}: v_p sweep, other settings at the defaults",
    )
# Outcome: the dip around player 1 grows, and the best region moves toward the net.

# %% [markdown]
# ## Cell 1.4: Maps Along the Ball Speed Sweep, Fast Player 1
#
# **Goal**
# - See how a slower ball hands the court to a fast player 1

# %% [markdown]
# **Description**
# - One map per ball speed, with `v_p` = 6 m/s and all else at the defaults

# %%
# Plot the maps along the ball speed sweep, for each sport.
for sport_name in config.sports:
    map_config = dataclasses.replace(
        utils.get_default_map_config(sport_name, n_samples=config.n_samples),
        v_p=utils.V_P_MAX_MPS,
    )
    values = utils.get_sweep_values(sport_name)["ball_speed"]
    balls = [values[0], values[2], values[4], values[-3], values[-1]]
    _ = utils.plot_montage(
        [dataclasses.replace(map_config, ball_speed=ball) for ball in balls],
        [f"ball = {ball:g} m/s" for ball in balls],
        f"{sport_name}: ball speed sweep, v_p = 6 m/s, other settings at the"
        " defaults",
    )
# Outcome: at 5 m/s both sports are a tie at 0, and with a faster ball the best
# target moves away from the net.

# %% [markdown]
# ## Cell 1.5: What the Middle Loses
#
# **Goal**
# - Measure in points of $P(winner)$ what player 2 loses by aiming at the middle of
#   the half, instead of only counting the serves where the middle is best

# %% [markdown]
# **Description**
# - The middle is the 2 cells that touch the exact center of the half, and its value
#   is the one of the better cell
#   - The exact center is on the edge between them: its $P(winner)$ is another
#     number, lower in pickleball
# - The 9 deuce serves, with 20,000 samples per target, the same in the reduced and
#   the full runs
# - Columns, each `_low` and `_high` over the serves
#   - `n_middle_best`: serves with a cell of the middle in the best region
#   - `loss_points`: the best target against the middle
#   - `gain_points`: the best target against the best one on the center line, when
#     both are at least `min_depth_m` from the net
#   - `off_center_m`, `depth_m`: distances of the best target from the center line
#     and from the net

# %%
# Compare the middle with the best target of each map.
losses = utils.run_middle_loss(config)
middle_loss = utils.summarize_middle_loss(losses)
print("middle_loss.shape=", middle_loss.shape)
# Outcome: one row per sport, `v_p`, `n_samples`, `seed`, and `min_depth_m`.

# %%
# Show what the middle loses for each speed of player 1.
is_main = (middle_loss["n_samples"] == middle_loss["n_samples"].max()) & (
    middle_loss["seed"] == middle_loss["seed"].min()
)
is_whole_half = middle_loss["min_depth_m"] == 0.0
columns = ["sport", "v_p", "n_serves", "n_middle_best"]
columns += ["loss_points_low", "loss_points_high"]
display(middle_loss.loc[is_main & is_whole_half, columns].round(3))
# Outcome: about 0 in tennis up to 4 m/s, and more at each speed in pickleball.

# %%
# Show what the side gains over the center line in pickleball.
default_v_p = utils.get_default_map_config("Pickleball").v_p
is_default = middle_loss["v_p"] == default_v_p
is_pickleball = middle_loss["sport"] == "Pickleball"
columns = ["min_depth_m", "gain_points_low", "gain_points_high"]
columns += ["off_center_m_low", "off_center_m_high", "depth_m_low"]
columns += ["depth_m_high", "best_p_winner_low", "best_p_winner_high"]
display(middle_loss.loc[is_main & is_default & is_pickleball, columns].round(3))
# Outcome: the side is always better, and it gains more farther from the net.

# %%
# Show how the count of tennis depends on the samples, at the default `v_p`.
is_tennis = middle_loss["sport"] == "Tennis"
columns = ["n_samples", "seed", "n_serves", "n_middle_best", "loss_points_low"]
columns += ["loss_points_high", "n_region_cells_low", "n_region_cells_high"]
is_shown = is_tennis & is_default & is_whole_half
samples = middle_loss.loc[is_shown, columns].sort_values(["n_samples", "seed"])
display(samples.round(3))
# Outcome: the count and the region change, and the loss stays about 0.

# %% [markdown]
# **Reading the output**
# - Tennis: the middle is best or tied
#   - It loses at most 0.02 points at 3 m/s, over 2 seeds and 2 sample sizes
#   - It loses at most 0.1 points at 4 m/s, and 2.5 at 6 m/s
# - Pickleball: the middle loses more the faster player 1 runs
#   - 0.6 to 0.7 points at 1.5 m/s, 7.0 to 9.8 at 3 m/s, and 17.5 to 23.9 at 4 m/s
#   - At 3 m/s most of it comes from aiming short: with targets at least 3 m from the
#     net the side gains 4.7 to 7.5 points over the center line
#   - So "aim to the side" depends on the 3 m/s, which is an assumption
# - How much the side gains in pickleball depends on how short player 2 can aim
#   - 1.0 to 1.6 points over the center line, with a target 2.3 m from the net
#   - 14.3 to 19.0 points, with targets at least 3.5 m from the net
#   - The model has no net, so the side is a result and the depth is not
# - The best pickleball target is not cross-court: the 2 sides of the center line
#   differ by less than 1 point
#   - Cross-court needs the second bounce of notebook 09, which is off here
# - Read the loss in tennis, not the count: where the best $P(winner)$ is 1 its
#   standard error is 0, so the best region depends on the number of samples
#   - It has 27 to 28 cells with 5,000 samples, and 17 to 20 with 20,000
#   - The count goes from 9 to 7 of 9 serves with seed 2, while the loss stays at
#     0.02 points or less

# %% [markdown]
# ## Cell 1.6: How the Best Target Moves with the Error
#
# **Goal**
# - See where player 2 should aim, and what the middle loses, when their return is
#   more or less accurate than the default

# %% [markdown]
# **Description**
# - Both spreads, `std_x2` and `std_y2`, are multiplied by the same factor: 1 is the
#   default, and 2 is a player with twice the error
# - The 9 deuce serves, as in Cell 1.5
#   - Full runs: 9 factors from 0.25 to 3, 200,000 samples per target, seeds 1 and 2
#   - Reduced runs: 4 factors, 2000 samples, and seed 1
# - Columns, each `_low`, `_median`, and `_high` over the serves and the seeds
#   - `loss_points`, `off_center_m`, `depth_m`: as in Cell 1.5
#   - `best_p_winner`: the highest $P(winner)$

# %%
# Compare the middle with the best target for each factor of the error.
errors = utils.run_error_sweep(config)
error_sweep = utils.summarize_error_sweep(errors)
print("error_sweep.shape=", error_sweep.shape)
# Outcome: one row per sport, `min_depth_m`, and `factor`.

# %%
# Show what the middle loses, and where the best target is.
columns = ["sport", "min_depth_m", "factor", "loss_points_low"]
columns += ["loss_points_median", "loss_points_high"]
columns += ["off_center_m_low", "off_center_m_high", "depth_m_low"]
columns += ["depth_m_high", "best_p_winner_low", "best_p_winner_high"]
display(error_sweep[columns].round(3))
# Outcome: in pickleball the loss goes up and then down, and the best target moves to
# the center line.

# %% [markdown]
# **Reading the output**
# - Pickleball: with more error the best target moves to the center line
#   - It is 1.4 m from the line at factor 1, 0.7 m at factor 2, and on it at factor 3
#   - From factor 0.5 on it stays 2.3 m from the net
# - Pickleball: the loss of the middle has a peak
#   - 7.8 to 10.3 points at factor 1.25, against at most 1.1 at factor 0.5 and 1.4 at
#     factor 3
#   - With a tiny error almost every target wins, and with a very large one the aim
#     hardly matters
#   - With targets at least 3 m from the net the peak is 4.4 to 7.0 points, at
#     factor 1, and the best target moves to the center line too
# - Tennis: the middle loses at most 1.6 points, at factor 2.5
#   - Mostly because it is a little too deep: the best target is 5.2 m from the net,
#     and the middle 5.9 m
#   - The side gains at most 0.06 points over the center line
# - Judge the middle by its loss, not by the best region: the region shrinks with
#   more samples, so the middle can leave it and lose almost nothing
# - Caveats
#   - The targets are cells, 0.7 m apart across the court in pickleball and 0.8 m in
#     tennis, so the best one moves in steps
#   - At factors 0.25 and 0.5 several cells are tied for the best
#   - The model has no net, so the depth is not a result, and the point ends at the
#     first bounce

# %% [markdown]
# # Part 2: Corners and the Best Serve

# %% [markdown]
# ## Cell 2.1: The Corners of the Settings
#
# **Goal**
# - Check GP's idea on #694: there are regions of the settings where the values do
#   not matter, and the central serve should be the best one

# %% [markdown]
# **Description**
# - Corners: 9 serves x 3 ball speeds x 3 values of `v_p`, per side and per sport
#   - Serves: wide, body, and T, each short, mid, and deep
#   - Ball speed: 5 m/s, the default, and the sport's fastest ball
#   - `v_p`: 0, the default, and 6 m/s
# - The score of a serve is the highest $P(winner)$ that player 2 can get after it,
#   so the best serve for player 1 has the lowest score
# - Each cell of the table shows the score and, below it, the mean over the half
#   - A box marks a serve lower than the highest of its row by more than 2 standard
#     errors of the difference; a row with no box is a tie within noise

# %%
# Run the corners.
corners = utils.run_corners(config)
print("corners.shape=", corners.shape)
# Outcome: one row per serve, corner, side, and sport.

# %%
# Plot the serve table of tennis.
_ = utils.plot_serve_table(corners, "Tennis")
# Outcome: the only row with boxes is the slow ball at the default `v_p`, and the
# row below it is a tie at 0.

# %%
# Plot the serve table of pickleball.
_ = utils.plot_serve_table(corners, "Pickleball")
# Outcome: the same 2 rows have the lowest scores.

# %% [markdown]
# **Reading the output**
# - The highest $P(winner)$ is at least 0.99 in 126 of 162 tennis corner runs, and in
#   72 of 162 pickleball ones
# - A slow ball (5 m/s) matters as soon as player 1 runs
#   - At the default 3 m/s: 0.847 to 0.873 in tennis, and 0.635 to 0.667 in
#     pickleball, over the serves
#   - At 6 m/s: a tie at 0 on all 18 serves of both sports, so no serve is the best
# - With `v_p` = 6 m/s and the default ball, pickleball falls to 0.843 to 0.868
# - The serve matters little: the scores of a row differ by at most 3.1 points
#   - The best serve for player 1 is wide and short, not deep
#   - The depth alone moves the score by about 2.3 points at most: a deep against a
#     short wide serve in pickleball, with a slow ball and player 1 at 3 m/s
#     - Measured apart, as the mean of 3 seeds with 50,000 samples per target: the
#       5,000 of this table are too few for a difference this small
#   - This comes from an assumption: player 2 always hits the return at the same
#     distance from the net, so a deep serve does not push them back

# %% [markdown]
# ## Cell 2.2: The Best Serve per Corner
#
# **Goal**
# - Read the best serve of each corner, and how many serves tie with it

# %% [markdown]
# **Description**
# - `best_serve`: the serve with the lowest score
#   - `tie at 0`: player 1 reaches every return after 2 or more serves, so none of
#     them is the best
# - `max_p_winner`: its score
# - `highest_over_serves`: the score of the worst serve of the corner
# - `n_tied`: serves within 2 standard errors of the best one, itself included

# %%
# Find the best serve of each corner, and show the corners where serves differ and
# the ones with a tie at 0.
best_serves = utils.find_best_serves(corners)
n_serves = corners["serve_name"].nunique()
is_shown = (best_serves["n_tied"] < n_serves) | (
    best_serves["best_serve"] == utils.TIE_AT_0
)
display(best_serves[is_shown].round(3))
# Outcome: outside these corners all the serves tie, so no serve is best.

# %% [markdown]
# ## Cell 2.3: The Serve Map
#
# **Goal**
# - Look between the named serves: the score of every legal deuce serve

# %% [markdown]
# **Description**
# - A grid of serve landing points, 0.5 m apart in the full runs, 1 m in the reduced
#   - The reduced runs draw only the corner of a fast player 1 and a slow ball
# - One color scale from 0 to 1 in all the panels, so a flat panel looks flat
# - The triangle marks the lowest score, the best serve for player 1
#   - There is none where 2 or more serves have a score of 0: a tie at 0

# %%
# Run the serve maps and plot them.
serve_map = utils.run_serve_map(config)
_ = utils.plot_serve_maps(serve_map)
# Outcome: with a slow ball and a fast player 1, every serve is a tie at 0.

# %% [markdown]
# **Reading the output**
# - With a slow ball and a fast player 1, all the serves are a tie at 0
# - With the default ball the serve hardly matters
#   - Tennis: every serve scores 1.000, so the triangle marks the first of many ties
#   - Pickleball: 0.976 to 0.978 at 3 m/s, and 0.845 to 0.868 at 6 m/s, with the
#     lowest score at (-2.8, 2.4), wide and short
# - GP's expectation, that the central serve is the best, does not show, but the
#   difference is small
#   - The serve only changes how far to the side player 2 hits from: after a wide and
#     short serve the return flies farther, so player 1 has more time to run
#   - The depth of the serve does not push player 2 back, since the model has them at
#     the same distance from the net after every serve: an assumption

# %% [markdown]
# # Part 3: The Speed Ratio and the Reaction Time

# %% [markdown]
# ## Cell 3.1: Scale Both Speeds, With No Reaction Time
#
# **Goal**
# - Check that with $t_r = 0$ the map depends on the two speeds only through the
#   ratio $r = v_p / v_b$ (#789)

# %% [markdown]
# **Description**
# - Player 1 reaches a landing point at distance $dist$, with flight distance $d$, if
#   $$dist \le v_p \max(0, d / v_b - t_r) = \max(0, r d - v_p t_r)$$
# - The landing points do not depend on the speeds, so with $t_r = 0$ only $r$ is
#   left in the rule
# - The check multiplies both speeds by $k$, keeps the seed, and compares every cell
#   of the 2 maps
#   - `max_diff`: the largest difference over `p_winner`, `p_winner_se`, `p_in`, and
#     `p_reached`
#   - `mean_p_reached`: how much of the court player 1 reaches, so the rule is active
#   - In `slow_ball_fast_p1` every target is a tie at 0, so its 2 maps match for a
#     trivial reason

# %%
# Scale both speeds on 5 settings per sport, all with `t_r = 0`.
ratio_checks = utils.run_ratio_checks(config)
display(ratio_checks[["sport", "setting", "k", "max_diff", "mean_p_reached"]])
# Outcome: `max_diff` is 0 on every row, with the reach rule active.

# %% [markdown]
# ## Cell 3.2: Random Settings and Factors
#
# **Goal**
# - Try to break the invariance with settings that nobody picked by hand

# %% [markdown]
# **Description**
# - Random sport, serve, spread, speeds, and seed, and a random factor from 0.1 to 10
#   - Small maps: 4 x 5 cells and 2000 samples
# - A factor that is not a power of 2 could flip a sample that sits within one
#   rounding error of the reach boundary, so a difference above `1e-12` is counted

# %%
# Run the check on random settings.
random_checks = utils.run_random_ratio_checks(config)
n_above = int((random_checks["max_diff"] > 1e-12).sum())
print("len(random_checks)=", len(random_checks))
print("n_above=", n_above)
print("random_checks['max_diff'].max()=", random_checks["max_diff"].max())
# Outcome: no setting has a difference above `1e-12`.

# %% [markdown]
# ## Cell 3.3: One Curve per Ratio
#
# **Goal**
# - See the invariance as 3 speed pairs with the same ratio falling on one curve, and
#   see it break when $t_r > 0$

# %% [markdown]
# **Description**
# - `v_p` = 1.5, 3, and 6 m/s, each with $v_b = v_p / r$, for a grid of ratios
# - `t_r` = 0, 0.2, and 0.25 s, with the default serve and spread
# - The table gives the largest spread across the 3 speed pairs of a ratio
#   - `max_cell_diff`: the largest difference of one cell

# %%
# Run the speed grid.
grid, p_winner_maps = utils.run_speed_grid(config)
print("grid.shape=", grid.shape)
# Outcome: one row per map, and the `p_winner` of every cell in `p_winner_maps`.

# %%
# Measure the spread across the speed pairs of each ratio.
display(utils.summarize_ratio_collapse(grid, p_winner_maps).round(4))
# Outcome: all 0 at `t_r = 0`, and not at `t_r > 0`.

# %%
# Plot the speed pairs of each ratio, for tennis.
_ = utils.plot_ratio_collapse(grid, "Tennis")
# Outcome: the top row is one curve, and the bottom row splits at high ratios.

# %%
# Plot the speed pairs of each ratio, for pickleball.
_ = utils.plot_ratio_collapse(grid, "Pickleball")
# Outcome: the same, with a wider split.

# %% [markdown]
# **Reading the output**
# - Proposition: with $t_r = 0$, $P(winner)$ of every target depends on $v_p$ and
#   $v_b$ only through $v_p / v_b$
#   - The sketch of the proof is the rule above, and it is in the paper's appendix
# - With $t_r > 0$ there is a second quantity: the reaction distance $v_p t_r$, the
#   reach player 1 loses while reacting
#   - The full grid has curves up to 17.0 points apart at $t_r = 0.2$ s
# - At the highest ratio, 1.2, player 1 reaches everything: every target is a tie at
#   0, so the best region jumps to the whole half

# %% [markdown]
# ## Cell 3.4: Reaction Time, None vs Realistic
#
# **Goal**
# - Answer GP's question on #789: does a realistic reaction time change the results?

# %% [markdown]
# **Description**
# - Each map of the speed grid against the same map with $t_r = 0$
#   - Realistic reaction times, from the paper's references: 0.2 s is the mean simple
#     visual reaction time at ages 18 to 24, corrected for the delay of the hardware
#     (Woods et al., 2015)
#   - The means over all ages are 231 and 238 ms, without this correction. The 0.25 s
#     of the grid is a little above them
#   - The default `v_p`, 3 m/s, is an assumption, with no source: a running speed
#     chosen by GP
# - The table keeps the ball speeds of the widget, from 5 m/s to the fastest ball,
#   and gives the largest change for each sport, `v_p`, and `t_r`
#   - `best_points`, `mean_points`: the highest $P(winner)$ and the mean over the
#     half, in percentage points
#   - `region_cells`, `centroid_m`: the best region
#   - `max_cell_diff`: the largest change of one cell

# %%
# Compare with no reaction time, within the ball speeds of the widget.
comparison = utils.compare_reaction_time(grid, p_winner_maps)
display(utils.summarize_reaction_time(comparison).round(3))
# Outcome: small at `v_p` = 1.5 m/s, and larger at 3 and 6 m/s.

# %%
# Plot the reaction times at the default player speed.
default_v_p = utils.get_default_map_config("Tennis").v_p
_ = utils.plot_reaction_time(grid, default_v_p)
# Outcome: the curves with a reaction time are above the one with none, most of all
# for the slow balls.

# %% [markdown]
# **Reading the output**
# - At $t_r$ = 0.2 s and the default `v_p`, 3 m/s, the reaction time matters with
#   slow balls
#   - The highest $P(winner)$ rises by up to 12.1 points in pickleball and 3.0 in
#     tennis, both at 5 m/s
#   - In pickleball it is 2.2 points at 10 m/s, and 1.1 at 15 m/s
#   - The mean over the half rises by up to 8.2 and 5.1 points
#   - The best region moves by up to 0.67 m in pickleball and 0.80 m in tennis, about
#     one cell
# - It matters more for a fast player 1, since the lost distance is $v_p t_r$
#   - The highest $P(winner)$ in pickleball: up to 1.1 points at 1.5 m/s, and 23.0 at
#     6 m/s
#   - In tennis: 0.1 and 20.1
# - A reaction time always helps player 2: it can only shrink the reach of player 1

# %% [markdown]
# # Part 4: Which Variables Matter

# %% [markdown]
# ## Cell 4.1: The Effect of Each Setting
#
# **Goal**
# - Put the sweeps of Part 1 side by side, and rank the settings

# %% [markdown]
# **Description**
# - One row per experiment, sport, and setting
#   - `best_low`, `best_high`, `best_range_points`: the highest $P(winner)$ over the
#     sweep
#   - `mean_low`, `mean_high`, `mean_range_points`: the mean over the half
# - Within an experiment and a sport, the setting that moves the highest $P(winner)$
#   most comes first

# %%
# Rank the settings by how much they move the highest `P(winner)`.
sensitivity = utils.summarize_sensitivity(sweeps)
display(utils.format_ties_at_0(sensitivity, "best_low"))
# Outcome: around the defaults a spread comes first in both sports, and the ball
# speed second.

# %% [markdown]
# ## Cell 4.2: Summary
#
# - Where to aim, over the 9 deuce serves (Cell 1.5)
#   - **Tennis: the middle is best or tied**: it loses at most 0.02 points, over 2
#     seeds and 2 sample sizes
#   - **Pickleball: aim to the side**: with targets at least 3 m from the net, the
#     side gains 4.7 to 7.5 points over the center line, 2.0 m from it
#     - At any depth the middle loses 7.0 to 9.8 points to a target 1.4 m from the
#       center line and 2.3 m from the net
#     - Most of that loss comes from aiming short: at that depth the side gains only
#       1.0 to 1.6 points over the center line
#     - The side is a result, the depth is not, since the model has no net
#   - Both depend on the 3 m/s of player 1, an assumption
#     - At 1.5 m/s the middle loses 0.6 to 0.7 points in pickleball, and at 4 m/s
#       17.5 to 23.9
#     - In tennis it loses at most 0.1 points up to 4 m/s
#   - With more error the best target moves to the center line (Cell 1.6)
#     - In pickleball the middle loses most, 7.8 to 10.3 points, at 1.25 times the
#       default spread; in tennis at most 1.6, at 2.5 times
# - Measured by the highest $P(winner)$, the target player 2 should aim at:
#   - **The error spread matters most, and the ball speed is a close second**
#     - With a spread of 3 m the highest $P(winner)$ falls to 0.827 in tennis and
#       0.681 in pickleball for `std_x2`, and to 0.945 and 0.599 for `std_y2`
#     - With a ball of 5 m/s it falls to 0.871 and 0.666
#   - **The speed of player 1 matters in pickleball**: down to 0.868 at `v_p` = 6 m/s
#     - With a slow ball too, both sports are a tie at 0: player 1 reaches everything
#   - **Reaction time matters with slow balls**: at 0.2 s up to 12.1 points in
#     pickleball, and 2.2 with a ball of 10 m/s
#     - With $t_r = 0$ the speeds enter only through $v_p / v_b$
#   - **The serve hardly matters**, and its depth moves the result by about 2.3
#     points at most (Cell 2.1)
#     - It comes from the assumption that player 2 always hits from the same distance
#       to the net
# - On the mean $P(winner)$ over the half, for a target picked at random, the ball
#   speed matters most: 60.8 points in pickleball and 69.0 in tennis
#   - `v_p` moves it from 0.35 to 0.83 in pickleball, so the speeds decide how much a
#     poor aim costs
# - What changed from `serve_landing`, the model before #1251, and why
#   - Player 1 runs at 3 m/s instead of 1.5, and has more time to run, since player 2
#     hits from behind the baseline and the return flies farther
#   - So player 1 covers the middle of the pickleball half, and slow balls lose more
#     - In `serve_landing` the middle loses at most 0.4 points in pickleball
#   - In `serve_landing` player 2 hits from where the serve lands, so a deep serve
#     pushes them back and helps player 1
# - Caveats
#   - Saturation: the highest $P(winner)$ is 1.000 for many tennis settings, so it
#     cannot rank them
#   - The spread does not depend on the ball speed here, so a faster ball always
#     looks better; notebook 07 makes it grow with the ball speed (#723)
#   - `v_p` = 6 m/s and spreads of 3 m are slider ends, not measured values
# - Next: a closed form for these relations, with symbolic regression (#790)

# %% [markdown]
# ## Cell 4.3: Save the Data of the Paper's Figures
#
# - The full runs of the model of the paper, `pong`, write 3 small CSV files next to
#   the paper's figures
#   - They are the sweeps of Cell 1.1, the loss of the middle of Cell 1.5, and the
#     error sweep of Cell 1.6
#   - `figures/make_figures.py` of the paper draws the figures of Section VII-A from
#     them
#   - The serve map is not one of them: the file there is from `serve_landing`, for
#     the older `paper.md`, and stays as it is
# - Any other model writes the 3 files and the serve map in the directory of the
#   environment variable `RACKET_OUTPUT_DIR`, and stops in Cell 0.1 if it is not set
# - The reduced runs write nothing, so they never change the paper's data

# %%
# Save the data of the paper's figures, for the full runs only.
if RUN_FULL_SIMS:
    paths = utils.save_paper_figure_data(
        sweeps, serve_map, middle_loss, error_sweep, figure_data_dir
    )
    print("paths=", paths)
# Outcome: nothing in the reduced runs.
