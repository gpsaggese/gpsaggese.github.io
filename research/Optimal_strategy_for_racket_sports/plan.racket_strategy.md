### [ ] Implement the Optimal Shot Placement Framework for Racket Sports

* Repo: <Which repos are affected>
- [ ] helpers (https://github.com/causify-ai/helpers)
- [x] umd_classes (https://github.com/gpsaggese/gpsaggese.github.io)

* Problem
- `papers/Optimal_strategy_for_racket_sports/paper.md` proposes a reduced-order
  framework for shot placement in tennis and pickleball
- Goal: a tested package in `research/Optimal_strategy_for_racket_sports/` that:
  - Implements Sections III-VII of the paper
  - Produces computational results that replace the hand-worked example
- Out of scope (paper future work, follow-up issues):
  - Calibration of $\sigma_\theta, \sigma_v, \sigma_\phi, t_r, v_p$ from tracking
    data (ii)
  - Graded, probabilistic reachability (iii)
  - Post-shot positioning as a repeated game (iv)
  - Doubles geometry and minimax validation on rally data (v)
  - Drag and spin bias quantification (Section VIII)

* Vision
- GP's ideas for applying this research
  ([#664](https://github.com/gpsaggese/gpsaggese.github.io/issues/664)):
  - An academic paper (`papers/Optimal_strategy_for_racket_sports/paper.md`)
  - Mainstream press coverage, e.g., "UMD research solves tennis"
  - A puzzle-style training app: players see a scenario ("player 1 here, player 2
    there") and choose the optimal shot, to train their intuition, like chess
    puzzles

* Model
- 2D court-fixed frame, already implemented in `racket_params.py`: origin at
  the net center on the ground, `x` lateral, `y` along the court (striker side
  `y < 0`, returner side `y > 0`)
- Striker: at a fixed position `(x_s, y_s)` on their side of the court, hits
  the ball
- Returner: at a fixed starting position `(x_r, y_r)` on the other side
  - For the first shot of a point, the starting position is the serve
    position (`get_service_box_region()`)
  - For later shots in a rally, the starting position is wherever the
    previous shot left the returner (out of scope until `PR7`'s example
    notebook)
- Shot: the striker aims at a target point `(x, y)` on the returner's side;
  execution error (`ShotErrorModel`) gives the actual landing a Gaussian
  scatter around `(x, y)`, already implemented in
  `racket_trajectory.get_feasible_launches()` / `simulate_landings()` (`PR2`)
- `PR3`'s grid scoring builds directly on this: each grid cell is a candidate
  target `(x, y)`; $P_{\mathrm{in}}$ is the in-bounds fraction of the landing
  scatter around it, and reachability $R$ compares the returner's travel time
  from `(x_r, y_r)` to the cell against the ball's flight time (a function of
  the ball's speed)
- The composite score $S(c) = P_{\mathrm{in}}(c)\,(1 - R(c))$ is exactly the
  "probability B misses the shot" (a winner) the user cares about; `PR6`'s
  notebook exposes this as a heatmap over every candidate `(x, y)`, driven by
  click-to-run controls for ball speed, player move speed, shot std dev, and
  both players' positions

* Info
- **Type**: feature
- **Reason of the problem**: the paper is a methodology only: no implementation or
  evaluation exists
- **Confidence in the fix**: medium
  - High for the physics (closed form) and the scoring (paper formulas)
  - Medium for 3 choices the paper leaves open:
    - $P_{\mathrm{in}}$ counts in-bounds landings, not landings in cell $c$
      (Section IV-B formula and text disagree):
      `racket_scoring.estimate_launch_table()`
    - The aim angle is the best feasible angle per cell (paper does not pick one
      point of $\mathcal{F}(T)$): `racket_scoring.score_targets()`
    - Game payoff $u$ adds a continuation value to $S$ (paper calls $u$ a
      point-win probability but only defines $S$): not built, since PR4 closed
      without code
- **Fix complexity**: medium
- **Verification plan**:
  - Unit tests reproduce the paper numbers:
    - Figure 1: $v_0 = 22.9$ m/s, $T_f = 0.88$ s, net clearance 0.40 m
    - Table II: $R$ and $S$ for both sports, argmax $c_3$ (tennis), $c_1$
      (pickleball)
  - `pytest research/Optimal_strategy_for_racket_sports/test` passes
  - Both notebooks run end to end in Docker
  - `make` in `papers/Optimal_strategy_for_racket_sports/` rebuilds `paper.pdf`

* Solution

- Module layering (each layer imports only the layers above it):
  - `racket_params.py`: sport, player, error parameters and court geometry
  - `racket_trajectory.py`: closed-form 1D/2D ball flight and error propagation
  - `racket_scoring.py`: grid, Monte Carlo $P_{\mathrm{in}}$, reachability, score
  - `racket_game.py`: zero-sum placement game (not built, since PR4 closed
    without code)
  - `racket_strategy_utils.py`: plots and experiment helpers for the notebooks

- PR1 to PR7 are done
  ([GP on #691](https://github.com/gpsaggese/gpsaggese.github.io/issues/691#issuecomment-6309187106)):
  we focus on the 2D model of the Milestones below and set the trajectory work
  aside, so PR4 and PR7 close without code

- [x] PR1: Scaffold the project and encode the sport parameters
  - Depends on: none
  - Copy the Docker files from `class_project/project_template/`
  - Add `racket_params.py` with Table I presets `TENNIS`, `PICKLEBALL`
  - Add `README.md` with quick start and the module table above
  - Add `test/test_racket_params.py`

- [x] PR2: Implement the closed-form trajectory model of Section III-C
  - Depends on: PR1
  - Add `racket_trajectory.py`: launch speed solver, feasible set, error sampling,
    vectorized landing simulation
  - Add `test/test_racket_trajectory.py` reproducing the Figure 1 numbers

- [x] PR3: Implement grid-based Monte Carlo scoring for rally and serve, Section IV
  - Depends on: PR2
  - Add `racket_scoring.py`: target grid, opponent-independent launch table,
    reachability, composite score, argmax, serve situation
  - Add `test/test_racket_scoring.py` reproducing Table II

- [x] PR4: Implement the zero-sum placement game of Section V-A (closed without
      code, see the 2D focus above)
  - Depends on: PR3
  - Add `racket_game.py`: payoff matrix, LP solver, best-response value
  - Add `test/test_racket_game.py`

- [x] PR5: Add the plotting utils and the API notebook
  - Depends on: PR2, PR3, PR4
  - Add `racket_strategy_utils.py` and
    `notebooks/racket_sports_02_strategy_API.ipynb` / `.py`
  - Add `test/test_racket_strategy_utils.py` and
    `test/test_docker_racket_strategy.py`
  - Partially done ahead of `PR4`: `draw_court()`, `plot_trajectory_fan()`,
    `plot_court_heatmap()`, `plot_launch_tradeoff()`, `build_score_widget()`,
    and the API notebook's Parts 1-7 (sport parameters through serve) are
    implemented, to unblock `PR6`; `plot_mixed_strategy()` and the
    notebook's Part 8 (placement game) are not built, since `PR4` closed
    without code

- [x] PR6: Add an interactive shot-placement exploration notebook
  - Depends on: PR3, PR5
  - Add `notebooks/racket_sports_03_strategy_exploration.ipynb` / `.py`:
    click-to-run controls for ball speed, player move speed, shot std dev
    (`error_scale`), and both players' positions, driving `P_in`, `1 - R`, and
    `S` heatmaps
  - Add `build_exploration_widget()` to `racket_strategy_utils.py`
  - Extend `test/test_racket_strategy_utils.py` and
    `test/test_docker_racket_strategy.py`

- [x] PR7: Add the example notebook with computational results for Sections VI-VIII
      (closed without code, see the 2D focus above)
  - Depends on: PR5
  - Add `racket_strategy.example.ipynb` / `.py` and the experiment helpers
  - Export result figures and tables to `results/`

- [x] PR8: Report the computational results in the paper, done in
      [#921](https://github.com/gpsaggese/gpsaggese.github.io/issues/921) with the 2D model, since PR7 closed without code
  - Depends on: PR7
  - No spec: prose update whose content is fixed by the PR7 outputs
  - Add a "Computational Results" section to `paper.md` with the PR7 figures
  - Fix the $P_{\mathrm{in}}$ formula of Section IV-B and describe the aim-angle
    choice
  - Update the abstract, the contributions, Section VI caveat, and Section IX
  - Copy the figures to `papers/Optimal_strategy_for_racket_sports/figures/` and
    update the `Makefile` dependencies

* Milestones
- The milestones of #590, defined by GP in the
  [checklist comment](https://github.com/gpsaggese/gpsaggese.github.io/issues/590#issuecomment-6075690143)
  - A simpler 2D track: the uncertainty sits directly on the landing point, without
    the trajectory model of `PR2` and `PR3`

- [x] Milestone 1: probability that a return lands in
  - Done in [#619](https://github.com/gpsaggese/gpsaggese.github.io/pull/619), with
    the follow-up [#654](https://github.com/gpsaggese/gpsaggese.github.io/pull/654)
  - Player 1 serves from the deuce or ad side to (`x1`, `y1`), following the serve
    rules; player 2 moves there and returns toward (`x2`, `y2`) with a 2D Gaussian
    spread (`std_x2`, `std_y2`)
  - $P_{\mathrm{in}}$ in closed form, checked by Monte Carlo, in
    `notebooks/racket_sports_01_shot_probability_utils.py` and
    `notebooks/racket_sports_01_shot_probability.ipynb`

- [x] Milestone 2: probability of a winning return
      ([#624](https://github.com/gpsaggese/gpsaggese.github.io/issues/624)), as
      agreed with GP in
      [#690](https://github.com/gpsaggese/gpsaggese.github.io/issues/690); done
      in [PR #715](https://github.com/gpsaggese/gpsaggese.github.io/pull/715)
  - Sources:
    [GP's answers on #624](https://github.com/gpsaggese/gpsaggese.github.io/issues/624#issuecomment-6186123404),
    [GP's answers on #690](https://github.com/gpsaggese/gpsaggese.github.io/issues/690#issuecomment-6252896405),
    and
    [the agreed plan](https://github.com/gpsaggese/gpsaggese.github.io/issues/690#issuecomment-6260766491)
  - One-shot setting: player 1 serves, player 2 returns
  - Player 1 serves with the Milestone 1 rules (a fault means no return), then
    stays at the center of the baseline, `(0, -L/2)`
  - Player 2 stands at the serve landing point (`x1`, `y1`) and aims at
    (`x2`, `y2`); the return lands with the same 2D Gaussian as Milestone 1
    - Changed in #1251: by default player 2 hits from behind the baseline, on the
      line of the serve
  - Flight time: for each sampled landing point $(X, Y)$, $T_f$ is the distance
    from (`x1`, `y1`) to $(X, Y)$ divided by the ball speed (a widget)
    - Why: the aim point is a latent variable, while the landing point is where
      the ball actually goes (GP on #690)
  - Player 1 reacts for a constant time $t_r$, the time to decide where the ball
    will land, then moves at a constant speed $v_p$, and reaches the ball if the
    distance from `(0, -L/2)` to $(X, Y)$ is at most $v_p \max(0, T_f - t_r)$
  - Winner: the return lands in AND player 1 does not reach it, computed by
    Monte Carlo as one event on the same samples, with no product of
    probabilities (GP on #690)
  - Defaults: ball speed 25 m/s for tennis and 12 m/s for pickleball,
    $t_r = 0.2$ s, $v_p = 1.5$ m/s, each with a slider
    - Changed in #1251: $v_p = 3$ m/s by default, a running speed chosen by GP, an
      assumption
  - A heatmap of the winner probability over every target (`x2`, `y2`) on player
    1's half, with the best target marked, for tennis and pickleball
  - Code: new functions in
    `notebooks/racket_sports_01_shot_probability_utils.py` and a new Part 2 of
    `notebooks/racket_sports_01_shot_probability.ipynb`, in
    [PR #715](https://github.com/gpsaggese/gpsaggese.github.io/pull/715)
  - Decisions made while building it:
    - **Common random numbers**: every target of the heatmap gets
      `np.random.default_rng(seed)` with the same seed, so all targets use the
      same standard normal draws, shifted to their own aim point
      - Two targets differ because of where they aim, not because of sampling
        noise, so comparing them to find the best one is fair
    - **Best region and star**: many targets can tie at the top (e.g., every
      sample a winner, $P(\text{winner}) = 1$), so the best is a region
      - The region holds every target within 2 standard errors of the highest
        $P(\text{winner})$, and is outlined on the map
      - The star is the cell of the region closest to its centroid
    - **Grid and samples**: 10 x 15 cells for tennis and 9 x 10 for pickleball,
      with 5000 samples per target, chosen so one map takes under 2 s
    - **Settings string**: the comments panel and a copyable line under the
      figure list every setting, e.g., `sport=Tennis side=deuce x1=-2.1 y1=3.2
      std_x2=0.5 std_y2=1.0 ball_speed=25.0 t_r=0.2 v_p=1.5 seed=1 n_x=10 n_y=15
      n_samples=5000`, so a result in the Gdoc can be reproduced exactly; since
      #1251 it ends with `contact_y`, `t_b`, and `c`, where player 2 hits and the
      play after the bounce
      ([GP on #694](https://github.com/gpsaggese/gpsaggese.github.io/issues/694#issuecomment-6336301932))
    - **Bounce ignored**: player 1 must reach the landing point by the time the
      ball lands; the bounce is a 3D effect, and the 2D approximation is good
      enough for the first and second order effects
      ([GP on #690](https://github.com/gpsaggese/gpsaggese.github.io/issues/690#issuecomment-6336175829))
    - **Spread independent of ball speed**: kept as a first approximation, so in
      this model hitting as fast as possible always looks best; GP filed
      [#723](https://github.com/gpsaggese/gpsaggese.github.io/issues/723)
  - Finding (updated in #1251): with the defaults, the best return is the middle of
    player 1's half in tennis, and to the side in pickleball
    - Tennis: the middle is best or tied, and loses at most 0.02 points of
      $P(\text{winner})$ at 3 m/s, over 2 seeds and 2 sample sizes, and at most 0.1
      up to 4 m/s
    - Pickleball: the middle loses 7.0 to 9.8 points to a target 1.4 m from the
      center line and 2.3 m from the net
      - Most of that loss comes from aiming short, and the model has no net to limit
        it, so the side is a result and the depth is not
      - With targets at least 3 m from the net the side gains 4.7 to 7.5 points over
        the center line
      - It is not cross-court: the 2 sides differ by less than 1 point
      - It depends on the 3 m/s, an assumption: at 1.5 m/s the middle loses 0.6 to
        0.7 points, and at 4 m/s 17.5 to 23.9
    - Why: a return landing next to player 1 flies about 25 m in 1.00 s in tennis, so
      they cover $3 \cdot (1.00 - 0.2) = 2.4$ m, and 3.0 m in pickleball, whose
      middle is 3.4 m from them, against 5.9 m in tennis
    - In `serve_landing`, the model of the paper, the middle is best in tennis and
      loses at most 0.4 points in pickleball, since player 1 covers only 0.6 m in
      tennis and 1.1 m in pickleball
  - Finding ([#789](https://github.com/gpsaggese/gpsaggese.github.io/issues/789),
    simulation): with $t_r = 0$ the map depends on the two speeds only through
    the ratio $r = v_p / v_b$; with $t_r > 0$ also on the reaction distance
    $v_p t_r$ (a proposition, with a proof sketch in the paper's appendix)
    - Same-seed maps are identical on 30 scaled pairs and 500 random settings
    - At $t_r = 0.2$ s and $v_p = 3$ m/s, the reaction time matters with slow balls:
      it raises the highest $P(\text{winner})$ by up to 12.1 points in pickleball
      and 3.0 in tennis, at 5 m/s, and by 2.2 in pickleball at 10 m/s
      - In `serve_landing`, at 1.5 m/s: at most 0.8 points
    - Decided ([GP on #789](https://github.com/gpsaggese/gpsaggese.github.io/issues/789#issuecomment-6528212968)): keep the
      model with all the variables, with $v_b$, $v_p$, and $t_r$ as separate
      controls and no ratio slider
    - Results and figures: the Gdoc,
      [Experiment 4](https://docs.google.com/document/d/19KGM-1a9U5E7CrE4ltljYz7IVtMfNuRzrqgGkkuXUSQ/edit?tab=t.0#heading=h.xvdn4n7zo860)
  - Finding ([#694](https://github.com/gpsaggese/gpsaggese.github.io/issues/694),
    corner sims, updated in #1251): the error spread matters most, and the ball speed
    is a close second; the speed of player 1 matters in pickleball
    - With a slow ball (5 m/s) and a fast player 1 (6 m/s) every target ties at 0
    - The depth of the serve hardly matters, by about 2.3 points at most (3 seeds,
      50,000 samples per target), since player 2 always hits from the same distance
      to the net, an assumption
    - In `notebooks/racket_sports_05_variable_sensitivity.ipynb`; Section VII-A of
      the paper has the results of `serve_landing`, where deep serves help player 1

* Open Points
- From
  [GP's answers on #624](https://github.com/gpsaggese/gpsaggese.github.io/issues/624#issuecomment-6186123404):
  - **Speed vs accuracy**: the spread does not depend on the ball speed yet, so
    hitting as fast as possible always looks best, since it leaves player 1 the
    least time
    - There is no clear model: ideally it is estimated by experiments, and it
      differs with the player's level
    - GP filed [#723](https://github.com/gpsaggese/gpsaggese.github.io/issues/723)
      for it; Milestone 2 keeps the spread independent of the ball speed
    - The plan of #723 and its decisions: the Gdoc,
      [Experiment 5](https://docs.google.com/document/d/19KGM-1a9U5E7CrE4ltljYz7IVtMfNuRzrqgGkkuXUSQ/edit?tab=t.0#heading=h.qrto9so35bnx)
  - **Optimal positioning**: where each player should stand, as a function of the
    ball and of the other player, is left to the RL algorithm later
    - GP was taught to gravitate toward the center, but does not believe it is
      optimal
    - In closed form, the optimal position maximizes the probability of reaching
      the ball given the opponent's hitting position: it can be solved numerically
      and compared with what RL finds by brute force
  - **Factorization**: whether the winner probability factorizes as
    $P_{\mathrm{in}} \cdot P(\text{not reached})$; GP believes some factorization
    may hold but is not sure
    - Resolved in
      [#690](https://github.com/gpsaggese/gpsaggese.github.io/issues/690#issuecomment-6252896405):
      Milestone 2 computes the winner probability as one event, with no product
- From
  [#690](https://github.com/gpsaggese/gpsaggese.github.io/issues/690#issuecomment-6322544771):
  - **Reaching after the bounce**: player 1 must reach the landing point by the
    time the ball lands; in real play they can also take the ball after the
    bounce, which gives them more time
    - Resolved in
      [#690](https://github.com/gpsaggese/gpsaggese.github.io/issues/690#issuecomment-6336175829):
      ignore the bounce, since it is a 3D effect
    - The reach rule lives only in `compute_is_reached()`, so a change stays
      there
    - Since #1251 the config has a switch, `second_bounce`, off by default: player 1
      can then also meet the ball after its bounce, with `compute_meeting_time()`

* Long-Term Goal
- From
  [GP's answers on #624](https://github.com/gpsaggese/gpsaggese.github.io/issues/624#issuecomment-6186123404):
  - First, the best strategy when there is only a serve and a response: maximize
    winners (Milestone 2)
  - Then, maximize the probability of winning a game, with brute-force RL or an
    iterative solution built from the same blocks, e.g., optimizing the
    probability of winning one step ahead instead of discounting the whole
    trajectory

* Phases
- GP's plan on
  [#714](https://github.com/gpsaggese/gpsaggese.github.io/issues/714#issuecomment-6336481113),
  tracked in [#787](https://github.com/gpsaggese/gpsaggese.github.io/issues/787):
  1. One-shot experiments without RL, to understand the problem and its solution
     in a simple setup: Milestone 2 and its follow-ups (#694, #723, #786, #788,
     #789)
  2. Brute-force RL that reproduces the results of phase 1; the game theory part
     should just extend phase 1 (#713)
  3. Combine: replace parts of phase 2 with the results of phase 1, for faster
     sims and more understanding (maybe not needed)
- Open question: how much the game theory part matters, only the next step or
  planning for long rallies (GP: "Totally unknown")

* Tasks
- GP's rule
  ([#625](https://github.com/gpsaggese/gpsaggese.github.io/issues/625#issuecomment-6185837906)):
  we only execute tasks that are on this master plan, after creating them in GH
- Status: `[x]` done, `[-]` in progress (open PR), `[ ]` not started

- [x] Milestone 1 of
      [#590](https://github.com/gpsaggese/gpsaggese.github.io/issues/590):
      [PR #619](https://github.com/gpsaggese/gpsaggese.github.io/pull/619)
- [x] [#623](https://github.com/gpsaggese/gpsaggese.github.io/issues/623):
      Milestone 1 follow-ups (renames, diagonal serve, "Fault" label),
      [PR #654](https://github.com/gpsaggese/gpsaggese.github.io/pull/654)
  - Manual widget checks of the Milestone 1 notebook are still pending
- [x] [#624](https://github.com/gpsaggese/gpsaggese.github.io/issues/624):
      Milestone 2, winner probability heatmap,
      [PR #715](https://github.com/gpsaggese/gpsaggese.github.io/pull/715)
- [x] [#625](https://github.com/gpsaggese/gpsaggese.github.io/issues/625):
      project log `log.racket_strategy.md`,
      [PR #660](https://github.com/gpsaggese/gpsaggese.github.io/pull/660)
- [x] [#626](https://github.com/gpsaggese/gpsaggese.github.io/issues/626):
      doc on creating a PR with the Claude Code skills
- [x] [#627](https://github.com/gpsaggese/gpsaggese.github.io/issues/627):
      paper, add the author and the Milestone 1 model,
      [PR #661](https://github.com/gpsaggese/gpsaggese.github.io/pull/661)
- [ ] [#663](https://github.com/gpsaggese/gpsaggese.github.io/issues/663):
      research other papers about optimal tennis strategy
- [ ] [#664](https://github.com/gpsaggese/gpsaggese.github.io/issues/664):
      brainstorm how to apply this research (see Vision)
- [x] [#666](https://github.com/gpsaggese/gpsaggese.github.io/issues/666):
      update this master plan with the Milestone 2 discussion
- [x] [#669](https://github.com/gpsaggese/gpsaggese.github.io/issues/669):
      meta-doc on how we run the research project
- [ ] [#670](https://github.com/gpsaggese/gpsaggese.github.io/issues/670):
      generate the paper figures from the notebooks; Figures 3 and 4 come from
      the CSV files that notebook 05 writes
- [x] [#691](https://github.com/gpsaggese/gpsaggese.github.io/issues/691):
      clean up the docs (specs, notebook names), with
      [#787](https://github.com/gpsaggese/gpsaggese.github.io/issues/787): the
      phases in this plan, in one PR,
      [PR #809](https://github.com/gpsaggese/gpsaggese.github.io/pull/809)

- Next steps (phase 1, then phase 2):
  - [x] [#694](https://github.com/gpsaggese/gpsaggese.github.io/issues/694):
        research Gdoc; the corner sims are done and in notebook 05
        ([PR #812](https://github.com/gpsaggese/gpsaggese.github.io/pull/812));
        the research questions and results that lived in GitHub comments are in
        the Gdoc, and `project_management.explanation.md` follows GP's rules,
        with a Paper and Gdoc checklist for research PRs
        ([PR #896](https://github.com/gpsaggese/gpsaggese.github.io/pull/896));
        GP's answers to
        [Q1 to Q3](https://docs.google.com/document/d/19KGM-1a9U5E7CrE4ltljYz7IVtMfNuRzrqgGkkuXUSQ/edit?tab=t.a8h8vb8v4lq8#heading=h.21d3arlkot6c)
        are in the docs; the general rules for the research guide of helpers
        are in the fork PR
        [gpsaggese/helpers#1455](https://github.com/gpsaggese/helpers/pull/1455)
  - [x] [#788](https://github.com/gpsaggese/gpsaggese.github.io/issues/788):
        red to green heatmaps,
        [PR #804](https://github.com/gpsaggese/gpsaggese.github.io/pull/804)
  - [x] [#789](https://github.com/gpsaggese/gpsaggese.github.io/issues/789):
        which variables matter, keeping all of them (see the findings above),
        in notebook 05,
        [PR #812](https://github.com/gpsaggese/gpsaggese.github.io/pull/812)
  - [ ] [#790](https://github.com/gpsaggese/gpsaggese.github.io/issues/790):
        symbolic regression, for a closed form of these relations
  - [x] [#823](https://github.com/gpsaggese/gpsaggese.github.io/issues/823):
        remove repetition in the code and the tests (GP's review of #804),
        [PR #844](https://github.com/gpsaggese/gpsaggese.github.io/pull/844)
  - [-] [#1250](https://github.com/gpsaggese/gpsaggese.github.io/issues/1250):
        one YAML file with the model and run parameters, `racket_config.yaml`,
        with no change in any result; what is still outside it is in `README.md`
    - Decision (2026-12-25): a small frozen dataclass per section, and not the
      `Config` class of helpers, which accepts unknown keys and wrong types;
      pending GP, so only `load_racket_config()` calls the loader
  - [x] [#723](https://github.com/gpsaggese/gpsaggese.github.io/issues/723):
        model the spread as a function of the ball speed; the plan, its
        decisions, and its open questions are in the Gdoc,
        [Experiment 5](https://docs.google.com/document/d/19KGM-1a9U5E7CrE4ltljYz7IVtMfNuRzrqgGkkuXUSQ/edit?tab=t.0#heading=h.qrto9so35bnx)
    - [x] The design principles of the model, from
          [GP on #723](https://github.com/gpsaggese/gpsaggese.github.io/issues/723#issuecomment-6602349966):
          `design_principles.explanation.md`,
          [PR #857](https://github.com/gpsaggese/gpsaggese.github.io/pull/857)
    - [x] The spread model: `compute_speed_factor()` and
          `build_spread_from_ball_speed()` in
          `notebooks/racket_sports_07_speed_vs_accuracy_utils.py`, with 4 shapes
          and a factor per direction, for the sweeps only (P1),
          [PR #914](https://github.com/gpsaggese/gpsaggese.github.io/pull/914)
    - [x] The sweeps: `build_sweep_spec()` and `run_speed_sweeps()`, with the
          full and the reduced runs, and no results yet,
          [PR #943](https://github.com/gpsaggese/gpsaggese.github.io/pull/943)
    - [x] The best ball speed as a band of tied speeds, the robustness table,
          and the speed scaling check of Proposition 1,
          [PR #944](https://github.com/gpsaggese/gpsaggese.github.io/pull/944)
    - [x] Notebook 07 and Section VII-B of the paper, with the results in the
          Gdoc, which finish the issue,
          [PR #946](https://github.com/gpsaggese/gpsaggese.github.io/pull/946),
          merged into #944
  - [-] [#984](https://github.com/gpsaggese/gpsaggese.github.io/issues/984):
        the threshold claim of speed vs accuracy (GP, meeting of 2026-11-19,
        Gdoc
        [Q21](https://docs.google.com/document/d/19KGM-1a9U5E7CrE4ltljYz7IVtMfNuRzrqgGkkuXUSQ/edit?tab=t.71s0u7ftk0yx)):
        the smallest `a` at which hitting at `2 v0` stops being among the best
        speeds, `a*`, so that the paper can say "if `a < a*`, hit as hard as you
        can; above it, hit near `v0`"; notebook 07, Part 5; the paper waits for
        its LaTeX version (#963)
    - Decision (2026-11-21): tennis ranks the speeds by the mean `P(winner)`
      over the half, with its standard error from 5 independent seeds (the
      standard deviation of the 5 means over `sqrt(5)`, for their average); the
      mean of the standard errors of the cells, an upper bound, is reported next
      to it; the choice goes to GP as a question in the Gdoc
    - Decision (2026-11-21): the seeds run only for the tennis maps of the 4
      shapes (6,656 maps); the variants of the base (the spread at `v0` and
      `v_p`) keep the bound of the cells in tennis
  - [-] [#1233](https://github.com/gpsaggese/gpsaggese.github.io/issues/1233):
        puzzle app v1.0 for tennis and pickleball (GP, meeting of 2026-12-17), in
        `app/`: puzzle mode only, with precomputed maps
    - Extension beyond #624, pending GP: player 1 can wait off the center of the
      baseline (`player1_xy` in the utils of notebook 01), in 26 of the 33 puzzles;
      the default is still the center
    - Decision (2026-12-23): no puzzle with a best region less than 3 m from the
      net, since `P(winner)` has no net and no trajectory; adding them is for v1.1
    - Decision (2027-01-02): in the app, player 2 hits from behind the baseline and
      player 1 can play the ball until its second bounce, with the model
      `pong_second_bounce` of `racket_config.yaml`
      - It is our choice, only for the app, and GP can change it; the default model
        is still `pong`, where the point ends at the first bounce
    - Decision (2027-01-02): 20 tennis and 13 pickleball puzzles, with player 1
      always on the baseline
    - Decision (2027-01-02): a guess that is not right, but at most 5 points of
      `P(winner)` below the best cell, is "close"
  - [-] [#1235](https://github.com/gpsaggese/gpsaggese.github.io/issues/1235):
        sensitivity study of the bounce: whether "aim for the middle" survives if
        player 1 can play the return after its bounce, and if player 2 hits it
        from near the baseline; notebook 09, which starts from the model before
        #1251
    - Decision (2026-12-23): "the middle" is the 2 grid cells that touch the
      center of the half, reported next to the exact center and to the best
      target on the center line at any depth
    - Decision (2026-12-23): the headline uses the time to the second bounce of
      each sample, an upper bound on player 1's reach, and half of it; the sweep
      of a fixed time is the sensitivity analysis
    - Open, for GP, listed in the issue: whether the bounce goes into the model, the
      default `v_p`, whether player 2 hits from behind the bounce of the serve, and
      whether the paper (#1058) holds the "aim for the middle" claim; the first 3
      are decided in #1251
  - [-] [#1251](https://github.com/gpsaggese/gpsaggese.github.io/issues/1251):
        make the "pong model" the default: player 2 hits the return from behind the
        baseline, on the line of the serve, and player 1 runs at 3 m/s
    - Decision (2026-12-24): GP chose 3 m/s as a running speed; it has no source, so
      it is an assumption
    - The model before is `serve_landing` in `racket_config.yaml`, the one of the
      paper; `RACKET_MODEL` chooses it
    - The play after the bounce is a switch of the config, off by default
    - Done: the full runs of notebooks 05, 06, and 07 with the new default, and their
      conclusions
    - Still with the results of `serve_landing`: the paper and the Gdoc
    - Not tested: the drift of PPO after about 100k steps with the new default
  - [ ] [#786](https://github.com/gpsaggese/gpsaggese.github.io/issues/786):
        model the spread as a function of player 2's movement
  - [x] [#714](https://github.com/gpsaggese/gpsaggese.github.io/issues/714):
        movement in the serving setup; its follow-ups are #786 and #787
  - [-] [#713](https://github.com/gpsaggese/gpsaggese.github.io/issues/713):
        model the RL problem (phase 2); the Gymnasium tutorial is in
        [PR #838](https://github.com/gpsaggese/gpsaggese.github.io/pull/838)
        and [PR #846](https://github.com/gpsaggese/gpsaggese.github.io/pull/846)
        (both merged); the racket RL env is in notebook 06,
        `notebooks/racket_sports_06_rl_return.ipynb`
        ([PR #881](https://github.com/gpsaggese/gpsaggese.github.io/pull/881),
        merged); its results and decisions are in the Gdoc,
        [Experiment 6](https://docs.google.com/document/d/19KGM-1a9U5E7CrE4ltljYz7IVtMfNuRzrqgGkkuXUSQ/edit?tab=t.0#heading=h.kntokyu5w697),
        and its open questions under
        [Questions for GP](https://docs.google.com/document/d/19KGM-1a9U5E7CrE4ltljYz7IVtMfNuRzrqgGkkuXUSQ/edit?tab=t.a8h8vb8v4lq8#heading=h.l217ky1fe8b4)
  - [-] [#921](https://github.com/gpsaggese/gpsaggese.github.io/issues/921):
        formalize the research in the paper (GP, 2026-11-12): the 2D model as
        the main method, Section VIII on the RL env of #713, and an index that
        links each result to its Gdoc experiment
  - [-] [#963](https://github.com/gpsaggese/gpsaggese.github.io/issues/963):
        convert the paper to LaTeX (GP, meeting of 2026-11-19): `paper.tex` is
        the source, with the questions for GP as notes in the paper; `paper.md`
        stays frozen until GP approves the LaTeX version
