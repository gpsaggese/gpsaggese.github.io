# Optimal Shot Placement Framework for Racket Sports

Implementation of the reduced-order framework for shot placement in tennis and pickleball from the paper "Optimal Strategy for Racket Sports."

## Quick Start

### Build Docker Image

```bash
> docker_build.sh
```

### Run Jupyter Lab

```bash
> docker_jupyter.sh
```

### Run Tests

```bash
> docker_exec.sh pytest test/
```

## Module Structure

Modules are organized in layers, with each layer importing only from layers above it:

| Module | Purpose |
|--------|---------|
| `racket_config.yaml` | Parameters of the model and of notebooks 01, 05, 06, and 07, each with its value, unit, and source; see [Parameters](#parameters) for what is not in it |
| `racket_config_loader.py` | Strict reader of such a file |
| `racket_config.py` | Which parameters exist, their types and checks; `get_racket_config()` returns them |
| `racket_params.py` | Sport, player, and error parameters, with the values of `racket_config.yaml`; court geometry |
| `racket_trajectory.py` | Closed-form 1D/2D ball flight and error propagation |
| `racket_scoring.py` | Grid, Monte Carlo in-bounds probability, reachability, score |
| `racket_game.py` | Zero-sum shot placement game (not built: PR4 closed without code) |
| `racket_strategy_utils.py` | Plotting and experiment helpers for notebooks |

## Parameters

- `racket_config.yaml` has the parameters of `racket_params.py` and of the
  notebooks 01, 05, 06, and 07
- To change a value, edit the file and restart the kernel. An unknown, missing, or
  repeated key, a wrong type, or a value that makes no sense is an error
- To add a parameter, add one line to the file and one field to its dataclass in
  `racket_config.py`
- One map is a `MapConfig` of the notebook 05 utils, and a sweep is a list of them,
  each built with `dataclasses.replace()`

The file has 3 models of the return, and `model` names the one that runs:

| Model | Player 1 runs at | Player 2 hits the return |
|-------|------------------|--------------------------|
| `pong`, the default | 3 m/s | On the line of the serve, about 1 m behind the baseline |
| `pong_second_bounce`, the model of the puzzle app | 3 m/s; the app sets its own speed in each puzzle | As in `pong` |
| `serve_landing`, the model of the paper | 1.5 m/s | From where the serve lands |

- What changes with `pong` (notebook 05, Cells 1.5 and 4.2):
  - Tennis: the middle of player 1's half is best or tied in both models
  - Pickleball: aim to the side. With targets at least 3 m from the net, the side
    gains 4.7 to 7.5 points of `P(winner)` over the center line
    - At any depth the middle loses 7.0 to 9.8 points, against at most 0.4 in
      `serve_landing`, to a target 2.3 m from the net
    - Most of that loss comes from aiming short, and the model has no net to limit
      it, so the side is a result and the depth is not
  - The 3 m/s is an assumption, and the loss depends on it: at 1.5 m/s the middle
    loses 0.6 to 0.7 points in `pong`
- The environment variable `RACKET_MODEL` chooses another model with no edit of the
  file, e.g., `RACKET_MODEL=serve_landing`. It is read once, at import, so restart
  the kernel after a change
  - The Docker scripts of this directory pass neither this variable nor
    `RACKET_OUTPUT_DIR` below to the container: add `-e RACKET_MODEL` to
    `docker run`, or set it in the notebook before the imports
- `second_bounce: true` in a model lets player 1 also meet the ball after its bounce,
  for a time that comes from `bounce_restitution` and `bounce`; it is on only in
  `pong_second_bounce`, which neither the paper nor the notebooks use
- A settings string with no `contact_y`, `t_b`, and `c` is a map of `serve_landing`,
  for example the ones of the Gdoc from before #1251
- The full runs of notebooks 05 and 07 save the data of their figures next to the
  paper only for `serve_landing`. For any other model, set `RACKET_OUTPUT_DIR`

These values are not in the file:

- The arguments of `compute_winner_probability()` and `compute_winner_heatmap()` in
  the utils of notebook 01: the caller passes each value
- `ScoringConfig` in `racket_scoring.py`: 2,000 samples, seed 1, and angles from -10
  to 45 degrees, for the trajectory model of notebooks 02 and 03
- The ranges of the widgets of notebooks 02 and 03, in `racket_strategy_utils.py`
- `make_code_figures.py` of the paper: it types the serve, the spread, and the seed
  of the tennis map, and reads the other values from the code, always for the model
  `serve_landing`
- The contact points, the bounce, and the speeds of notebook 09: they are typed in
  its utils, and a test checks that they are the ones of the file
- Values typed in the cells of the notebooks, for example:
  - The sport of notebook 01, the demos of notebooks 02 to 04, and the first demo of
    the environment in notebook 06
  - The maps that notebook 05 draws: `v_p` of 0, 1.5, 3, 4, and 6 m/s
  - The curves and the maps that notebook 07 draws: `a` of 0.5 and 1, and ball
    speeds of 0.5, 1, 1.5, and 2 times the default
- The settings of the puzzle app:
  - Of each puzzle, in `app/export_puzzles.py`: where the serve lands, the position
    and the speed of player 1, and the spread and the speed of the return
  - Of all the puzzles, in the same file: the seed, the shortest distance of the best
    region from the net (3 m), and the limits between easy, medium, and hard
  - In `app/index.html`: how far below the best cell a guess is still right (1 point)
    or close (5 points)
- The settings of PPO that stay at the defaults of stable-baselines3 2.9.2, and the
  rescaling of the observations to the range -1 to 1 in notebook 06
- The middle serve of notebook 06, computed from the court and not rounded
- Plot styles, which curves a plot shows, the bands of 2 standard errors, slider
  steps, and rounding

## Notebooks

The notebooks are in `notebooks/`, numbered in their logical order.

| Notebook | Purpose |
|----------|---------|
| `racket_sports_01_shot_probability.ipynb` | Serve and return widget: probability that a Gaussian return lands in, closed form vs Monte Carlo |
| `racket_sports_02_strategy_API.ipynb` | Guided walkthrough of the package API, one layer at a time |
| `racket_sports_03_strategy_exploration.ipynb` | Click-to-run exploration of shot placement: ball speed, shot dispersion, player positions |
| `racket_sports_04_trajectory_API.ipynb` | Guided walkthrough of `racket_trajectory.py`, the closed-form ball flight (set aside) |
| `racket_sports_05_variable_sensitivity.ipynb` | Which variables matter: one setting at a time, what the middle of the half loses, the corners and the best serve, the speed ratio check, and the reaction time comparison; reduced runs by default, `RUN_FULL_SIMS` for the full runs |
| `racket_sports_06_rl_return.ipynb` | A one-shot RL env for the return of serve: the brute force through the env, Milestone 2 recomputed, and PPO learning the target; a reduced run by default (about 10 minutes), `RUN_FULL_SIMS` for the full run (about 1 hour); its pip cell installs `gymnasium`, `stable-baselines3`, and the CPU `torch` |
| `racket_sports_07_speed_vs_accuracy.ipynb` | Speed vs accuracy: a spread that grows with the ball speed, the best ball speed as a band of tied speeds, what it is robust to, Proposition 1 with this spread, and the threshold `a*` above which hitting as hard as possible stops paying; a reduced run by default (about a minute and a half), `RUN_FULL_SIMS` for the full run, with the threshold (about 55 minutes) |
| `racket_sports_09_bounce_sensitivity.ipynb` | Sensitivity study: whether "aim for the middle" survives if player 1 can play the return after its bounce and player 2 hits it from near the baseline, at realistic values and in a sweep of the time after the bounce, and where to aim instead; it always starts from the model `serve_landing` (1 to 4 minutes) |

## Puzzle App

- [`app/`](/research/Optimal_strategy_for_racket_sports/app/README.md): a page with
  tennis and pickleball puzzles, where you guess the best target of a return and see
  the `P(winner)` map

## Development

Requirements are in `requirements.txt`. Add scipy for optimization and numerical integration.

```bash
> pip install -r requirements.txt
```

Run tests locally:

```bash
> pytest test/
```

## References

- Paper: "Optimal Strategy for Racket Sports" (Sections III-VII)
- Data: Table I (sport parameters), Figure 1 (trajectory validation)
