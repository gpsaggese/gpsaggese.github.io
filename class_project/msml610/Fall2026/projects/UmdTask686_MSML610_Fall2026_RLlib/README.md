# RLlib Optimal Trade Execution

Train RLlib agents (DQN and PPO) to liquidate an order of SPY shares within
one trading day, minimizing the implementation shortfall (bps) versus the
arrival price, and compare them with TWAP, an immediate full sale, and the
Almgren-Chriss schedule.

- Issue: [#686](https://github.com/gpsaggese/gpsaggese.github.io/issues/686)
- Spec:
  [RLlib_Project_Description.md](../../../../project_descriptions/MSML610/RLlib_Project_Description.md),
  Project 1
- Video: [walkthrough](
  https://drive.google.com/file/d/1PINFCWO2zjXAE0zBeB0vblaSEgRTUpZQ/view)

This is a running doc: status, results, and decisions are updated with each
milestone, newest first.

## Status

| Milestone | Content | Status |
|---|---|---|
| M1 | Container, environment, SPY calibration, TWAP and sell-all baselines | Done |
| M2 | `rllib.API.ipynb`: RLlib API on CartPole | Done |
| M3 | `rllib.example.ipynb`: DQN agent, evaluation by VIX regime, order-size sweep | Done |
| Bonus 1 | Almgren-Chriss variance penalty and analytic schedule | Done |
| Bonus 2 | PPO vs DQN on the execution environment | Done |

## Results

### Bonus: PPO vs DQN

Setup:

- PPO with the env step budget of DQN: 60 iterations of 1,000 env steps,
  3 training seeds; same environment, actions, and test paths as the M3 and
  Almgren-Chriss DQN agents
- PPO is on-policy: each iteration samples 50 fresh episodes and fits them
  in 10 clipped epochs (minibatch 100), where DQN replays old transitions
- Evaluation uses the most likely action of the PPO policy, as the greedy
  action of DQN

Test results at 100,000 shares, all episodes (bps, variance in bps^2):

| Risk aversion | Policy | Expected cost | Variance | Risk-adjusted cost |
|---|---|---|---|---|
| 0 | TWAP | 0.208 | | |
| 0 | DQN (`shortfall`) | 0.223 ± 0.003 | | |
| 0 | DQN (`expected_cost`) | 0.241 ± 0.009 | | |
| 0 | PPO (`expected_cost`) | 0.227 ± 0.011 | | |
| 1e-5 | Almgren-Chriss | 0.213 | 1,512 | 0.228 |
| 1e-5 | DQN | 0.269 | 1,559 | 0.285 ± 0.001 |
| 1e-5 | PPO | 0.247 | 1,599 | 0.263 ± 0.025 |
| 1e-4 | Almgren-Chriss | 0.250 | 413 | 0.291 |
| 1e-4 | DQN | 0.276 | 1,330 | 0.409 ± 0.027 |
| 1e-4 | PPO | 0.274 | 351 | 0.309 ± 0.005 |

Findings:

- Without the risk penalty, PPO lands between the two DQN agents, 9% above
  TWAP, and sells on a schedule between theirs without holding a tail of
  inventory until the last step
- At `1e-4`, PPO follows the Almgren-Chriss schedule almost exactly
  (inventory plot in the notebook) and gets within 6% of its risk-adjusted
  cost (0.309 vs 0.291), where DQN stays 40% above it; PPO's variance (351)
  is below the schedule's (413), so it pays its extra cost in impact
- At `1e-5`, PPO is better than DQN but still worse than TWAP (0.263 vs
  0.236), and its spread over seeds is the largest of all agents
- The risk penalty is the term the agents learn from: the PPO learning
  curves move by under 0.01 bps without the penalty and by 0.03 bps at
  `1e-4`
- The DQN rows differ from the ones first reported for M3 and the
  Almgren-Chriss bonus, since the notebook was re-run end to end for this
  bonus; the M3 and Almgren-Chriss tables below are from the same run

### Bonus: Almgren-Chriss Risk Aversion

Setup:

- Objective: `expected cost + risk_aversion * variance`, where the variance
  is that of the shortfall from the price noise on the shares still held
  - Each step's reward subtracts `risk_aversion` times the variance of its
    price shock, so the episode return is minus this objective
- Baseline: the analytic Almgren-Chriss schedule, computed from each test
  calibration; it sells faster early along a sinh curve and is TWAP when
  `risk_aversion = 0`
- Actions: multiples 0 to 8x of the TWAP pace, since the schedule sells ~5x
  the TWAP pace at the first step when `risk_aversion = 1e-4`
- DQN: `expected_cost` reward plus the risk penalty, 60 iterations, 3
  training seeds; same test paths as M3

Test results at 100,000 shares, all episodes (bps, variance in bps^2):

| Risk aversion | Policy | Expected cost | Variance | Risk-adjusted cost |
|---|---|---|---|---|
| 1e-5 | TWAP | 0.208 | 2,721 | 0.236 |
| 1e-5 | Almgren-Chriss | 0.213 | 1,512 | 0.228 |
| 1e-5 | DQN | 0.269 | 1,559 | 0.285 ± 0.001 |
| 1e-4 | TWAP | 0.208 | 2,721 | 0.481 |
| 1e-4 | Almgren-Chriss | 0.250 | 413 | 0.291 |
| 1e-4 | DQN | 0.276 | 1,330 | 0.409 ± 0.027 |

Findings:

- The analytic schedule has the lowest risk-adjusted cost at both risk
  aversions
- At `1e-4`, DQN beats TWAP by 15% on the risk-adjusted cost but stays far
  from the analytic schedule (0.409 vs 0.291)
- At `1e-5`, DQN is worse than TWAP: it sells faster than the schedule and
  pays more impact than the risk it saves
- DQN learns about the same schedule at both risk aversions (variance
  ~1,300-1,600), close to the front-loaded M3 schedule, and still keeps ~8%
  of the order until the last step
- Training 150 iterations instead of 60 at `1e-4` made it worse (0.493 ±
  0.066), so more training alone does not close the gap

### M3: DQN on the Execution Environment

Setup:

- Train on the 2015-2019 calibration; test on 1,000 episodes calibrated on
  2020-2024, split by VIX regime (519 calm and 481 stressed episodes, in
  proportion to the days)
  - A day is calm if the previous VIX close is below 20
- Actions: multiples 0 to 3x of the TWAP pace (remaining inventory over
  remaining steps), so TWAP is the action 1.0 at every step
- Rewards: `shortfall` (the spec reward) and `expected_cost` (the same minus
  the P&L of the price shock on the shares still held, which removes the
  price noise without changing the expected return)
- DQN: 60 iterations (~60,000 env steps), 3 training seeds per agent; the
  DQN rows average the seeds
- Every policy runs on the same test paths, so the win rate compares each
  episode with TWAP

Test results at 100,000 shares, all episodes (bps):

| Policy | Shortfall mean ± std | Expected cost | Expected cost std over seeds | Win rate vs TWAP |
|---|---|---|---|---|
| TWAP | 1.67 ± 53.51 | 0.208 | | |
| Sell-all | 0.54 ± 0.10 | 0.541 | | 0.49 |
| DQN (`shortfall`) | 1.02 ± 37.10 | 0.223 | 0.003 | 0.59 |
| DQN (`expected_cost`) | 0.57 ± 44.74 | 0.241 | 0.009 | 0.56 |

Order-size sweep, `expected_cost` agent, expected cost (bps):

| Order | TWAP | Sell-all | DQN | DQN / TWAP |
|---|---|---|---|---|
| 1% ADV (0.73M shares) | 0.449 | 2.890 | 0.682 ± 0.070 | 1.52x |
| 5% ADV (3.67M shares) | 1.564 | 13.765 | 2.716 ± 0.511 | 1.74x |
| 10% ADV (7.34M shares) | 2.957 | 27.360 | 4.659 ± 0.453 | 1.58x |

Findings:

- With linear impact and no risk penalty, TWAP has the lowest expected cost;
  DQN is 7-16% above it at 100,000 shares and 1.5-1.7x TWAP for larger
  orders
- The shortfall means are dominated by price noise (~38-68 bps std), so
  compare the expected cost, not the shortfall mean or the win rate
- Both DQN agents sell faster than TWAP early in the day (inventory plot in
  the notebook); the `expected_cost` agent also keeps ~12% of the order until
  the last step
- Selling early lowers the shortfall std (37-45 vs 54 bps) and wins slightly
  more than half the episodes, but pays more impact on average
- The spread over seeds is small next to the gap to TWAP, so the gap is not
  a training accident

### M2: RLlib API on CartPole

- `rllib.API.ipynb` covers `register_env`, `PPOConfig`, `DQNConfig`,
  `Algorithm.train()`, `Algorithm.evaluate()`, the `RLModule`, and checkpoints
- Results vary between runs, since the parallel env runners make training
  nondeterministic

| | PPO | DQN |
|---|---|---|
| Env steps sampled | 32,000 | 12,000 |
| Best mean episode return | 500 (solved at 24,000 steps) | 235 |
| Evaluation return (10 episodes) | 486 | n/a |

### M1: Calibration and Baselines

Setup:

- Order: sell 100,000 SPY shares in 20 steps within one trading day
- Data: SPY 1-minute bars built from NYSE TAQ (WRDS), regular hours,
  2015-2024
- Volatility: std of the open-to-close log return
- Impact: coefficients from Almgren, Thum, Hauptmann, and Li (2005), scaled by
  SPY volatility, linear in the traded fraction of daily volume
- Spread: half the volume-weighted effective spread, paid on every share sold
- Baselines: 1,000 episodes each, same price paths for both

| | 2015-2019 (calibration) | 2020-2024 (test) |
|---|---|---|
| Trading days | 1258 | 1258 |
| Open-to-close daily vol (%) | 0.68 | 0.94 |
| Avg daily volume (M shares) | 73.4 | 66.4 |
| Order as % of ADV | 0.136 | 0.151 |
| Half spread (bps) | 0.268 | 0.179 |
| gamma (permanent) | 0.00213 | 0.00295 |
| eta (temporary) | 0.0192 | 0.0267 |
| TWAP shortfall, mean ± std (bps) | 0.21 ± 37.17 | 0.10 ± 51.47 |
| Sell-all shortfall, mean ± std (bps) | 0.53 ± 0.00 | 0.58 ± 0.00 |
| gamma fitted on TAQ signed volume (comparison only) | 0.0955 (t = 58.9, R^2 = 0.127) | 0.1044 (t = 35.9, R^2 = 0.051) |

Findings:

- 100,000 shares is 0.14% of SPY's daily volume, so impact and spread cost
  together are below 1 bp
- TWAP shortfall is driven by price noise (~37-51 bps std), not by impact
- The order size needs to be a larger fraction of daily volume for the agent
  to have a cost to optimize
- The gamma fitted on the market's signed volume is 35-45x the Almgren et al.
  value: it measures the whole market's order flow, and fast traders trade
  after price moves, so it overstates the impact of one order

## Decisions

- 2026-12-18: PPO gets the env step budget of DQN (60,000 steps) rather
  than the same wall-clock or the same number of gradient updates, so the
  comparison is at equal experience
- 2026-11-17: For the Almgren-Chriss bonus, actions go up to 8x the TWAP
  pace, so the agent can follow the analytic schedule; risk aversions `1e-5`
  and `1e-4` (1/bps), one close to TWAP and one far from it
- 2026-11-14: 100,000 shares stays the headline, with the 1/5/10% ADV sweep
  next to it; results average 3 training seeds per agent, since one run of
  the same notebook gave 5.52 and the next 4.18 bps at 10% ADV
- 2026-11-05: Actions as multiples of the TWAP pace instead of fractions of
  the remaining inventory, since no fraction action can follow TWAP; tuned on
  the 2015-2019 market only, so the test set is used once
- 2026-10-28: `expected_cost` reward next to the spec's `shortfall` reward,
  since the price noise is ~100x the cost differences between schedules
- 2026-10-26: NYSE TAQ on WRDS as the data source, replacing Alpaca
  - Covers 2015-2019, as in the spec (Alpaca starts in 2016)
  - Check against Alpaca 2016-2024: all 2,264 trading days match, close
    within 0.0 bps (median), volume ~95% of Alpaca
  - Prices, spreads, and trade signs use only regular trades; block trades
    (average-price, contingent) print away from the quotes and are counted
    only in volume
  - Trades are signed buy or sell by the quote rule; trades at the midpoint
    are unsigned
- 2026-10-26: Impact coefficients from Almgren, Thum, Hauptmann, and Li
  (2005), since the spec calibrates volatility and volume from data, and the
  Almgren-Chriss bonus uses the same coefficients; the fitted gamma is
  reported only as a check
- 2026-10-22: SPY 1-minute bars instead of daily data, since higher resolution
  is better

## Pending

- Drop cancelled and corrected trades (`tr_corr` other than 00), which the
  WRDS consolidated trades keep; they are under 0.01% of SPY trades

## Files

- `rllib_utils.py`: `ExecutionEnv` Gymnasium environment, TWAP, sell-all, and
  Almgren-Chriss baselines, episode runner, `train_dqn()`, `train_ppo()`,
  plots
- `taq_utils.py`: SPY 1-minute bars from NYSE TAQ on WRDS
- `data_utils.py`: SPY (Alpaca) and VIX download, calibration, VIX regimes,
  M1 table
- `test/`: unit tests
- `rllib.API.ipynb`, `rllib.example.ipynb`: notebooks (M2; M3 and the two
  bonuses)
- `rllib.blog.md`: blog post
- `Dockerfile`, `requirements.txt`, `docker_*.sh`: container, see
  `docker_scripts.README.md`

## How to Run

- Build the container and start Jupyter
  ```bash
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```

- Download the TAQ bars into `data/taq/` (not committed; WRDS data must not
  be shared) with a WRDS account, the username in `WRDS_USERNAME`, and a
  `~/.pgpass` file; needs `pip install wrds pyarrow`
  ```bash
  > WRDS_USERNAME=<user> PYTHONPATH=$(git rev-parse --show-toplevel):$(git rev-parse --show-toplevel)/helpers_root python -c \
      'import class_project.msml610.Fall2026.projects.UmdTask686_MSML610_Fall2026_RLlib.taq_utils as t; t.download_spy_taq(2015, 2024)'
  ```

- Download the VIX and the Alpaca bars (used for the TAQ check) into `data/`
  with a free Alpaca account, passing the keys as `ALPACA_API_KEY_ID` and
  `ALPACA_API_SECRET_KEY`
  ```bash
  > docker run --rm --env-file <keys.env> -v $(git rev-parse --show-toplevel):/git_root \
      -w /git_root -e PYTHONPATH=/git_root:/git_root/helpers_root \
      gpsaggese/umd_project_rllib python -c \
      'import class_project.msml610.Fall2026.projects.UmdTask686_MSML610_Fall2026_RLlib.data_utils as d; d.download_vix(); d.download_spy(2016, 2024)'
  ```

- Reproduce the M1 table
  ```python
  import class_project.msml610.Fall2026.projects.UmdTask686_MSML610_Fall2026_RLlib.data_utils as d
  print(d.compute_m1_table({"2015-2019": (2015, 2019), "2020-2024": (2020, 2024)}))
  ```

- Run the unit tests
  ```bash
  > pytest test/test_rllib_utils.py test/test_data_utils.py test/test_taq_utils.py
  ```

## Data Citation

Wharton Research Data Services (WRDS) was used in preparing this project. This
service and the data available thereon constitute valuable intellectual
property and trade secrets of WRDS and/or its third-party suppliers.
