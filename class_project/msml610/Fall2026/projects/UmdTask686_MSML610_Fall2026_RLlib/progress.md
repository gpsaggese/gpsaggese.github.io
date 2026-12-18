# RLlib Optimal Trade Execution Progress

- **Issue**: [#686](https://github.com/gpsaggese/gpsaggese.github.io/issues/686)
- **Author**: Simran Kharbanda (@Sim2200)
- **Format**: follows `docs/planning/all.document_research.how_to_guide.md`.
  The notebooks hold the details, this log holds the findings, the README holds
  the decisions, and the Google Doc holds the visual evidence
- **Google Doc**:
  [Research results - MSML610 RLlib Project 1](https://docs.google.com/document/d/1E73NTJcTl_BcskJEdCJQoa3q1EduAlgtuekzBBLWOGU/edit)

## Status

| Milestone | Scope                                                   | Status      | PR                                                                 |
| :-------- | :------------------------------------------------------ | :---------- | :----------------------------------------------------------------- |
| 1         | Container, `ExecutionEnv`, calibration, baselines       | Done        | [#725](https://github.com/gpsaggese/gpsaggese.github.io/pull/725) |
| 2         | `rllib.API.ipynb`: RLlib API on CartPole                | Done        | [#796](https://github.com/gpsaggese/gpsaggese.github.io/pull/796) |
| 3         | `rllib.example.ipynb`: DQN on the execution environment | Done        | [#873](https://github.com/gpsaggese/gpsaggese.github.io/pull/873) |
| Bonus 1   | Almgren-Chriss variance penalty and analytic schedule   | Done        | [#952](https://github.com/gpsaggese/gpsaggese.github.io/pull/952) |
| Bonus 2   | PPO vs DQN on the execution environment                 | In review   | [#1127](https://github.com/gpsaggese/gpsaggese.github.io/pull/1127) |

## Built

- `rllib_utils.py`: `ExecutionEnv` (Gymnasium), TWAP, sell-all, and
  Almgren-Chriss baselines, risk penalty, episode runner, greedy policy,
  summary table, `train_dqn()`, `train_ppo()`, plots
- `data_utils.py`: Alpaca and FRED VIX downloads, calibration, VIX regime labels,
  `compute_m1_table()`
- `taq_utils.py`: SPY 1-minute bars from NYSE TAQ on WRDS
- `rllib.API.ipynb` / `.py`: RLlib API tutorial on CartPole-v1
- `rllib.example.ipynb` / `.py`: DQN and PPO against TWAP and Almgren-Chriss
  on the calibrated market
- `rllib.blog.md`: blog post
- `test/`: unit tests for `rllib_utils`, `data_utils`, `taq_utils`
- `README.md`: setup, results, and how to run

## Findings

1. 100,000 shares is 0.14% of SPY's daily volume, so impact and spread together
   cost below 1 bp, and the TWAP shortfall is driven by the price noise (~37-51
   bps std)
   - Data: README, section "M1: Calibration and Baselines"
2. NYSE TAQ matches Alpaca on all 2,264 trading days of 2016-2024: close within
   0.0 bps (median), volume ~95% of Alpaca
3. The permanent impact fitted on TAQ signed volume is 35-45x the Almgren et al.
   (2005) value (0.0955 vs 0.00213 on 2015-2019), since it measures the whole
   market's order flow; it is reported only as a check
4. On CartPole-v1, PPO solves the task at 24,000 env steps and DQN reaches 235
   - Data: `rllib.API.ipynb`, section "Compare PPO and DQN"
5. With fraction-of-inventory actions, DQN sold early, held ~20% of the order
   until the last step, and dumped it; no fraction action matches TWAP
6. The price noise (~38-53 bps std per episode) is ~100x the cost differences
   between schedules, so the shortfall reward is mostly noise; the
   `expected_cost` reward is ~100x less noisy
7. TWAP-multiple actions help DQN; training 2.5x longer and hiding the price do
   not (tuned on the 2015-2019 market only)
8. With TWAP-multiple actions, averaged over 3 training seeds, DQN's expected
   cost is 7-16% above TWAP at 100,000 shares (0.223 and 0.241 vs 0.208 bps)
   and 1.5-1.7x TWAP for larger orders (1/5/10% ADV)
   - Data: `rllib.example.ipynb`, sections "Evaluate the Policy" and "Order Size
     Sweep"
9. Two runs of the same notebook gave DQN 5.52 vs 4.18 bps at 10% ADV, so one
   training run is not enough to compare policies
10. With the Almgren-Chriss risk penalty at `1e-4`, DQN beats TWAP by 15% on
    the risk-adjusted cost (0.409 vs 0.481 bps) but not the analytic schedule
    (0.291); at `1e-5` it is worse than TWAP (0.285 vs 0.236)
    - Data: `rllib.example.ipynb`, section "Bonus: Almgren-Chriss Risk
      Aversion"
11. DQN learns about the same front-loaded schedule at both risk aversions,
    and training 150 instead of 60 iterations at `1e-4` made it worse (0.493
    ± 0.066), so more training alone does not close the gap
12. PPO with the env step budget of DQN lands between the two DQN agents
    without the risk penalty (0.227 vs 0.223 and 0.241 bps), and with the
    penalty at `1e-4` it follows the Almgren-Chriss schedule almost exactly:
    0.309 vs 0.291 risk-adjusted, where DQN is at 0.409
    - Data: `rllib.example.ipynb`, section "Bonus: PPO vs DQN"
13. The risk penalty is the term the agents learn from: the PPO learning
    curves move by under 0.01 bps without it and by 0.03 bps at `1e-4`
14. Re-running the notebook end to end moved the DQN rows within the seed
    noise (e.g. 0.225 to 0.223 bps for the `shortfall` agent); the README
    tables follow the committed notebook

## Next

1. Address the review of #1127

## Open Work

- [#1127](https://github.com/gpsaggese/gpsaggese.github.io/pull/1127): PPO vs DQN bonus, in review
