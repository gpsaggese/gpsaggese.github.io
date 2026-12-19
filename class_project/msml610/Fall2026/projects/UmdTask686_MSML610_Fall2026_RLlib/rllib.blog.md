---
title: "RLlib in 60 Minutes: Optimal Trade Execution"
draft: false
authors:
  - Sim2200
date: 2026-12-18
description: A 60-minute RLlib tutorial on optimal trade execution, DQN and PPO against TWAP and Almgren-Chriss
categories:
  - Machine Learning
---

TL;DR: A 60-minute RLlib tutorial that trains DQN and PPO agents to sell
100,000 SPY shares in one trading day on a market calibrated on NYSE TAQ, and
finds that TWAP is the schedule to match, not to beat, until risk enters the
objective.

<!-- more -->

## Tutorial in 30 Seconds

RLlib is the reinforcement learning library of Ray. One `AlgorithmConfig`
object describes an experiment: the environment, the algorithm, the number of
parallel workers, and the training settings. The same object trains on a
laptop or on a cluster without changing the training code.

Key capabilities:

- **One API for many algorithms**: `PPOConfig`, `DQNConfig`, and the other
  algorithms share the same `build_algo()`, `train()`, and `evaluate()` calls
- **Parallel sampling**: env runners sample episodes in their own processes,
  and a learner updates the network
- **Custom environments**: any Gymnasium environment, registered by name with
  `register_env`
- **Checkpoints and inspection**: save a trained algorithm and read its
  `RLModule` to act without Ray

This tutorial's goal is to show you in 60 minutes:

- The RLlib new API stack on CartPole: PPO and DQN side by side
- A real problem, optimal trade execution: a Gymnasium environment calibrated
  on market data, DQN and PPO trained on it, and how they compare with the
  textbook schedules

## Official References

- [RLlib documentation](https://docs.ray.io/en/latest/rllib/index.html)
- [RLlib algorithms](https://docs.ray.io/en/latest/rllib/rllib-algorithms.html)
- [Ray on GitHub](https://github.com/ray-project/ray/tree/master/rllib)

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker files in
[UmdTask686_MSML610_Fall2026_RLlib](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/README.md): setup, how to run, the results tables, and the
  decisions taken along the way
- A Docker system to build and run the environment using the standard class
  approach
- [`rllib.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/rllib.API.ipynb): the RLlib workflow on CartPole,
  from `register_env` and `AlgorithmConfig` to `Algorithm.train()`,
  `Algorithm.evaluate()`, the `RLModule`, and checkpoints
- [`rllib.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/rllib.example.ipynb): the execution problem end
  to end, from the market calibration to the agents and the baselines
- [`rllib_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/rllib_utils.py): the `ExecutionEnv` Gymnasium
  environment, the TWAP, sell-all, and Almgren-Chriss schedules, the training
  helpers, and the plots
- [`taq_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/taq_utils.py) and [`data_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/data_utils.py):
  SPY 1-minute bars from NYSE TAQ on WRDS, the VIX, and the market calibration
- [`progress.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/progress.md): the findings in the order they were made
- [Video walkthrough](https://drive.google.com/file/d/1PINFCWO2zjXAE0zBeB0vblaSEgRTUpZQ/view): the recorded walkthrough of the files, the notebooks, and the results

## The Problem

An investor has to sell 100,000 SPY shares before the close. Selling fast
moves the price against the order; selling slowly leaves shares exposed to the
market for longer. The cost is the implementation shortfall, the difference
between the arrival price and what the sale brings in, in basis points of the
order value.

The environment splits the day into 20 steps. At each step the agent chooses
how many shares to sell as a multiple of the TWAP pace, the remaining
inventory over the remaining steps, so the time-weighted schedule is the action
1.0 at every step. The market is calibrated on NYSE TAQ: the volatility, the
volume, and the spread come from the data, the impact coefficients from
Almgren, Thum, Hauptmann, and Li (2005). The agents train on 2015 to 2019 and
are tested on 1,000 paths calibrated on 2020 to 2024, split by calm and
stressed VIX regimes.

## What the Example Shows

- **The reward matters more than the algorithm.** The spec reward, the
  shortfall of each step, carries the price noise of the shares still held,
  which is about 100 times larger than the cost differences between schedules.
  Removing that zero-mean noise from the reward leaves the objective unchanged
  and lets the agent learn.
- **TWAP is the benchmark to match.** With linear impact and no risk penalty,
  the equal-slice schedule has the lowest expected cost. Averaged over 3
  training seeds, DQN lands 7 to 16 percent above it at 100,000 shares, and
  1.5 to 1.7 times TWAP for orders of 1 to 10 percent of the daily volume,
  where the schedule matters.
- **Risk changes the answer.** Adding the Almgren-Chriss variance penalty
  rewards selling early. The analytic schedule then beats TWAP on the
  risk-adjusted cost, and so does DQN at the higher risk aversion, by 15
  percent, while staying well short of the analytic optimum.
- **One run is not a result.** The same notebook gave DQN 5.5 and then 4.2
  basis points on the largest order, so every agent is trained with 3 seeds
  and the tables report the spread across them.

- **The algorithm matters once there is something to learn.** PPO, trained
  with the same environment step budget, lands between the two DQN agents
  without the risk penalty. With the penalty, it follows the Almgren-Chriss
  schedule almost exactly and gets within 6 percent of its risk-adjusted
  cost, where DQN stays 40 percent above it.

## How to Run

```bash
> ./docker_build.sh
> ./docker_jupyter.sh
```

The TAQ bars are not in the repository, since the WRDS license does not allow
sharing them. The `README.md` shows how to download them with a WRDS account,
and how to reproduce every table in the notebooks.
