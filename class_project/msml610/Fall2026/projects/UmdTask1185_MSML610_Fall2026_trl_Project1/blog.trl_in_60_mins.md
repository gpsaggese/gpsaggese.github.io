---
title: "trl in 60 Minutes"
draft: true
authors:
    - DysDiv
    - gpsaggese
date: 2026-12-18
description:
categories:
    - AI Research
    - Machine Learning
---

TL;DR: Learn how to post-train a small language model with Hugging Face `trl` in
60 minutes, from supervised fine-tuning to reinforcement learning against a
verifiable reward, on a financial tweet sentiment task.

<!-- more -->

## Tutorial in 30 Seconds

`trl` (Transformer Reinforcement Learning) is the Hugging Face library to
post-train language models: it steers a pre-trained model towards a goal that
is hard to write as a plain loss, by imitation, by preferences, or by
optimizing a reward.

Key capabilities:

- **Supervised fine-tuning**: `SFTTrainer` trains on demonstrations, with the
  loss on the completion only
- **Reward modeling**: `RewardTrainer` learns a scorer from preference pairs
- **Preference optimization**: `DPOTrainer` aligns a model to preference pairs
  without a reward model or an RL loop
- **Online reinforcement learning**: `GRPOTrainer` samples groups of answers and
  optimizes any reward, including plain Python functions, with a KL penalty to a
  reference model
- **One pattern for every method**: a dataset in the expected format, an
  `XxxConfig`, and an `XxxTrainer`, all built on `transformers.Trainer`

This tutorial's goal is to show you in 60 minutes:

- The basic API of `trl` and the dataset format of each trainer
- A complete example: `Qwen2.5-0.5B-Instruct` learns to label financial news
  tweets as bearish, bullish, or neutral with a 200-tweet SFT warm start
  followed by GRPO against a verifiable reward, compared with the zero-shot
  model and a TF-IDF baseline

## Official References

- [`trl` GitHub Repository](https://github.com/huggingface/trl)
- [`trl` Documentation](https://huggingface.co/docs/trl)

## Tutorial Content

This tutorial includes all the code, notebooks, and Docker containers in
[class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1)

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1/README.md):
  Instructions, design decisions, and version notes
- A Docker system to build and run the environment, with GPU support, using our
  standardized approach
- [`trl.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1/trl.API.ipynb):
  Dataset formats, `SFTTrainer`, `RewardTrainer`, `DPOTrainer`, `GRPOTrainer`
  with a custom reward function, and a comparison with `trlx`
- [`trl.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1/trl.example.ipynb):
  Financial news sentiment with a verifiable reward
    - Baselines: zero-shot model and TF-IDF + logistic regression
    - SFT warm start that teaches the answer format
    - GRPO with a correctness reward and a capped format penalty
    - Evaluation with macro-F1, accuracy, invalid answers, reward curve, and
      confusion matrices
- [`trl_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1/trl_utils.py):
  Utility functions used by the notebooks
