---
title: "Which Step Broke the Agent? Counterfactual Attribution of Agent Failures"
draft: true
authors:
    - gpsaggese
date: 2026-12-11
description:
categories:
    - AI Research
    - LLM
---

TL;DR: Rewind a failed agent run to each step, let the agent decide again, and the
steps where a fresh decision rescues the run are the ones to blame.

<!-- more -->

## The Problem

- An LLM agent fails a task after 20 steps. Which step caused the failure?
- Reading the transcript gives a story, not a measurement
    - The last step often looks guilty, but the agent may have lost the task much
      earlier
    - A step can look wrong and still cost nothing, because the agent recovers
- We wanted a number for each step: how much does the chance of success change if the
  agent had decided differently at that step?

## The Idea

- Save a checkpoint before every step of a run: the full conversation, the model
  settings and the state of the environment
- For each step of a failed run, restore the checkpoint and play the rest of the task
  many times in two arms:
    - **Keep**: the agent reuses its original reply at that step, then continues
    - **Re-decide**: the agent samples a fresh reply, then continues
- The repair gain of a step is `G = P(win | re-decide) - P(win | keep)`
- A step with a large positive `G` is a step where the original decision hurt
- The set of `G` values over a run is its blame profile

## The Testbed

- Agent: [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) with Claude
  Haiku 5.5
- Main task: King and Rook vs. King chess endgames
    - The agent plays White with two commands, `play show` and `play move`
    - A tablebase plays Black's best defence
    - The Syzygy tablebase scores every position exactly, so we get ground truth for
      free
- Second task: Sokoban puzzles with a move budget, with an exact solver as the
  referee
- Every paid experiment froze its design and analysis before any outcome, ran under a
  spending cap, and reported results with Wilson and Newcombe intervals and Fisher
  tests with Holm correction

## Results

### Checkpoint and Resume Work

- Restoring a checkpoint and replaying the recorded replies reproduced every run
  exactly: 62 of 62 checks passed
- Two groups of 50 continuations from the same checkpoint differed by up to 0.14 in
  win rate, so with 50 per arm we cannot tell apart differences below about 0.19
- A continuation cost about half a cent

### Most Steps Do Not Matter, a Few Matter a Lot

- We profiled 48 decisions from 7 failed chess games, with 30 continuations per arm
  (2,880 games)
- 3 decisions had a harmful effect that survived Holm correction, all in one starting
  position
    - Re-deciding at these steps raised the win rate by 67, 37 and 37 percentage
      points
- The other 45 decisions showed no measurable effect
- A fresh run of 1,260 continuations blamed the same 3 decisions again (+63, +53 and
  +33 pp)
- The worst step, the king move Ke2, came with a false claim about which squares the
  rook attacked

### Blame Depends on the Policy That Continues

- We repeated the profiles with the same model at a higher reasoning effort
- The ranking transferred: the steps that mattered before still mattered (Spearman
  0.77)
- The size did not:
    - At Ke2 the harm shrank from +63 to +27 pp, because the stronger policy usually
      repaired the mistake on its own
    - At the other two blamed steps the harm grew to +83 pp: the stronger policy
      gained more from a fresh decision but never recovered after the original one
- Takeaway: a blame profile belongs to the decision and to the policy that plays the
  rest of the task

### Why the Agent Fails

- Two reviewers labelled the 48 chess decisions and agreed on 44
- The most common failure mode: a false claim about attacks or legal replies, in all
  7 failed runs
- On Sokoban the same four general categories appeared: an irreversible loss, the
  budget running out while the puzzle was still winnable, revisiting states, and
  false claims about the board

### The Negative Results

- **Cheap predictor**: no model predicted `G` from features of the step better than
  chance (Spearman between -0.14 and +0.06), even though the labels themselves
  reproduced well (+0.91)
- **Sokoban**: none of the 20 profiled decisions reached significance at 10
  continuations per arm; at the losing step, a fresh reply rescued about 1 game in 5
- **Fixing the scaffold**: we gave the agent a clock line and a `play replies`
  command to check Black's answers before moving
    - On 480 unseen games the win rate went from 34.2% to 40.0%, but the 95% interval
      [-2.8, +14.3] pp includes 0
    - The agent used the new command once in 1,494 commands, even with a hint to use
      it

## What We Learned

- Counterfactual replay turns "which step failed?" into a measurement, with
  intervals, for about half a cent per continuation
- Failures in these tasks concentrate on a few steps, and the blamed steps reproduce
- Blame depends on who plays after the step: a stronger policy can erase a mistake or
  make it worse
- Offering a verification tool does not help if the agent does not use it; a future
  version should show Black's replies to a candidate move automatically

## Where to Find It

- Project overview:
  [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/README.md)
- Results by milestone:
  [`docs/milestone1.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/docs/milestone1.md),
  [`docs/milestone2.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/docs/milestone2.md),
  [`docs/milestone3.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/docs/milestone3.md),
  [`docs/milestone4.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/docs/milestone4.md)
- Blame profile figure:
  [`primary_profiles.png`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/milestone2/experiments/m2_direct_v2/primary_profiles.png)
- Issue: [#677](https://github.com/gpsaggese/gpsaggese.github.io/issues/677)
