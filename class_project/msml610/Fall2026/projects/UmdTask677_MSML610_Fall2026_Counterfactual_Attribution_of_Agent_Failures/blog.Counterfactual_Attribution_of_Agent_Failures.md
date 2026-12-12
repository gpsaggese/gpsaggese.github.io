---
title:
    "When an AI Agent Fails, Which Step Do We Blame? Counterfactual Attribution
    of Agent Failures"
draft: true
authors:
    - LinuTeresa
date: 2026-12-11
description:
categories:
    - AI Research
    - LLM
---

TL;DR: Replaying each step of a failed agent run with a fresh decision measures
which steps caused the failure. In failed chess games, only 3 of 48 steps
mattered, and a rerun blamed the same 3.

## The Problem

- An LLM agent fails a task after 20 steps. Which step caused the failure?
- Reading the transcript gives a story, not a measurement: a step can look wrong
  and cost nothing, or look fine and lose the game
- We wanted a number for each step: how much would the chance of success change
  if the agent had decided differently there?

## The Idea

- Save a checkpoint before every step: the full conversation, the model settings
  and the environment state
- For each step of a failed run, restore the checkpoint and finish the task many
  times in two arms:
    - **Keep**: the agent reuses its original reply, then continues
    - **Re-decide**: the agent samples a fresh reply, then continues
- The repair gain of a step is `G = P(win | re-decide) - P(win | keep)`; a large
  `G` means the original decision hurt

## The Testbed

- Agent: [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) with
  [Claude Haiku 5.5](https://docs.anthropic.com/en/docs/about-claude/models)
- Task: [King and Rook vs. King](https://en.wikipedia.org/wiki/Checkmate) chess
  endgames, where a [tablebase](https://en.wikipedia.org/wiki/Endgame_tablebase)
  plays Black and scores every position exactly, so we get ground truth for free
- Second task: [Sokoban](https://en.wikipedia.org/wiki/Sokoban) puzzles, with an
  exact solver as the referee
- We froze every experiment's design before seeing outcomes, and a continuation
  cost about half a cent

## Results

- **A few steps matter a lot**: of 48 decisions in 7 failed chess games, 3 had a
  clear harmful effect (re-deciding raised the win rate by 67, 37 and 37
  percentage points); the other 45 showed none
- **The blame reproduces**: 1,260 fresh continuations blamed the same 3
  decisions again
- **Blame depends on who plays next**: at a higher reasoning effort, the same
  steps still mattered most, but by different amounts; a stronger agent repaired
  one mistake on its own and never recovered from the other two
- **Why the agent fails**: the most common failure was a false claim about the
  board, such as which squares the rook attacks; it appeared in all 7 failed
  runs
- **What did not work**:
    - No cheap model predicted `G` from features of the step better than chance
    - On Sokoban, no single step reached significance with 10 continuations per
      arm
    - A tool to check Black's replies before moving did not measurably raise the
      win rate (34.2% to 40.0%, interval includes 0), because the agent used it
      once in 1,494 commands

## What We Learned

- [Counterfactual](https://en.wikipedia.org/wiki/Counterfactual_thinking) replay
  turns "which step failed?" into a measurement with error bars
- Failures concentrate on a few steps, and the blamed steps hold up on a rerun
- Blame belongs to the step and to the agent that plays after it
- A tool helps only if the agent calls it: our move checker changed little
  because the agent almost never used it

## Where to Find It

- Project overview:
  [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/README.md)
- Results by milestone:
  [`docs/milestone2.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/docs/milestone2.md),
  [`docs/milestone3.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/docs/milestone3.md),
  [`docs/milestone4.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures/docs/milestone4.md)
- Issue: [#677](https://github.com/gpsaggese/gpsaggese.github.io/issues/677)
