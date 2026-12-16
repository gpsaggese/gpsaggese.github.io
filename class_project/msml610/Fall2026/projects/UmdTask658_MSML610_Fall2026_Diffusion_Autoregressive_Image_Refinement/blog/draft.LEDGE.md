---
title: "Is It the Critic or the Editor? Why Image Self-Correction Stalls"
draft: true
authors:
    - vyomya
    - mokshdagangrade
date: 2026-12-18
description:
categories:
    - Machine Learning
    - Generative AI
---

TL;DR: A better critic fixes many more wrong images, but even a perfect critic
cannot push today's image editors much past 65% on GenEval: the editor, not the
critic, is now the bottleneck.

<!-- more -->

## Images That Almost Match the Prompt

Ask a small text-to-image model for "a photo of a dog left of a bicycle" and you
often get both objects, just not in the right place. Counting, position and
binding a color to the right object are where diffusion models fail most. On
GenEval, Stable Diffusion 1.5 gets 96% of single objects right but only 4.5% of
positions.

A popular fix is self-correction: a vision-language model (the critic) looks at
the image, says what is wrong, and an image editor fixes it. When this does not
work, it is hard to say why. The critic may have missed the error, or asked for
the wrong edit. Or the instruction was right and the editor failed to carry it
out.

## A Perfect Critic as a Ruler

GenEval prompts state their requirements: which objects, how many, which
colors, where. From them we compile an **oracle** instruction for every image,
the instruction a perfect critic would give. With oracle instructions, any
failure left is the editor's. The gap between a real critic and the oracle is
the critic's.

The same oracle labels give us training data. We fine-tune Qwen3-VL-8B with LoRA
to return a structured diagnosis (`add`, `remove`, `recolor`, `move`), on
prompts kept apart from the test set. A fixed template turns the diagnosis into
one instruction for the editor, VAREdit-8B.

## What We Found

On the same 2,212 SD1.5 images, with the same editor:

| Instructions from | GenEval |
| :--- | ---: |
| None (original images) | 42.2% |
| Off-the-shelf critic | 50.9% |
| Our fine-tuned critic (LEDGE) | 59.4% |
| Oracle (perfect critic) | 64.3% |

- **The critic matters.** Fine-tuning closes most of the distance to the
  oracle. The share of images where the critic's diagnosis is exactly right rises
  from 33.3% to 70.8%.
- **The editor sets the ceiling.** A second editor, FLUX.1 Kontext, stops at
  almost the same point with oracle instructions (64.9%). What remains is mostly
  counting and position: "add one more apple" and "move the dog to the left" are
  still hard for editors.
- **It transfers.** The critic saw only SD1.5 images in training, yet it lifts
  SD3.5-Large from 72.0% to 76.0%, and an independent benchmark,
  T2I-CompBench, agrees (47.45 to 61.17).

## What This Means

Better critics are worth building, but the next large gain in self-correction
will come from editors that can count and place objects. An oracle like ours is
a cheap way to measure any new editor before pairing it with a critic.

Limitations: GenEval scores images with an object detector, so its mistakes are
ours too, and the oracle needs GenEval's structured prompts.

The paper is on [arXiv](https://arxiv.org/abs/TODO) and the code is in the
[project directory](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask658_MSML610_Fall2026_Diffusion_Autoregressive_Image_Refinement).
