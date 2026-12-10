# How Small Can a Language Model Be and Still Reason?

Training math and logic models from scratch, from 1M to 1.3B parameters.

MSML610 Advanced Machine Learning, Fall 2026, final project report.
Team: Gokulakannan Sakthivel, Basil Varghese.

## Contents

- [Summary](#summary)
- [1. Problem and Research Questions](#1-problem-and-research-questions)
- [2. Background](#2-background)
- [3. Data](#3-data)
- [4. Models](#4-models)
- [5. Training Pipeline](#5-training-pipeline)
- [6. Evaluation Protocol](#6-evaluation-protocol)
- [7. Results](#7-results)
- [8. What Went Wrong and How We Fixed It](#8-what-went-wrong-and-how-we-fixed-it)
- [9. Limitations](#9-limitations)
- [10. Deployment](#10-deployment)
- [11. Reproducibility](#11-reproducibility)
- [12. Conclusions](#12-conclusions)
- [References](#references)

## Summary

We trained decoder-only language models from scratch at six sizes (1.0M to
1.31B non-embedding parameters) with the same data and recipe, and measured
how their ability to solve multi-step math and logic problems depends on size
and on each training stage: pretraining, supervised fine-tuning (SFT),
rejection-sampling fine-tuning (RFT) and reinforcement learning with a
correctness reward (GRPO).

Main findings:

1. **About 50M parameters is the smallest size with reliable multi-step
   reasoning.** We call a size *reliable* when it reaches at least 80%
   accuracy at every length from 2 to 4 steps, on both synthetic arithmetic
   (M1) and word problems (M3), for the GRPO models. The 50M model scores
   80-93% (arithmetic) and 88-96% (word problems) at 2-4 steps; the 10M
   model falls to 66% and 49% at 3 and 4 arithmetic steps, the 1M model to
   14% at 3. 50M is exactly at the line (80.0% at 4 arithmetic steps), so
   the threshold lies between 10M and 119M rather than sharply at 50M. Above
   50M the gains per size doubling become small for 2-4 steps.
2. **Pretraining data decides real-benchmark ability.** A 125M model pretrained
   only on our synthetic data scores 0.6% on GSM8K; a 119M model pretrained on
   90% real math text scores 36.5%. (The two runs also differ in tokens, 2.5B
   vs 5B, and architecture, Llama-style vs Qwen2.5-style, but no amount of
   either explains a 0.6% score.) Post-training changes GSM8K by only a few
   points.
3. **GRPO is the only post-training stage that helps GSM8K, and only at some
   sizes.** It adds a statistically significant 4.8 points over RFT at 10M and
   3.0 at 119M. At matched compute it beats supervised fine-tuning on the
   same problems by 11.1 (119M) and 8.3 (358M) points, but that control
   overfit and ended below its starting point, so the conservative estimate
   of GRPO's own effect is its gain over RFT: +3.0 at 119M (significant) and
   +0.9 at 358M (within noise).
4. **Post-training teaches logic.** ProofWriter depth-5 accuracy goes from
   0.4-13% after pretraining to 57-68% after GRPO, at every size.
5. **Length generalization is the hard limit.** Every size degrades on
   problems longer than those in training (arithmetic 5-8 steps, word problems
   6+ steps), and word problems collapse to 0-30% beyond 5 steps at every size.
6. Our 119M model (38.4% GSM8K) beats SmolLM2-1.7B (27.1%) and Qwen2.5-0.5B
   (34.6%) under our evaluation; Qwen2.5-1.5B (62.2%) remains far ahead.

Training the six model lineages (pretraining to GRPO) cost 19,953 SU (≈139 H100
GPU-hours) on UMD's Zaratan cluster; evaluations and ablations come on top.

## 1. Problem and Research Questions

The assigned project is to create a small language model for logic and find
the minimum model size that can perform multi-step reasoning. The project idea
(`research/ideas/draft.Create_a_Small_Large_Language_Model_for_Logic.md`)
asks three questions; this is where each is answered:

| Idea question | Answer | Where |
|---|---|---|
| 1. Minimum parameter count for reliable 2-3-step arithmetic, compared with story coherence in the Kids_Book variant | ~50M non-embedding parameters (reliable = ≥ 80% at 2-4 steps, GRPO models); the Kids_Book comparison can only be made with the literature (TinyStories) | 7.3, 12 |
| 2. Does exposure to formal logic improve arithmetic word problems? | No transfer measured: removing the logic data slightly *raised* GSM8K / SVAMP | 7.5 |
| 3. Is a checkable signal more sample-efficient than supervised training? | GRPO beats matched-compute supervised *fine-tuning* by 8-11 GSM8K points; conservatively, GRPO adds +3.0 / +0.9 over RFT. Supervised *pretraining* was not compared at matched compute | 7.6, 12 |

We broke these down into five sub-questions:

| # | Question | Where answered |
|---|---|---|
| Q1 | How does accuracy grow with model size, for a fixed recipe? | 7.1 |
| Q2 | What does each training stage add (pretraining, SFT, RFT, GRPO)? | 7.2, 7.6 |
| Q3 | Is synthetic, checkable data enough, or is real text needed? | 7.5 |
| Q4 | Does reinforcement learning help beyond more supervised training? | 7.6 |
| Q5 | Do models generalize to longer problems and unseen templates? | 7.3, 7.4 |

"Multi-step reasoning" is measured directly: our synthetic problems are
generated with a known number of steps (1-8), so accuracy can be plotted as a
function of the number of steps, separately for every size.

## 2. Background

- **Small models for math.** TinyGSM (Liu et al., 2023) showed that a 1.3B
  model trained on synthetic GSM8K-style problems can reach high GSM8K scores;
  Phi-1.5 (Li et al., 2023) used synthetic textbook data. We use TinyGSM as
  one of our training sources.
- **Small models for narrow domains.** TinyStories (Eldan and Li, 2023)
  showed that models below 10M total parameters can write fluent, consistent
  children's stories when the domain is restricted: the "restrict the domain
  to shrink the model" idea this project tests on math and logic.
- **Procedurally generated math.** The DeepMind Mathematics Dataset (Saxton
  et al., 2019) generates algebra and arithmetic problems with controlled
  difficulty; our M2 generator follows its style (own implementation).
- **Scaling suites.** Pythia (Biderman et al., 2023) trains several sizes on
  identical data in identical order; we do the same, so size is the only
  variable.
- **Sampling-based training.** Cobbe et al. (2021) introduced GSM8K and showed
  that sample diversity (pass@k) collapses after a few SFT epochs. Rejection
  sampling fine-tuning (Yuan et al., 2023) trains on the model's own correct
  answers. GRPO (Shao et al., 2024, DeepSeekMath) is a PPO variant without a
  value network: each problem gets a group of answers, and answers better than
  the group average become more likely.
- **Logic.** ProofWriter (Tafjord et al., 2021) is a deductive-reasoning
  benchmark with proofs of known depth.
- **Reference models.** SmolLM2 (Allal et al., 2025) and Qwen2.5 (Qwen Team,
  2024) are open small models; our larger sizes reuse Qwen2.5 layer shapes so
  the comparison is direct.

## 3. Data

### 3.1 Output Format

Every problem, real or synthetic, uses one plain-text format
(`references/format_v2.md`):

```text
Problem: Julia keeps 22 bottles of water in a cupboard. Julia buys 57 more ...
Solution:
bottles of water after buying more: 22 + 57 = 79
sales: 79 * 2 = 158
earnings with tip: 158 + 57 = 215
total earnings: 215 * 9 = 1935
#### 1935
```

One step per line and a single final `#### <answer>` line make answers easy to
score by exact match and, for synthetic problems, every step can be checked.

### 3.2 Synthetic Generators (10% of Pretraining Tokens)

Six program generators produce unlimited, correct-by-construction problems:

| Generator | Content | Steps checked by |
|---|---|---|
| M1 | Arithmetic expressions, 1-8 operations | recomputing each `a op b = c` with exact fractions |
| M2 | Symbolic math: linear equations, function evaluation and composition, comparisons | same |
| M3 | English word problems from templates, with distractor sentences | same |
| L1 | Propositional logic (forward-chaining solutions) | z3 |
| L2 | First-order fragment (forall rules, ground facts) | z3 |
| L3 | L1 / L2 problems rendered with English templates | z3 |

Each generator has an in-distribution test set (same step range as training:
1-4) and, except L3, an extrapolation set (5-8 steps, never seen in
training). M3 and L3 also have a held-out-template set (templates never seen
in training).

### 3.3 Real Data (90% of Pretraining Tokens)

| Source | Share of pretraining tokens |
|---|---|
| FineMath | 46% |
| TinyGSM (Python solutions converted to our format) | 20% |
| OpenMathInstruct-2 | 19% |
| MetaMathQA | 3% |
| Orca-Math | 2% |
| GSM8K train | 0.04% |
| Our synthetic generators (M1-M3, L1-L3) | 10% |

- TinyGSM solutions are Python programs. `logic_slm_tinygsm.py` converts them
  to our step format with a whitelist interpreter that parses the program and
  **never executes it**.
- **Decontamination.** Every training source is filtered against every
  evaluation set with 13-gram overlap (`logic_slm_decontam.py`), and exact eval
  prompts are excluded from SFT and post-training pools.
- The tokenizer is byte-level BPE with 32,763 tokens, trained on the corpus,
  with **one token per digit** (numbers become digit sequences, which small
  models learn to process column by column) and reserved tokens for logic
  symbols.

## 4. Models

All models are decoder-only Transformers with Qwen2.5-style blocks (RMSNorm,
SwiGLU, rotary positions, grouped-query attention, tied embeddings). The two
largest use exactly the Qwen2.5-0.5B and Qwen2.5-1.5B layer stacks.

| Label | Layers | Hidden | Query / KV heads | FFN | Non-embedding params | Total params | Pretraining tokens |
|---|---|---|---|---|---|---|---|
| 1M | 5 | 128 | 4 / 2 | 384 | 1.0M | 5.2M | 0.5B |
| 10M | 8 | 320 | 5 / 1 | 1,040 | 10.0M | 20.4M | 1B |
| 50M | 13 | 576 | 9 / 3 | 1,728 | 50.3M | 69.2M | 2B |
| 119M | 18 | 768 | 12 / 4 | 2,176 | 118.6M | 143.8M | 5B |
| 358M | 24 | 896 | 14 / 2 | 4,864 | 357.9M | 387.3M | 8B |
| 1.31B | 28 | 1,536 | 12 / 2 | 8,960 | 1,310.3M | 1,360.7M | 12B |

Sizes are labeled by non-embedding parameters, which is what scaling studies
compare. The API notebook rebuilds this table on a laptop in a second (models
are built on PyTorch's `meta` device).

## 5. Training Pipeline

```text
real data + synthetic generators
        │  build_corpus_v2.py (tokenizer, eval sets, tokenized sources)
        ▼
  pretraining ─► SFT + fixes ─► RFT ─► GRPO
  pretrain.py     sft.py        posttrain_sample.py   grpo.py
                                + sft.py
        │              │             │           │
        └──────────────┴─────────────┴───────────┴─► evaluate.py (after every stage)
```

1. **Pretraining.** Next-token prediction on the 90/10 mixture, AdamW, warmup
   and cosine decay. Training blocks are a deterministic function of (seed,
   block index), so all sizes see the same data in the same order and a
   stopped job resumes exactly.
2. **SFT + fixes.** Fine-tuning on (problem, solution) pairs, loss on solution
   tokens only, 3 epochs. The checkpoint kept is the one with the best
   validation **pass@8**, not the best greedy accuracy, because the next
   stages need diverse samples (Cobbe et al.). "Fixes" are targeted changes
   from a failure analysis of the first models (section 8).
3. **RFT.** The SFT model writes 8 answers for each of 25,469 problems it was
   not trained on; up to 4 correct answers per problem become new training
   pairs (17,093 pairs at 1M, 60,431 at 358M, 65,205 at 1.31B).
4. **GRPO.** 1,000 steps; each step takes 32 problems and samples 8 answers
   per problem. Reward = 1 if the final answer matches the dataset's answer
   (the same scorer as the evaluation), plus 0.1 for a clean final answer line.
   Problems are disjoint from those used by SFT and RFT. Learning rates are
   per size (2e-5 to 5e-5 for small models, 1e-5 for the two largest) and are
   recorded in `results/posttrain/grpo/summary.json`.

All rewards come from the datasets' own answers. No model judges, filters or
writes training data.

## 6. Evaluation Protocol

- **Benchmarks:** GSM8K test (1,319 problems), SVAMP (300), MATH-500 (500,
  1,024 new tokens), ProofWriter depth-5 (2,100: 350 per proof depth 0-5), and
  the synthetic test sets of section 3.2.
- **Metric:** greedy exact match after answer normalization. pass@k and
  majority@k are reported in the result files.
- **Same settings after every stage**, with the same `evaluate.py`.
- **Uncertainty:** 95% bootstrap intervals over problems; stage differences are
  computed as paired differences on the same problems
  (`results/analysis/confidence.md`). Sampling noise across 3 evaluation seeds
  is small (pass@1 standard deviation ≤ 0.16 points on GSM8K, ≤ 0.42 on SVAMP).
- **Open models** (SmolLM2-135M/360M/1.7B, Qwen2.5-0.5B/1.5B) are evaluated
  with the same scorer, using 8 worked GSM8K examples (math) or 6 ProofWriter
  examples (logic) as a few-shot prompt, since they were not trained on our
  format.

## 7. Results

### 7.1 Accuracy Grows with Size; Diminishing Returns on Real Benchmarks

![Accuracy by size and stage](figures/accuracy_by_size_and_stage.png)

GRPO models, greedy accuracy (%):

| Benchmark | 1M | 10M | 50M | 119M | 358M | 1.31B |
|---|---|---|---|---|---|---|
| GSM8K | 2.9 | 17.3 | 27.4 | 38.4 | 42.3 | 46.3 |
| SVAMP | 7.7 | 30.3 | 35.3 | 48.3 | 57.0 | 57.3 |
| MATH-500 | 2.6 | 3.2 | 5.8 | 10.0 | 17.8 | 20.0 |
| ProofWriter depth-5 | 57.5 | 58.0 | 62.0 | 68.3 | 67.5 | 66.0 |

Pretraining validation loss falls steadily with size (2.434, 1.815, 1.514,
1.349, 1.236, 1.140), but GSM8K gains shrink from +14 points (1M→10M) to +4
points (358M→1.31B). ProofWriter stops improving after 119M.

### 7.2 What Each Stage Adds

GSM8K greedy accuracy (%) after each stage:

| Size | Pretrained | SFT + fixes | RFT | GRPO |
|---|---|---|---|---|
| 1M | 2.1 | 1.9 | 2.2 | 2.9 |
| 10M | 13.4 | 11.0 | 12.4 | **17.3** |
| 50M | 26.8 | 24.9 | 25.8 | 27.4 |
| 119M | 36.5 | 36.2 | 35.4 | **38.4** |
| 358M | 43.0 | 41.3 | 41.4 | 42.3 |
| 1.31B | 47.5 | 46.4 | 45.9 | 46.3 |

Bold: GRPO is significantly better than RFT (paired 95% interval excludes 0).

- SFT does not improve GSM8K (it is significantly worse at 10M, −2.4). The
  pretrained models already produce our format on GSM8K (95-99% of answers
  end with a `####` line at 119M and 1.31B), because the real problem
  datasets (all real sources except FineMath web text) were converted to our
  format before pretraining.
- RFT changes nothing significant on GSM8K.
- GRPO helps at 10M (+4.8) and 119M (+3.0); at 358M and 1.31B the change is
  within noise.
- **ProofWriter is the opposite case:** pretrained models score 0.4-13%
  (most of their completions do not even end with a final answer: only 4-59%
  do, from 4% at 50M to 59% at 1.31B);
  SFT + fixes brings them to 51-64%, and GRPO adds another 2-8 points.

### 7.3 Minimum Size for Multi-Step Reasoning

![Arithmetic accuracy by number of steps](figures/m1_accuracy_by_steps.png)

Synthetic arithmetic (M1), GRPO models, accuracy (%) by number of steps.
Training used 1-4 steps; 5-8 steps were never seen.

| Size | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1M | 51.0 | 37.7 | 14.3 | 4.5 | 2.9 | 2.4 | 0.7 | 0.0 |
| 10M | 89.4 | 79.5 | 65.5 | 49.0 | 28.3 | 18.3 | 7.5 | 6.9 |
| 50M | 99.0 | 93.4 | 83.2 | 80.0 | 65.2 | 45.2 | 26.9 | 21.6 |
| 119M | 99.0 | 92.6 | 87.4 | 85.2 | 79.0 | 61.1 | 35.8 | 13.7 |
| 358M | 100.0 | 98.4 | 91.6 | 91.0 | 87.7 | 73.8 | 55.2 | 37.3 |
| 1.31B | 100.0 | 98.4 | 93.3 | 91.6 | 93.5 | 80.2 | 59.0 | 52.0 |

- The 1M model fails beyond 1-2 steps; the 10M model is unreliable at 3-4.
- **The 50M model is the smallest reliable size**: at least 80% accuracy at
  every length from 2 to 4 steps, on both arithmetic (here: 80-93%) and word
  problems (below: 88-96%), GRPO models. Going from 50M to 1.31B (26x
  larger) adds 5-12 arithmetic points in that range.
- **50M is exactly at the line**: 80.0% at 4 arithmetic steps (124 of 155
  problems; 95% interval about 74-86%). Another test sample could put it on
  either side of 80%, so the answer is "between 10M and 119M, at about 50M",
  not a sharp boundary. The next size, 119M, clears the line with 85.2% at 4
  steps.
- Larger models extrapolate further: at 6 unseen steps, 45% (50M) vs 80%
  (1.31B).

Word problems (M3) show the same threshold within the training range (50M:
88-99% for 1-4 steps) but a much harder length limit:

![Word problem accuracy by number of steps](figures/m3_accuracy_by_steps.png)

| Size | 4 steps | 5 steps | 6 steps | 7 steps |
|---|---|---|---|---|
| 50M | 87.8 | 69.8 | 11.9 | 0.9 |
| 358M | 98.5 | 94.4 | 18.3 | 1.9 |
| 1.31B | 98.5 | 92.1 | 29.4 | 0.9 |

### 7.4 Generalization to Unseen Templates

Held-out templates test whether the models learned the task or the template
wording (GRPO models, %):

| Set | 1M | 10M | 50M | 119M | 358M | 1.31B |
|---|---|---|---|---|---|---|
| M3 in-distribution | 22.2 | 78.8 | 93.8 | 97.8 | 99.0 | 99.2 |
| M3 held-out templates | 5.4 | 20.8 | 40.2 | 42.2 | 52.0 | 52.6 |
| L3 in-distribution | 65.6 | 77.8 | 91.6 | 96.2 | 97.0 | 97.8 |
| L3 held-out templates | 45.4 | 45.2 | 43.0 | 48.0 | 47.8 | 48.4 |

Word-problem transfer improves with size but stays near 50%; English logic
transfer does not improve with size at all (43-48% everywhere). Within the
training templates, the models are near perfect; the gap is wording, not
reasoning depth.

### 7.5 Data Ablations

GSM8K greedy accuracy (%) of pretrained models:

| Run | GSM8K | SVAMP | L1 test |
|---|---|---|---|
| v1 125M: synthetic data only | 0.6 | 1.7 | 100.0 |
| v2 119M: 90% real + 10% synthetic | 36.5 | 45.3 | 98.8 |
| 10M, standard mixture | 13.4 | 23.3 | 83.6 |
| 10M, easy-to-hard curriculum | 11.3 | 18.3 | 76.4 |
| 10M, no logic data | 14.0 | 25.7 | 0.0 |
| 50M, standard mixture | 26.8 | 35.3 | 94.6 |
| 50M, easy-to-hard curriculum | 25.5 | 35.3 | 93.2 |
| 50M, no logic data | 28.7 | 40.3 | 0.0 |

- **Synthetic data alone does not transfer** to real benchmarks (0.6% GSM8K),
  even though the v1 model is near perfect on its own synthetic test sets.
  The two runs differ in more than data: v1 (125M) was pretrained on 2.5B
  tokens with the older Llama-style configuration, v2 (119M) on 5B tokens
  with the Qwen2.5-style one. Those differences cannot account for a model
  that solves almost no real problem, but the gap is not a pure data effect.
- **A curriculum** (synthetic problems ordered easy to hard during pretraining)
  slightly hurts at both sizes.
- **Removing logic data** (5% of tokens, given to math instead) raises
  GSM8K/SVAMP by 0.6-5 points but lowers MATH-500 at 50M (5.8 → 3.4) and removes
  logic ability entirely: logic does not emerge from math text.

### 7.6 GRPO vs. Matched-Compute Supervised Fine-Tuning (E11)

To separate "the reward helps" from "more training helps", we fine-tuned the
same RFT checkpoints with plain supervised learning on the same 25,466 problems
GRPO used, with the datasets' own solutions, for slightly more GPU time than
GRPO used (119M: 4,482 s vs 3,673 s; 358M: 6,546 s vs 5,440 s).

| Size | Benchmark | E11 (supervised) | GRPO | Difference [95% interval] |
|---|---|---|---|---|
| 119M | GSM8K | 27.2 | 38.4 | +11.1 [+8.6, +13.6] |
| 358M | GSM8K | 34.0 | 42.3 | +8.3 [+5.9, +10.8] |
| 119M | SVAMP | 36.3 | 48.3 | +12.0 [+7.0, +17.0] |
| 358M | SVAMP | 51.7 | 57.0 | +5.3 [+0.3, +10.3] |

Supervised fine-tuning on the gold solutions makes the models *worse* than
their starting point (RFT: 35.4 and 41.4 on GSM8K), while GRPO on the same
problems makes them better. This control is not a clean "more training"
baseline:

- **It overfit.** It made about 21 passes over the same 25k problems, and its
  best checkpoint (by validation pass@8) came after about 10 (epoch 2 of 5).
  The 8-11-point gap therefore overstates what the reward itself adds.
- **The conservative estimate** of GRPO's own effect is its gain over its
  starting point, RFT: +3.0 GSM8K points at 119M (significant) and +0.9 at
  358M (within noise; section 7.2).
- **A possible second cause:** the gold solutions are written in other
  styles (several source datasets), so imitating them may pull the model away
  from what it already does well, while the reward lets it keep its own way of
  solving.

E11 is supervised *fine-tuning*. The project idea's question 3 asks about
supervised *pretraining*; that comparison at matched compute was not run.

### 7.7 Comparison with Open Models

Greedy accuracy (%), open models few-shot, ours zero-shot:

| Model | Parameters | GSM8K | SVAMP | ProofWriter d5 |
|---|---|---|---|---|
| SmolLM2-135M | 135M | 1.1 | 2.7 | 17.2 |
| SmolLM2-360M | 360M | 4.3 | 21.3 | 27.2 |
| Qwen2.5-0.5B | 0.5B | 34.6 | 45.0 | 34.2 |
| SmolLM2-1.7B | 1.7B | 27.1 | 48.3 | 22.4 |
| Qwen2.5-1.5B | 1.5B | 62.2 | 72.3 | 45.9 |
| **Ours, 119M (GRPO)** | 119M | **38.4** | 48.3 | **68.3** |
| **Ours, 358M (GRPO)** | 358M | **42.3** | 57.0 | 67.5 |
| **Ours, 1.31B (GRPO)** | 1.31B | 46.3 | 57.3 | 66.0 |

Our models are specialists trained on 0.5-12B tokens; the open models are
generalists trained on trillions of tokens. Qwen2.5-1.5B remains much stronger
on GSM8K and SVAMP. The comparison is fair on scoring but
not on prompting: open models see few-shot examples of our format, which can
cost them some accuracy.

### 7.8 Cost

![Training cost vs GSM8K](figures/cost_vs_gsm8k.png)

Training cost per size (Zaratan SU; 144 SU = 1 H100 GPU-hour):

| Size | Pretraining | SFT + fixes | RFT | GRPO | Total | Pretraining share |
|---|---|---|---|---|---|---|
| 1M | 57 | 130 | 64 | 74 | 324 | 18% |
| 10M | 90 | 214 | 77 | 78 | 458 | 20% |
| 50M | 218 | 422 | 119 | 115 | 874 | 25% |
| 119M | 734 | 625 | 154 | 156 | 1,669 | 44% |
| 358M | 2,467 | 960 | 215 | 227 | 3,870 | 64% |
| 1.31B | 10,201 | 1,766 | 379 | 414 | 12,759 | 80% |

The largest model costs 3.3x the 358M model for +4 GSM8K points. For small
models, post-training (fixed per-step overheads) dominates; RFT + GRPO is 34-42%
of the cost at 1M-10M and 6% at 1.31B.

## 8. What Went Wrong and How We Fixed It

| Problem | How we found it | Fix |
|---|---|---|
| Synthetic-only v1 models: 0.6% GSM8K | Evaluating v1 on real benchmarks | Plan v2: 90% real math data, Qwen2.5-style models, new corpus |
| ProofWriter below the "always unknown" baseline; eval set was depth-0 only | Pre-SFT failure analysis of the 1.31B model | Fix B: 60k ProofWriter problems with worked proofs; new depth-5 eval set (350 per depth 0-5) |
| Long arithmetic: models dropped terms or flipped signs | Same analysis (pretrained 5-8-step arithmetic 22.2 / 20.8 / 25.4% at 119M / 358M / 1.31B: flat with size) | Fix C: M1 "state-tracking" steps, each step rewrites the remaining expression |
| MATH-500: a third of misses had no final answer | 144-178 completions per model hit the 512-token limit | Fix E: MATH-500 evaluated with 1,024 new tokens |
| Six GRPO runs learned nothing | Importance-sampling ratio 0.27: the trainer scored answers with dropout on, vLLM sampled with dropout off | GRPO loads the model with dropout 0 and stops itself if the ratio is below a threshold |
| GRPO at 1M collapsed at lr 1e-4 | Training reward fell; sampled answers became near-identical | Rerun at lr 2e-5 (the discarded run is recorded in the GRPO summary) |
| A 2,164-token prompt crashed GRPO | vLLM refuses prompts beyond the 2,048 context | Post-training pools drop prompts longer than the context minus the answer budget |
| Trained verifier (best-of-N) | Planned experiment E5/E6 | Dropped (2026-11-23) to keep all rewards grounded in dataset answers and within budget |

## 9. Limitations

- **One training run per size.** The seed analysis covers evaluation sampling
  only; the budget did not allow retraining each size with several seeds.
  Stage differences below ~2 points are within the bootstrap intervals.
- **Token budgets grow with size** (0.5B to 12B), as in compute-optimal
  practice; the size curve therefore mixes model size and data size.
- **Synthetic templates.** Held-out-template accuracy (≈50%) shows that part
  of the synthetic skill is template-specific.
- **Few-shot vs zero-shot.** Open models are prompted few-shot in our format,
  which is not their native format.

## 10. Deployment

- **Hugging Face.** `deploy/prepare_release.py` builds a release folder per
  size (model, tokenizer, model card with evaluation and cost tables);
  `deploy/upload_hf.py` uploads it. The six GRPO models are public at
  [huggingface.co/ShigaGo9](https://huggingface.co/ShigaGo9): logi-chopper-1M,
  logi-nami-10M, logi-sanji-50M, logi-robin-119M, logi-zoro-358M,
  logi-luffy-1.3B.
- **Phone demo** (`deploy/phone/README.md`). `deploy/gguf_export.py` converts a
  checkpoint to GGUF (f16, Q8_0, Q4_K_M) for llama.cpp-based phone apps, with
  the chat template embedded, and checks that the GGUF tokenizer and greedy
  outputs match the Hugging Face model; a token or template mismatch stops
  the export. On the six released models every check passed (907 / 907
  identical token ids, both template cases, 40 / 40 identical greedy answers:
  20 GSM8K and 20 ProofWriter), and the files to ship (6 MB at 1M to 831 MB
  at 1.31B) score within noise of the original models (`results/phone/`).
  These checks ran on a laptop CPU with llama.cpp. The test on a real phone
  in airplane mode is not done yet, so running offline on a phone is the
  goal, not a verified result.

## 11. Reproducibility

- Every number in this report comes from committed files:
  `results/eval/*/eval_metrics.json` (per model and eval set),
  `results/analysis/confidence.md` (intervals), `results/analysis/training_cost.json`
  (cost), `results/posttrain/*/summary.json` (post-training statistics),
  `results/seeds/` (sampling-seed spread).
- `UmdTask778_..._Logic.example.ipynb` regenerates the tables and figures from
  these files on a laptop in under a minute.
- `smoke_cpu.py` runs every stage end to end on CPU (seconds on a laptop, a
  few minutes on a slow CPU node); the class Docker image runs it as a test.
- Commands for the full pipeline are in the project `README.md`.

## 12. Conclusions

- **Answer to the assigned question:** with our recipe, about **50M
  parameters** is the smallest reliable size (≥ 80% at 2-4 steps, GRPO
  models: 80-93% on arithmetic, 88-96% on word problems), exactly at the
  line (80.0% at 4 arithmetic steps); 10M models handle 1-2 steps; 1M models
  handle single steps only.
- **Compared with stories:** no Kids_Book sibling results exist, so the
  comparison rests on the literature: TinyStories reports coherent stories
  below 10M total parameters, while reliable multi-step reasoning here needs
  ~50M non-embedding parameters. That suggests reasoning needs more capacity
  than story coherence, but data, metrics and parameter counting differ, so
  it is only indicative.
- Real pretraining data, not post-training, provides the ability on real
  benchmarks; synthetic checkable data is useful for structure and for
  measuring steps, not as the only data.
- GRPO with a correctness reward is the only post-training stage that raised
  GSM8K. It beats matched-compute supervised fine-tuning by 8-11 points, but
  that control overfit; its conservative gain over RFT is +3.0 points at 119M
  (significant) and +0.9 at 358M (within noise).
- Logic must be in the data: it does not emerge from math, and post-training
  on worked proofs is what makes ProofWriter work at all sizes.
- Open problems: length generalization beyond the training range, and
  transfer to unseen wording.

## References

- Allal, L. B. et al. (2025). SmolLM2: When Smol Goes Big. arXiv:2502.02737.
- Biderman, S. et al. (2023). Pythia: A Suite for Analyzing Large Language
  Models Across Training and Scaling. ICML.
- Cobbe, K. et al. (2021). Training Verifiers to Solve Math Word Problems.
  arXiv:2110.14168.
- Eldan, R., Li, Y. (2023). TinyStories: How Small Can Language Models Be and
  Still Speak Coherent English? arXiv:2305.07759.
- Li, Y. et al. (2023). Textbooks Are All You Need II: phi-1.5 technical
  report. arXiv:2309.05463.
- Liu, B. et al. (2023). TinyGSM: achieving >80% on GSM8k with small language
  models. arXiv:2312.09241.
- Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115.
- Saxton, D., Grefenstette, E., Hill, F., Kohli, P. (2019). Analysing
  Mathematical Reasoning Abilities of Neural Models. ICLR.
- Shao, Z. et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical
  Reasoning in Open Language Models. arXiv:2402.03300.
- Tafjord, O., Dalvi, B., Clark, P. (2021). ProofWriter: Generating
  Implications, Proofs, and Abductive Statements over Natural Language.
  Findings of ACL.
- Yuan, Z. et al. (2023). Scaling Relationship on Learning Mathematical
  Reasoning with Large Language Models. arXiv:2308.01825.
