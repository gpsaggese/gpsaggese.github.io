# Small Language Models for Math and Logic: Final Report

- **Course**: MSML610 Advanced Machine Learning, Fall 2026
- **Team**: Gokulakannan Sakthivel, Basil Varghese
- **Project**: UmdTask778, Create a Small Language Model for Logic
- **Models**: the six final models are public on Hugging Face under CC-BY-4.0
  (https://huggingface.co/ShigaGo9): `logi-chopper-1M`, `logi-nami-10M`,
  `logi-sanji-50M`, `logi-robin-119M`, `logi-zoro-358M` and `logi-luffy-1.3B`
- **Figures**: made by `make_figures.py`, the values behind each one are in
  `reports/figures/figure_data.json`
- **Intervals**: every "interval" in this report is a 95% bootstrap interval over
  test problems, from `confidence_intervals.py`

## Summary

- **What we built**: six decoder-only language models trained from scratch, from
  0.99M to 1.31B non-embedding parameters, each taken through four stages:
  pretraining, SFT + fixes, rejection-sampling fine-tuning (RFT) and GRPO
  - Every answer is scored by exact match against the dataset's answer
  - No model is used as a judge
- **Size matters most**: GSM8K accuracy of the pretrained models goes from 2.1% (1M)
  to 47.5% (1.31B), and no post-training stage moves it by more than a few points
  (Fig. 1, Sec. 4.3)
- **Minimum size**: reliable (at least 90%) 2-3 step word problems need about 50M
  non-embedding parameters; arithmetic expressions need about 50M for 2 operations
  and about 120M for 3 (Fig. 2, Sec. 4.2)
- **Targeted data fixes a named failure**: ProofWriter accuracy goes from 0-13% to
  51-64% at every size, and accuracy on 5-8 operations goes up by 15 to 48 points
  (from 10M up), after we added data aimed at the failures we had found (Fig. 2,
  Fig. 3)
  - Deep logic is not solved: at proof depth 5 the models score 29-41%, below the
    52% of always answering "no", because they answer "unknown" when they cannot
    finish the proof
- **GRPO is the only stage that moves GSM8K at small sizes**: +4.8 points at 10M and
  +3.0 at 119M, and it beats supervised training with the same GPU time by 8 to 11
  points (Fig. 4, Fig. 5)
  - It costs 5 to 7 points on arithmetic with 5-8 operations at 10M, 50M and 119M
- **Logic data does not help real math**: no significant effect on GSM8K or SVAMP; a
  small gain on longer arithmetic at 10M only. An easy-to-hard curriculum does not
  help (Fig. 7)
- **Context**: our 119M model (GSM8K 38.4%) beats every open model up to 1.7B
  parameters except Qwen2.5-1.5B (62.2%), with the caveat that the open models are
  prompted with a few examples and we fine-tune (Fig. 8)
- **Cost**: the six final models cost about 20.0k service units (SU), 138.6 GPU-hours
  on H100 (Fig. 9, Sec. 5)

## 1. Questions

The assigned idea asks three questions (minimum size, logic transfer, checkable
signal). We added four more about stages, data, generalization and curriculum.

| # | Question | Short answer | Where |
| :-- | :------- | :----------- | :---- |
| Q1 | What is the minimum size for reliable 2-3 step arithmetic? | About 50M for 2-3 step word problems; 50M to 120M for 2-3 operation expressions | Sec. 4.2 |
| Q2 | How much does each training stage add? | Pretraining and size dominate; SFT + fixes fixes named failures; RFT adds little; GRPO adds a little on GSM8K | Sec. 4.3 |
| Q3 | Does real math data beat synthetic-only data? | Yes: GSM8K 0.6% to 36.5%, and longer problems also improve | Sec. 4.7 |
| Q4 | Is a checkable reward better than supervised training at the same compute? | Yes, by 8 to 11 GSM8K points, with a caveat on the control | Sec. 4.5 |
| Q5 | Do the models generalize to longer problems, new templates, real benchmarks? | Weakly: longer and unseen-template problems are the main failures | Sec. 4.6 |
| Q6 | Does logic data improve arithmetic (assigned idea, Q2)? | No on real math; a small gain on longer arithmetic at 10M | Sec. 4.8 |
| Q7 | Does an easy-to-hard curriculum help? | No; it is worse at 10M | Sec. 4.8 |

- The assigned idea compares its answer to Q1 with the size needed for story
  coherence in the sibling Kids_Book idea
  - We did not run that experiment: the comparison is literature only (Sec. 4.2)
- Related work is in Sec. 10

## 2. Data and Evaluation

### 2.1 Training Data

| Source | License | Role |
| :----- | :------ | :--- |
| FineMath-4+ | ODC-By | Pretraining: real math explanations |
| TinyGSM | MIT | Pretraining and SFT: Python solutions converted to steps (parsed, never executed) |
| OpenMathInstruct-2 | CC-BY-4.0 | Pretraining and SFT |
| MetaMathQA | MIT | Pretraining and SFT |
| Orca-Math | MIT | Pretraining and SFT |
| GSM8K train | MIT | Pretraining and SFT |
| Our generators M1-M3, L1-L3 | ours | Pretraining, SFT and RL pools |

- The synthetic generators are:
  - M1 arithmetic expressions, M2 symbolic math, M3 word problems
  - L1 propositional logic, L2 first-order logic, L3 English renderings of L1 and L2
  - Every logic label is confirmed with the z3 solver
- The pretraining mixture is 90% real and 10% synthetic: FineMath 46%, TinyGSM 20%,
  OpenMathInstruct-2 19%, MetaMathQA + Orca-Math + GSM8K 5%, synthetic math 5%,
  synthetic logic 5%
  - After decontamination the corpus has 6.92B training tokens and a 32k vocabulary
  - Shares keep every source at about 4 passes or fewer for the largest model
- Every training example with a 13-gram overlap with any evaluation set was removed
  (2,056 FineMath documents among them)
- All sources share one output format:

  ```text
  Problem: <text>
  Solution:
  <one step per line>
  #### <answer>
  ```

### 2.2 Evaluation Sets

| Set | Problems scored | What it measures |
| :-- | :-------------- | :--------------- |
| GSM8K test | 1,319 | Grade-school word problems |
| SVAMP | 300 | Robustness on simple word problems |
| MATH-500 | 500 | Harder competition math |
| ProofWriter depth 0-5 | 2,100 (350 per proof depth) | Logic in English |
| 13 synthetic test sets | 500 each | In-distribution, longer, and unseen-template problems |

- Each synthetic set has 2,000 problems on disk, but every evaluation scored only the
  first 500
- Greedy decoding is the main metric. Sampling metrics (pass@8, majority@8) use 8
  samples at temperature 0.7
  - GSM8K, SVAMP and MATH-500: all problems
  - ProofWriter: the first 300 problems (the file is shuffled, so all depths appear)
  - Synthetic sets: the first 200 problems
- Generation limits: 512 new tokens, except 1,024 for MATH-500 and 384 for the
  synthetic sets

### 2.3 How Much Noise to Expect

- GSM8K: an interval is about 5 points wide (for example 36.5 [34.0, 39.0])
- SVAMP: about 11 points wide, because there are only 300 problems
- Accuracy by number of operations uses about 100 to 155 problems per count, so a
  single cell in Fig. 2 has an interval of about plus or minus 9 points
- Seed spread: sampling with seeds 0, 1 and 2 on the 12 RFT and GRPO models gives a
  standard deviation of at most 0.2 points for GSM8K pass@1 and 0.4 for SVAMP pass@1
  - For majority@8 and pass@8 it is at most 0.7 (GSM8K) and 1.4 (SVAMP)
  - This varies the sampling only: each model was trained once

## 3. Models and Training

### 3.1 Architecture and Sizes

All models use the same decoder-only block as the Qwen2.5 family: RMSNorm, rotary
positions, SwiGLU, grouped-query attention, QKV bias and tied embeddings. They are
trained from scratch with our own tokenizer, so they are not compatible with Qwen
weights.

| Size | Non-embedding params | Total params | Pretraining tokens | Validation loss |
| :--- | -------------------: | -----------: | -----------------: | --------------: |
| 1M | 985,728 | 5,179,392 | 0.5B | 2.434 |
| 10M | 9,962,304 | 20,446,464 | 1B | 1.815 |
| 50M | 50,347,392 | 69,218,880 | 2B | 1.514 |
| 119M | 118,606,080 | 143,768,064 | 5B | 1.349 |
| 358M | 357,898,112 | 387,253,760 | 8B | 1.236 |
| 1.31B | 1,310,340,608 | 1,360,664,576 | 12B | 1.140 |

- The 358M and 1.31B models have the layer shapes of Qwen2.5-0.5B and Qwen2.5-1.5B
- Sizes in this report are non-embedding parameters, as in the plan
- The three smaller models keep the architecture and data, so the size curve
  isolates size
  - Peak learning rates are higher for smaller models, and context is 2,048 tokens

### 3.2 Pipeline

![Pipeline: data, four training stages, controls and evaluation](figures/fig0_pipeline.png)

_Figure 0 (`fig:pipeline`): data flows into pretraining, then SFT + fixes, RFT and
GRPO; green is data, orange a training stage, blue a result or evaluation, purple a
control or reference._

### 3.3 The Four Stages

- **Pretraining**: next-token prediction on corpus v2
  - Every size sees the same data in the same order
- **SFT + fixes**: supervised fine-tuning on solutions only, 3 epochs, checkpoint
  chosen by pass@8 on a validation set
  - The fixes target failures found after pretraining (Sec. 4.4):
    - ProofWriter training proofs (60k, depths 0-3), built from the dataset's own
      proofs
    - Arithmetic solutions that rewrite the remaining expression after each step
      ("state tracking"), in conventional order
    - 120k synthetic examples instead of 50k
    - MATH-500 scored with 1,024 tokens, since a third of misses had no final answer
  - A plain SFT run without the fixes is kept as a baseline at 119M, 358M and 1.31B
- **RFT**: sample 8 answers for each of about 25.5k problems with the SFT + fixes
  model, keep up to 4 distinct correct solutions per problem, mix in about 20%
  replayed SFT data, and train 2 epochs at half the SFT learning rate
  - The pool takes 3,000 problems from each of MetaMathQA, OpenMathInstruct-2,
    Orca-Math, TinyGSM and ProofWriter, plus synthetic problems and all 7,469 GSM8K
    training problems
- **GRPO**: reinforcement learning with the TRL library and vLLM sampling, 1,000
  steps of 32 problems with 8 answers each (temperature 1.0, up to 512 new tokens)
  - Reward: 1 for an answer that matches the dataset, plus 0.1 for a clean final
    `####` line
  - The problem pool uses the same sources as the RFT pool but different problems
    (skipping the first 3,000 of each source)
  - Learning rates by size: 1M 2e-5, 10M 5e-5, 50M 3e-5, 119M 2e-5, 358M and
    1.31B 1e-5. Only the 10M value was tested before the full runs

## 4. Results

### 4.1 The Final Models

Greedy accuracy (%) of the models after GRPO. The sampled columns are for GSM8K.

| Size | GSM8K | majority@8 | pass@8 | SVAMP | MATH-500 | ProofWriter | Arithmetic 5-8 ops |
| :--- | ----: | ---------: | -----: | ----: | -------: | ----------: | -----------------: |
| 1M | 2.9 | 2.7 | 12.0 | 7.7 | 2.6 | 57.5 | 1.6 |
| 10M | 17.3 | 18.1 | 30.5 | 30.3 | 3.2 | 58.0 | 15.8 |
| 50M | 27.4 | 32.8 | 51.6 | 35.3 | 5.8 | 62.0 | 41.0 |
| 119M | 38.4 | 44.5 | 61.3 | 48.3 | 10.0 | 68.3 | 49.6 |
| 358M | 42.3 | 48.7 | 66.9 | 57.0 | 17.8 | 67.5 | 65.2 |
| 1.31B | 46.3 | 53.0 | 70.0 | 57.3 | 20.0 | 66.0 | 72.4 |

![Pretraining loss and GSM8K accuracy against model size](figures/fig1_scaling.png)

_Figure 1 (`fig:scaling`): validation loss falls steadily with size, and GSM8K
accuracy rises with size but flattens at the top (about 2 points per doubling from
358M to 1.31B); post-training (orange) barely moves it._

- The gap between greedy accuracy and pass@8 is large (46.3% against 70.0% at 1.31B)
  - A correct answer is often among 8 samples but the model does not pick it first
  - This is the room that RFT and GRPO try to use, and they use only a little of it

### 4.2 Minimum Size for Multi-Step Arithmetic

![Arithmetic accuracy by number of operations and size](figures/fig2_arithmetic_by_steps.png)

_Figure 2 (`fig:arithmetic`): accuracy on arithmetic expressions with 1 to 8
operations; training used 1 to 4 operations; darker blue is higher accuracy; each
cell has about 100 to 155 problems._

- Pretrained models, 90% as the line for "reliable":
  - 2 operations: 84% at 10M, 95% at 50M
  - 3 operations: 68% at 10M, 87% at 50M, 95% at 119M
  - 4 operations: 80% at 50M, 89% at 119M, 97% at 358M
- So the size needed grows with the number of operations: about 50M for 2, about
  120M for 3 and 120M to 360M for 4
  - The 87% of 50M at 3 operations is within noise of 90%
- Beyond the training range accuracy collapses and size does not help: 5-8 operations
  is 22% at 119M and 25% at 1.31B for the pretrained models
- The fix with state-tracking solutions raises 5-8 operations by 15 points at 10M up
  to 48 points at 1.31B (right panel; every interval excludes 0 except at 1M)
  - It is bundled with 70k more synthetic examples, so we cannot separate the two
- Real word problems are much harder than these expressions: the 50M model solves
  95% of 2-operation expressions but 27% of GSM8K
- Literature context (not an experiment of ours): TinyStories reports fluent,
  consistent stories from models with fewer than 10M parameters. Reliable
  arithmetic needed about 5 to 10 times more parameters here, but the tasks and the
  metrics differ

Word problems with 1 to 4 steps, the form the project spec asks about (M3 test set,
pretrained models, accuracy %, about 125 problems per cell):

| Size | 1 step | 2 steps | 3 steps | 4 steps |
| :--- | -----: | ------: | ------: | ------: |
| 1M | 39 | 11 | 3 | 2 |
| 10M | 94 | 86 | 80 | 69 |
| 50M | 100 | 98 | 92 | 92 |
| 119M | 100 | 98 | 97 | 99 |
| 358M | 100 | 100 | 99 | 99 |
| 1.31B | 99 | 100 | 100 | 100 |

- The 90% line for 2-3 steps is crossed at 50M (98% and 92%); the 10M model is
  below it (86% and 80%)
  - So the answer to Q1 is about 50M for word problems, the same size as for
    arithmetic expressions
- Sudden or gradual: the accuracy climbs steeply from 1M to 10M (3-11% to 80-86% at
  2-3 steps) and then saturates (92-98% at 50M)
  - With 1M, 10M and 50M only, we cannot tell whether the climb between 1M and 10M
    is a sharp step or a steady slope on a log scale
  - The 5M model of the milestone, which we did not train, would answer it

### 4.3 What Each Stage Adds

GSM8K greedy accuracy, % [95% interval]:

| Size | Pretrained | SFT + fixes | RFT | GRPO |
| :--- | :--------- | :---------- | :-- | :--- |
| 1M | 2.1 [1.4, 3.0] | 1.9 [1.2, 2.6] | 2.2 [1.4, 3.0] | 2.9 [2.0, 3.8] |
| 10M | 13.4 [11.6, 15.3] | 11.0 [9.3, 12.7] | 12.4 [10.7, 14.2] | 17.3 [15.3, 19.3] |
| 50M | 26.8 [24.4, 29.2] | 24.9 [22.6, 27.3] | 25.8 [23.4, 28.1] | 27.4 [25.0, 29.8] |
| 119M | 36.5 [34.0, 39.0] | 36.2 [33.7, 38.8] | 35.4 [32.9, 38.0] | 38.4 [35.8, 40.9] |
| 358M | 43.0 [40.3, 45.7] | 41.3 [38.7, 44.0] | 41.4 [38.8, 44.0] | 42.3 [39.6, 45.0] |
| 1.31B | 47.5 [44.8, 50.2] | 46.4 [43.8, 49.1] | 45.9 [43.2, 48.5] | 46.3 [43.6, 49.0] |

![Change in accuracy from each stage to the next](figures/fig4_stage_effects.png)

_Figure 4 (`fig:stage-effects`): paired change in accuracy between consecutive stages
on the same problems, in points; blue means the 95% interval excludes 0; note the
different x scale of the first ProofWriter panel._

- **SFT + fixes** (against pretrained):
  - GSM8K: no significant change, except 10M (-2.4 points)
  - ProofWriter: +45 to +62 points at every size
  - Arithmetic with 5-8 operations: +15 to +48 points from 10M up
- **RFT** (against SFT + fixes): no significant change on GSM8K; ProofWriter +2 to
  +3 points at 10M, 50M and 358M
- **GRPO** (against RFT):
  - GSM8K: +4.8 at 10M and +3.0 at 119M; other sizes are within noise
  - ProofWriter: +6.1 at 1M, +6.6 at 119M, +1.6 at 1.31B
  - SVAMP: +6.3 at 10M but -6.7 at 50M
  - Arithmetic with 5-8 operations: -5.2 (10M), -5.2 (50M), -7.0 (119M); not
    significant at 358M and 1.31B
  - Arithmetic with 1-4 operations, against the pretrained model: -3 to -4 points at
    119M and above
- Plain SFT against SFT + fixes (greedy %):

  | Size | Variant | GSM8K | SVAMP | MATH-500 | ProofWriter | Arithmetic 5-8 ops |
  | :--- | :------ | ----: | ----: | -------: | ----------: | -----------------: |
  | 119M | Plain SFT | 34.0 | 50.3 | 11.2 | 8.1 | 16.6 |
  | 119M | SFT + fixes | 36.2 | 48.0 | 12.0 | 60.4 | 58.8 |
  | 358M | Plain SFT | 42.5 | 54.7 | 17.6 | 20.6 | 18.2 |
  | 358M | SFT + fixes | 41.3 | 53.7 | 17.8 | 64.2 | 67.2 |
  | 1.31B | Plain SFT | 47.2 | 63.3 | 21.4 | 9.3 | 30.0 |
  | 1.31B | SFT + fixes | 46.4 | 56.3 | 20.0 | 63.5 | 73.4 |

  - The fixes are the large effect. SVAMP at 1.31B drops 7 points, more than the
    width of a single SVAMP interval
- We read this as: real-math ability comes from pretraining and size, and
  post-training mostly reshapes the answer format and fixes failures we can name

### 4.4 Logic: A Failure We Found and Fixed

![ProofWriter before and after SFT + fixes, and by proof depth](figures/fig3_proofwriter.png)

_Figure 3 (`fig:proofwriter`): left, accuracy on all proof depths before and after
SFT + fixes, with the rate of always giving the same label; right, accuracy by proof
depth after GRPO, with a last row that guesses the most frequent label of each depth;
darker blue is higher accuracy._

- After pretraining the models were below the rate of always giving the same label
  (34%): 0.4% to 13% on ProofWriter
  - The synthetic logic data has template English, so ProofWriter phrasing was new
  - Our first ProofWriter evaluation had used the first 2,000 test rows, which are
    all depth 0. We replaced it with 350 problems per depth from 0 to 5
- With 60k ProofWriter proofs in SFT, accuracy is 51% to 64% at every size
- The label mix depends on the depth, so 34% is not the right baseline for each depth
  (last row of the right panel):
  - "Unknown" is 70% of the depth-0 problems and 2% of the depth-5 problems
  - Guessing the most frequent label of each depth would score 50% overall, which
    the 1M model after SFT + fixes (51.3%) matches
- By depth, the models after GRPO against that guess:
  - Depths 0 to 3: above it at every size (for example depth 2: 55-69% against 35%),
    except that the 1M model is only 2 points above it at depth 1 (60% against 58%)
  - Depth 4: mixed (39-59% against 48%)
  - Depth 5: below it at every size (29-41% against 52%)
- The models fail deep proofs by giving up: at depth 5 the 119M and 1.31B models
  answer "unknown" for 61% and 69% of the problems
  - Training proofs reach only depth 3, and depths 4 and 5 improve little with size
  - The 1M model scores highest at depth 5 (41%) because it answers "unknown" less
    often (44%), not because it reasons better

### 4.5 GRPO Against Supervised Training With the Same Compute

![RFT, supervised control and GRPO at 119M and 358M](figures/fig5_grpo_vs_supervised.png)

_Figure 5 (`fig:grpo-vs-supervised`): greedy accuracy of the RFT starting point, a
supervised control and GRPO, at two sizes; error bars are 95% intervals._

- The control (E11) starts from the same RFT checkpoint and trains with the datasets'
  own solutions on the same problems as GRPO, for about the same GPU time
  - The control got about 20% more GPU time than GRPO: 4,482 s against 3,673 s at
    119M and 6,546 s against 5,440 s at 358M
  - Its best checkpoint (by validation) was after epoch 2 of 5

| Greedy %, size | Benchmark | RFT (start) | Control | GRPO |
| :------------- | :-------- | ----------: | ------: | ---: |
| 119M | GSM8K | 35.4 | 27.2 | 38.4 |
| 119M | SVAMP | 45.3 | 36.3 | 48.3 |
| 119M | ProofWriter | 61.7 | 58.1 | 68.3 |
| 358M | GSM8K | 41.4 | 34.0 | 42.3 |
| 358M | SVAMP | 56.7 | 51.7 | 57.0 |
| 358M | ProofWriter | 66.5 | 62.6 | 67.5 |

- GRPO beats the control on GSM8K by 11.1 points [8.6, 13.6] at 119M and 8.3 points
  [5.9, 10.8] at 358M
- Caveat: the control fell below its own starting point on every real benchmark
  - It made about 21 passes over 25k problems with the datasets' solutions and
    overfit, so part of the gap is the control getting worse
  - Against the starting point, GRPO gains +3.0 [0.7, 5.2] at 119M and +0.9 (within
    noise) at 358M. A lighter control, with 1 or 2 passes, would probably sit near
    RFT. We did not run it
- Answer to Q4: a checkable reward is better than supervised training on the same
  problems, but the gain over the RFT starting point is small and shrinks with size
- Wording of the idea's Q3: it compares with "supervised pretraining at the same
  compute"
  - Our control is supervised fine-tuning from the RFT checkpoint with the same GPU
    time as GRPO, which is the cheaper comparison
  - We did not train a model from scratch with that extra compute

### 4.6 Generalization

![Accuracy on the 13 synthetic test sets before and after GRPO](figures/fig6_generalization.png)

_Figure 6 (`fig:generalization`): exact-match accuracy on all 13 synthetic test sets
at every size, before post-training (left) and after GRPO (right); darker blue is
higher accuracy; 500 problems per set._

- In distribution (rows with "1-4" or "seen templates"): before post-training, 95% or
  more from 119M up on every set
  - After GRPO, arithmetic with 1-4 operations falls to 90% at 119M and 95% at 358M
    and above (the 3-4 point cost in Sec. 4.3); the other in-distribution sets stay
    at 96% or more from 119M up
- Longer problems (5-8 steps) are the largest gap, in every family. At 1.31B,
  before post-training and after GRPO:
  - Arithmetic 25% and 72%
  - Symbolic math 30% and 38%, word problems 31% and 31%
  - Logic degrades less with depth: propositional 86% and 92%, first-order 64% and
    73%
- Unseen templates are also hard: word problems 50% (pretrained) and 53% (GRPO) at
  1.31B; English logic 45% and 48%
  - Size helps little here: English logic with unseen templates is 35% at 1M and 45%
    at 1.31B before post-training
- This matches the failure the assigned idea predicted: individual steps are right,
  but the model loses the state of the whole problem
  - Writing the state down explicitly (the fix) helps a lot on arithmetic. We did not
    test it for word problems

### 4.7 Real Against Synthetic-Only Data (E4)

v1 was trained on synthetic data only; v2 on real plus synthetic. Both were scored on
the same test sets (greedy %). The v1 25M weights are no longer available, so one
size is compared.

| Set | v1 125M, synthetic only | v2 119M, real + synthetic |
| :-- | ----------------------: | ------------------------: |
| GSM8K | 0.6 | 36.5 |
| SVAMP | 1.7 | 45.3 |
| Arithmetic, 5-8 operations | 4.2 | 22.2 |
| Word problems, 5-8 steps | 3.6 | 27.8 |
| Word problems, unseen templates | 6.8 | 40.4 |
| Propositional logic, depth 5-8 | 82.0 | 87.0 |
| First-order logic, depth 5-8 | 58.6 | 62.2 |
| English logic, unseen templates | 38.6 | 41.2 |
| Mean of the 13 synthetic sets | 62.1 | 68.3 |

- Real math data is what gives GSM8K and SVAMP ability. It also helps on our own
  synthetic sets, most on the harder ones
- ProofWriter is left out of the comparison: v1 always answers with one of the three
  labels, so it scores 32.8%, about the rate of always giving the same label (34%).
  The v2 pretrained model answers with numbers and scores 4.5% before SFT
- Caveat: the two runs differ in data, architecture (multi-head against grouped-query
  attention), tokenizer, context length (1,024 against 2,048) and tokens (2.5B
  against 5B), so this is not a clean ablation of data

### 4.8 Logic Transfer and Curriculum (E9, E10)

![Curriculum and no-logic ablations at 10M and 50M](figures/fig7_ablations.png)

_Figure 7 (`fig:ablations`): greedy accuracy of three pretrained variants at 10M and
50M, with the same token count; error bars are 95% intervals._

Paired difference from the fixed-mixture model, in points [95% interval]; a star
means the interval excludes 0:

| Size | Variant | GSM8K | SVAMP | Arithmetic 1-4 ops | Arithmetic 5-8 ops |
| :--- | :------ | :---- | :---- | :----------------- | :----------------- |
| 10M | Curriculum | -2.1 [-3.9, -0.4]* | -5.0 [-9.3, -0.3]* | +0.2 [-3.6, +3.8] | -3.2 [-5.4, -1.0]* |
| 10M | No logic data | +0.6 [-1.2, +2.5] | +2.3 [-2.3, +7.0] | +0.8 [-2.8, +4.4] | -3.6 [-6.0, -1.4]* |
| 50M | Curriculum | -1.3 [-3.5, +0.8] | +0.0 [-5.3, +5.3] | +0.2 [-2.2, +2.6] | -0.4 [-3.4, +2.8] |
| 50M | No logic data | +1.8 [-0.5, +4.1] | +5.0 [-0.3, +10.3] | +1.4 [-0.6, +3.6] | -2.4 [-5.6, +1.0] |

- **Curriculum (Q7)**: no benefit. At 10M it is worse on GSM8K, SVAMP and longer
  arithmetic; at 50M it is not different from the fixed mixture
- **Logic transfer (Q6)**: removing the logic data does not change GSM8K, SVAMP or
  in-distribution arithmetic in a way we can tell from noise
  - The point estimates for GSM8K and SVAMP are slightly higher without logic, as
    the 5% of tokens spent on logic could have gone to math, but none is significant
  - Longer arithmetic (5-8 operations) goes the other way: it is lower without logic
    at both sizes, significantly so at 10M (-3.6 points)
  - So the evidence is a small positive transfer from logic to length generalization
    in arithmetic at 10M. With 16 comparisons in this table, one or two intervals
    excluding 0 could be chance, so we call this suggestive
- Logic accuracy without logic data is 0%, as expected: the format is never seen

### 4.9 Open Models as Reference Points (E12)

![GSM8K, SVAMP and ProofWriter accuracy against total parameters](figures/fig8_open_models.png)

_Figure 8 (`fig:open-models`): greedy accuracy against total parameters for our final
models (blue) and open models prompted with a few examples (orange, green)._

| Model | Total params | GSM8K | SVAMP | ProofWriter |
| :---- | -----------: | ----: | ----: | ----------: |
| SmolLM2-135M | 134.5M | 1.1 | 2.7 | 17.2 |
| SmolLM2-360M | 361.8M | 4.3 | 21.3 | 27.2 |
| Qwen2.5-0.5B | 494.0M | 34.6 | 45.0 | 34.2 |
| SmolLM2-1.7B | 1,711.4M | 27.1 | 48.3 | 22.4 |
| Qwen2.5-1.5B | 1,543.7M | 62.2 | 72.3 | 45.9 |
| Ours, 119M (GRPO) | 143.8M | 38.4 | 48.3 | 68.3 |
| Ours, 358M (GRPO) | 387.3M | 42.3 | 57.0 | 67.5 |
| Ours, 1.31B (GRPO) | 1,360.7M | 46.3 | 57.3 | 66.0 |

- Our 119M model beats every open model up to 1.7B on GSM8K except Qwen2.5-1.5B
  - At about 1.5B parameters Qwen2.5 is 16 points ahead of our 1.31B model
- Read this with care:
  - The open models see 8 (math) or 6 (logic) examples in the prompt, in our format;
    ours are fine-tuned on this format
  - ProofWriter favors us because we trained on its training split
  - The open models were trained on trillions of tokens; ours on 5 to 12 billion
- These baselines are reference points only: they are never a judge and never
  training data

### 4.10 What the Models Get Wrong

Nine hand-written problems were run through the six final models (`answers.md`). Each
model from 50M up solves 7 of 9, the 10M model 4 and the 1M model 1. The two misses
of the larger models are the same at every size:

- A distractor in a word problem (correct answer 225):

  ```text
  Problem: A baker makes 24 muffins every morning. She sells 15 of them for $3
  each and gives the rest to a shelter. How much money does she make in 5 days?
  ```

  | Model | 1M | 10M | 50M | 119M | 358M | 1.31B |
  | :---- | -: | --: | --: | ---: | ---: | ----: |
  | Answer | 370 | 285 | 360 | 135 | 135 | 180 |

  - All six models are wrong. The 119M and 358M models compute `24 - 15 = 9` (the
    muffins that go to the shelter), price them at $3 and multiply by 5 days
    - Each step is arithmetically right; the model lost what the question asks
- English logic with words outside ProofWriter's vocabulary (correct answer: yes):

  ```text
  Premises: The cat is small. The cat chases the mouse. If someone is small then
  they are quick. If someone is quick and they chase the mouse then they are happy.
  Question: The cat is happy?
  ```

  - All six models answer "unknown". They rewrite or garble the rule with other words
    ("big", "nice", "young", "fast") instead of "quick", so the chain breaks
- Correct on most sizes: a 5-operation expression (693, right from 10M up), the
  modus tollens problem `p -> q. q -> r. ~r.` (answer "no", right at all sizes except
  10M), and a two-step rain and game chain (right from 10M up)

### 4.11 Other Domains (Literature Only)

The idea asks whether "restrict the domain to shrink the model" holds equally for
language, math and code (the sibling Kids_Book and Python ideas).

- No sibling result exists to compare with: those ideas are drafts, and no project
  for them is published
- From the literature only:
  - TinyStories reports fluent, consistent stories from models with fewer than 10M
    parameters (language)
  - phi-1 reports strong code results at 1.3B parameters with curated "textbook"
    data (code)
- Partial evidence from our results (math):
  - Our 119M model (GSM8K 38.4%) beats open general-purpose models up to 1.7B
    parameters, except Qwen2.5-1.5B (Fig. 8)
  - That supports the idea for math, with the caveats of Sec. 4.9: the open models
    are prompted with a few examples, and ours are fine-tuned
- We ran no experiment for language or code, so we do not claim that the idea holds
  equally for all three

## 5. Cost and How the Runs Were Run

![Share of each stage in a model's compute](figures/fig9_cost.png)

_Figure 9 (`fig:cost`): share of each stage in the compute of each final model, with
the total in SU._

- SU is the Zaratan billing unit: 144 SU per H100 GPU-hour
- The training lineage of the six final models, from the scheduler's accounting (SU,
  with GPU-hours in brackets):

  | Size | Pretraining | SFT + fixes | RFT | GRPO | Total |
  | :--- | ----------: | ----------: | --: | ---: | ----: |
  | 1M | 57.0 (0.4) | 129.5 (0.9) | 63.7 (0.4) | 73.8 (0.5) | 324.0 (2.3) |
  | 10M | 89.8 (0.6) | 213.5 (1.5) | 76.9 (0.5) | 77.8 (0.5) | 458.0 (3.2) |
  | 50M | 217.9 (1.5) | 422.0 (2.9) | 119.0 (0.8) | 114.7 (0.8) | 873.6 (6.1) |
  | 119M | 734.2 (5.1) | 625.0 (4.3) | 153.6 (1.1) | 156.2 (1.1) | 1,669.0 (11.6) |
  | 358M | 2,467.4 (17.1) | 959.8 (6.7) | 215.2 (1.5) | 227.2 (1.6) | 3,869.6 (26.9) |
  | 1.31B | 10,200.5 (70.8) | 1,766.0 (12.3) | 379.0 (2.6) | 413.8 (2.9) | 12,759.3 (88.6) |

  - The six lineages add up to 19,953.5 SU and 138.6 GPU-hours
  - Pretraining is the largest part from 119M up (44% at 119M, 80% at 1.31B); at 50M
    and below, SFT + fixes costs more (40% to 48%)
  - RFT and GRPO together cost 6% of a model's compute at 1.31B and 42% at 1M
  - Evaluations, sampling, ablations and controls are not included
- Other compute, in SU: the GRPO evaluations 440; the E11 control about 774 including
  its evaluations; the open-model baselines 133; the seed study 68; the v1
  evaluation 46
- How the runs were run, and the checks the project now applies:
  - Every stage ran as a batch job on H100 or A100 GPUs. New or changed code first
    passed its unit tests and a tiny end-to-end run on a CPU node (the idea behind
    `smoke_cpu.py`), and a long run starts with a CPU scan of its whole input (prompt
    lengths against the context, required fields)
  - A smoke test must read the training diagnostics, not only check that the job runs.
    For GRPO the key one is the importance-sampling ratio, which must be about 1. The
    SFT and RFT checkpoints store `attention_dropout=0.1`; with dropout on, the trainer
    scores answers differently from vLLM, which samples with it off (ratio 0.27). So
    `grpo.py` loads the model with dropout 0 and stops itself if the ratio is below 0.7
    after 10 steps
  - Settings saved in a checkpoint travel to the next stage: check the loaded config
    at every stage boundary
  - GRPO drops prompts longer than the 2,048-token context before training starts
  - SFT scores only the labelled positions (logits over a 32k vocabulary at every
    position do not fit in memory) and saves the model before the validation of each
    epoch, so an error in validation cannot lose the epoch
  - Approved follow-up steps are chained in the scheduler (`--dependency=afterok`) so
    progress does not depend on someone reacting, and each job uses node-local temporary
    directories and caches so parallel jobs do not share compile caches

## 6. Limitations

- **One training run per model**: intervals measure the noise from the test problems,
  not from the training seed. Differences of 1 to 3 points between stages are
  within what a second run could change
- **Resumed SFT runs**: the SFT + fixes runs of the 358M and the 1.31B were interrupted
  and resumed from saved weights: the 358M at epoch 3 and the 1.31B at epoch 2, each
  from the weights saved after the previous epoch. The optimizer state restarted, with
  a 100-step learning-rate ramp (`--rewarm-steps`), so these two models did not follow
  one uninterrupted schedule
- **Small test sets**: each synthetic set has 500 problems and each step count about
  125, so per-cell numbers in Fig. 2 and Fig. 6 are rough (plus or minus 9 points)
- **Bundled fixes**: SFT + fixes added ProofWriter proofs, state-tracking steps and
  more synthetic data at once. We attribute each gain to the fix aimed at it (by
  benchmark), but did not ablate the fixes one at a time
- **GSM8K training problems are reused**: SFT used them, and the RFT and GRPO pools
  contain all 7,469 of them (about 30% of each pool, tagged as seen in SFT)
  - GSM8K test is separate and decontaminated, but part of GRPO's GSM8K gain may be
    in-distribution. Its SVAMP and ProofWriter gains are less open to this
- **Sizes not trained**: the project milestone lists 1M, 5M, 10M, 25M and 50M. We
  trained 1M, 10M and 50M (and three larger sizes), so the shape of the rise between
  1M and 10M is unresolved (Sec. 4.2)
  - Curriculum and no-logic were tested at 10M and 50M only, not at every size
- **Control is fine-tuning**: the idea's Q3 compares with supervised pretraining at
  the same compute. Our control is supervised fine-tuning from the RFT checkpoint
  (Sec. 4.5)
- **Control with 21 passes**: the supervised control in Sec. 4.5 overfit, so the
  "8 to 11 points" overstates what a well-tuned supervised baseline would lose to
  GRPO
- **GRPO learning rates**: the 10M value was tested; others were scaled from it and
  watched early. The 1M model collapsed at 1e-4 and was rerun at 2e-5. A tuned
  setting could change the GRPO numbers
- **Distilled training data**: MetaMathQA, OpenMathInstruct-2, Orca-Math and TinyGSM
  were themselves generated by larger models, so our models learn from that
  distillation even though we never call a larger model
- **Baselines are not matched**: few-shot prompting against fine-tuning, and a very
  different token budget (Sec. 4.9)
- **v1 against v2 is not a clean ablation** (Sec. 4.7)
- **Contamination checks are 13-gram only**: paraphrases of test problems in the web
  data would not be caught
- **ProofWriter label priors**: the label mix changes with the depth, so part of the
  accuracy at small sizes can come from label priors and problem length rather than
  proofs (Sec. 4.4). Guessing the best label per depth scores 50%
- **Narrow tasks**: exact match on a final number or a three-way label. We did not
  measure whether the written steps are correct on real data, only on synthetic sets

## 7. Reproducing the Tables and Figures

- Intervals and paired differences, from the saved predictions:
  ```bash
  > python confidence_intervals.py \
      --out results/analysis/confidence.json \
      --markdown results/analysis/confidence.md
  ```
- All figures, plus the table view `figure_data.json`:
  ```bash
  > ./make_figures.py
  ```
- The pipeline diagram:
  ```bash
  > dot -Tpng -Gdpi=170 reports/figures/fig0_pipeline.dot \
      -o reports/figures/fig0_pipeline.png
  ```
- Per-set failure analysis of any run (loops, missing answers, accuracy by depth):
  ```bash
  > python analyze_eval.py pt2_q125m sftfix_q125m
  ```
- The notebooks and the CPU smoke run of the whole pipeline (corpus, pretraining, SFT,
  sampling, RFT, GRPO, evaluation on tiny settings), in the CPU Docker image; details
  in `docker_images.md`:
  ```bash
  > ./docker_build.sh
  > ./docker_jupyter.sh
  > ./docker_cmd.sh 'cd /git_root/class_project/msml610/Fall2026/projects/UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic && python smoke_cpu.py --out /tmp/smoke'
  ```

## 8. Team and Contributions

- **Gokulakannan Sakthivel**:
  - Data: the arithmetic, symbolic, word-problem and logic generators, the 13-gram
    decontamination, corpus v2 and the tokenizer
  - The pretraining, SFT, RFT and GRPO code and all the training runs
  - The evaluation, confidence-interval and open-model baseline code, the figures and
    this report
  - The Hugging Face release (weights and model cards)
- **Basil Varghese**:
  - Review of the training code (commit `5651d6df`): the bf16 copy saved by `sft.py`
    no longer casts the live model, which had rounded the fp32 training weights and
    desynchronized the ranks; train time is stored in checkpoints so a resumed run
    reports its cost correctly; unparseable logic steps now count as invalid; a 2 h
    collective timeout keeps the rank-0 evaluation from aborting multi-GPU jobs;
    pass@k sampling no longer resets the training random state. Each fix has a test
  - Docker (issue #22, PR #48): a CPU class image with the CPU build of PyTorch (about
    0.8 GB compressed instead of carrying about 4 GB of CUDA libraries), a fix for a
    pin conflict (`ipykernel`) that stopped the image from building, a GPU image, and
    `smoke_cpu.py` with its configuration
  - Notebooks (issue #23, PR #49): `*_utils.py` with its tests, the API notebook and
    the example notebook, both executed inside the CPU image
  - Phone demo (issue #45, PR #51, merged): export of the six models to GGUF with
    checks that the tokenizer, the prompt template and the greedy answers match the
    Hugging Face models. It found that the released `tokenizer.json` has another
    form from the one trained (same token ids on all 4,738 GSM8K and ProofWriter
    eval texts), and that taking the first N records of the depth-ordered ProofWriter
    set made accuracy look far higher than on the full set

## 9. Open Items

Done:

- [x] Offline phone demo, reduced scope: the GGUF export, the checks and the results of
      the six models are merged (PR #51). The GGUF files were run on a laptop only and
      are not published; the test on a phone in airplane mode was dropped (issue #45,
      closed as not planned)
- [x] Paper (`reports/paper/paper.md`), README with a Results in Brief section, figures
      and the descriptive power-law fit (issues #47 and #25)
- [x] Pull request #57 (`_7` into `master` of the fork): conflicts in the two notebooks
      resolved, then merged on 2026-12-10 with a merge commit, so every author's
      commits are kept. Its CI check failed at the `helpers_root` submodule checkout
      (the commit that `master` points to is not in the helpers repository), as it
      does on `master` itself
- [x] Docker build fixed: `python-sat==1.9.dev22` had been removed from PyPI, so
      `docker_build.sh` stopped with "No matching distribution found". The pin is now
      `1.9.dev23` in `requirements.in` and `requirements.txt` (all 115 pins of
      `requirements.txt` were checked against PyPI). In the rebuilt CPU image, 483
      tests pass (13 skipped: datasets not downloaded, llama.cpp not built) and both
      notebooks run in Jupyter without an error. `Dockerfile.gpu` uses the same
      requirements file but was not built

Open:

- [ ] Team review of every claim and number in the paper against `results/` (Basil),
      and approval of the "Use of AI Tools" paragraph (`TODO(team)` in `paper.md`)
- [ ] Open the course pull request from the fork into `gpsaggese/gpsaggese.github.io`:
      the only pull request of this project found there is the merged template (#780)
- [ ] Build `Dockerfile.gpu` on an x86 machine with an NVIDIA GPU and run a training
      script in it (not verified in PR #48)
- [ ] Final project total of SU, from `sacct` (the paper says about 32k)
- [ ] Video recording of the project (to be recorded later)

## 10. Related Work

Each note says what the paper did, and what it means for this project. The notes on
the five papers named in the assigned idea are from their abstracts.

- **GSM8K and verifiers** (Cobbe et al., 2021)
  - What it did: introduced GSM8K, 8.5K grade-school word problems, and showed that
    even large models fail at multi-step math. It proposed training a verifier to
    rank sampled solutions, and found that verification scales better with data than
    fine-tuning alone
  - For us: GSM8K is our main real benchmark, with the same exact-match scoring
  - Difference: we dropped the verifier and best-of-N (the judge would itself be a
    model) and used the dataset's own answer as the reward instead. Majority vote is
    reported as a reference only
- **TinyGSM** (Liu et al., 2023)
  - What it did: released 12.3M synthetic grade-school problems with Python
    solutions, generated by GPT-3.5. A 1.3B generator plus a 1.3B verifier reached
    81.5% on GSM8K, above the 77.4% of the GPT-3.5 teacher
  - For us: TinyGSM is one of our training sources (6.5M problems kept, solutions
    converted to steps by parsing and never executed). It supports the idea that data
    quality matters more than size
  - Difference: we use no verifier, and our 1.31B model reaches 46.3% greedy and
    70.0% pass@8 on GSM8K, so we cannot say how much a verifier would close the gap.
    The data is also model-generated, which is a form of distillation (Sec. 6)
- **phi-1, "Textbooks Are All You Need"** (Gunasekar et al., 2023)
  - What it did: trained a 1.3B code model on 6B tokens of "textbook quality" web
    data and 1B tokens of GPT-3.5 synthetic textbooks, reaching 50.6% on HumanEval.
    A 350M model from the same pipeline still reached 45%
  - For us: it motivates curated and synthetic data over scale, and a small
    narrow-domain model as a serious target
  - Difference: code, not math; the synthetic text comes from a large model, while
    ours comes from programmatic generators whose solutions are checked
- **DeepMind Mathematics Dataset** (Saxton et al., 2019)
  - What it did: a suite of procedurally generated problems in arithmetic, algebra,
    probability and calculus, with splits built to expose what architectures can and
    cannot generalize
  - For us: it is the model for our M1 and M2 generators and for holding out longer
    problems (our 5-8 step sets)
  - Difference: we wrote our own generators in its style, did not use the dataset,
    and added step-count control and checked worked solutions
- **TinyStories** (Eldan and Li, 2023)
  - What it did: a synthetic corpus of stories in the vocabulary of a young child,
    generated by GPT-3.5 and GPT-4. Models under 10M parameters, or with a single
    transformer block, produced fluent and consistent stories. GPT-4 was used as the
    grader
  - For us: it is the language counterpart of the Kids_Book idea, and the context
    for Q1 (Sec. 4.2 and Sec. 4.11)
  - Difference: we score by exact match and use no judge model
- **Methods we reuse**
  - Data-constrained scaling (Muennighoff et al., 2023): we cap every source at about
    4 passes
  - Rejection-sampling fine-tuning (Yuan et al., 2023): our RFT stage
  - GRPO (Shao et al., 2024, DeepSeekMath): our reinforcement-learning stage
- What this report adds: all stages (pretraining, SFT, RFT, GRPO) at six sizes from
  1M to 1.31B parameters, a supervised control at equal compute, and intervals on
  every comparison, with exact match as the only judge

## 11. References

- 2025, Allal et al., "SmolLM2: When Smol Goes Big - Data-Centric Training of a Small
  Language Model" (https://arxiv.org/abs/2502.02737)
- 2024, Qwen Team, "Qwen2.5 Technical Report" (https://arxiv.org/abs/2412.15115)
- 2024, Toshniwal et al., "OpenMathInstruct-2: Accelerating AI for Math with
  Massive Open-Source Instruction Data" (https://arxiv.org/abs/2410.01560)
- 2024, Mitra et al., "Orca-Math: Unlocking the potential of SLMs in Grade School
  Math" (https://arxiv.org/abs/2402.14830)
- 2024, Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in
  Open Language Models" (https://arxiv.org/abs/2402.03300)
- 2023, Liu et al., "TinyGSM: achieving >80% on GSM8K with small language models"
  (https://arxiv.org/abs/2312.09241)
- 2023, Yu et al., "MetaMath: Bootstrap Your Own Mathematical Questions for Large
  Language Models" (https://arxiv.org/abs/2309.12284)
- 2023, Kwon et al., "Efficient Memory Management for Large Language Model Serving
  with PagedAttention" (https://arxiv.org/abs/2309.06180)
- 2023, Yuan et al., "Scaling Relationship on Learning Mathematical Reasoning with
  Large Language Models" (https://arxiv.org/abs/2308.01825)
- 2023, Muennighoff et al., "Scaling Data-Constrained Language Models"
  (https://arxiv.org/abs/2305.16264)
- 2023, Eldan et al., "TinyStories: How Small Can Language Models Be and Still Speak
  Coherent English?" (https://arxiv.org/abs/2305.07759)
- 2023, Lightman et al., "Let's Verify Step by Step"
  (https://arxiv.org/abs/2305.20050)
- 2023, Gunasekar et al., "Textbooks Are All You Need"
  (https://arxiv.org/abs/2306.11644)
- 2021, Cobbe et al., "Training Verifiers to Solve Math Word Problems"
  (https://arxiv.org/abs/2110.14168)
- 2021, Hendrycks et al., "Measuring Mathematical Problem Solving With the MATH
  Dataset" (https://arxiv.org/abs/2103.03874)
- 2021, Patel et al., "Are NLP Models really able to Solve Simple Math Word
  Problems?" (https://arxiv.org/abs/2103.07191)
- 2021, Tafjord et al., "ProofWriter: Generating Implications, Proofs, and
  Abductive Statements over Natural Language"
  (https://arxiv.org/abs/2012.13048)
- 2019, Saxton et al., "Analysing Mathematical Reasoning Abilities of Neural Models"
  (https://arxiv.org/abs/1904.01557)
