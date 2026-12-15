---
title: "How Small Can a Language Model Be and Still Do Math?"
draft: true
authors:
    - Gokulakannan Sakthivel
    - Basil Varghese
date: 2026-12-15
description: "Six from-scratch language models, from 1M to 1.3B parameters, trained for math and logic: the architecture, data, four training stages, mistakes and results"
categories:
    - AI Research
    - LLM
---

TL;DR: We trained six language models from scratch, from 1M to 1.3B parameters, and
about 50M parameters was the smallest size that solved two- and three-step word
problems with 90% accuracy.

<!-- more -->

_By Gokulakannan Sakthivel and Basil Varghese_

A language model that runs offline on a phone can help with math homework only if it
can still reason. Small models are cheap to train and cheap to run, so we spent a
semester asking a simple question about them: how small can a model get before
multi-step reasoning breaks down?

To answer it, the two of us trained a family of six decoder-only models from scratch,
at 1M, 10M, 50M, 119M, 358M and 1.31B non-embedding parameters. Every model saw the
same data in the same order and went through the same four training stages, and we
tested every stage of every model on the same problems. We kept one rule throughout:
no model ever judged another model's answers. An answer counted as correct when it
matched the answer in the dataset.

You will find the architecture, the data, the settings of each training stage, the
hardware, our mistakes and the results below. The six models are public on Hugging
Face, and the code and the paper are linked at the end.

## The Models at a Glance

The family, in model-card form:

- **Architecture**: decoder-only Transformer with the Qwen2 block, trained from
  scratch
- **Sizes**: 1M, 10M, 50M, 119M, 358M and 1.31B non-embedding parameters
- **Context**: 2,048 tokens
- **Vocabulary**: 32,763 tokens, with one token per digit
- **Training**: pretraining, supervised fine-tuning, rejection-sampling fine-tuning
  and GRPO
- **Hosting**: Hugging Face, as safetensors with model cards, under the CC-BY-4.0
  license
- **Use**: math word problems, arithmetic and short deductive logic questions, in one
  fixed prompt format

And the six sizes, with their layer counts, hidden widths, attention heads, total
parameters (embeddings included) and pretraining tokens:

- **1M** (`logi-chopper-1M`): 5 layers, width 128, 4 query and 2 key-value heads,
  5.2M total, 0.5B tokens
- **10M** (`logi-nami-10M`): 8 layers, width 320, 5 and 1 heads, 20.4M total, 1B
  tokens
- **50M** (`logi-sanji-50M`): 13 layers, width 576, 9 and 3 heads, 69.2M total, 2B
  tokens
- **119M** (`logi-robin-119M`): 18 layers, width 768, 12 and 4 heads, 143.8M total,
  5B tokens
- **358M** (`logi-zoro-358M`): 24 layers, width 896, 14 and 2 heads, 387.3M total, 8B
  tokens
- **1.31B** (`logi-luffy-1.3B`): 28 layers, width 1,536, 12 and 2 heads, 1,360.7M
  total, 12B tokens

## The Architecture

We wanted the architecture to stay out of the way, so we picked a well-tested block
and changed only its width and depth. Every model uses the Qwen2 decoder block:
RMSNorm before each sublayer, rotary position embeddings, a SwiGLU feed-forward
layer, grouped-query attention and a bias on the query, key and value projections.
The input embedding and the output layer share one matrix.

Grouped-query attention lets several query heads share one key-value head. In the
1.31B model, 12 query heads share 2 key-value heads, which shrinks the cache a model
keeps while it generates. On a phone, memory runs out before compute does, so a
smaller cache lets the model handle longer answers.

The shared embedding matters more at the small end than you might expect. A
32,763-token vocabulary at width 128 costs 4.2M parameters, so the "1M" model has
5.2M parameters in total, and most of them sit in the embedding. We therefore name
every model by its non-embedding parameters, the part of the network that does the
computing.

The two largest models copy the layer stacks of Qwen2.5-0.5B and Qwen2.5-1.5B: same
width, depth and head counts. We trained them from scratch with our own tokenizer, so
they share only the shape with Qwen.

### The Tokenizer

We trained a byte-level BPE tokenizer with 32,763 tokens on our own corpus. It splits
every number into single digits, so `4018` becomes the four tokens `4`, `0`, `1` and
`8`. A tokenizer that merges digits into chunks like `40` and `18` makes arithmetic
harder to learn, because the same digit lands in different tokens depending on its
neighbors. We also reserved single tokens for the format markers (`Problem:`,
`Solution:`, `####` and the others) and for logic symbols such as `->`, `=>`,
`forall` and `exists`, so the tokenizer never splits them.

## The Data

### One Format for Everything

Every training example, from every source, uses one plain-text format. A problem
starts with `Problem:` (or `Premises:` and `Question:` for logic), then `Solution:`,
then one step per line, and a final line `#### <answer>`. Our arithmetic generator
writes problems like this three-operation one:

```text
Problem: (90 - 8) * (48 + 1) = ?
Solution:
90 - 8 = 82
48 + 1 = 49
82 * 49 = 4018
#### 4018
```

A fixed final line gives us an exact answer to compare, and one step per line lets a
script check each step on its own.

### Problems We Generated

We wrote six generators. Three produce math: arithmetic expressions (M1), symbolic
math such as linear equations and function evaluation (M2), and word problems built
from templates, with distractor sentences that mention numbers the answer does not
need (M3). Three produce logic: propositional logic (L1), a small first-order
fragment (L2), and English versions of both (L3). A short L3 example:

```text
Premises: Joe is a doctor. No doctor is a chef. Ann is a doctor.
Question: Is Ann a chef?
Solution:
Ann is a doctor, no doctor is a chef => Ann is not a chef
#### no
```

The z3 solver confirms every logic label, and our code recomputes every arithmetic
step. Each generator controls difficulty by the number of steps. Training covered 1
to 4 steps, and the test sets include 5 to 8 steps and, for word problems and English
logic, templates the models never saw. With those held-out sets we can tell a model
that learned the skill from one that memorized the phrasing.

### Open Math Data

Generated problems alone did not get us far. An earlier 125M model, pretrained only
on generated problems, scored 0.6% on GSM8K, the standard benchmark of grade-school
word problems. So 90% of the final pretraining mixture comes from open math datasets,
and 10% from our generators:

- **FineMath-4+**: 46%, math web pages
- **TinyGSM**: 20%, generated grade-school problems (we converted its Python
  solutions into steps by parsing them, without running any code)
- **OpenMathInstruct-2**: 19%, competition-style problems with solutions
- **MetaMathQA, Orca-Math and the GSM8K training set**: 5%
- **Our generated math**: 5%
- **Our generated logic**: 5%

Before training, we removed every document that shared a 13-word sequence with any
test problem. That step dropped 2,056 FineMath documents, among others. The final
corpus has 6.92B tokens, and we set the shares so that no source repeats more than
about four times for the largest model, a level at which repeated data helps about as
much as new data.

## Pretraining

All six models trained with the same recipe:

- **Optimizer**: AdamW with betas 0.9 and 0.95, weight decay 0.1 on the weight
  matrices, gradient clipping at 1.0
- **Learning rate**: linear warmup over the first 2% of steps, then cosine decay to
  10% of the peak
- **Peak learning rate**: 2e-3 at 1M, 1.5e-3 at 10M, 1e-3 at 50M, 6e-4 at 119M, 4e-4
  at 358M and 2.5e-4 at 1.31B
- **Batch**: 262,144 tokens per step up to 50M, and 524,288 tokens from 119M up, in
  sequences of 2,048 tokens
- **Precision**: bf16 autocast, with the model compiled by `torch.compile`
- **Data order**: one seed fixes the order of the training blocks, so every size
  reads the same data in the same order

We trained on Zaratan, the University of Maryland's research cluster, on NVIDIA H100
GPUs with 80 GB of memory. The four smaller models each fit on one GPU: the 1M model
pretrained in 11 minutes, and the 119M model in about 5 hours. The 358M model used
two GPUs for 8.4 hours, and the 1.31B model used four GPUs for 17.5 hours.

![Pretraining loss and GRPO reward](reports/figures/fig10_training_curves.png)

_Figure 1. Left: validation loss against training tokens for the six pretraining
runs; the dashed line marks 0.5B tokens. Right: share of correct answers in the GRPO
training batches_

The left panel of Figure 1 shows the validation loss, measured on 5.5M held-out
tokens. The loss of every run fell without a spike. We noticed one detail in this
plot that changed how we read our results. At 0.5B tokens, the point every run
reached, the five models from 10M to 1.31B sit within 0.14 of each other. By the end
of training their losses differ by 0.67. A good part of the gap between sizes comes
from the extra tokens the larger models saw, and less of it from the extra
parameters.

## Fine-Tuning, Stage by Stage

Figure 2 shows the full pipeline. Each stage starts from the previous stage's
checkpoint and writes files that the next stage reads, so we could rerun any stage by
itself.

![Training pipeline](reports/figures/fig0_pipeline.png)

_Figure 2. Data flows into pretraining, then SFT with fixes, RFT and GRPO; we
evaluate every stage on the same test sets_

### Supervised Fine-Tuning with Fixes

Supervised fine-tuning (SFT) trains on problem and solution pairs, and we computed
the loss on the solution tokens only, so the model learns to answer and does not
waste capacity learning to write problems. Each model trained for 3 epochs on about
577,000 examples, with batches of 128 sequences, attention dropout of 0.1 and peak
learning rates from 3e-4 at 1M down to 3e-5 at 1.31B.

We kept the checkpoint with the best validation pass@8, the chance that at least one
of eight sampled answers is correct, instead of the best greedy accuracy. The next
two stages learn from the model's own samples, and they need a model that produces a
variety of correct answers.

The "fixes" came from reading the wrong answers of the pretrained models. The first
fix targeted long arithmetic. Our pretrained models got each step right and then lost
track of the expression: for `0 + 1 + 8 * 7 + 9 + 841 - 293`, the pretrained 119M
model ended at `0 + 907 = 907` and forgot the `- 293`. So we changed the solutions to
rewrite the rest of the expression after every step, which gives the model a written
record of where it is:

```text
Problem: (90 - 8) * (48 + 1) = ?
Solution:
90 - 8 = 82, so 82 * (48 + 1)
48 + 1 = 49, so 82 * 49
82 * 49 = 4018
#### 4018
```

The second fix targeted logic, and the results section describes that failure. The
third raised the number of generated examples from 50,000 to 120,000.

### Rejection-Sampling Fine-Tuning

Rejection-sampling fine-tuning (RFT) teaches the model from its own correct work. The
SFT model sampled 8 answers for each of about 25,500 problems it had not trained on.
We kept up to 4 distinct correct answers per problem, which gave 17,093 new training
pairs at 1M and 65,205 at 1.31B. The larger model solves more problems, so it earns
more pairs. We mixed in about 20% of the SFT data to keep the model from drifting,
and trained for 2 epochs at half the SFT learning rate.

### GRPO

GRPO is a reinforcement learning method from the DeepSeekMath paper. For each
problem, the model samples a group of answers, and each answer gets a reward. GRPO
then raises the probability of the answers that beat the group's average and lowers
the others. Because GRPO compares answers inside a group, it needs no separate value
network of the kind PPO trains, and that saves GPU memory.

Our reward was 1 for a final answer that matched the dataset, plus 0.1 for a clean
final line. The settings:

- **Steps**: 1,000, each with 32 problems and 8 sampled answers per problem, so
  256,000 answers per run
- **Sampling**: temperature 1.0, up to 512 new tokens per answer
- **Learning rate**: constant after 20 warmup steps, from 1e-5 (358M and 1.31B) to
  5e-5 (10M)
- **Regularization**: no KL penalty against the starting model, and the usual
  PPO-style clipping of the probability ratio to between 0.8 and 1.2
- **Software**: TRL for training and vLLM for sampling, on the same H100, with vLLM
  using 30% of its memory

A GRPO run trained for between 26 minutes (1M) and 2.8 hours (1.31B). The right panel
of Figure 1 shows the share of correct answers in the training batches. It rose
during the first 100 to 200 steps and then flattened, with the largest gains at 10M,
50M and 119M.

## Things That Went Wrong

We made four mistakes that cost us compute or time, and each one changed how we work.

**All six GRPO runs learned nothing on the first try.** The SFT checkpoints stored an
attention dropout of 0.1 in their configuration, and our GRPO script loaded them as
saved. The trainer scored each answer with dropout on, while vLLM had sampled it with
dropout off, so the two disagreed about the probability of every answer. TRL logged
the problem from the first step: the mean importance-sampling ratio was 0.27, where
it should sit near 1. We caught it only after the runs finished, at a cost of about
1,500 service units, about 10 H100 GPU-hours. GRPO now loads the model with dropout
off and stops itself within 10 steps if the ratio falls below 0.7. Our smoke tests
had checked that the jobs ran and how fast; since then they also check the training
diagnostics.

**Our first logic test set was all easy.** We built the first ProofWriter test set
from the first 2,000 rows of the test file, and every one of them turned out to need
zero reasoning steps. We replaced it with 350 problems at each proof depth from 0 to
5.

**Our first GRPO learning rate broke the 1M model.** At 1e-4 the run collapsed, and
we reran it at 2e-5. We had tested the GRPO learning rate only at 10M before the full
runs, and the smallest model needed a gentler one.

**The class storage filled up during SFT.** Three SFT runs crashed when the shared
class storage reached its quota. Two of them were mid-training, and we resumed them
from their last finished epoch with a fresh optimizer; the third had finished
training and lost only its final evaluation. Our launch scripts now refuse to start a
job without enough free space.

## Evaluation Setup

Every score in this post is greedy decoding with exact match: we normalize the final
answer (whitespace, LaTeX wrappers, equivalent number formats) and compare it with
the dataset's answer. We also sampled 8 answers at temperature 0.7 for pass@8 and
majority voting. Each comparison has a 95% bootstrap interval over the test problems,
and stage comparisons pair the same problems before and after.

The real benchmarks are GSM8K (1,319 test problems), SVAMP (its 300-problem test
split), MATH-500 with up to 1,024 new tokens, and ProofWriter with 350 problems at
each proof depth. On top of those, thirteen generated test sets of 500 problems each
cover the training range, longer problems and unseen templates. An interval on GSM8K
is about 5 points wide, so differences smaller than that need care.

## What We Found

### About 50M Parameters for Two- and Three-Step Problems

We called a size reliable when it reached 90% accuracy. On generated word problems,
the 50M model solved 98% of two-step problems and 92% of three-step problems. The 10M
model came close at 86% and 80%, and the 1M model solved 11% and 3%. Arithmetic
expressions need more capacity as the number of operations grows: two operations
reach 95% at 50M, three reach 95% at 119M, and four reach 97% at 358M (Figure 3).

![Arithmetic accuracy by number of operations](reports/figures/fig2_arithmetic_by_steps.png)

_Figure 3. Arithmetic accuracy by number of operations and model size; training
covered 1 to 4 operations, and 5 to 8 test longer problems_

Real problems are harder than generated ones. The 50M model solves 95% of
two-operation expressions but 27% of GSM8K. And as Figure 1 showed, larger models
also read more tokens, so these thresholds mix model size with data size.

### Pretraining Did Most of the Work

On GSM8K, the pretrained models score from 2.1% at 1M to 47.5% at 1.31B. Fine-tuning
moved that number less than we expected. SFT and RFT did not raise GSM8K at any size,
and GRPO added 4.8 points at 10M and 3.0 points at 119M, with changes inside the
noise at the other sizes. Each doubling of size also buys less: going from 358M to
1.31B, 3.7 times the parameters, adds 4 points (Figure 4).

![Validation loss and GSM8K accuracy by size](reports/figures/fig1_scaling.png)

_Figure 4. Validation loss and GSM8K accuracy against model size; post-training moves
GSM8K by a few points at most_

We think the answer format explains part of this. We converted the open datasets to
our format before pretraining, so the pretrained models already wrote GSM8K answers
in the right shape. The largest model also knows more than its first answer shows: it
gets 46.3% right on its first try and 70.0% when we count any correct answer among
eight samples.

### Fine-Tuning Paid Off Where We Aimed It

After pretraining, our models scored 0.4% to 13% on ProofWriter, below the 34% you
would get by always giving the most common label. Most of their answers never reached
a final label. Our logic data used template English, and ProofWriter's wording was
new to the models. We added 60,000 ProofWriter problems to SFT, each with a proof
built from the dataset's own proof annotations, and every size rose to between 51%
and 64% (Figure 5). The final 119M model wrote this answer to a two-step problem:

```text
Premises: Anne is cold. Bob is nice. Fiona is big. Fiona is round. Harry is big.
Harry is nice. Harry is smart. All smart people are round. If Anne is kind then
Anne is big. All smart, big people are furry. All nice people are kind. Kind,
round people are big. If someone is kind then they are smart.
Question: Bob is smart?
Solution:
Bob is nice, All nice people are kind => Bob is kind
Bob is kind, If someone is kind then they are smart => Bob is smart
#### yes
```

![ProofWriter accuracy before and after the fix](reports/figures/fig3_proofwriter.png)

_Figure 5. ProofWriter accuracy before and after SFT with fixes, and by proof depth
after GRPO_

Deep proofs remain a weak spot. On problems that need five steps, the 119M and 1.31B
models answer "unknown" for 61% and 69% of problems; our training proofs stopped at
three steps. The state-tracking fix had a similar effect on long arithmetic, where
accuracy on 5 to 8 operations rose by 15 points at 10M and 48 points at 1.31B.

### The Reward Helped, by Less Than It First Looked

GRPO trains on the reward alone, so we asked whether ordinary fine-tuning with the
same compute would do as well. We trained a control from the same starting checkpoint
on the same problems, using the datasets' own solutions, for about 20% more GPU time
than GRPO. GRPO beat the control on GSM8K by 11.1 points at 119M and 8.3 points at
358M (Figure 6).

![GRPO against a supervised control](reports/figures/fig5_grpo_vs_supervised.png)

_Figure 6. Greedy accuracy of the starting checkpoint, the supervised control and
GRPO at two sizes, with 95% intervals_

That gap overstates the reward's value. The control made about 21 passes over the
problems, overfit and fell below its own starting point. Our conservative estimate of
what the reward adds is GRPO's gain over its starting point: 3.0 points at 119M,
which is significant, and 0.9 points at 358M, which is within noise. The reward also
has a cost. It checks only the final answer, and accuracy on 5- to 8-operation
arithmetic fell by 5 to 7 points at 10M, 50M and 119M.

### Two Ideas That Did Not Help

We expected logic training to help arithmetic. At 10M and 50M, we pretrained a
variant without the logic data, and GSM8K moved by 0.6 and 1.8 points, inside the
noise. We also tried ordering the generated problems from easy to hard. At 10M this
curriculum lowered GSM8K by 2.1 points and SVAMP by 5.0, and at 50M it matched the
fixed mixture.

### Our Models Against Open Models

Our 119M model scores 38.4% on GSM8K, ahead of SmolLM2-1.7B at 27.1% and Qwen2.5-0.5B
at 34.6%. Qwen2.5-1.5B scores 62.2%, 16 points above our largest model (Figure 7). We
scored all of them with the same exact-match rule, but the comparison still favors us
in one way and them in another: we fine-tuned our models on this answer format while
we prompted the open models with eight worked examples, and they trained on trillions
of tokens against our 0.5B to 12B.

![Comparison with open models](reports/figures/fig8_open_models.png)

_Figure 7. GSM8K, SVAMP and ProofWriter accuracy against total parameters, for our
final models and open models prompted with a few examples_

## What It Cost

Training all six models through the four stages took 19,954 service units on Zaratan,
or 138.6 H100 GPU-hours. Pretraining dominates from 119M up, with 80% of the cost at
1.31B, while fine-tuning costs more than pretraining at 50M and below. The whole
project, with every evaluation, ablation, control and failed run, used about 32,000
service units.

## Limitations

We trained each model once, so differences of a few points between stages could
change with a second run; our intervals cover the noise of the test problems, and the
noise of training stays unmeasured. Larger models read more tokens, so the size
thresholds mix model size with data size. We added the three SFT fixes together and
did not test them one at a time. Larger models wrote several of our open datasets, so
our models learn from that distillation even though no large model runs in our
pipeline.

## Try the Models

The six models are on Hugging Face under [ShigaGo9](https://huggingface.co/ShigaGo9),
each with a model card that describes its architecture and evaluation. They load with
Hugging Face `transformers` (version 5.0 or later) and expect the prompt format from
above:

```python
import transformers

tok = transformers.AutoTokenizer.from_pretrained("ShigaGo9/logi-robin-119M")
model = transformers.AutoModelForCausalLM.from_pretrained("ShigaGo9/logi-robin-119M")
prompt = "Problem: A baker makes 24 muffins and sells 3/4 of them. How many are left?\nSolution:\n"
ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
print(text)                                   # steps, then "#### 6"
print(text.rsplit("####", 1)[-1].strip())    # final answer
```

For logic, use `Premises: <facts and rules>\nQuestion: <statement>?\nSolution:\n`,
and the model answers `#### yes`, `#### no` or `#### unknown`.

The [project
folder](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic)
on GitHub holds everything else: the data generators, the training code for all four
stages, the evaluation results, two notebooks, Docker images for CPU and GPU, a
script that converts the models to GGUF for llama.cpp, and the paper
([`paper/paper.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic/paper/paper.md))
with every number in this post.

## Takeaways

- About 50M parameters solved two- and three-step word problems at 90% accuracy, and
  three-operation arithmetic needed about 120M
- Size and pretraining data set the real-benchmark score; fine-tuning paid off when
  we aimed it at a failure we found by reading wrong answers

To see the threshold yourself, give the 1M model a two-step word problem on your
laptop, then give the same problem to the 50M model and compare the steps they write.

## Acknowledgments

We thank Professor GP Saggese and the MSML610 teaching assistants, Dev and Ameer, for
giving us the chance to work on this project, and for their guidance and feedback
along the way.
We also thank the University of Maryland for access to the Zaratan high-performance
computing cluster, where we trained and evaluated all six models.
