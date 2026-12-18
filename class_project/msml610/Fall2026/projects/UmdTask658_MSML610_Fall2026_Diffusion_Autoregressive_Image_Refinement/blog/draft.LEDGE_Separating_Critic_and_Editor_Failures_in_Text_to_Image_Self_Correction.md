---
title:
    "LEDGE: Separating Critic and Editor Failures in Text-to-Image Self-Correction"
draft: true
authors:
    - mokshdagangrade
    - vyomwal5
date: 2026-12-17
description: >-
    LEDGE separates critic and editor failures in text-to-image self-correction
    and improves diagnosis through oracle supervision.
categories:
    - AI Research
    - Deep Learning
    - Machine Learning
---

TL;DR: _When image self-correction fails, did the critic misdiagnose the problem,
or could the editor not execute the fix?_ LEDGE compares critic and oracle
instructions with images and editor fixed. Oracle-supervised training raises
exact diagnosis from 33.3% to 70.8%, but editing remains a bottleneck.

<!-- more -->

# LEDGE: Separating Critic and Editor Failures

## Why Self-Correction Fails

Convincing images can contain missing objects, wrong colors, or spatial errors. On GenEval, Stable Diffusion 1.5 scores only 4.5% on position
and 7.8% on color attribution.

A vision-language model (VLM) critic diagnoses errors for an image editor.
**Critic misdiagnosis** or **editor execution failure** can derail correction.
End-to-end scores obscure this distinction.

## The LEDGE Framework

LEDGE (Learning Error Diagnosis in Generation and Editing) holds generated images
and the editor fixed while comparing Qwen3-VL-8B critic instructions with oracle
instructions compiled from GenEval requirements and detector failure reasons.

```mermaid
%%{init: {'theme': 'neutral', 'flowchart': {'curve': 'linear', 'nodeSpacing': 35, 'rankSpacing': 45}}}%%
flowchart TB
    P["Text prompt"] --> G["Generate image<br/>Stable Diffusion"]
    G --> X["Fixed input for both branches<br/>Original image + text prompt"]

    X --> C["CRITIC BRANCH<br/>Qwen3-VL-8B diagnoses errors"]
    X --> V["ORACLE BRANCH · analysis only<br/>GenEval checks prompt requirements"]
    V --> O["Oracle compiler<br/>Turns failure reasons into edits"]

    C -->|"Critic edit list"| R["Same instruction renderer<br/>Run separately for each branch"]
    O -->|"Oracle edit list"| R
    R --> E["Same editor · VAREdit-8B<br/>Applies instructions to the original image"]
    E --> S["Same evaluation · GenEval<br/>Compare critic-guided and oracle-guided results"]
```

_Figure 1 (fig:ledge-architecture): Critic and oracle edit lists run separately
through identical templates and the fixed editor; they are not combined._

- **Instruction gap**: GenEval score difference between oracle and critic instructions.
- **Editor gap**: Failures unrepaired even with oracle instructions.

The oracle reads evaluator verdicts, so it is an analytical reference, not a
test-time method. Its labels train the critic on disjoint prompts.

## Training an Oracle-Supervised Critic

The critic outputs add, remove, recolor, or move edits, rendered through fixed
templates shared with the oracle. Training uses 765 prompts and development uses
188, with two SD1.5 images per prompt: 1,339 failed training images receive edits
and 191 correct images receive KEEP labels.

LoRA adapts Qwen3-VL-8B's language model while freezing its vision encoder. Official
test prompts, images, and verdicts are excluded from training and checkpoint selection.

## Experimental Setup

- **Generators**: SD1.5 and SD3.5-Large; the latter's images are downscaled to 512 pixels.
- **Editors**: VAREdit-8B, with FLUX.1 Kontext testing transfer.
- **Benchmark**: GenEval's 553 prompts × four samples: 2,212 images per generator.
- **Metrics**: Macro accuracy averages six tasks; micro accuracy counts passing images.
  Repairs are failures converted to passes; regressions are the reverse.
- **Statistics**: Exact McNemar tests for paired comparisons.

## Measuring the Two Bottlenecks

- On SD1.5, oracle instructions raise GenEval macro accuracy from 42.2% to 64.3%,
  compared with 50.9% for the baseline critic
    - The instruction gap is 13.4 percentage points
    - The oracle repairs 512 failures compared with 226 for the baseline critic

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#EEEDFE', 'primaryBorderColor': '#7F77DD', 'primaryTextColor': '#26215C', 'lineColor': '#888888', 'fontFamily': 'Helvetica'}}}%%
xychart-beta
    title "GenEval macro accuracy on SD1.5"
    x-axis ["Original", "Baseline", "Trained", "Oracle"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [42.2, 50.9, 59.4, 64.3]
```

_Figure 2 (fig:geneval-comparison): GenEval macro accuracy improves as instruction
quality improves with VAREdit held fixed._

- Even with oracle instructions, many failures remain unrepaired:
    - SD1.5: 812 of 1,324 failures (61.3%)
    - SD3.5-Large: 435 of 644 failures (67.5%)
- Counting is especially challenging on SD1.5, where only 19% of failures are
  repaired; spatial position is particularly difficult on SD3.5-Large

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#EEEDFE', 'primaryBorderColor': '#7F77DD', 'primaryTextColor': '#26215C', 'lineColor': '#888888', 'fontFamily': 'Helvetica'}}}%%
xychart-beta
    title "Oracle repair rates by task"
    x-axis ["Single", "Two objects", "Counting", "Colors", "Position", "Color attr."]
    y-axis "Failures repaired (%)" 0 --> 100
    bar [84.6, 64.2, 18.9, 67.7, 29.3, 31.7]
    bar [100, 55, 32.2, 60, 16.2, 45]
```

_Figure 3 (fig:editor-gap): Oracle repair rates by task for SD1.5 (first bar) and
SD3.5-Large (second bar) show substantial remaining editor failures._

## Improving the Critic

- The baseline critic correctly identifies the error type and object in only 39.4% of
  SD1.5 failures
    - Sends 34.9% of failures for review
    - Misses 12.4% of failures
    - Sometimes requests removals when objects are actually missing
- Oracle-supervised training improves exact diagnosis and reduces unnecessary edits
  on correct images

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#EEEDFE', 'primaryBorderColor': '#7F77DD', 'primaryTextColor': '#26215C', 'lineColor': '#888888', 'fontFamily': 'Helvetica'}}}%%
xychart-beta
    title "Critic diagnosis before and after training"
    x-axis ["Exact diagnosis", "Edits on correct images"]
    y-axis "Rate (%)" 0 --> 100
    bar [33.3, 22.0]
    bar [70.8, 6.5]
```

_Figure 4 (fig:critic-diagnosis): The structured zero-shot critic (first bar) and
oracle-supervised critic (second bar) differ in diagnosis accuracy and unnecessary
editing._

- With VAREdit unchanged, our trained critic achieves:
    - 59.4% GenEval macro accuracy, compared with 50.9% for the baseline
    - 420 repairs and 18 regressions
    - 63% of the instruction gap closed

## Qualitative Examples

Our critic requests recoloring a red vase rather than adding one, identifies a
missing pink donut beside an orange motorcycle, and corrects a plant's color.

![Original, baseline and LEDGE corrections](./draft.LEDGE_Separating_Critic_and_Editor_Failures_in_Text_to_Image_Self_Correction.figs/fig5.qualitative_examples.png)

_Figure 5 (fig:qualitative-examples): Original, baseline, and LEDGE outputs. Green
frames indicate GenEval passes; red indicates failures._

## Generalization and Independent Evaluation

- **Cross-generator transfer**: Although trained only on SD1.5, our critic improves
  SD3.5-Large from 72.0% to 76.0%, compared with 74.1% for the baseline
- **Unseen objects**: Our critic closes 63% of the instruction gap on images
  containing object classes absent from training
- **Second editor**: With FLUX.1 Kontext, our critic reaches 61.5%, compared with
  51.6% for the baseline and 64.9% for the oracle
- **Independent judges**: T2I-CompBench scores rise from 47.45 for original images to
  53.89 for baseline corrections and 61.17 for our corrections, recovering 97% of the
  oracle's gain

## Limitations and Future Directions

Oracle labels, checkpoint selection, and main evaluation share GenEval's detector.
Small-scale human evaluation supports the ranking but finds a smaller gain:
3.4 versus 9.0 micro points. Training uses one seed, without a matched-compute
comparison against larger generators.

Next steps include editors better at counting and spatial relations, and distilling
verified corrections into generators.

## Conclusion

- LEDGE separates knowing what to fix from being able to fix it
- Oracle supervision narrows the instruction gap, but the editor gap requires better
  editing models
- Read the [full LEDGE research paper](https://arxiv.org/pdf/2611.20446)
