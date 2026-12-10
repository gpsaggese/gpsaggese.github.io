# Video Script: Small Language Models for Math and Logic

Script for the final-project video (class requirement: 10-20 minutes, Steps
1-7 of the class `README.md`, "Video Recording Guidelines"). Target length:
about 16 minutes. Two presenters: Gokulakannan (G) and Basil (B). Each block
lists what to show on screen and what to say; the spoken text is a guide, not
something to read word for word.

Upload the recording to the class Google Drive folder linked in the class
`README.md`.

## Before Recording

- [ ] All four PRs merged into the team branch; `git pull` in the repo.
- [ ] Docker image built once already (`./docker_build.sh`), so the recording
      does not wait for the download.
- [ ] Optional: a phone with the 119M GGUF model loaded in PocketPal AI, in
      airplane mode, for the 1-minute demo in Step 6.
- [ ] Screen resolution so code is readable (editor font ≥ 14 pt); close
      notifications.

## Timing Overview

| Step | Content | Presenter | Time |
|---|---|---|---|
| 1 | Introduction | G, B | 0:45 |
| 2 | Files in the PR, naming conventions | B | 0:45 |
| 3 | Docker build and run, successful execution | B | 0:45 |
| 4 | Open Jupyter | B | 0:15 |
| 5a | API notebook walkthrough | B | 4:30 |
| 5b | Example notebook walkthrough | G | 4:30 |
| 6 | Discussion of results (+ phone demo) | G, B | 3:00 |
| 7 | Documentation review | B | 1:30 |
| | **Total** | | **≈16:00** |

## Step 1: Introduction (0:45)

**Show:** the project `README.md` title and results table.

**G:** "Hi, I'm Gokulakannan Sakthivel, UID `<UID>`." **B:** "And I'm Basil
Varghese, UID `<UID>`." **G:** "Our MSML610 project is UmdTask778, *Create a
Small Language Model for Logic*. The tool is PyTorch with Hugging Face
Transformers and TRL, and the difficulty is `<difficulty from the project
assignment>`. The question we answer: how small can a language model be and
still do multi-step math and logic reasoning? We trained six models from
scratch, from 1 million to 1.3 billion parameters, with the same data and
recipe, and measured each training stage."

## Step 2: Files in the PR (0:45)

**Show:** the project directory in the editor or on GitHub.

**B:** "All files follow the class naming convention: the two notebooks
`UmdTask778_..._Logic.API.ipynb` and `.example.ipynb`, their Jupytext `.py`
pairs, and the shared `UmdTask778_..._Logic_utils.py` that holds all notebook
logic. The library modules start with `logic_slm_`; the pipeline scripts are
`pretrain.py`, `sft.py`, `posttrain_sample.py`, `grpo.py` and `evaluate.py`.
Results are in `results/`, the report in `reports/`, tests in `test/`, and the
Docker files are the class template plus a GPU image for training."

## Step 3: Docker (0:45)

**Show:** a terminal in the project directory.

```bash
> ./docker_build.sh
> ./docker_cmd.sh 'cd /git_root/class_project/msml610/Fall2026/projects/UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic && python smoke_cpu.py --out /tmp/smoke'
```

**B:** "The class image is CPU-only: we install the CPU build of PyTorch, so
the image is about 0.8 GB compressed instead of several GB of CUDA libraries.
Inside it, `smoke_cpu.py` runs every stage of our pipeline end to end on a
tiny model: corpus, pretraining, SFT, sampling, RFT, GRPO and evaluation, in
about 20 seconds here; on a slow CPU node it takes a few minutes." *(Point at
the final `SMOKE OK: 7 stages in ... s` line.)* "The real training ran on the
Zaratan cluster in a Python environment with the same libraries;
`Dockerfile.gpu` is a GPU image for reproducing it elsewhere, and
`docker_images.md` explains both."

If something fails on recording day, say what failed and show the workaround
(for example, the local venv: `python smoke_cpu.py`).

## Step 4: Open Jupyter (0:15)

```bash
> ./docker_jupyter.sh
```

**B:** "This starts Jupyter Lab in the container on port 8888." *(Open the
URL, open the API notebook.)*

## Step 5a: API Notebook (4:30, Basil)

Run every cell in order; say what each cell does before running it.

| Section | Say |
|---|---|
| Generators | "Six program generators: M1 arithmetic, M2 symbolic math, M3 word problems, L1-L3 logic. Every problem is correct by construction and has a known number of steps." Point at the step lines and the `####` answer line. |
| Format | "One step per line and one final answer line. That makes answers easy to score and steps checkable." |
| Step checking | "The second solution reaches the right answer, 51, through a wrong step: 17 + 4 = 22. Exact match would count it as correct; the step checker recomputes every `a op b = c` with exact fractions and flags it. For logic, z3 proves each step. The scorer reports these as `correct_invalid_steps`." |
| Tokenizer | "One token per digit. A standard tokenizer splits 1234 unpredictably; with digits the model can learn column-by-column arithmetic." |
| Model sizes | "The six sizes, built on PyTorch's meta device so even the 1.3B model is counted instantly. The two largest copy the Qwen2.5-0.5B and 1.5B layer stacks." |
| pass@k | "pass@k is the chance that at least one of k samples is right. We pick SFT checkpoints by pass@8, because RFT and GRPO need diverse correct samples." |
| Tiny training | "A 2-layer model trained for a few seconds on CPU, through the same code as the real runs. Its answers are meaningless; the point is that the full pipeline runs anywhere." |

## Step 5b: Example Notebook (4:30, Gokulakannan)

Run every cell in order. The notebook reads the committed result files, so it
runs in under a minute without a GPU.

| Section | Say |
|---|---|
| Accuracy by size and stage | "GSM8K goes from 3% at 1M to 46% at 1.3B. ProofWriter jumps from almost zero after pretraining to 57-68% after post-training." |
| Stages, with confidence intervals | "SFT and RFT do not move GSM8K significantly. GRPO adds a significant 4.8 points at 10M and 3 points at 119M." |
| Accuracy by number of steps | "This is the answer to our question. We call a size reliable when it gets at least 80% at every length from 2 to 4 steps, on arithmetic and on word problems. 50M is the smallest: 80-93% on arithmetic, 88-96% on word problems. 10M drops to 49% at four steps; 1M fails after two. Grey area: lengths never seen in training; larger models extrapolate further." |
| Word problems by steps | "Word problems hit a wall at six steps for every size: length generalization is the open problem." |
| Held-out templates | "On unseen wording, word problems reach about 50%, English logic stays at 43-48% at every size." |
| Ablations | "Synthetic-only pretraining: 0.6% on GSM8K. Real data: 36.5%. A curriculum did not help; without logic data, logic disappears completely." |
| E11 | "Is GRPO better only because it trains longer? We fine-tuned with supervised learning on the same problems for the same GPU time: GRPO wins by 11 and 8 points. But that control overfit, so the honest estimate of the reward's own effect is GRPO over RFT: +3 points at 119M, +1 at 358M, which is within noise." |
| Open models | "Our 119M model beats SmolLM2-1.7B and Qwen2.5-0.5B on GSM8K; Qwen2.5-1.5B is still far ahead." |
| Cost | "The whole size sweep cost about 139 GPU-hours. The 1.3B model costs 3.3 times the 358M model for 4 more GSM8K points." |

## Step 6: Discussion of Results (3:00)

**Show:** `reports/final_report.md`, Summary and section 8.

**G:** "So, the answer: about 50 million parameters is the minimum for
reliable multi-step reasoning with our recipe: at least 80% at 2 to 4 steps.
Below that, models
handle one or two steps. Above it, gains are small within the training range,
but larger models extrapolate further."

**B:** "Three lessons. First, data matters more than post-training for real
benchmarks: synthetic data alone did not transfer. Second, reinforcement
learning with a plain correctness reward is the only post-training stage that
raised GSM8K, by about 3 points where it was significant; our supervised
comparison overfit, so we report that conservative number. Third, a lot of
the work was debugging: the report lists what went wrong, for example GRPO
runs that learned nothing because dropout was on in the trainer and off in
the sampler. We found it
through the importance-sampling ratio, and the code now stops itself if it
happens again."

**B (optional phone demo, 1 minute; only if the airplane-mode test in
`deploy/phone/README.md`, Step 5, passed):** "Small also means it runs on a phone.
This is the 119M model converted to GGUF, running in PocketPal AI in airplane
mode." *(Ask one problem from `deploy/phone/demo_problems.md`, show the steps
and the answer.)* "The conversion script checks that the phone model gives the
same tokens and the same answers as the original."

## Step 7: Documentation (1:30, Basil)

**Show,** in order:

1. `README.md`: "A reader starts here: what the project is, the results
   table, setup with Docker, a quick start that needs no GPU, the full
   pipeline commands, and the design decisions with the alternatives we
   rejected."
2. `reports/final_report.md`: "The full story for a non-technical reader:
   question, data, models, results with plain-language takeaways, what went
   wrong, limitations."
3. Docstrings in one script (for example `grpo.py`): "Every script starts with
   what it does and an example command; `--help` lists all options."
4. `docker_images.md` and `deploy/phone/README.md`: "How to run the images and
   the phone demo step by step."
5. `test/`: "The tests run in the class Docker image, including the full
   pipeline smoke run."

**G (close):** "Thank you for watching."
