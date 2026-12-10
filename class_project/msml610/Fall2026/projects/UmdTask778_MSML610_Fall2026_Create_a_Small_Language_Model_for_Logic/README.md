# Small Language Models for Math and Logic

MSML610 Advanced Machine Learning, Fall 2026: small research project
(`UmdTask778`). Team: Gokulakannan Sakthivel, Basil Varghese.

We train decoder-only language models **from scratch** at six sizes, from
~1M to ~1.31B non-embedding parameters, to solve grade-school math and
multi-step logic. The training data is real open math data plus our own
program-generated problems whose every step can be checked. We measure how
ability depends on model size and on each training stage: pretraining,
supervised fine-tuning (SFT), rejection-sampling fine-tuning (RFT) and
reinforcement learning with a correctness reward (GRPO).

**Main results** (GRPO models, greedy accuracy; details in
`reports/final_report.md`):

| Size | 1M | 10M | 50M | 119M | 358M | 1.31B |
|---|---|---|---|---|---|---|
| GSM8K (%) | 2.9 | 17.3 | 27.4 | 38.4 | 42.3 | 46.3 |
| ProofWriter depth-5 (%) | 57.5 | 58.0 | 62.0 | 68.3 | 67.5 | 66.0 |
| Synthetic arithmetic, 3 steps (%) | 14.3 | 65.5 | 83.2 | 87.4 | 91.6 | 93.3 |
| Training compute (SU) | 324 | 458 | 874 | 1,669 | 3,870 | 12,759 |

- **~50M parameters is the smallest size with reliable multi-step
  reasoning.** *Reliable* means at least 80% accuracy at every length from 2
  to 4 steps, on both synthetic arithmetic and word problems (GRPO models):
  50M scores 80-93% and 88-96%, exactly at the line at 4 arithmetic steps
  (80.0%); 10M falls to 49% at 4 arithmetic steps.
- Pretraining provides almost all of the GSM8K ability: SFT and RFT move it by
  less than 2.5 points, and GRPO adds a significant 3-5 points only at 10M and
  119M. Post-training is what teaches the logic task (ProofWriter 0.4-13% after
  pretraining, 57-68% after GRPO).
- At matched compute GRPO beats supervised fine-tuning on the same problems
  by 8-11 GSM8K points (119M and 358M). That control overfit, so the
  conservative estimate of GRPO's own gain is its gain over RFT: +3.0 points
  at 119M (significant), +0.9 at 358M (within noise).
- Our 119M model beats every open model up to 1.7B on GSM8K except
  Qwen2.5-1.5B (SmolLM2-1.7B: 27.1%, Qwen2.5-0.5B: 34.6%).

## Contents

- [Repository Layout](#repository-layout)
- [Setup](#setup)
- [Quick Start (Laptop, No GPU)](#quick-start-laptop-no-gpu)
- [Full Pipeline (GPU Cluster)](#full-pipeline-gpu-cluster)
- [Design Decisions](#design-decisions)
- [Tests](#tests)
- [Deliverables](#deliverables)

## Repository Layout

All paths are relative to this directory.

| Path | What it is |
|---|---|
| `UmdTask778_..._Logic.API.ipynb` | The building blocks on tiny examples: generators, format, step checking, tokenizer, model sizes, pass@k, a tiny CPU training run |
| `UmdTask778_..._Logic.example.ipynb` | The results: accuracy by size, stage and number of steps, ablations, open-model comparison, cost |
| `UmdTask778_..._Logic_utils.py` | All notebook logic (unit tested in `test/test_notebook_utils.py`) |
| `logic_slm_format.py` | The solution format (`Problem: ... Solution: <steps> #### <answer>`), parsing, answer normalization |
| `logic_slm_math_m1.py`, `_m2.py`, `_m3.py` | Synthetic math generators: arithmetic, symbolic math, word problems |
| `logic_slm_logic.py` | Synthetic logic generators L1-L3 (propositional, first-order, English), z3-checked |
| `logic_slm_proofwriter.py` | ProofWriter problems with worked proofs (fix B) |
| `logic_slm_realdata.py`, `logic_slm_tinygsm.py` | Converters of the open datasets to our format |
| `logic_slm_decontam.py` | 13-gram decontamination against every eval set |
| `logic_slm_tokenizer.py` | Byte-level BPE, one token per digit, reserved logic symbols |
| `logic_slm_model.py` | Model configurations (Qwen2.5-style; v1 Llama-style baselines) |
| `logic_slm_mixture.py` | Streamed, deterministic pretraining mixture |
| `logic_slm_train.py`, `logic_slm_sft.py`, `logic_slm_posttrain.py` | Training utilities (DDP, checkpoints, SFT data, post-training pools) |
| `logic_slm_scorers.py`, `logic_slm_eval.py`, `logic_slm_metrics.py` | Exact match, pass@k, step checking, run ledger and cost |
| `build_corpus.py`, `build_corpus_v2.py` | Build the corpora (eval sets, tokenizer, tokenized real sources) |
| `pretrain.py`, `sft.py`, `posttrain_sample.py`, `grpo.py` | The training stages |
| `evaluate.py`, `baseline_eval.py`, `seed_eval.py` | Evaluation of our models and of open models |
| `confidence_intervals.py`, `analyze_eval.py`, `e11_pairs.py` | Analysis and the matched-compute control |
| `smoke_cpu.py`, `configs/smoke_cpu.json` | Every stage end to end on CPU (seconds on a laptop) |
| `try_models.py` | Try trained models on your own problems |
| `deploy/` | Hugging Face release (model cards, upload, demo Space) and the phone demo (`deploy/gguf_export.py`, `deploy/phone/`) |
| `results/` | Committed evaluation summaries, post-training statistics, confidence intervals, cost |
| `reports/` | The paper (`reports/paper/`), the full project report and figures |
| `references/` | Format specifications |
| `data/`, `models/` | Downloads, corpora and checkpoints (gitignored) |
| `Dockerfile`, `Dockerfile.gpu`, `docker_*.sh`, `docker_images.md` | CPU class image and GPU training image |

## Setup

### Docker (Recommended for the Notebooks)

The class image is CPU-only (PyTorch CPU build, all other packages at the
versions pinned in `requirements.txt`):

```bash
> ./docker_build.sh        # build the image (~0.8 GB compressed)
> ./docker_jupyter.sh      # Jupyter Lab on http://localhost:8888
```

Open the two notebooks and run all cells. Both run in under a minute on a
laptop: the example notebook reads the committed results in `results/`, so no
GPU, dataset or checkpoint is needed.

GPU training uses `Dockerfile.gpu` (`./docker_build_gpu.sh`,
`./docker_cmd_gpu.sh`); see `docker_images.md`, which also explains running
the image on a cluster with Apptainer.

### Local Python Environment

Python 3.12:

```bash
> python -m venv .venv && source .venv/bin/activate
> pip install -r requirements.txt     # pinned; CUDA 13 build of torch on Linux
> pytest                              # the project tests (pytest.ini sets the paths)
```

`requirements.txt` is generated from `requirements.in` with `pip-compile`; edit
`requirements.in` and regenerate, never edit the pinned file by hand.

## Quick Start (Laptop, No GPU)

```bash
# Every stage end to end on a 2-layer model: seconds on a laptop,
# a few minutes on a slow CPU node.
> python smoke_cpu.py --out models/smoke_cpu

# Generate and look at synthetic problems.
> python -c "import logic_slm_math_m3 as m3, logic_slm_format as f; \
    print(f.render_example(next(m3.generate_dataset(1, 0))))"

# Try a trained model on your own problems (needs a checkpoint in models/).
> python try_models.py --prompts my_prompts.txt --models models/grpo2_q125m/final --out answers.md
```

The trained checkpoints are not in git (they are large). The six final (GRPO)
models are public on Hugging Face, under
[huggingface.co/ShigaGo9](https://huggingface.co/ShigaGo9):

| Size | Repository |
|---|---|
| 1M | `ShigaGo9/logi-chopper-1M` |
| 10M | `ShigaGo9/logi-nami-10M` |
| 50M | `ShigaGo9/logi-sanji-50M` |
| 119M | `ShigaGo9/logi-robin-119M` |
| 358M | `ShigaGo9/logi-zoro-358M` |
| 1.31B | `ShigaGo9/logi-luffy-1.3B` |

`try_models.py` takes a local folder, so download a model first:

```bash
> hf download ShigaGo9/logi-robin-119M --local-dir models/grpo2_q125m/final
```

## Full Pipeline (GPU Cluster)

The runs were done on UMD's Zaratan cluster (NVIDIA H100, 144 SU per
GPU-hour). Every script takes `--help`; the docstrings have examples. Slurm job
scripts are kept outside git (cluster-specific); below are the commands they
run.

**1. Data** (login node: compute nodes cannot reach Hugging Face):

```bash
> python logic_slm_realdata.py build-eval --out data/processed/real/eval
> python logic_slm_realdata.py build-train --source metamathqa --out data/processed/real/metamathqa
#   ... same for openmathinstruct2, orcamath, gsm8k-train; TinyGSM:
> python -I logic_slm_tinygsm.py --out_dir data/processed/real/tinygsm
> python logic_slm_decontam.py --in-dir data/processed/real/gsm8k-train \
    --out-dir data/processed/real/gsm8k-train.decontam --eval-dir data/processed/real/eval
> python build_corpus_v2.py --out data/processed/corpus_v2 --workers 32
```

TinyGSM's solutions are Python programs; `logic_slm_tinygsm.py` parses them
with a whitelist interpreter and **never executes them**.

**2. Pretraining** (sizes `q1m q10m q50m q125m q0.5b q1.5b`; tokens 0.5B / 1B
/ 2B / 5B / 8B / 12B):

```bash
> torchrun --nproc_per_node 4 pretrain.py --size q0.5b --corpus data/processed/corpus_v2 \
    --out models/pt2_q0.5b --tokens 8e9 --seq-len 2048 --wandb-project logic-slm
```

Training blocks are deterministic in (seed, block index), so every size reads
the same data in the same order, and a stopped job resumes exactly where it
stopped.

**3. SFT + fixes** (loss on solution tokens only; checkpoint chosen by
validation pass@8):

```bash
> torchrun --nproc_per_node 2 sft.py --init models/pt2_q0.5b/final \
    --corpus data/processed/corpus_v2 --out models/sftfix_q0.5b --epochs 3 \
    --proofwriter-n 60000 --synth-override '{"m1": {"state_steps": true}}'
```

**4. Post-training** (problems SFT did not train on; rewards from the datasets'
answers only, no model judges):

```bash
# RFT: sample 8 answers per problem, keep up to 4 correct ones, fine-tune on them.
> python posttrain_sample.py --model models/sftfix_q0.5b/best --out results/posttrain/rft_q0.5b \
    --n-samples 8 --per-real 3000 --proofwriter 3000 --synth-unit 30000
> python sft.py --init models/sftfix_q0.5b/best --corpus data/processed/corpus_v2 \
    --out models/rft_q0.5b --extra-pairs results/posttrain/rft_q0.5b/rft_pairs.jsonl
# GRPO: 1,000 steps, 32 problems x 8 answers per step, reward = exact match (+0.1 format).
> python grpo.py --init models/rft_q0.5b/best --out models/grpo2_q0.5b --steps 1000 --lr 1e-5 --use-vllm
```

The learning rates and step counts of each size are recorded in
`results/posttrain/*/summary.json`.

**5. Evaluation** (after every stage, identical settings):

```bash
> python evaluate.py --model models/grpo2_q0.5b/final --name grpo2_q0.5b --stage grpo \
    --eval-dir data/processed/corpus_v2/eval --out results/eval/grpo2_q0.5b/real --sets 'real_*'
> python baseline_eval.py --model models/baselines/SmolLM2-360M --name base_smollm2-360m \
    --out results/eval/base_smollm2-360m
> python confidence_intervals.py --out results/analysis/confidence.json \
    --markdown results/analysis/confidence.md
```

**6. Release and phone demo**: `deploy/prepare_release.py` and
`deploy/upload_hf.py` (Hugging Face), `deploy/phone/README.md` (GGUF files for
llama.cpp phone apps; checked on a laptop, the on-phone airplane-mode test is
not done yet).

## Design Decisions

| Decision | Why | Alternative considered |
|---|---|---|
| Train from scratch, six sizes, one recipe | Isolates size: the assigned question is the minimum size for multi-step reasoning | Fine-tuning existing models (their pretraining would confound the size curve) |
| Qwen2.5 layer shapes at 358M and 1.31B | Directly comparable with Qwen2.5-0.5B / 1.5B; grouped-query attention is cheaper at inference | Llama-style (kept for the v1 baselines) |
| One token per digit | Numbers become positional digit sequences, which small models learn to add and multiply column by column | Standard BPE merges digits unpredictably (`1234` -> `12`, `34`) |
| 90% real + 10% synthetic pretraining data | Synthetic-only v1 models scored 0.6% on GSM8K; real data is needed for real problems, synthetic data adds checkable multi-step structure | Synthetic-only data (our v1 models) |
| Program-generated problems with checkable steps | Unlimited, correct-by-construction data; step validity can be measured, not only final answers | Only final-answer metrics |
| Rewards from the datasets' answers only | No model-judge bias; the signal is exactly the evaluation metric | A trained verifier model (dropped 2026-11-23) |
| SFT checkpoint chosen by pass@8, not accuracy | pass@k measures the diversity that RFT and GRPO need (Cobbe et al. 2021) | Validation loss or greedy accuracy |
| Matched-compute control for GRPO (E11) | Separates the effect of the reward from the effect of more training (the control overfit, so the report also gives the conservative GRPO − RFT gain) | Comparing GRPO with its starting point only |
| 13-gram decontamination + exact-prompt exclusion | Benchmarks must be unseen; GSM8K-style data is widely copied | Exact-match removal only |
| Bootstrap confidence intervals, paired across stages | Many stage differences are 1-2 points; intervals tell them from noise | Point estimates only |

The full story of the project, including what failed and how it was fixed, is
in `reports/final_report.md`.

## Tests

```bash
> pytest                                   # all project tests (~2.5 min on a laptop CPU)
> pytest test/test_smoke_cpu.py            # the whole pipeline on a tiny model
> LLAMA_CPP_DIR=~/llama.cpp pytest test/test_gguf_export.py   # GGUF conversion checks
```

The class Docker tests (image build, both notebooks, smoke run inside the
container) are in `test/test_docker_template.py`; `docker_images.md` explains
how to run them.

## Deliverables

| Deliverable | Where |
|---|---|
| Code, notebooks, utils | this directory |
| Docker (CPU class image, GPU image) | `Dockerfile`, `Dockerfile.gpu`, `docker_images.md` |
| Final report (paper) | `reports/paper/paper.md`; build the PDF with `make` in `reports/paper/` |
| Video (10-20 min) | recording uploaded to the class Drive folder |
| Model cards and checkpoints | `deploy/model_card.py`; [huggingface.co/ShigaGo9](https://huggingface.co/ShigaGo9) (public) |
| Phone demo | `deploy/phone/README.md` |
