# Learn `trl` in 60 Minutes: Financial News Sentiment with a Verifiable Reward

- **Project type**: tutorial ("Learn X in 60 minutes")
- **Technology**: [`trl`](https://github.com/huggingface/trl) (Transformer
  Reinforcement Learning), Hugging Face's library to post-train language models
- **Project**: MSML610 Fall 2026, `trl` Project 1
  ([description](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/project_descriptions/MSML610/trl_Project_Description.md))
- **Author**: William Peng (@DysDiv)
- **Issue**: [#1185](https://github.com/gpsaggese/gpsaggese.github.io/issues/1185)

## Problem Statement

- Teach a small language model (`Qwen2.5-0.5B-Instruct`) to label financial news
  tweets as `bearish`, `bullish`, or `neutral`:
  1. Supervised fine-tuning (SFT) on 200 labeled tweets, so the model learns the
     answer format
  2. Reinforcement learning with GRPO on 2,000 other tweets, against a
     _verifiable_ reward: +1 for the correct label, a penalty for extra text
- Measure the gain in macro-F1, accuracy, and rate of invalid answers over the
  zero-shot base model and a TF-IDF + logistic regression baseline, on the
  untouched validation file
- Dataset:
  [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
  (`sent_train.csv` for training, `sent_valid.csv` held out)

## Files

| File | Content |
|:--|:--|
| `trl.API.ipynb` / `.py` | The `trl` API: dataset formats, `SFTTrainer`, `RewardTrainer`, `DPOTrainer`, `GRPOTrainer` with a custom reward function, cheat sheet, comparison with `trlx` |
| `trl.example.ipynb` / `.py` | The full project: data, baselines, SFT, GRPO, evaluation, plots, a class-weighted GRPO variant, optional bonus ablations |
| `trl_utils.py` | Data loading and prompts, dataset builders, reward functions, batched generation, metrics, plots |
| `Dockerfile`, `requirements.txt` | Container with the pinned post-training stack (`trl==1.20.0`, `torch==2.15.0`, `transformers==5.27.1`) |
| `gpu_opts.sh` | Adds `--gpus all` and the Hugging Face cache mount to the `docker_*.sh` scripts |
| `docker_*.sh`, `run_jupyter.sh`, `utils.sh`-based scripts | Standard class Docker workflow |
| `blog.trl_in_60_mins.md` | Blog post pointing to this tutorial |
| `outputs/` (not checked in) | Cached answers, metrics, models, and plots produced by the notebooks |

- The `.py` files are the `jupytext` pairs of the notebooks (`py:percent`), so
  the diffs are easy to review

## Setup

### Requirements

- Docker
- An NVIDIA GPU is strongly recommended for `trl.example.ipynb` (tested target:
  16 GB, e.g., RTX 5070 Ti)
  - The pinned `torch` wheel bundles CUDA 13.2: the host needs a recent NVIDIA
    driver (`nvidia-smi` should report `CUDA Version: 13.x`)
  - Linux: install the
    [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  - Windows: Docker Desktop with the WSL2 backend supports `--gpus all` out of
    the box; run the scripts from a WSL2 shell
  - Check: `docker run --rm --gpus all ubuntu nvidia-smi`
- Without a GPU, everything still runs on CPU, but the full GRPO stage is too
  slow: use the smoke test mode below

### Build and Run

```bash
> cd class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1
# Build the image.
> ./docker_build.sh
# Check that the container sees the GPU.
> ./docker_bash.sh
docker> python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Start Jupyter and go to http://localhost:8888.
> ./docker_jupyter.sh
```

- `gpu_opts.sh` adds `--gpus all` when `nvidia-smi` works on the host
  (`USE_GPU=0` forces CPU, `USE_GPU=1` forces the flag), and mounts
  `~/.cache/huggingface` so that the model and the dataset are downloaded once

### Run the Notebooks

1. `trl.API.ipynb`: every trainer runs for 30 steps (about 5 minutes on an RTX
   5070 Ti, most of it loading models)
2. `trl.example.ipynb`: the full experiment (about 10 minutes on an RTX 5070 Ti;
   each 500-step GRPO run takes ~3-4 minutes)
   - The results are cached in `outputs/`: a second run reloads them, which is
     convenient to present the results; set `FORCE_RERUN = True` to retrain
   - Set `RUN_BONUS = True` to also run the bonus ablations

- Environment variables (optional):

| Variable | Default | Meaning |
|:--|:--|:--|
| `TRL_SMOKE` | `0` | `1` runs every stage for a few steps on a subset (CPU check) |
| `TRL_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | base model (Hub id or local path) |
| `TRL_DATA_DIR` | unset | local dir with `sent_train.csv` and `sent_valid.csv`, instead of downloading |
| `TRL_OUTPUT_DIR` | `outputs` | where models, answers, and plots are saved |

- Run a notebook headless, e.g., for the smoke test:

```bash
> TRL_SMOKE=1 jupyter nbconvert --to notebook --execute trl.example.ipynb --output /tmp/smoke.ipynb
```

## Design Decisions

- **Model**: `Qwen2.5-0.5B-Instruct` has a chat template and follows
  instructions, and a full fine-tune (policy, reference model, optimizer state)
  fits in 16 GB with `bf16`, so no LoRA is needed
- **Conversational datasets**: prompts are lists of chat messages, and `trl`
  applies the chat template itself
- **SFT warm start on 200 tweets**: GRPO learns only from groups whose answers
  get different rewards; a base model that rarely answers in the right format
  gives almost no signal, so SFT first teaches the format
- **Reward = correctness + capped format penalty**: the penalty (-0.1 per extra
  word, at most -0.5) can never outweigh a correct label, so the model is not
  pushed to trade correctness for brevity
- **Lenient but strict-enough parser**: "Bullish." and "the tweet is bullish"
  are accepted, an answer with no label or several labels is invalid and counts
  as wrong in every metric
- **KL penalty**: `beta=0.04` is set explicitly, since `trl` 1.20 defaults to
  `beta=0.0` (no KL term and no reference model)
- **Macro-F1** is the main metric because ~65% of the tweets are neutral
- **Fair baseline**: TF-IDF is trained on the same 2,200 tweets as the language
  model, plus a reference run on the full training file
- **Class-weighted reward with `scale_rewards="batch"`**: GRPO's default
  `scale_rewards="group"` divides each prompt's rewards by their std, which
  cancels any weight that is constant for a prompt (such as a class weight), so
  the weighted variant scales the rewards by the std of the whole batch
- **GPU memory between trainers**: `del trainer` does not free the GPU, because a
  `Trainer` holds reference cycles; `trl_utils.free_gpu_memory()` runs the
  garbage collector, otherwise the next trainer offloads layers to the CPU and
  runs ~30x slower

## Version Notes (`trl` 1.20 / `transformers` 5)

- `bf16=True` is the default in every config, which fails without a GPU:
  `trl_utils.precision_kwargs()` sets it from `torch.cuda.is_available()`
- `GRPOConfig.beta` defaults to `0.0`
- `PPOTrainer` is no longer part of `trl`; `GRPOTrainer` and `RLOOTrainer` cover
  online RL
- `warmup_ratio` was removed from `TrainingArguments`: `warmup_steps` accepts a
  float in `[0, 1)` as a ratio
- `GRPOConfig` objects cannot be copied with `dataclasses.replace()` (its
  `__post_init__` fills in derived fields), so the notebook keeps the options in
  a dict

## Results

- Validation file (2,388 tweets), reference run on an RTX 5070 Ti with seed 42:

| Model | Macro-F1 | Accuracy | Macro-recall | Invalid rate |
|:--|--:|--:|--:|--:|
| TF-IDF + logistic regression (2,200 tweets) | 0.655 | 0.754 | | 0 |
| TF-IDF + logistic regression (all 9,543 tweets) | 0.737 | 0.799 | | 0 |
| Base Qwen2.5-0.5B-Instruct (zero-shot) | 0.384 | 0.658 | 0.406 | 0.0004 |
| SFT (200 tweets) | **0.791** | **0.836** | 0.786 | 0 |
| SFT + GRPO (correctness + format reward) | 0.773 | 0.831 | 0.748 | 0 |
| SFT + GRPO (class-weighted reward) | 0.743 | 0.779 | **0.798** | 0 |

- SFT on only 200 tweets lifts macro-F1 from 0.384 to 0.791, above TF-IDF even
  when TF-IDF sees all 9,543 training tweets
- GRPO with the plain correctness reward lowers macro-F1 to 0.773: the reward
  pays the same for every correct answer, so it optimizes accuracy, and with
  ~65% neutral tweets the model answers `neutral` more often (bullish recall
  0.82 -> 0.60)
- GRPO with a class-weighted reward gets the best macro-recall (bearish recall
  0.66 -> 0.87), but labels 290 neutral tweets as bearish, so its macro-F1 is
  the lowest of the three
- Each reward optimizes its own metric (accuracy, macro-recall), and macro-F1,
  which depends on precision over all predictions, cannot be written as a
  reward on one answer at a time; RL with a verifiable reward is the tool to
  choose _which_ errors to trade off
- In the 30-step GRPO demo of `trl.API.ipynb`, the policy collapsed to always
  answering `neutral` (`frac_reward_zero_std` = 1): the same majority-class pull,
  visible in a few steps
- Limitations: one seed, one small model, and tweets only

## Use of the Class Skills

- The class `.claude/skills` (`notebook.*`, `tutorial_in_60_mins.*`, `blog.*`)
  were not run on this project because of time; the notebooks follow the
  structure of the class tutorials (e.g., `msml610/tutorials/L03_knowledge_representation`)

## References

- `trl` documentation: <https://huggingface.co/docs/trl>
- GRPO: Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning
  in Open Language Models", 2024
- DPO: Rafailov et al., "Direct Preference Optimization: Your Language Model is
  Secretly a Reward Model", 2023
- Dataset: <https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment>
