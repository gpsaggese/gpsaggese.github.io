# trl Project: Details

This file has the material behind the short [`README.md`](README.md): how to
run, the cluster pipeline, data and model licenses, deviations, related work
and notes on the course format. The results and their discussion are in
`trl.example.ipynb`.

## Running Notes

- On a Mac with Colima, start the Docker engine first (8 GB is enough):

  ```bash
  > colima start --memory 8
  ```

- The Docker scripts source shared helpers from
  `class_project/project_template/utils.sh`, so run them inside a clone of the
  repo
- The repo is mounted at `/git_root` in the container, and Jupyter opens in
  this folder
- `trl.example.ipynb` only reads `results/` and needs no network or GPU
- `trl.API.ipynb` downloads `HuggingFaceTB/SmolLM2-135M-Instruct` and trains
  four tiny demos on CPU; its checkpoints go to `outputs/`, which git ignores
- Tests (they download tiny test models from Hugging Face):

  ```bash
  > P=/git_root/class_project/msml610/Fall2026/projects
  > P=$P/UmdTask757_MSML610_Fall2026_trl_Project2
  > ./docker_cmd.sh "cd $P && pytest"
  > ./docker_cmd.sh "cd $P && pytest -m \"not slow\""
  ```

  - The second command skips the `trl.API` run
  - `pytest.ini` in this folder makes it the pytest root, so the repo level
    `conftest.py` is not loaded

## How the Experiments Were Run on the Cluster

The heavy work ran on the UMIACS Nexus cluster with Slurm. Each `.sbatch` file
activates a virtual environment, sets `HF_HOME` to a scratch cache, and runs
one Python script from `cluster/`. Outputs go to `TRL_OUT`, which defaults to
`/fs/nexus-scratch/kakhil/trl_outputs`. Paths in the `.sbatch` files are
specific to our scratch space and need editing for another user.

The cluster virtual environment uses both requirements files: the project
`requirements.txt` (the same pins as the Docker image) and
`cluster/requirements.txt` (the crawler packages, used only by
`cluster/build_corpus.py`):

```bash
pip install -r requirements.txt -r cluster/requirements.txt
```

### Order of jobs

- **v1** (keyword reward):
  1. `generate_pairs.sbatch`: picks the questions, saves the train and test
     split, samples two answers per question, builds keyword pairs
  2. `train_models.sbatch`: reward model, then DPO
  3. `evaluate.sbatch`: base vs DPO on the test questions
- **v2** (judge labels):
  1. `generate_judge_pairs.sbatch`: four samples per question, scored by the
     judge (`TRL_JUDGE`, default `Qwen/Qwen3-8B`)
  2. `train_v2.sbatch`: `train_models.py` with `TRL_TAG=_v2`
  3. `final_eval.sbatch`: base, v1 and v2 judged by OLMo-2-7B
- **v3** (distillation):
  1. `v3_build_data.sbatch`: teacher answers, filtered Kuvera rows, student
     answers, SFT data and expert vs base pairs
  2. `v3_train.sbatch`: SFT, reward model, then DPO from the SFT model
  3. `final_eval_v3.sbatch`: judge with the new prompt plus the quiz
- **v4 library**:
  1. `python cluster/build_corpus.py`: crawls the sources and builds chunks
     (no GPU and no `.sbatch` file)
  2. `build_index.sbatch`: embeddings and a retrieval check
- **v4 data** (`v4_build_data.py`, stage set by `TRL_STAGE`; it reads the v3
  SFT file `sft_v3.jsonl`):
  1. `v4_retrieve.sbatch`: passages for every training question
  2. failed reviser attempt, kept for the record: `v4_revise.sbatch`
     (Qwen3-14B), then `v4_gate.sbatch` (OLMo-2-13B)
  3. `v4_write.sbatch`: grounded teacher answers
  4. `v4_pairs.sbatch`: NLI verified sentences (`verify`), then one fact
     changed per pair (`corrupt`)
  5. `v4_assemble.sbatch`: merges shards into `sft_v4.jsonl` and
     `pairs_v4.jsonl`
- **v4 training** (`v4_train.py`), once per student size:
  1. `v4_sft.sbatch`
  2. `v4_dpo.sbatch` (starts from the SFT model)
  3. `v4_rm.sbatch` (diagnostic reward model)
- **v4 evaluation** (`v4_final_eval.py`):
  1. `v4_eval_retrieve.sbatch`: passages for the test questions and the quiz
  2. `v4_eval_generate.sbatch`: answers from the nine models
  3. `v4_eval_judge.sbatch`: phi-4 scores and quiz grading (2 GPUs)
  4. `v4_eval_nli.sbatch`: NLI support and contradiction per sentence
  5. `v4_eval_summarize.sbatch`: `summary.csv`, `summary.md`, `examples.md`
  6. `python cluster/audit_sample.py <model> [results_dir]`: prints the
     number of NLI "contradicted" sentences and the 20 sampled for the manual
     audit (seed 42, in the order labeled in `results/manual_audit.csv`); the
     folder defaults to `$TRL_OUT/final_v4`, and the repo copy works too:

     ```bash
     python cluster/audit_sample.py v4_sft_1.5b results/final_v4
     python cluster/audit_sample.py base_1.5b_rag results/final_v4
     ```

Example: train the 0.5B student and shard the answer writing over 4 jobs.

```bash
TRL_STUDENT=Qwen/Qwen2.5-0.5B-Instruct sbatch cluster/v4_sft.sbatch
TRL_NUM_SHARDS=4 sbatch --array=0-3 cluster/v4_write.sbatch
```

### Environment variables

- `TRL_STAGE`: the stage to run
  - `v4_build_data.py`: `retrieve`, `revise`, `gate`, `assemble_revise`,
    `write`, `verify`, `corrupt`, `assemble`
  - `v4_train.py`: `sft`, `dpo`, `rm`
  - `v4_final_eval.py`: `retrieve`, `generate`, `judge`, `nli`, `summarize`
  - the `v4_*.sbatch` files set it for you
- `TRL_TAG`: suffix for output files and folders (`_v2`, `_v3`, `_v4`)
- `TRL_LIMIT`: use only the first N rows, for a small test run (0 means all)
- `TRL_STUDENT`: the student model for `v4_train.py` (default
  `Qwen/Qwen2.5-1.5B-Instruct`)
- `TRL_MODELS`: comma separated subset of the nine evaluation models, such as
  `base_0.5b,v4_dpo_1.5b` (empty means all)
- `TRL_NUM_SHARDS`: split `v4_build_data.py` over a Slurm job array; each
  task reads its shard from `SLURM_ARRAY_TASK_ID`, and `assemble` needs the
  same value
- `TRL_JUDGE`: judge model for `generate_judge_pairs.py` (default
  `Qwen/Qwen3-8B`) and `v4_final_eval.py` (default `microsoft/phi-4`)
- `TRL_OPTIM`: `adafactor` (default) or `adamw` for `v4_train.py`
- Others with safe defaults: `TRL_OUT`, `TRL_POLICY`, `TRL_TEACHER`,
  `TRL_EVAL_JUDGE`, `TRL_EXTRA_MODELS`, `TRL_K`, `TRL_MIN_RERANK`,
  `TRL_NLI`, `TRL_EMBED`, `TRL_RERANK`, `TRL_DELETE_JUDGE`

### Small test first, then the full run

- Every stage was first run with a small `TRL_LIMIT` (for example
  `TRL_LIMIT=16`), checked by hand, and only then run in full
- `v4_train.py` adds `_limitN` to its model folders and `v4_final_eval.py`
  writes to `final_v4_limitN`, so a test run never mixes with the full run
- `v4_build_data.py`, `v3_build_data.py` and `generate_judge_pairs.py` reuse
  their output folders, so give a test run its own `TRL_TAG` (for example
  `TRL_TAG=_v4test`)
- All scripts skip work that is already saved (finished chunks or a saved
  model), so a requeued job resumes where it stopped

### GPU notes

- Jobs use the `scavenger` partition on `rtxa5000` GPUs (24 GB) with
  `--requeue`; the reviser and gatekeeper used `rtxa6000` (48 GB), and the
  phi-4 judge uses two `rtxa5000` GPUs
- To fit the 1.5B student with 2,560 token examples in 24 GB, `v4_train.py`
  uses Adafactor instead of AdamW, gradient checkpointing, bf16 mixed
  precision, and batch size 1 (SFT, DPO) or 2 (reward model) with gradient
  accumulation to an effective batch of 16
- DPO uses `precompute_ref_log_probs=True`: reference log probabilities are
  computed once, so the reference model is not kept in GPU memory during
  training; the script stops if a reference model is still loaded
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces fragmentation

### Disk notes

- The scratch quota cannot hold every 8B to 14B model at once, so jobs delete
  a model from the Hugging Face cache as soon as they are done with it
- `cluster/hf_delete.py <repo_id> ...` deletes the cached revisions of the
  given models, then removes orphaned blobs (files no longer linked from any
  model, including blobs that several models shared) and the `xet` cache
- Blobs changed in the last 2 hours are skipped, so a download running in
  another job is not deleted
- `v4_final_eval.py` calls `hf_delete.py` on the judge after judging, unless
  `TRL_DELETE_JUDGE=0`

## Data, Models and Sources

### Datasets

- [Akhil-Theerthala/Personal-Finance-Queries][pfq] (MIT): Reddit personal
  finance questions; we keep "Investing & Wealth Building" and "Retirement
  Planning", 2,871 questions, split into 2,671 train and 200 test with seed 42
- [Akhil-Theerthala/Kuvera-PersonalFinance-V2.1][kuvera] (Apache 2.0): extra
  SFT answers for v3 and v4
  - its queries are reworded Reddit posts, so a test question could leak in
  - test leak filter: we drop every Investing, Retirement or Savings row with
    TF-IDF cosine similarity above 0.25 to any test question, which keeps
    6,157 of 6,918 rows

[pfq]: https://hf.co/datasets/Akhil-Theerthala/Personal-Finance-Queries
[kuvera]: https://hf.co/datasets/Akhil-Theerthala/Kuvera-PersonalFinance-V2.1
[rag_drive]: https://drive.google.com/drive/folders/103mGqBWKf8zzrwYlmKM8vA_XeSyLmFJE?usp=sharing

### Document library (v4)

806 pages split into 6,297 chunks:

| Source                                    | Chunks | License                 |
|-------------------------------------------|--------|-------------------------|
| IRS publications                          | 2,391  | US government work      |
| US Department of Labor, EBSA              | 1,564  | US government work      |
| CFPB                                      | 1,350  | US government work      |
| Saylor Academy Personal Finance textbook  | 875    | CC BY-NC-SA 3.0         |
| FDIC                                      | 117    | US government work      |

- US government works are in the public domain in the United States
- Crawler rules (`rag_utils.PoliteFetcher`):
  - reads each site's `robots.txt` and fetches only allowed pages
  - waits at least 1 second between requests
  - sends a user agent that names it as a research crawler
  - a page that is blocked or fails is skipped, never worked around
- Sources skipped because they block crawlers or require permission, and not
  worked around:
  - Investor.gov (returns 403 to crawlers)
  - TreasuryDirect (`robots.txt` disallows all)
  - FTC, Bogleheads and SSA (blocked)
  - FINRA (reprinting requires written permission)
  - OpenStax pages were also skipped because they render with JavaScript
- The chunks, their embeddings and the retrieval check are in [Google
  Drive][rag_drive] (`trl_project2_rag_library.zip`), not in the repo

### Models

| Model | Role | License |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | student (all versions) | Apache 2.0 |
| `Qwen/Qwen2.5-1.5B-Instruct` | student (v4) | Apache 2.0 |
| `Akhil-Theerthala/Kuvera-8B-qwen3-v0.2.1` | teacher (v3, v4) | MIT |
| `Qwen/Qwen3-8B` | v2 judge that labeled pairs | Apache 2.0 |
| `allenai/OLMo-2-1124-7B-Instruct` | judge for v1 to v3 evals | Apache 2.0 |
| `Qwen/Qwen3-14B` | reviser (failed attempt) | Apache 2.0 |
| `allenai/OLMo-2-1124-13B-Instruct` | gatekeeper (failed attempt) | Apache 2.0 |
| `microsoft/phi-4` | final judge and quiz grader | MIT |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | NLI fact checks | MIT |
| `BAAI/bge-base-en-v1.5` | retrieval embeddings | MIT |
| `BAAI/bge-reranker-base` | retrieval reranker | MIT |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `trl.API` tutorial | Apache 2.0 |

- Licenses were read from each model card on Hugging Face in December 2026
- phi-4 is the third model family used as a judge (after Qwen and OLMo), so
  the final judge is not from the same family as the students or the v2
  labeler
- The tests use tiny public test models (for example
  `trl-internal-testing/tiny-Qwen3ForCausalLM`), never the models above

## Deviations from the Project Description

- **Dataset**: we used Personal-Finance-Queries instead of Finance-Alpaca.
  Finance-Alpaca has too few real advice questions; most rows are definitions
  or generic finance text. We kept the two advice categories (2,871
  questions) instead of filtering 2,000 rows by keywords
- **Held out set**: 200 test questions, as specified, never used for training
- **Caution score**: the keyword caution score from the description is kept
  as v1, and we show that it was hacked (template openers, invented dollar
  amounts, keyword stuffing)
- **Evaluation**: as specified, v1 and v2 report an overconfident claim rate
  from a second phrase list, the disclaimer rate and answer length
  - overconfident claims: `trl_utils.is_overconfident`, which uses
    `EVAL_OVERCONFIDENT_TERMS`, a different list from the one in
    `caution_score`
  - for the nine final models we also report a corrected rate
    (`trl_utils.is_overconfident_corrected`) and the real overstatements
    found by reading all 55 matches, next to the original rate that is
    comparable with v1 and v2
  - disclaimers: `trl_utils.disclaimer_rate`; length: `trl_utils.word_count`
  - `cluster/evaluate.py` adds the reward model win rate of v1 over the base
    model (`trl_utils.evaluate_answers` and `trl_utils.summarize_eval`) in
    `results/final/eval_summary.csv`: the v1 reward model preferred the v1
    answer on 85.5% of the 200 test questions
  - `cluster/final_eval.py` reports these for base, v1 and v2 next to an
    OLMo-2-7B judge score (`results/final/summary.csv`)
  - later versions add an LLM judge, a quiz and NLI checks
- **Reading examples**: we read examples by hand for every version, not only
  once; this is how we found the v1 reward hacking, the v3 quiz parsing
  failure and the v4 judge blind spot
- **Extra work beyond the description**:
  - v3 distillation from a finance expert model
  - v4 retrieval over a public domain library and NLI verified fact pairs
  - a judge from a third model family (phi-4)
  - a manual audit of 40 NLI flagged sentences, sampled reproducibly by
    `cluster/audit_sample.py`
  - a manual read of the 55 overconfident phrase matches
    (`results/overconfident_audit.csv`)

## Limitations

- The limitations are listed once, in Part 13 of `trl.example.ipynb`

## Reproducibility Notes

- **Seeds**: seed 42 for the question selection, the train and test split,
  the pair splits (`split_pairs` and `v4_train.split_by_question`), every
  TRL trainer, the audit sample and the bootstrap (2,000 resamples).
  Sampling during data generation uses a fixed seed per chunk
- **Versions**: all packages are pinned in `requirements.txt` and
  `cluster/requirements.txt`; `requirements.txt` pins the image packages,
  including `trl==1.19.0`, `transformers==5.24.1`, `torch==2.15.0`,
  `datasets==5.2.0` and `accelerate==1.16.0`, and `cluster/requirements.txt`
  pins the crawler packages
  - `docker_build.sh` writes `docker_build.version.log` locally, with the
    installed package versions; it is not in the repo
- **Large outputs** (models, sampled answers, judge chunks) live on cluster
  scratch under `TRL_OUT`, not in the repo
- **RAG library**: `chunks.jsonl` (6,297 chunks), `embeddings.npy` and
  `retrieval_check.csv`, crawled in December 2026, are in [Google
  Drive][rag_drive] as `trl_project2_rag_library.zip`
  - Unzip it inside `$TRL_OUT/` to skip `build_corpus.py` and
    `build_index.sbatch`; a new crawl can differ because the source pages
    change
- **`results/`** keeps only what the notebook needs: summaries, per question
  answers and scores for the final evaluation, training logs, a slim copy of
  the fact pairs and the manual audit labels
- GPU runs are not bit for bit deterministic, so retraining can move scores
  slightly

## Related Work

- Fall2025 class projects with TRL or related libraries:
  - [UmdTask20][t20] (TRL, sentiment): chose DPO over PPO because PPO needs a
    separate reward model and careful tuning, and used the SFT model as the
    DPO reference model
    - We made the same choice and start DPO from the SFT model in v3 and v4
  - [UmdTask_43][t43] (TRL, dialogue): trained with the old
    `PPOTrainer.step(queries, responses, rewards)` loop
    - `trl.API.ipynb` Part 6 explains why that loop is gone
  - [UmdTask18][t18] (trlx, summarization): wrote a custom DPO trainer on top
    of `trlx` and used its `reward_fn` interface
    - `trl.API.ipynb` Part 7 compares TRL and `trlx`
  - [UmdTask96][t96] (PEFT, LoRA on RoBERTa): LoRA adapters are a next step
    for our 1.5B student, to use AdamW and longer examples on 24 GB GPUs
    instead of Adafactor
- Course notebooks on reinforcement learning: [L12_01][l12_01] and
  [L12_02][l12_02] (4x3 grid world, with Gymnasium in L12_02)
  - Policy, reward and value on a small MDP; `trl.API.ipynb` Part 5 links them
    to the GRPO demo

[t20]: ../../../Fall2025/projects/UmdTask20_Fall2025_trl_Sentiment_Analysis_with_Reinforcement_Learning
[t43]: ../../../Fall2025/projects/UmdTask_43_Fall2025_trl_Dialogue_System_Enhancement
[t18]: ../../../Fall2025/projects/UmdTask18_Fall2025_trlx_Automated_Text_Summarization_with_Feedback_Loop
[t96]: ../../../Fall2025/projects/UmdTask96_Fall2025_PEFT_Sentiment_Analysis_on_Movie_Reviews
[l12_01]: ../../../../../msml610/tutorials/L12_reinforcement_learning/L12_01_gridworld_4x3.ipynb
[l12_02]: ../../../../../msml610/tutorials/L12_reinforcement_learning/L12_02_gridworld_4x3_gymnasium.ipynb

## Fall2025 Code Under `trl==1.19.0`

- Static check: we read the TRL imports and calls of the Fall2025 projects
  above and checked each name against `trl==1.19.0` in our image, without
  running their code
- `PPOTrainer`, `PPOConfig` and `AutoModelForCausalLMWithValueHead` no longer
  exist in `trl` (nor in `trl.experimental`)
  - The UmdTask_43 imports and its `PPOTrainer.step` loop fail at import time
- `DPOConfig(use_mps_device=..., no_cuda=...)`, as in UmdTask20, raises
  `TypeError: DPOConfig.__init__() got an unexpected keyword argument`
  - Removing the two arguments is enough: the device is chosen automatically
- The `DPOTrainer(model=..., ref_model=..., args=..., train_dataset=...,
  eval_dataset=..., processing_class=...)` signature that UmdTask20 uses
  still works
- This is why `requirements.txt` pins `trl`, `transformers`, `torch`,
  `datasets` and `accelerate`

## How We Used the Notebook Skills

- The notebooks were brought to the course format with the `notebook.*`
  skills, in the order given in `tutorials/README.gp.md`; every step and
  deviation is in [`notes/skills_used.md`](notes/skills_used.md)
- **Function names**: functions used by one notebook cell are named after the
  cell (`cell10_2_format_overconfident_table`)
  - Functions that `cluster/` or `test/` import (`caution_score`,
    `load_pairs`, `overconfident_table`, `overconfident_matches`,
    `overconfident_term_counts`, `v1_v2_overconfident_table`, ...) keep their
    names
  - Renaming them would mean editing the cluster scripts that produced the
    saved results, which we cannot re-run here to check
  - Several of them are also used outside one cell (tests, other functions),
    so a single cell number would not describe them
- **`hnotebook` fallback**: the setup cell imports `helpers.hnotebook` inside
  `try` / `except ImportError`
  - Without `helpers`, it prints `hnotebook not found: using the plain logging
    setup` and calls `logging.basicConfig()`
  - `trl_utils.init_loggers()` and `trl_utils.print_obj_info()` have the same
    fallback
  - `trl_utils.py` and `rag_utils.py` import `helpers.hdbg` the same way, so
    the cluster scripts still run without `helpers`; the checks then raise a
    plain `AssertionError`
