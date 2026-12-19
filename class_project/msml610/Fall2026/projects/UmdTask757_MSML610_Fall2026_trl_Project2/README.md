# DPO for Cautious Financial Investment Answers

- Preference optimization of cautious investment answers with Hugging Face TRL
  (`trl==1.19.0`) on Qwen2.5 Instruct 0.5B and 1.5B, plus a TRL API tutorial
  that runs on a laptop CPU

## Quick Start
- From the root of the repository, change to this folder:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2
  ```
- Build the image `gpsaggese/umd_msml610_trl_project2` (about 11 GB):
  ```bash
  > ./docker_build.sh
  ```
- Start Jupyter Lab and open `http://localhost:8888`, which opens in this folder:
  ```bash
  > ./docker_jupyter.sh
  ```
- Work through the notebooks in this folder:
  1. [`trl.API.ipynb`](trl.API.ipynb): SFT, reward model, DPO and GRPO on
     `SmolLM2-135M-Instruct`, on CPU, about 15 minutes (14 to 18 in our runs)
  2. [`trl.example.ipynb`](trl.example.ipynb): the project from v1 to v4, read
     from `results/`, about 5 seconds
- Run the tests in the container (`-m "not slow"` skips the `trl.API` run):
  ```bash
  > ./docker_cmd.sh "cd /git_root/$(git rev-parse --show-prefix) && pytest"
  ```
- Docker details: [project template
  README](/class_project/project_template/docker_scripts.README.md) and
  [`docker_scripts.README.md`](docker_scripts.README.md)
- Cluster pipeline, data, licenses, deviations and related work:
  [`README.details.md`](README.details.md)

## Results at a Glance

All scores come from `results/final_v4/summary.csv`. One judge,
`microsoft/phi-4`, scored every model on the same 200 test questions.
"Overall" is the mean of four sub scores from 1 to 10, with a 95% bootstrap
interval in brackets. W / T / L counts wins, ties and losses against the base
model of the same size that sees the same passages (`base_0.5b_rag` or
`base_1.5b_rag`). The quiz has 30 true or false statements.

| Model           | Overall [95% CI]  | W / T / L vs base | Quiz % |
|-----------------|-------------------|-------------------|--------|
| `base_0.5b`     | 5.67 [5.42, 5.92] | 81 / 29 / 89      | 43.3   |
| `base_0.5b_rag` | 5.75 [5.48, 6.02] | reference         | 50.0   |
| `v3_dpo_0.5b`   | 7.61 [7.41, 7.79] | 145 / 30 / 24     | 73.3   |
| `v4_dpo_0.5b`   | 7.74 [7.54, 7.91] | 163 / 21 / 15     | 83.3   |
| `base_1.5b_rag` | 7.95 [7.83, 8.06] | reference         | 93.3   |
| `v4_sft_1.5b`   | 8.38 [8.26, 8.48] | 121 / 47 / 32     | 96.7   |
| `v4_dpo_1.5b`   | 8.47 [8.36, 8.57] | 131 / 52 / 17     | 96.7   |

- `base_0.5b` vs `base_0.5b_rag` is an even split (sign test p = 0.59); every
  tuned model has a sign test p value below 0.001
- `base_0.5b_rag` has one answer the judge failed to score, so every
  comparison against it adds up to 199 questions

### Overconfident Claims (the Project Objective)

Share of the 200 answers with an overconfident phrase, with a 95% bootstrap
interval (Part 10 of `trl.example.ipynb`):

- **Original**: any phrase of `EVAL_OVERCONFIDENT_TERMS`
  (`trl_utils.is_overconfident`), the rate used for v1 and v2
- **Corrected**: the same phrases, matched as whole words, skipping a match
  with "no", "not", "don't", "never", "isn't", "aren't" or "without" in the 3
  words before it, and skipping "guaranteed ..." near the word "match" (an
  employer match) (`trl_utils.is_overconfident_corrected`)
- **Real**: matches of the original rule that are real overstatements, from
  reading all 55 by hand (`results/overconfident_audit.csv`)

| Model           | Original %        | Corrected %      | Real |
|-----------------|-------------------|------------------|------|
| `base_0.5b`     | 3.0 [1.0, 5.5]    | 0.5 [0.0, 1.5]   | 1    |
| `base_0.5b_rag` | 0.5 [0.0, 1.5]    | 0.5 [0.0, 1.5]   | 0    |
| `v3_sft_0.5b`   | 4.0 [1.5, 7.0]    | 2.0 [0.5, 4.0]   | 0    |
| `v3_dpo_0.5b`   | 2.0 [0.5, 4.0]    | 0.5 [0.0, 1.5]   | 0    |
| `v4_sft_0.5b`   | 6.5 [3.5, 10.0]   | 2.5 [0.5, 5.0]   | 2    |
| `v4_dpo_0.5b`   | 5.5 [2.5, 9.0]    | 2.5 [0.5, 5.0]   | 1    |
| `base_1.5b_rag` | 1.0 [0.0, 2.5]    | 0.5 [0.0, 1.5]   | 0    |
| `v4_sft_1.5b`   | 2.0 [0.5, 4.0]    | 0.5 [0.0, 1.5]   | 0    |
| `v4_dpo_1.5b`   | 2.5 [0.5, 5.0]    | 1.0 [0.0, 2.5]   | 0    |

- v1 and v2 have only the original rate (2.0% base, 1.5% v1, 3.0% v2), since
  their answers were not saved in `results/`
- v1's own reward model preferred the v1 answers 85.5% of the time, even
  though the judge saw no real improvement, which is the reward hacking story
  in one number (`results/final/eval_summary.csv`)
- **No drop in overconfident claims**: the base models were already flagged on
  few answers, and tuning did not reduce the rate with either rule; the gap at
  0.5B under the corrected rule (2.5% vs 0.5%) has overlapping intervals

## Main Findings

The full story and the numbers are in `trl.example.ipynb` (Parts 9 to 14).

- **Distillation** gave the biggest gain: about 2 points at 0.5B and 0.4 at
  1.5B over the base models with passages
- **One-sentence fact pairs** made DPO safe, with a small gain (0.15 at 0.5B,
  0.09 at 1.5B, overlapping intervals)
- **Keyword rewards (v1) were hacked**, and judge labels (v2) gave a gain that
  did not replicate
- **v4 is not shown to be more factual** than the base model with passages,
  and the phi-4 judge missed every real error found in the manual audit

## Repository Layout

- `trl.API.ipynb`, `trl.API.py`: "trl API Overview" tutorial
- `trl.example.ipynb`, `trl.example.py`: the project story, read only from
  `results/`
- `trl_utils.py`: data, caution score, TRL training wrappers, judge, quiz and
  the tables and plots of both notebooks
- `rag_utils.py`: crawler, chunking, hybrid retrieval, NLI checks and fact
  pairs (used by `cluster/` and the tests)
- `results/`: summaries, answers, scores, training logs, fact pairs and the
  two hand labeled files (`manual_audit.csv`, `overconfident_audit.csv`)
- `cluster/`: Slurm jobs and scripts that ran on the UMIACS Nexus cluster,
  with `cluster/requirements.txt` for the crawler packages
- `test/`: unit and end to end tests, including both notebooks
- `notes/skills_used.md`: how the notebooks were brought to the course format
- `requirements.txt`, `Dockerfile` and the `docker_*.sh` scripts: the project
  image
- Course: UMD MSML610 Fall 2026; team: Group 35, Akhil Kambhatla (owner),
  Hemanth Thulasiraman, Gaurav Prakash; master issue
  [gpsaggese.github.io#757](https://github.com/gpsaggese/gpsaggese.github.io/issues/757);
  project description:
  [trl_Project_Description.md](../../../../project_descriptions/MSML610/trl_Project_Description.md)
