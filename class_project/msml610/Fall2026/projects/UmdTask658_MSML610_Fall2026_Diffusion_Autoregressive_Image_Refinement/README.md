# LEDGE: Separating Critic and Editor Failures in Text-to-Image Self-Correction

When a text-to-image model corrects its own images with a critic and an editor,
does the correction fail because the critic gives the wrong diagnosis, or
because the editor cannot execute a correct instruction?

- Issue: gpsaggese/gpsaggese.github.io#658
- Project type: research project (MSML610, Fall 2026)
- Team: Vyom Agarwal (UID 122246614), Mokshda Gangrade (UID 122151017)
- Paper: [arXiv](https://arxiv.org/abs/2611.20446)
- Blog: [`blog/draft.LEDGE.md`](blog/draft.LEDGE.md)
- Video: [TODO: Google Drive link](TODO)
- Critic checkpoint: https://huggingface.co/vyom-yay1/ledge-critic-lora

## TL;DR

LEDGE compiles **oracle** edit instructions from the GenEval requirements of
each prompt. With oracle instructions, the critic is perfect, so the editor's
score is the ceiling any critic can reach with that editor. The gap between a
critic and the oracle is the critic's fault; the gap between the oracle and
100% is the editor's. The same oracle labels are used to fine-tune the critic.

All rows edit the same 2,212 SD1.5 images of GenEval with VAREdit-8B; only the
instructions change.

| Instructions from | GenEval (macro) |
| :--- | ---: |
| None (original SD1.5 images) | 42.2% |
| Baseline critic (Qwen3-VL-8B) | 50.9% |
| LEDGE critic (Qwen3-VL-8B + LoRA, oracle labels) | 59.4% |
| Oracle | 64.3% |

- The fine-tuned critic closes most of the gap to the oracle. Its exact-diagnosis
  rate rises from 33.3% (structured zero-shot) to 70.8%.
- Even with oracle instructions, two editors stop at about the same ceiling
  (64.3% VAREdit-8B, 64.9% FLUX.1 Kontext [dev]). Most remaining failures are
  counting and position edits: the editor is the bottleneck.
- The critic, trained only on SD1.5 images, also improves SD3.5-Large (72.0% to
  76.0%) and the T2I-CompBench judges (47.45 to 61.17).

## Pipeline

```
prompt ──> SD1.5 ──> image ──> critic (Qwen3-VL-8B + LoRA) ──> JSON diagnosis
                                                                   │ fixed template
                                                                   v
                 GenEval <── edited image <── VAREdit-8B <── edit instruction
```

1. **Generate**: SD1.5, 512 px, 30 steps, guidance 7.5, pinned revision
2. **Critique**: the critic returns `keep` or a list of edits (`add`, `remove`,
   `recolor`, `move`) in a fixed JSON schema; invalid output leaves the image
   unchanged
3. **Render**: a fixed template turns the edits into one instruction, ending
   with "Preserve all unrelated objects, their attributes, and the background."
4. **Edit**: VAREdit-8B-512, CFG 3.0, τ 0.1, seed 42
5. **Score**: official GenEval; paired repairs and regressions with exact
   McNemar tests

## Quick start (Docker, CPU, minutes)

- From this directory, build the image and start Jupyter:
  ```bash
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- Run the notebooks in this order:
  - [`ledge.API.ipynb`](ledge.API.ipynb): the building blocks: critic output to
    instruction, GenEval scoring, paired tests, a saved demo run (seconds)
  - [`ledge.example.ipynb`](ledge.example.ipynb): the study: generator
    failures, Table 1, per-task editor ceiling, demo examples (seconds)
- The notebooks read saved results from `pipeline/results/` and a saved demo run
  from `demo_outputs/`, so they need no GPU
- `Dockerfile` and `requirements.txt` are the template's, unchanged: the CPU part
  needs only pandas, matplotlib and Pillow
- Run the unit tests:
  ```bash
  > ./docker_bash.sh
  > pytest test/test_ledge_utils.py
  ```

## Reproduce the results

### Table 1 from the saved results (CPU, seconds)

```bash
> cd pipeline
> DATA=. bash scripts/reproduce_table1.sh
```

This prints macro, micro, repairs, regressions and exact McNemar p-values for
every row and writes `table1/table1.json`.

### Everything from scratch (GPUs, days)

The experiments ran on the UMIACS Nexus cluster (Slurm, NVIDIA RTX A6000 48 GB;
VAREdit-8B across 2 GPUs). Paths to the cluster in the scripts are defaults
that can be overridden with environment variables.

| Step | Script(s) in `pipeline/` |
| :--- | :--- |
| GenEval prompts, model lock | `prepare.py`, `download_models.sh` |
| Generate the baselines | `generate.py`, `configs/models.json` |
| Score with official GenEval | `evaluate.py`, `scores.py`, `audit.py` |
| Training/dev pilot (disjoint from the test prompts) | `create_pilot.py`, `fix_pilot_metadata.py` |
| Oracle instructions | `oracle_instructions.py` |
| Fine-tune the critic (LoRA) | `train_critic.py`, `critic_schema.py`, `eval_checkpoints.sh` |
| Run critics | `critic_infer.py`, `create_instructions.py`, `molmo_to_cases.py`, `molmo_qlora_to_cases.py` |
| Edit with VAREdit-8B | `benchmark.py` |
| Second and third editors | `edit_diffusers.py`, `run_kontext.sh`, `run_qie.sh` |
| Score diagnoses | `score_critic.py`, `editor_failures.py` |
| Paired tests, Table 1 | `paper_checks.py`, `compare_runs.py`, `scripts/reproduce_table1.sh` |
| Controls | `image_controls.py`, `run_small_controls.sh`, `run_sample_controls.sh`, `run_resample.sh`, `small_sample.py` |
| T2I-CompBench | `setup_compbench_env.sh`, `compbench_prompts.py`, `run_compbench.sh`, `export_compbench.py`, `export_geneval_for_compbench.py`, `run_crossjudge.sh`, `compare_compbench.py` |
| Human check | `prepare_human_check.py`, `human_eval.py`, `human_check_pool.py`, `summarize_human_check.py` |
| Figures | `make_qualitative.py`, `select_contrast.py` |
| Generator fine-tuning (negative result, not in the paper) | `prepare_hqedit.py`, `audit_repairs.py`, `train_sd15_paired.py` |

The GPU environments are listed in `pipeline/requirements*.txt`. GenEval and
VAREdit are used from their official repositories:

- GenEval: https://github.com/djghosh13/geneval (revision in
  `pipeline/data/geneval/source.json`)
- VAREdit: https://github.com/HiDream-ai/VAREdit

### Live demo (2 GPUs, minutes per prompt)

`ledge_demo/` runs one prompt through all the stages with both critics and
writes a side-by-side page. See [`ledge_demo/README.md`](ledge_demo/README.md).

```bash
> cd ledge_demo
> bash run_demo.sh "a photo of a blue clock and a red car"
```

## Files

- `ledge_utils.py`: CPU functions used by the notebooks (scoring, paired tests,
  critic output parsing, demo plots)
- `ledge.API.ipynb` / `ledge.API.py`: tour of the building blocks
- `ledge.example.ipynb` / `ledge.example.py`: the study end to end
- `test/`: unit tests for `ledge_utils.py`, and the class Docker notebook test
- `ledge_demo/`: the four-stage GPU demo (generate, critique, edit, show)
- `demo_outputs/`: a saved demo run, read by the notebooks
- `pipeline/`: all the experiment code of the paper, and `results/` with the
  GenEval results
- `paper/`: the paper (LaTeX source and `paper.pdf`)
- `blog/draft.LEDGE.md`: the blog, a short summary of the paper
- `Dockerfile`, `docker_*.sh`, `requirements.txt`, ...: the class project
  template, unchanged except `IMAGE_NAME` in `docker_name.sh`

## API

The notebooks use these functions from `ledge_utils.py`:

- `load_geneval_results(path)`: one row per image, with task and correctness
- `geneval_scores(results)`: per-task accuracy, macro and micro
- `paired_comparison(before, after)`: repairs, regressions, exact McNemar p
- `build_table1(results_dir)`: Table 1 from the saved results
- `critic_to_instruction(style, raw)`: critic text to decision and instruction
- `render_instruction(edits)`: structured edits to the editor's instruction
- `list_demo_jobs(run_dir)`, `plot_demo_job(job)`: look at a demo run

The parser and the templates are imported from
`ledge_demo/stage2_critique.py`, the code used for the paper, so they are not
copied twice.

## Design decisions

- **Structured diagnosis, templated instruction.** The critic does not write
  free text. A fixed schema makes each diagnosis right or wrong against the
  oracle, which is what lets us split critic errors from editor errors, and
  gives the editor instructions in one consistent style.
- **Oracle from GenEval metadata.** GenEval prompts state their requirements
  (objects, counts, colors, relations), so a perfect instruction can be
  compiled without a model. The oracle bounds what any critic can achieve with
  a given editor.
- **Frozen editor, frozen generator.** Only the critic changes between rows, so
  differences in Table 1 come from the instructions alone.
- **Disjoint prompts.** The critic is trained on a pilot of 765 training and 188
  development prompts, disjoint from the 553 GenEval test prompts.
- **Paired statistics.** Every row covers the same 2,212 images, so we count
  repairs and regressions per image and use exact McNemar tests instead of
  comparing two percentages.
- **No edit when unsure.** `keep`, `review` and invalid critic output leave the
  image unchanged, which limits regressions.

## Limitations

- GenEval scores images with an object detector, so its errors become ours. The
  paper checks the main results with T2I-CompBench.
- The oracle needs GenEval's structured metadata; free-form prompts have none.
- Each image is edited once; several rounds of critique and editing are not
  studied.
- Gated models (SD3.5, FLUX.1) need their licenses accepted on Hugging Face.
