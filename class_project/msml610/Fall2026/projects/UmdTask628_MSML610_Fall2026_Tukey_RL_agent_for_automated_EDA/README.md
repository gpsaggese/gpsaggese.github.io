# Tukey: An RL Agent for Automated EDA

- MSML610 Fall 2026 research project, issue
  [#628](https://github.com/gpsaggese/gpsaggese.github.io/issues/628)
- Team: Rayhan Patel (@Rayhanpatel), Ronak Vimal (@Kytamnh), Sai Katupilla
  (@Anirudh-Ka)
- [Spec](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/RL_for_auto_EDA.md)

## What Tukey Does

- An agent gets a data table and must recover the causal graph that generated it
- It calls statistical tools on the training rows (independence tests,
  regressions, direction tests, mutual information), then emits a graph
- Training data come from random causal graphs, so every answer is scored
  exactly: structural distance to the true graph plus prediction on held-out rows
- A policy, a tool chooser and a graph decoder, is trained with behaviour
  cloning of the prototype's scripted rule and then REINFORCE on that score
  (Milestone 3)
- Milestone 4 tests how far the trained policy holds up: new graph sizes,
  generators and shapes, shortcut and confounder checks, a curriculum, and
  real data

## Status

- A first version of all four milestones is built locally; its last full check
  was on Oct 16 (fresh clone: 371 tests passed, both notebooks ran). Milestones
  1-2 are merged (`PR_B1`, #962, 169 tests), and so is Milestone 3 (`PR_R1`,
  [#1017](https://github.com/gpsaggese/gpsaggese.github.io/pull/1017), 349
  tests, both notebooks, a smoke training of about 2 minutes); this PR adds
  Milestone 4 and the paper for the final submission, rechecked on Dec 3 on
  that Milestone 3 (403 tests, both notebooks, a curriculum smoke training),
  on Dec 5 with the final docs (403 tests, both notebooks), on Dec 7 after
  the merge of `master` and on Dec 12 after the next merge (403 tests, both
  notebooks; `helpers` at the commit that `master` pins, `21ffc415`)
- We submit it one milestone per PR; each code PR reruns the full tests and the
  Docker build. This replaces
  [#629](https://github.com/gpsaggese/gpsaggese.github.io/pull/629) (one 93-file PR)
- The research is not finished: see the open questions below
- Plan: [`docs/04-plan.md`](docs/04-plan.md)

## In This PR: Milestone 4

| File | What it does |
| :--- | :--- |
| `tukey_m4.py` | Plays policies and methods on the Milestone 4 suites and holds the analyses of the frozen plan: paired differences, transfer, the shortcut and tool-order checks, the confounder measures, and the real-data helpers (play on a table, agreement with a reference graph, held-out gain) |
| `tukey_eval_m4.py` | The Milestone 4 and real-data commands of the evaluation, split from `tukey_eval.py`: play a policy or run a method on the suites, combine the outputs into the report, evaluate on real data |
| `tukey_real_data.py`, `data/` | The Sachs protein data and the diabetes data, each Sachs file checked by its SHA-256, and the two published Sachs reference graphs; `data/README.md` names each file's source and SHA-256 |
| `configs/m4_plan.json` | The plan of the Milestone 4 evaluation: 22 suites, arms, methods and seven criteria, committed before the first Milestone 4 result file and frozen before the sealed evaluation (its note and its addendum cite "plan 5.5" and "plan 3.10", sections of a planning note that is not in this repository; the file is pinned by the freeze record, so it is kept byte for byte) |
| `configs/sets/V_m4_conf_hidden_a.json`, `V_sachs_matched.json` | Manifests of two validation sets the tests sample; the other 44 Milestone 4 manifests (79,640 lines, the sealed ones included) are not in the repository |
| `results/m4/` | The stored results: the freeze record, the report on the 22 sealed suites (`confirmatory_report.json`), the final real-data evaluation (`real_final.json`) and four small development files |
| `results/post_audit/` | Three more files from the audit: the corrected diabetes violations, the budget deviation and the withdrawn PC and GES diagnostics of the sealed suites |
| `docs/05-sim-to-real.md` | The Milestone 4 report: what generalizes, the failure modes, the curriculum, real data, and what the results do not show |
| `tukey_utils.py`, `tukey.API.*`, `tukey.example.*` | The API notebook's Part 5 (live: mutual information, a hidden confounder, real data) and the example notebook's Part 4 (the stored results) |
| `test/` | `test_tukey_m4.py` (35 tests), `test_tukey_eval_m4.py` (8) and `test_tukey_real_data.py` (9); two more in `test_tukey_utils.py` for the Part 4 tables |
| `checks/` | Three scripts that recompute stored numbers from the result files, written apart from the evaluation code: the Milestone 3 primary result and the decoder-only control, the Sachs agreement and ranges, the curriculum differences; and the trace table of the report's real-data section |
| `docs/02-spec-answers.md`, `docs/06-related-work.md` | The spec's three questions, three key examples and four milestones, each with the project's answer and its evidence; related work, one paragraph per entry |
| `docs/01-overview.md`, `docs/09-blog-part1.md`, `docs/10-blog-part2.md` | A plain-language overview with a glossary, and the blog entry in two parts: how Tukey works, and what it learned and did not |
| `paper/` | The paper in LaTeX, on the template of `papers/template`: `paper.tex` (title and abstract), one file per section and `reference.tex`; see [Paper](#paper) for the build |

## From `PR_R1`: Milestone 3

| File | What it does |
| :--- | :--- |
| `tukey_features.py` | What a policy reads: node, pair and global features built only from the agent's evidence |
| `tukey_policy.py` | The policy: a tool chooser over the legal calls plus STOP, and a decoder that samples a causal order, then the edges along it |
| `tukey_rollout.py` | Plays episodes with a policy through the same `Evidence` the scripted agent uses |
| `tukey_rl.py` | The training losses: behaviour cloning (A), decoder RL with a leave-one-out baseline (B), tool REINFORCE with optional shaping (C) |
| `tukey_train.py` | Training runs: one preset per Milestone 3 variant, and `spike`, a smoke run of a few minutes; the Milestone 4 presets are defined here too (they evaluate on `V_m4_s4`, whose manifest is not in the repository; the curriculum command below switches evaluation off), and so are the presets of the noise-level study, which is not delivered |
| `tukey_eval.py` | Matched budgets, the development criterion, the confirmatory evaluation and its safeguards, training diagnostics |
| `run_job.sh`, `tukey_runs.py`, `tukey_batch.py` | Run each job in its own container from a committed snapshot and record its provenance; the freeze check a confirmatory run must pass before it starts |
| `configs/b_match.json`, `configs/m3_confirmatory.json` | The matched budget per graph size; the plan of the confirmatory run, fixed before it ran (its note cites "plan 5.4", a section of a planning note that is not in this repository; the file is pinned by the freeze record, so it is kept byte for byte) |
| `configs/sets/T_main.json`, `T_proto.json` | Manifests (seeds and hashes) of the two sealed test sets, so their hashes can be compared with the freeze record; the evaluation code loads them only in the confirmatory command. This guards against loading them by accident; it is not a lock, since their seeds follow from the code |
| `results/m3/` | The stored Milestone 3 results, each written by a `tukey_eval.py` command (the freeze record by `tukey_runs.py freeze`): the confirmatory comparison (its primary part also per seed) and its freeze record, the development variants including the decoder-only control, learning curves and diagnostics |
| `checkpoints/m3_main_s0_fp16.json` | Measurement for the demo checkpoint `m3_main_s0_fp16.pt` (one trained policy, seed 0, in half precision, 385 KB): the same scores as the original on 100 validation graphs. The `.pt` file is not in the repository (the project commits no binary files); the API notebook downloads it once from the team's Drive folder and checks its SHA-256 (`tukey_policy.fetch_checkpoint()`) |
| `test/` | Tests for the modules above, including that the policy never sees the true graph or the test rows (`test_tukey_leaks.py`, with `test_tukey_env.py`) |

## From `PR_B1`: Milestones 1-2

| File | What it does |
| :--- | :--- |
| `tukey_env.py` | Random causal graphs (13 generator families), data, train/test split, and `TukeyEnv`, which gives an agent only `Evidence` (no graph, no test rows); `d_test`, `instance` and `reward_oracle()` are for the experimenter and the trainer |
| `tukey_sets.py` | Seeded validation and test sets with manifests: on the machine type that wrote the manifests a different instance hash stops the run; on another machine type it is counted and warned about (see "Other CPUs") |
| `tukey_tools.py` | The statistical tools and `Evidence`, everything an agent sees |
| `tukey_scoring.py` | The verifiable score: structure against the identifiable target plus held-out prediction |
| `tukey_scripted.py` | The prototype's scripted rule as an agent, with cycle removal for DAG scoring |
| `tukey_baselines.py` | PC, GES, FCI, DirectLiNGAM and sort-and-regress baselines |
| `tukey_benchmark.py` | The Milestone 2 baseline table |
| `tukey_sortability.py` | How much simulated data leak about the causal order |
| `tukey_results.py` | Regenerates the 22 manifests and the files under `results/m1` and `results/m2`, one command per file (not `results/post_audit/`) |
| `tukey_utils.py`, `tukey.API.*`, `tukey.example.*` | Notebook helpers and the two notebooks (the parts for Milestones 3 and 4 come with `PR_R1` and this PR) |
| `test/` | Unit tests for the ten modules above; `test_docker_tukey.py` runs both notebooks |
| `configs/sets/` | Manifests of the 22 sets Milestones 1-2 use: `V_main`, `V_proto` and the 20 sets of the Milestone 2 table (later milestones add theirs) |
| `results/m1`, `results/m2` | Stored Milestone 1-2 results, each written by `tukey_results.py`: the example notebook reads `sortability.json` and `table_summary.json`; `generators.json` (per-family generator summary), `proto_check.json` (the prototype's Oct 10 numbers, reproduced within 0.1 SHD) and `per_graph.json` (per-graph rows behind the Milestone 2 table) are kept as evidence |
| `results/post_audit/pc_ci_counts.json` | Corrected PC test counts after an audit (the stored counts included 3 non-test cache entries); the example notebook applies its entries to `table_summary.json` and `results/m3/confirmatory.json` only while each file has the SHA-256 they record; the others correct files of later PRs |

## Quick Start

- Base image: the class template (`python:3.12-slim`), with no Dockerfile
  change
- Dependencies: `requirements.in` lists the direct ones; `requirements.txt` is
  generated by pip-compile and pinned to the versions every stored result was
  produced with (why: the packages depend on each other, see the file's header)
- The code imports the prototype
  `research/agentic_data_science/RL_for_auto_EDA_prototype.py` and the
  `helpers` package from this repository; the scripts mount the repository at
  `/git_root`
- From the repository root, initialize the `helpers` submodule once, then work
  from the project folder (every script expects it):

  ```bash
  > git submodule update --init helpers_root
  > cd class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA
  > ./docker_build.sh
  > ./run_tests.sh          # the unit tests, in the container
  > ./docker_jupyter.sh     # then open tukey.API.ipynb and tukey.example.ipynb
  ```

- If the submodule command stops with
  `git@github.com: Permission denied (publickey)`, this machine has no SSH key
  for GitHub, and the submodule address uses SSH. Run the HTTPS form of the
  same command, still from the repository root, then go on with the `cd` line
  (it worked on a fresh clone on Dec 5, 2026, with SSH keys switched off):

  ```bash
  > git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init helpers_root
  ```

- `./docker_build.sh` ends with `SUCCESS` between two rows of stars and
  `./run_tests.sh` with `403 passed` (Dec 5, 2026, on an Apple M4 laptop:
  2 min 16 s for the build, under a minute for the tests). The build also
  writes its log to `../docker_build.log`, one folder above this one and
  outside its `.gitignore`, so leave that file out of commits
- Run both notebooks in the container, from the host (needs `pytest` there):
  `pytest test/test_docker_tukey.py`
- Part 4 of the API notebook loads a demo checkpoint that is not in the
  repository (the project commits no binary files). Its first run downloads
  the file from the team's Drive folder and checks its SHA-256
  (`tukey_policy.fetch_checkpoint()`), so that run needs the network; if the
  download fails, the error names the address and where to save the file
- The notebooks show each helper's source with `print_obj_info()`, which reads
  the address of the `origin` remote. In a clone whose `origin` was a local
  path that call failed and the notebook stopped; in a clone whose `origin`
  is the GitHub address of a fork both notebooks ran
- Regenerate a stored result in the container, e.g. the sortability report:

  ```bash
  > ./docker_cmd.sh "cd /git_root/$(git rev-parse --show-prefix) && ./tukey_results.py sortability --out results/m1/sortability.json"
  ```

  Every file's command is in the docstring of `tukey_results.py`; the
  Milestone 2 table takes about 1.5 minutes with 10 workers
- Train a small policy (smoke run: 60 behaviour-cloning, 40 decoder-RL and 10
  tool-RL updates, with an evaluation on 100 validation graphs after each
  phase; 100-229 s measured on a 14-core Apple-silicon laptop, depending on
  its other load):

  ```bash
  > ./docker_cmd.sh "cd /git_root/$(git rev-parse --show-prefix) && python tukey_train.py --preset spike --dst_dir tmp.spike_s0 --seed 0"
  ```

  A full Milestone 3 run of one seed took about 100 minutes: behaviour cloning
  (`tukey_train.py --preset m3_bc`, 24 minutes), then the main recipe from its
  checkpoint (`--preset m3_main --init_checkpoint <BC checkpoint>`, 78
  minutes); the stored results in `results/m3/` come from five seeds
- Train a small policy with the curriculum (Milestone 4: all four phases with
  few updates, evaluation switched off because the Milestone 4 presets
  evaluate on `V_m4_s4`, whose manifest is not in the repository; 158-209 s
  measured on the same laptop, 166 s on a 10-core Apple M4 laptop):

  ```bash
  > ./docker_cmd.sh "cd /git_root/$(git rev-parse --show-prefix) && python tukey_train.py --preset m4_curriculum --dst_dir tmp.curriculum_s0 --seed 0 --set phases=ABCD --set bc_iters=60 --set dec_iters=40 --set tool_iters=10 --set refresh_iters=20 --set eval_set=V_main --set eval_graphs=0 --set final_eval_graphs=0 --set eval_every=0"
  ```

  In `tmp.curriculum_s0/train_log.jsonl` every phase moves through the four
  stages (`task`: `curriculum_1` to `curriculum_4`, for 10%, 15%, 25% and 50%
  of its updates)
- The commands of `tukey_eval_m4.py` (Milestone 4), and what a clean clone
  can run:

  | Command | From a clean clone |
  | :--- | :--- |
  | `m4_policy`, `m4_methods` | Yes on `V_m4_conf_hidden_a`, the one Milestone 4 suite whose manifest is here (`m4_policy` with the Milestone 3 checkpoint); the stored records need the other 21 manifests and the October policies, which are not in the repository |
  | `m4_report`, `tool_shares`, `reversible_orientation` | Yes, on outputs of the two commands above; `results/m4/confirmatory_report.json` came from the sealed suites and is not re-run |
  | `real_data --mode calibration` | Yes with a plan whose three arms name a checkpoint that is here, e.g. the Milestone 3 one; the frozen plan names the October policies |
  | `real_data --mode final` | No: it runs only inside the frozen confirmatory run, on the sealed `T_sachs_matched` |

## Other CPUs

- Every stored result and every manifest hash was produced on Apple silicon,
  in the `linux/arm64` container
- On another machine type (Intel or AMD) the generator draws the same graphs,
  but the last bits of the data depend on the CPU's math kernels, so a few
  instances hash differently; there `check_instance()` in `tukey_sets.py`
  warns once per process and goes on (and warns again if most instances
  differ, which would mean a changed generator; each worker process of a
  parallel run counts on its own), and the one test that compares bit-level
  hashes is skipped
- `rel_sort_regress` breaks the ties of its count by variable index, so equal
  counts give the same order on every CPU
- Measured under x86-64 emulation on Nov 14, 2026 (the run on a real Intel
  machine is the next bullet; no AMD machine has been tried):
  - Hashes: 129 of the 4,800 instances of the 22 open sets differ; in 118 the
    data agree to 1e-12 and a value crosses a rounding boundary of the hash;
    in 11, all in the pgmpy family (sets `V_m2_G` and `B_m2_G`), the sample
    itself differs, because pgmpy's own sampler depends on the CPU
  - Milestone 2 table (`tukey_results.py m2_table`): 859 of its 52,000
    per-graph scores and structural distances differ from the stored ones;
    780 belong to `var_sort_regress`, which on standardized data orders the
    variables by rounding noise (its setting means move by at most 0.008),
    and 79 to the other methods, all on the 5 pgmpy graphs of setting `G`
    with a different sample; every other value is equal
  - Milestone 3 (`tukey_eval.py method_on_set` for the scripted rule, and
    the final evaluation of the seed-0 policy, each on the 600 graphs of
    `V_main`): every structural distance and call count equals the stored
    one, and the scores agree to 1e-14
  - Milestone 4: all tests pass with the one skipped (263 passed); the 400
    graphs of its two manifests hash as on Apple silicon, and the Milestone 4
    parts of both notebooks, run in-process, print the same text
- Measured on a real Intel machine on Nov 27, 2026 (Intel Core i9-14900HX,
  Windows 11 with WSL2, Docker Desktop; commit `795932e`):
  - Tests: 393 passed and 1 skipped (the bit-level hash test), with no hash
    warning
  - Notebooks: both stopped at startup inside the container on git's
    ownership check (`detected dubious ownership` for `/git_root`: the
    container runs as root and the WSL clone belongs to the user); with
    `safe.directory` set for `/git_root` and `/git_root/helpers_root` both
    ran, and their text output equals the tracked notebooks apart from
    source links and the last digits of two numbers
  - Sortability (`tukey_results.py sortability`): 85 values differ from
    `results/m1/sortability.json`, the largest by 1.10; 77 belong to
    `var_sort_regress` on standardized data and 8 to the empirical
    relatives-sortability of `pgmpy_lg`, for the two reasons above; no
    conclusion changes
  - Smoke training (`--preset spike`, seed 0): start -1.000, after_A
    -0.518, after_B -0.474, after_C -0.475, against -1.000, -0.519, -0.493
    and -0.486 on Apple silicon on Nov 21; the rule scores -0.413 on both

## Preliminary Results

- Milestone 3, stored in `results/m3/` and shown in the example notebook
  (Part 3); see also [`docs/07-progress.md`](docs/07-progress.md)
- On 600 sealed synthetic graphs (5 seeds) the trained policy beats the scripted
  rule: score -0.275 vs -0.413 (+0.138, 95% CI [0.125, 0.151]); structural
  distance 4.25 vs 5.86
  - This comparison cannot be repeated from this repository: the 15 trained
    policies of the run are not committed, and the freeze record
    (`results/m3/FREEZE.json`) names a commit and a Docker image of the local
    runs of Oct 13. What can be checked here: the four committed frozen
    inputs (the two manifests, the plan, the matched budgets) have the
    recorded hashes, and the primary comparison, interval and seed count
    included, follows from the per-seed values in
    `results/m3/confirmatory.primary_per_seed.json` (a test recomputes it).
    The secondary comparisons need the run's full per-graph file (1.4 MB),
    which is not committed
  - `results/m3/confirmatory.json` has no `comparator_seeds` field: it was
    written before a trained comparator was paired seed by seed
    (`_comparator()`), so its intervals against behaviour cloning and the
    no-tool decoder hold those five policies fixed. Cell 3.1 of the example
    notebook reports how little the pairing moves them, computed from the
    per-graph file that is not committed
  - Scope of the statistics: the 95% intervals of the comparisons resample the
    five training seeds and the graphs. The Wilcoxon p-values and the
    per-noise-family intervals in the same file average the five policies
    first, so they describe these five policies, not another training run,
    and a signed-rank test is not a test of the mean difference
- On the same graphs GES (-0.211) and DirectLiNGAM (-0.184) beat the policy;
  PC is 0.021 behind it on the score (95% CI [0.004, 0.038]), with no
  resolved difference in structural distance (+0.035, 95% CI [-0.190, 0.258])
- On the prototype's own setting (`T_proto`, 200 sealed graphs) the gain over
  the rule is smaller, +0.031 (95% CI [0.017, 0.044]); there is no resolved
  difference from the tuned rule (-0.005, [-0.018, 0.008]) or from scripted+
  (+0.004, [-0.010, 0.019]), and DirectLiNGAM is 0.149 ahead
- A decoder-only control recovers the gain on 600 validation graphs: keeping
  the cloned tool head and training only the decoder gives +0.137 [0.124, 0.150]
  over the rule, against +0.141 [0.128, 0.154] for the full recipe; a gain from
  learned test selection is not shown (`results/m3/dev_bd.json`)
- Milestone 4, stored in `results/m4/`, shown in the example notebook (Part
  4) and discussed in [`docs/05-sim-to-real.md`](docs/05-sim-to-real.md):
  - On 22 sealed suites the policies score above the rule on 17-18 of the 19
    with a score and below GES on 15-16; the curriculum is ahead of no
    curriculum on 9 (+0.024 on the main suite), not distinguishable on 8 and
    behind on 2
  - No variance shortcut, sort-by-relatives shortcut or fixed tool order was
    found
  - On real protein data (Sachs et al. 2005) every method scores low:
    skeleton F1 0.53 for the Milestone 3 policy, 0.52 for GES, DirectLiNGAM
    and the rule, 0.58 for PC, against 0.71-0.87 on simulated graphs of the
    same size

## Open Questions

- Does learned test selection help anywhere? On the main task's validation
  graphs the decoder alone recovers the gain, and the policy rarely calls the
  direction test (0.0007 calls per graph)
- Why do GES and DirectLiNGAM stay ahead?
- Messy data (missing values, drift, mixed types; spec Question 2): tested
  only on synthetic corruptions in a local study that is not delivered
  (`PR_X2` was removed from the plan); real messy data untested
- Human-level discovery without heuristics (spec Question 3): not shown
- Scoring Gaussian data against its equivalence class and hidden confounders
  against a PAG need the reviewers' agreement
  ([`D1`, `D2`](docs/03-decisions.md))

## Related Work

- One paragraph per entry, with what Tukey takes from it or does differently:
  [`docs/06-related-work.md`](docs/06-related-work.md)
- In this repo: [#506](https://github.com/gpsaggese/gpsaggese.github.io/issues/506),
  the prototype [#527](https://github.com/gpsaggese/gpsaggese.github.io/pull/527),
  the PC/GES benchmark [#587](https://github.com/gpsaggese/gpsaggese.github.io/pull/587)
  and the [paper draft](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/papers/RL_for_Automated_EDA/paper.md)
- RL for causal discovery: [Zhu et al. 2019](https://arxiv.org/abs/1906.04477)
- Amortized causal discovery: [Lorch et al. 2022 (AVICI)](https://arxiv.org/abs/2205.12934)
- RL for causal experiment design: [Annadani et al. 2024 (CAASL)](https://arxiv.org/abs/2405.16718)
- Shortcuts in simulated benchmarks: [Reisach et al. 2021](https://arxiv.org/abs/2102.13647)
- Agentic causal discovery: [Ma et al. 2026](https://arxiv.org/abs/2610.22846)

## Paper

- Source: [`paper/paper.tex`](paper/paper.tex) and one `.tex` file per
  section; the style and the `Makefile` are the ones of `papers/template`
- Written: the abstract and all nine sections. Rayhan wrote the abstract and
  Sections 2, 3, 4, 8 and 9, Ronak Sections 1 and 5, Sai Sections 6 and 7;
  each file names its author
- The PDF is not committed. Build it from the repository root, with Docker
  running and the `helpers` submodule initialized as in the Quick Start:

  ```bash
  > export PYTHONPATH=$PWD/helpers_root
  > export CSFY_DOCKER_ENGINE=docker
  > make -C class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA/paper RUN_LATEX_ACTIONS="--skip_action open_pdf"
  ```

- On a clean tree run the `make` line twice (the second time with `-B`): the
  first run leaves the citations and the cross-references undefined
- Without the first `export` the build stops with
  `No module named 'helpers'`. Without the second one, on a Mac, it stops with
  `Docker engine is not running`. Without `RUN_LATEX_ACTIONS` the script also
  tries to open the PDF in a viewer, and `make` ends with an error where that
  fails, although the PDF is written
- Built on Dec 7, 2026, on a Mac: 10 pages, no undefined reference. That Mac
  runs macOS 27, which the `helpers` submodule does not know yet: the command
  above stops there with `ValueError: Invalid host_os_version='27.2.0'`
  (`helpers/hserver.py`). The PDF was built with the reported Darwin release
  set to 25.0.0 for `run_latex.py`; the script, the `Makefile` and the LaTeX
  container were unchanged

## Docs

- [Index](docs/README.md), [paper](paper/paper.tex), [plan](docs/04-plan.md),
  [decisions](docs/03-decisions.md), [progress](docs/07-progress.md),
  [Milestone 4 report](docs/05-sim-to-real.md),
  [the spec's questions answered](docs/02-spec-answers.md),
  [related work](docs/06-related-work.md),
  [how we work](docs/08-how_we_work.md),
  [plain-language overview](docs/01-overview.md),
  [blog, part 1](docs/09-blog-part1.md),
  [blog, part 2](docs/10-blog-part2.md), [checks](checks/)
