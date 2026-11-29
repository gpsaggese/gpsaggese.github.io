# Tukey: An RL Agent for Automated EDA

- MSML610 Fall 2026 research project, issue
  [#628](https://github.com/gpsaggese/gpsaggese.github.io/issues/628)
- Team: Rayhan Patel (@Rayhanpatel), Ronak Vimal (@Kytamnh), Sai Katupilla
  (@Anirudh-Ka)
- [Spec](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/in_progress.RL_for_auto_EDA.md)

## What Tukey Does

- An agent gets a data table and must recover the causal graph that generated it
- It calls statistical tools on the training rows (independence tests,
  regressions, direction tests, mutual information), then emits a graph
- Training data come from random causal graphs, so every answer is scored
  exactly: structural distance to the true graph plus prediction on held-out rows
- A policy, a tool chooser and a graph decoder, is trained with behaviour
  cloning of the prototype's scripted rule and then REINFORCE on that score
  (Milestone 3)

## Status

- A first version of all four milestones is built locally; its last full check
  was on Oct 16 (fresh clone: 371 tests passed, both notebooks ran). Milestones
  1-2 are merged (`PR_B1`, #962, 169 tests); this PR adds Milestone 3, rechecked
  on Nov 28 and 29 after a rebase onto the current master (349 tests, both
  notebooks, a smoke training of about 2 minutes), with `helpers` at the commit
  that master pins (`63bb4dc8`)
- We submit it one milestone per PR; each code PR reruns the full tests and the
  Docker build. This replaces
  [#629](https://github.com/gpsaggese/gpsaggese.github.io/pull/629) (one 93-file PR)
- The research is not finished: see the open questions below
- Plan: [`docs/04-plan.md`](docs/04-plan.md)

## In This PR: Milestone 3

| File | What it does |
| :--- | :--- |
| `tukey_features.py` | What a policy reads: node, pair and global features built only from the agent's evidence |
| `tukey_policy.py` | The policy: a tool chooser over the legal calls plus STOP, and a decoder that samples a causal order, then the edges along it |
| `tukey_rollout.py` | Plays episodes with a policy through the same `Evidence` the scripted agent uses |
| `tukey_rl.py` | The training losses: behaviour cloning (A), decoder RL with a leave-one-out baseline (B), tool REINFORCE with optional shaping (C) |
| `tukey_train.py` | Training runs: one preset per Milestone 3 variant, and `spike`, a smoke run of a few minutes; the Milestone 4 and noise-study presets are defined here too, but need sets that arrive with `PR_G1` |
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
| `tukey_utils.py`, `tukey.API.*`, `tukey.example.*` | Notebook helpers and the two notebooks (Milestones 1-3: the API notebook's Part 4 and the example notebook's Part 3 come with this PR) |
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
- Measured under x86-64 emulation on Nov 14, 2026 (not yet on a real Intel or
  AMD machine):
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
- From local runs of Milestone 4, not from this PR (its files arrive with
  `PR_G2`): on real protein data (Sachs et al. 2005) every method scores low:
  skeleton F1 0.53 for the policy, 0.52 for GES, DirectLiNGAM and the rule,
  0.58 for PC

## Open Questions

- Does learned test selection help anywhere? On the main task's validation
  graphs the decoder alone recovers the gain, and the policy rarely calls the
  direction test (0.0007 calls per graph)
- Why do GES and DirectLiNGAM stay ahead?
- Messy data (missing values, drift, mixed types; spec Question 2): tested on
  synthetic corruptions only (arrives with a later PR); real messy data untested
- Human-level discovery without heuristics (spec Question 3): not shown
- Scoring Gaussian data against its equivalence class and hidden confounders
  against a PAG need the reviewers' agreement
  ([`D1`, `D2`](docs/03-decisions.md))

## Related Work

- In this repo: [#506](https://github.com/gpsaggese/gpsaggese.github.io/issues/506),
  the prototype [#527](https://github.com/gpsaggese/gpsaggese.github.io/pull/527),
  the PC/GES benchmark [#587](https://github.com/gpsaggese/gpsaggese.github.io/pull/587)
  and the [paper draft](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/papers/RL_for_Automated_EDA/paper.md)
- RL for causal discovery: [Zhu et al. 2019](https://arxiv.org/abs/1906.04477)
- Amortized causal discovery: [Lorch et al. 2022 (AVICI)](https://arxiv.org/abs/2205.12934)
- RL for causal experiment design: [Annadani et al. 2024 (CAASL)](https://arxiv.org/abs/2405.16718)
- Shortcuts in simulated benchmarks: [Reisach et al. 2021](https://arxiv.org/abs/2102.13647)
- Agentic causal discovery: [Ma et al. 2026](https://arxiv.org/abs/2610.22846)

## Docs

- [Index](docs/README.md), [plan](docs/04-plan.md),
  [decisions](docs/03-decisions.md), [progress](docs/07-progress.md),
  [how we work](docs/08-how_we_work.md)
