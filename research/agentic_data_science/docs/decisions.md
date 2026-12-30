# Agentic Data Science Decisions

## Process

### D-1. Build on what exists; every PR ships something that runs

- **Decision**: each PR starts from an artifact already in the repo and ends in
  code that runs, not in another plan
- **Why**: the project had many plans and surveys and little code that ran; work
  kept restarting from scratch
- **Alternatives**: more scoping docs before building
- **Status**: accepted

### D-2. One plan, in the format of the planning guide

- **Decision**: `docs/plan.md` replaces `../track_plan.md`; the project keeps
  `plan.md`, `progress.md`, `decisions.md`, and `how_we_work.md`
- **Why**: `docs/planning/all.plan_work.how_to_guide.md` asks for one plan,
  because two plans drift apart (issue #880)
- **Alternatives**: keep `track_plan.md` next to a new plan
- **Status**: accepted

## Bake-off

### D-3. The Bake-off lives in `research/agentic_data_science/bakeoff/`

- **Decision**: move the harness from `tutorials/agentic_eda/bakeoff/` to this
  repo, next to `schema_agent/`, keeping its conventions (absolute imports,
  `_parse()`/`_main()`, `hunitest` tests)
- **Why**: `gpsaggese/tutorials` was archived after `#706` merged, so it takes no
  new PRs; most entrants already live in this repo
- **Alternatives**: keep it in `tutorials` (no longer possible)
- **Status**: accepted

### D-4. Offline samples by default; never fake real data

- **Decision**: `Dataset.load()` returns a small, deterministic, synthetic sample
  with the real schema; `load(real=True)` reads a cached CSV or a real loader and
  otherwise raises, naming the source
- **Why**: the harness and its tests run with no network access, and a run can
  never silently use fake data where real data was meant
- **Alternatives**: download the real data in every test run
- **Status**: accepted, PR `gpsaggese/tutorials#706`

## RL-for-EDA Benchmark

### D-5. Use existing causal-discovery libraries instead of a new benchmark

- **Decision**: generate graphs with `pgmpy` and run baselines with
  `causal-learn`
- **Why**: graph recovery against a known graph is a settled benchmark task, see
  `../RL_for_auto_EDA_benchmark_scoping.md`; `gCastle` was the first choice, but
  `castle.datasets` failed to import in Colab and it pulls in `torch`
- **Alternatives**: `gCastle`; a generator written from scratch
- **Status**: accepted, PR #587

### D-6. Score the CPDAG on linear-Gaussian data

- **Decision**: `shd(..., cpdag=True)` compares Markov equivalence classes by
  default
- **Why**: from observational linear-Gaussian data, edge direction is identifiable
  only up to the equivalence class, so a raw-DAG score penalizes answers that no
  method can get right
- **Alternatives**: non-Gaussian (LiNGAM) noise, where the full DAG is
  identifiable and the raw-DAG score is fair
- **Status**: proposed, waiting for GP's reading of the first worked example in
  the spec

### D-7. Leave the trained RL policy to the Tukey project

- **Decision**: this project keeps the environment, the scoring, and the
  benchmark; the trained policy is built by the Tukey class project
  (#628, PR #865), which already builds on `../RL_for_auto_EDA_prototype.py`
- **Why**: two teams building the same policy would duplicate work (D-1)
- **Alternatives**: train our own policy in parallel
- **Status**: proposed, to confirm with GP and the Tukey team

### D-8. One Bake-off with three task groups

- **Decision**: the Bake-off scores agents on three task groups with one runner
  and one scorecard: 1, questions with known answers; 2, prediction and
  robustness on real data; 3, causal structure against a known graph
- **Why**: each class project (#850, #628, #802, #673) measures one of these on
  its own; in one harness their agents meet the same tasks, and the paper can ask
  whether any agent wins across all three; each group can be given to
  different people
- **Alternatives**: keep each class project as a separate comparison
- **Status**: accepted by GP on 2026-11-29

### D-9. Develop on cheap models, run Claude when tokens are free

- **Decision**: while the setup is built, agents run on cheap or free models
  through OpenRouter and on small runs (1 task, then 10, then the full sample);
  the full runs on Claude wait for free research tokens or GP's budget
- **Update 2026-12-07**: no free Qwen or DeepSeek model was available, so the
  setup check used `nvidia/nemotron-3-ultra-550b-a55b:free`; GP is funding an
  OpenRouter key ($100) for the experiments; free-token applications in #1030
- **Why**: the full Claude runs cost about $120, and setup bugs found on 2 tasks
  are cheap to fix
- **Alternatives**: pay for the full Claude runs now
- **Status**: accepted by GP on 2026-11-30

### D-10. Three research outputs

- **Decision**: the project delivers (1) a benchmark and method for evaluating
  data-science agents, (2) a scorecard of the main agents and models with
  accuracy, cost and time, and (3) an analysis of what the agents lack, to
  guide improvements
- **Why**: each run feeds all three, and output 3 is what makes the scorecard
  useful beyond a ranking
- **Status**: agreed with GP on 2026-12-12

### D-11. Leave out DA-Code tasks that ship without data

- **Decision**: DA-Code tasks `di-text-026` and `data-sa-061` are removed from
  the sample and from every score, so DA-Code has 48 tasks
- **Why**: their folders hold only a `README.md`; no agent can answer from the
  files, and the one correct answer (a Claude Code run) came from memory
- **Alternatives**: keep them and score every agent 0; look for the data
  elsewhere (not found yet)
- **Status**: done on 2026-12-22

### D-12. Tell OpenDsStar its sandbox rules; run it on the paid Nemotron

- **Decision**: OpenDsStar's prompt lists only the libraries its sandbox has,
  says that import lines are removed (write `scipy.stats.ttest_ind`), and says
  to read every file with `load_file` because `open()` is blocked; its full
  run used the paid `nvidia/nemotron-3-ultra-550b-a55b`
- **Why**: the shared prompt promised statsmodels and sklearn, and the sandbox
  rules were not stated, so OpenDsStar lost tasks to rules it could not know;
  the free endpoint of the same model returned 404 on 2026-12-22, and the paid
  one keeps the comparison on the same model (the full run cost $2.09)
- **Alternatives**: patch OpenDsStar's sandbox (changes the agent under test);
  switch OpenDsStar to another free model (breaks the comparison)
- **Status**: done on 2026-12-22; the old-prompt runs are kept in
  `results/benchmark_runs_open_ds_star_old_prompt.jsonl`

### D-14. Correct misspelled field names in DA-Code's answer key

- **Decision**: `DACODE_KEY_FIXES` renames two misspelled fields (`Conlcusion`,
  `Agriculytural Land %`) to the names the question asks for; no answer value is
  changed
- **Why**: an answer that follows the question could never match the key, so
  every agent scored 0 on these tasks
- **Alternatives**: drop the tasks (loses two valid ones); also change keys whose
  values look wrong (we would be writing our own answers; they are reported as a
  limit of the benchmark instead)
- **Status**: decided on 2026-12-30
