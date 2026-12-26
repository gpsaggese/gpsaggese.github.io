# Tukey Decisions

- `proposed` decisions wait for the reviewers' agreement

## Problem and Scoring

### `D1` (Score against the graph the data can identify)

- **Decision**: score against the equivalence class (CPDAG) for linear-Gaussian
  data, and against the DAG where the model identifies it (non-Gaussian noise,
  equal noise variances on the raw scale, nonlinear additive noise)
- **Why**: linear-Gaussian data cannot reveal every edge direction, so Key
  Example 1 is read as "directions where identifiable"
- **Alternatives**: the true DAG everywhere (reported as a diagnostic)
- **Status**: proposed

### `D2` (Hidden confounders are scored against a PAG)

- **Decision**: an observed-confounder variant, where tests can remove the false
  edge, and a hidden-confounder variant scored against a PAG
- **Why**: conditioning on observed variables cannot remove a hidden common cause
- **Alternatives**: the DAG over the observed variables
- **Status**: proposed

### `D3` (Combine structure and prediction with `lam = 0.5`)

- **Decision**: score = -`lam` x (target SHD / true edges) - (1 - `lam`) x
  (prediction shortfall on the test rows)
- **Why**: prediction alone barely penalizes extra parents (`lam = 0` reaches an
  SHD of 16.8 against the rule's 5.9);
  structure alone (`lam = 1`) scored -0.278 against -0.274 on development
  graphs, with no significance test (results arrive with `PR_R1`)
- **Alternatives**: structure only
- **Status**: proposed

## Data

### `D4` (Standardize columns with training statistics)

- **Decision**: standardize each column with training-row statistics; keep the
  graph, the generation order and the test rows out of the agent's view
- **Why**: raw simulated data leak the causal order through variance (Reisach et
  al. 2021)
- **Alternatives**: raw data, which a variance sort solves
- **Status**: accepted

## Baselines and Evaluation

### `D5` (The prototype's rule is the baseline to beat)

- **Decision**: the prototype's threshold heuristic is the scripted baseline; PC,
  GES and DirectLiNGAM are references
- **Why**: the spec's M3 asks to beat the scripted baseline; the rule is not PC,
  so PC is reported too
- **Alternatives**: a hand-tuned rule (a secondary comparison)
- **Limits**: the tuned variants search small grids (`GRIDS` in
  `tukey_benchmark.py`) on the validation sets, and the chosen value is often
  the smallest of its grid (`scripted_plus` in 9 of the 10 settings,
  `scripted_tuned` in 5), so the Milestone 2 table reports these grids, not
  the best each method can do
- **Status**: accepted

### `D6` (The policy runs under a call budget)

- **Decision**: cap the policy's calls at the rule's median calls on 200
  validation graphs of the same size; the rule runs uncapped; classical methods
  have no tool budget
- **Why**: keeps the policy near the rule's typical effort; it is a cap, not equal
  calls or runtime
- **Alternatives**: exactly matched calls per graph
- **Status**: accepted

### `D7` (Sealed test sets are used once)

- **Decision**: create test sets once, record their hashes, evaluate once per
  registered comparison after freezing; report development results separately
- **Why**: tuning after seeing test results overstates them
- **Alternatives**: development results only
- **Status**: accepted

## Training

### `D8` (Behaviour cloning, then REINFORCE)

- **Decision**: clone the rule, then alternate REINFORCE on the decoder
  (leave-one-out baseline) and on the tool head (value baseline, KL to the clone,
  entropy bonus)
- **Why**: the spec allows REINFORCE or PPO; cloning avoids a random start
- **Alternatives**: PPO from scratch
- **Limits**: the tool head's shaped return (value baseline, terminal score
  averaged over decoder samples) showed no benefit in development: learning
  was not faster and the gradient variance was higher (example notebook,
  Cell 3.5). It stays in the main recipe because the confirmatory run was
  frozen with it
- **Status**: accepted

## Process

### `D9` (Submit one milestone per PR)

- **Decision**: one reviewed PR at a time; AVICI, listed in #628, is dropped from
  the reference methods
- **Why**: #629 (93 files) was too large to review; AVICI was never implemented
- **Alternatives**: one PR at the end
- **Status**: accepted

### `D10` (What Milestone 4 delivers, and what it leaves out)

- **Decision**: Milestone 4 brings the stored results of its October
  evaluation with the code that produced them: the curriculum against no
  curriculum, transfer to 22 suites, the shortcut, tool-order and confounder
  checks, Sachs and diabetes, and a short report
  ([`05-sim-to-real.md`](05-sim-to-real.md)); it is delivered inside the
  final PR, as one plan entry instead of `PR_G1` and `PR_G2`
- **Left out**: the noise-level study (it ran locally; its plan, manifests
  and results are not delivered, so it cannot be checked from this
  repository; its training presets and set definitions remain in
  `tukey_train.py` and `tukey_sets.py`), the messy-data extra `PR_X2`, any
  new training (including a curriculum arm that trains only the decoder),
  and a Milestone 4 checkpoint (the notebooks reuse the Milestone 3 one)
- **Why**: the sealed suites were evaluated once and cannot be re-run, so the
  results are ported and re-checked, not re-made; one PR fewer saves a review
  round before the final submission
- **Alternatives**: new Milestone 4 experiments (no time, and nothing new
  could be confirmed on unused sealed graphs); stored results and a report
  without code (a reviewer could not re-check a number)
- **Status**: proposed
