# Related Work

- The spec's first next step is "Look for related research". This page covers
  each item in the README's "Related Work" (four in this repository, five
  papers), plus the two sortability papers cited in `tukey_sortability.py`
- For each one, it says what the work does and how Tukey differs from it or
  uses it. Paper descriptions only use what the arXiv page says, or the full
  text where the entry says so
- Papers are listed by year, first author, title and link, newest first

## In This Repository

### #506: RL Agents for EDA and ML

- [Issue #506](https://github.com/gpsaggese/gpsaggese.github.io/issues/506) is
  the planning issue for the research track. It has a checklist and progress
  notes with ETAs, including finding a benchmark and building a prototype loop
  that creates a random ground-truth graph and generates data from it
- Tukey is one project in this track. Its issue
  [#628](https://github.com/gpsaggese/gpsaggese.github.io/issues/628)
  implements the spec's four milestones

### #527: The Prototype

- [PR #527](https://github.com/gpsaggese/gpsaggese.github.io/pull/527), "RL
  auto-EDA prototype (#506)", merged Aug 14, 2026. It builds a random
  ground-truth DAG with LiNGAM data. An LLM agent does the EDA and writes a
  graph, which is scored with SHD. The `--simulate` flag skips the agent and
  runs a scripted heuristic instead
  (`research/agentic_data_science/RL_for_auto_EDA_prototype.py`)
- Tukey uses this heuristic as its baseline. `tukey_scripted.py` imports the
  prototype's `simulate_agent_output()` and reproduces its numbers within 0.1
  SHD (`results/m2/proto_check.json`). The trained policy starts by cloning it
  ([`D5`](03-decisions.md), [`D8`](03-decisions.md))

### #587: The PC and GES Benchmark

- [PR #587](https://github.com/gpsaggese/gpsaggese.github.io/pull/587),
  "Benchmark harness for RL auto-EDA (#506)", merged Oct 14, 2026. It runs a
  scripted baseline against PC and GES on `pgmpy` linear-Gaussian graphs. SHD
  uses the CPDAG by default, with an option to use the DAG
- Tukey uses the same target for linear-Gaussian data ([`D1`](03-decisions.md))
  and widens the comparison to 13 methods in 10 settings (example notebook,
  Cells 2.1 and 2.2)

### The Paper Draft

- [`papers/RL_for_Automated_EDA/paper.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/papers/RL_for_Automated_EDA/paper.md):
  the draft proposes training the EDA agent with verifiable rewards on random
  graphical models. It describes an environment, a toolbox and a reward, and
  walks through two hand-traced examples: linear-Gaussian recovery and a
  spurious edge caused by an unmeasured confounder. Its "Discussion and
  Limitations" section says nothing has been implemented or measured
- Tukey builds this framework and measures it. That includes the environment,
  toolbox, reward, trained policy and the saved results of all four milestones

## Papers

### 2026, Ma et al., "Benchmarking and Enhancing Agentic Causal Discovery"

- [arXiv 2610.22846](https://arxiv.org/abs/2610.22846) (P. Ma, R. Ding, S.
  Wang): the paper asks whether LLM agents do more than pick and run a causal
  discovery algorithm. It introduces a benchmark of anonymous simulated
  datasets and separates the gain from choosing a better algorithm from the
  gain from looking more closely at the data. Of the two stronger agents, one
  beats the best chosen algorithm on all six families. For the other, the
  abstract only reports a gain on the hardest family
- Tukey's agent is not an LLM. It is a small policy trained with reinforcement
  learning. The paper's question is close to Tukey's open one: does the gain
  come from choosing tests, or from the final step that builds the graph? That
  is what the decoder-only control tests (README "Preliminary Results")

### 2026, Reisach et al., "A Topological Sorting Criterion for Random Causal Directed Acyclic Graphs"

- [arXiv 2605.06288](https://arxiv.org/abs/2605.06288) (A. G. Reisach, A.
  Chambaz, G. Blanchard, S. Weichwald; v1 May 7, 2026, v2 Nov 15, 2026): the
  paper orders the variables of a random DAG by their number of relatives,
  meaning the descendants of their ancestors. Its sortability counts each edge
  once, with ties scored as 1/2. Algorithm 1, "Estimating an ordering by the
  number of relatives", estimates that number by counting sample correlations
  above a threshold. Definitions checked in the full text (v1 and v2)
- Tukey uses it in three places: the relatives-sortability of the simulated
  data (example notebook, Cell 1.3, and `results/m1/sortability.json`: over the
  13 random-graph settings, 0.69 to 0.82 with the true number of relatives and
  0.67 to 0.78 with the estimated number), the sort-by-relatives baseline
  (`rel_sort_regress`), and the Milestone 4 shortcut check (criterion 4,
  [`05-sim-to-real.md`](05-sim-to-real.md)). The code and Cell 1.3 cite the
  measure as Eq. 4 in v1 and Eq. 3 in v2

### 2024, Annadani et al., "Amortized Active Causal Induction with Deep Reinforcement Learning"

- [arXiv 2405.16718](https://arxiv.org/abs/2405.16718) (Y. Annadani, P. Tigas,
  S. Bauer, A. Foster): CAASL is a transformer policy trained with
  reinforcement learning on a simulator to choose interventions adaptively. Its
  reward measures how close the true graph is to a posterior inferred from the
  collected data. The paper reports better graph estimates than other
  strategies and generalization to new settings and higher dimensions
- Tukey also trains a policy with reinforcement learning on simulated graphs.
  Its actions are statistical tests on observational rows, not interventions,
  and its reward scores the output graph directly

### 2023, Reisach et al., "A Scale-Invariant Sorting Criterion to Find a Causal Order in Additive Noise Models"

- [arXiv 2303.18211](https://arxiv.org/abs/2303.18211) (A. G. Reisach, M. Tami,
  C. Seiler, A. Chambaz, S. Weichwald; NeurIPS 2023): the paper defines
  R2-sortability: how well the causal order matches the order of each
  variable's R2 when regressed on all the other variables. Unlike
  var-sortability, it does not change when the data are rescaled. Its
  sortability counts, for each path length, the pairs joined by a directed path
  of that length. Definition checked in the full text (v2)
- Tukey reports R2-sortability next to var-sortability for every generator
  family (example notebook, Cell 1.3, `results/m1/sortability.json`), using
  this paper's path definition

### 2022, Lorch et al., "Amortized Inference for Causal Structure Learning"

- [arXiv 2205.12934](https://arxiv.org/abs/2205.12934) (L. Lorch, S. Sussex, J.
  Rothfuss, A. Krause, B. Schölkopf; NeurIPS 2022): AVICI is a model trained
  only on simulated data to predict causal structure directly from a dataset,
  with no score function and no graph search. The paper reports generalization
  under distribution shift and to larger graphs
- Tukey is also trained only on simulated graphs. It builds its graph through a
  budget of statistical tests and is trained with policy gradients on a
  verifiable score. AVICI was listed in #628 as a reference method and then
  dropped because it was never implemented ([`D9`](03-decisions.md))

### 2021, Reisach et al., "Beware of the Simulated DAG! Causal Discovery Benchmarks May Be Easy To Game"

- [arXiv 2102.13647](https://arxiv.org/abs/2102.13647) (A. G. Reisach, C.
  Seiler, S. Weichwald; NeurIPS 2021): the paper shows that in commonly
  simulated additive noise models, marginal variance tends to grow along the
  causal order (var-sortability). This explains the strong results of some
  methods, and on standardized data those methods fail
- Tukey measures the same leak in its generators (var-sortability on raw data:
  0.73-1.00 in every family except iSCM, which has 0.49;
  `results/m1/sortability.json`) and standardizes every column using training
  statistics ([`D4`](03-decisions.md)). In Milestone 4 it checks that a policy
  trained on raw equal-variance data does not use the variance tool
  (criterion 3)

### 2019, Zhu et al., "Causal Discovery with Reinforcement Learning"

- [arXiv 1906.04477](https://arxiv.org/abs/1906.04477) (S. Zhu, I. Ng, Z. Chen;
  ICLR 2020): the paper uses reinforcement learning to search over DAGs for one
  dataset. An encoder-decoder generates graphs. The reward is a score function
  plus acyclicity penalties, and the output is the best graph seen during the
  search
- Tukey trains one policy on many random graphs and then runs it on a new table
  with no new search. Its reward is the distance to the known true graph plus
  held-out prediction, which exists only for simulated data
