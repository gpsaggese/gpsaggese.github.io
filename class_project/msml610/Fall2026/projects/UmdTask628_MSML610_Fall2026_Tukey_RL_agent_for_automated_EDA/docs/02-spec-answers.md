# The Spec's Questions, Key Examples and Milestones

- The professor's
  [spec](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/in_progress.RL_for_auto_EDA.md)
  has three questions, three key examples and four milestones. This page
  answers each one and links to the files, sections and notebook cells that
  back it up
- All figures come from saved results. We did not rerun any experiments for
  this page. "Not shown" and "not tested" mean the repo has no evidence for
  that claim
- In notebook references, "example" is `tukey.example.ipynb` and "API" is
  `tukey.API.ipynb`

## Questions

| Item | The project's answer | Evidence |
| :--- | :--- | :--- |
| Q1. What is the right verifiable reward for structure discovery, when ground truth exists only for synthetic data? | The training reward is -0.5 x (SHD to the target / true edges) - 0.5 x (shortfall of held-out prediction). The target should be whatever the data can actually identify, which could be a DAG, an equivalence class or a PAG. Training on prediction alone does badly: -0.952, with SHD 16.8 against the rule's 5.9. Training on structure alone gains +0.138 over the rule, against +0.141 for the full reward (not tested). Real data has no known true graph to score against, so the only measure available there is held-out log-likelihood gain. The scoring targets are a proposal and have not been agreed on | `docs/03-decisions.md` `D1`, `D2`, `D3`; example Cell 3.4 (`results/m3/dev_lam0.json`, `dev_lam1.json`, `dev_main.json`); example Cell 4.6 and API Cell 5.3 (label-free measures) |
| Q2. Does a policy trained on synthetic graphs transfer to real, messy data (mixed types, missing values, drift)? | The Sachs results partly cover real data. Skeleton F1 is 0.71-0.87 on simulated graphs of the same size but drops to 0.45-0.58 on Sachs, and no method does well there. Messy data is not tested. The synthetic-corruption experiment was run locally but never delivered (`PR_X2` removed) | `docs/05-sim-to-real.md`, "Real Data and the Two Reference Graphs" and "Scope"; example Cells 4.6, 4.7 (`results/m4/real_final.json`); README, "Open Questions" |
| Q3. Can RLVR on synthetic graphs give an agent comparable to a human data scientist, without hand-crafted heuristics? | Not shown. The policy started as a copy of the prototype's scripted heuristic and then beat it by +0.138. It scores -0.275, which is still behind GES (-0.211) and DirectLiNGAM (-0.184). There is no comparison with a person either, and the experiments do not show that learned test selection improves the result | README, "Preliminary Results" and "Open Questions"; `docs/03-decisions.md` `D8`; example Cells 3.1, 3.4 (`results/m3/confirmatory.json`, `dev_bd.json`) |

## Key Examples

| Item | The project's answer | Evidence |
| :--- | :--- | :--- |
| 1. Linear-Gaussian recovery: on a `pgmpy` linear-Gaussian DAG, the agent recovers edges and directions with regressions | Linear-Gaussian data can't identify every edge direction, so results only count "directions where identifiable" and use the CPDAG as the reference. Among the non-learned methods, GES and PC lead on Gaussian data, and GES is first on the `pgmpy` graphs. The policies score 0.035-0.051 lower on the `pgmpy` suite than on the main suite. On Gaussian edges where direction can't be identified, the policies match sort-by-relatives 0.52-0.54 of the time. Every interval includes 0.5 | `docs/03-decisions.md` `D1`; example Cells 2.1, 2.2 (settings `B`, `G`; `results/m2/table_summary.json`), 4.1 and 4.3; `docs/05-sim-to-real.md`, criteria 2 and 4 |
| 2. Confounded features: a hidden confounder makes two unrelated variables correlate, and the agent must use conditional independence tests to avoid a false edge | There are two cases. When U is observed, every policy tests T1 and T2 given U on every graph, and after that it rarely keeps a T1-T2 edge (0.09, 0.01 and 0.00 of graphs). When U is hidden, no test on the observed variables can remove the edge, so scoring uses a PAG. All the DAG agents keep the pair adjacent (0.95-1.00), but they have to pick a direction. FCI also keeps the pair connected and leaves it unoriented | `docs/03-decisions.md` `D2`; example Cell 4.5; API Cell 5.2; `docs/05-sim-to-real.md`, "Confounders (Criterion 6)" |
| 3. Overfitting to tool-call patterns: a policy runs the same fixed sequence of tests whatever the data, and fails on other topologies | Not found. A predictor that only sees the step index gets 77-78% of tool calls right, well below the 90% line that would mean a fixed order. 86-91% of call sequences are different from each other, but independence tests make up 80-82% of all calls, and that helps explain the prediction rate. On other topologies, chain graphs cost the policies only -0.01 to -0.05, but on chains the rule beats every policy | example Cell 4.4; `docs/05-sim-to-real.md`, "Failure Modes", criterion 5, and "What Generalizes" |

## Milestones

| Item | The project's answer | Evidence |
| :--- | :--- | :--- |
| M1. Synthetic environment: random graphs, data split into train and test, an environment that keeps the true graph for scoring | Built and merged in #962. The environment has 13 generator families, separate train and test splits, and standardization using training statistics. The agent sees its test results but not the graph or the test rows. Raw simulated data can leak causal order through variance: var-sortability is 0.73-1.00 in the other families and 0.49 for iSCM. Standardization brings it down to 0.50 | `tukey_env.py`, `tukey_sets.py`; README, "From `PR_B1`"; example Cell 1.3 (`results/m1/sortability.json`); `test/test_tukey_leaks.py`; `docs/03-decisions.md` `D4` |
| M2. Tool-use baseline: the toolbox, a scripted agent, and a scoring pipeline (SHD plus out-of-sample prediction) | Built and merged in #962. It has the tools, the scoring system, an agent that runs the prototype's rule, and the PC, GES, FCI, DirectLiNGAM and sort-and-regress baselines. The rule-based agent matches the prototype to within 0.1 SHD, but the classical methods do better on the main task | `tukey_tools.py`, `tukey_scripted.py`, `tukey_scoring.py`, `tukey_baselines.py`; example Cells 2.1, 2.2; `results/m2/proto_check.json`, `table_summary.json` |
| M3. RLVR training loop: a trained policy that beats the scripted baseline on held-out synthetic graphs | Target met on 600 sealed graphs with 5 seeds. The policy scores -0.275 against the rule's -0.413, a gain of +0.138 (95% CI [0.125, 0.151]). SHD also drops from 5.86 to 4.25. GES and DirectLiNGAM are still ahead. On the prototype's original setting the gain is only +0.031. Training only the decoder gives +0.137, almost the full system's +0.141, so a gain from learned test selection is not shown | example Cells 3.1-3.4; `results/m3/confirmatory.json`, `dev_bd.json`, `dev_main.json`; README, "Preliminary Results"; `checks/check_m3.py` |
| M4. Generalization and sim-to-real: a curriculum over graph size, edge density and noise, transfer to real data, and a report on the gap and the failure modes | Delivered as saved results and a report. The curriculum changes graph size and density and switches noise families across four stages. Compared with training without a curriculum, it wins on 9 of the 19 scored suites (+0.024 on the main suite), shows no clear difference on 8, and loses on 2. The separate noise-level study was run locally but not delivered. We found no shortcut through variance, sort-by-relatives or a fixed tool order. The real datasets are Sachs and diabetes | `docs/05-sim-to-real.md`; `curriculum_config()` in `tukey_sets.py`; example Cells 4.1-4.7; `results/m4/confirmatory_report.json`, `real_final.json`; `docs/03-decisions.md` `D10` |

## What the Project Does Not Answer

- Spec Question 2, messy data: missing values, drift and mixed types were not
  tested on real datasets or in any delivered experiment
- Spec Question 3: the project does not show human-level discovery without
  heuristics
- Milestone 4, noise: the curriculum changes the noise family, not the noise
  level, and the noise-level study was not delivered
- The scoring targets of `D1` and `D2` are proposals that wait for the
  reviewers' answer
