# Agentic Data Science Progress

Running record of the project: updated with every run and PR. The plan and the
three research outputs are in `plan.md`.

## Status

| Milestone                                     | Target date | Status      | PR                                    |
| :-------------------------------------------- | :---------- | :---------- | :------------------------------------ |
| `v0.1`: two harnesses run end to end          | -           | done        | #527, #587, `gpsaggese/tutorials#706` |
| `v0.2`: Milestone 1, comparison of DS agents  | 2026-12-19  | in progress | #941, #955, #1009, #1055, #1057, #1097, #1099 |
| `v0.3`: task group 2, prediction and robustness | TBD       | planned     | -                                     |
| `v0.4`: task group 3, causal structure        | TBD         | planned     | -                                     |
| `v0.5`: quality of open-ended analyses        | TBD         | planned     | -                                     |
| `v1.0`: Bake-off paper and tutorial           | TBD         | planned     | -                                     |

## Built

- Bake-off harness: `../bakeoff/`, see its `README.md`
- RL-for-EDA environment, scoring, and agents: `../RL_for_auto_EDA_prototype.py`,
  design in `../RL_for_auto_EDA_prototype_design.md`
- RL-for-EDA benchmark against PC and GES: `../RL_for_auto_EDA_benchmark.py`
- Profiler agent, a future entrant: `../schema_agent/`, see its `README.md`

## Findings

1. On one 6-node graph with LiNGAM noise (seed 0), the Claude Code agent from
   `PR_R1` recovered the graph at SHD 2 (TPR 0.667, FDR 0.2, F1 0.727); the
   scripted agent got SHD 3 and a random agent about 9
   - This is a single live run, not a benchmark; its output is not committed
   - Command: `python RL_for_auto_EDA_prototype.py`, with `cc_lib` on the path
2. Measuring the direction of an edge needs a higher-order test: the Pearson
   correlation between a cause and its regression residual is zero by
   construction, while the correlation with the absolute residual is not
   - Fixing it lowered the mean SHD of the scripted agent from 4.4 to 1.8 and of
     a mock LLM agent from 9.0 to 6.2, on the prototype's test graphs
3. Mean CPDAG SHD over 10 random linear-Gaussian graphs per row (lower is better):

   | Nodes | Edges | Random | Scripted | PC   | GES  |
   | :---- | :---- | :----- | :------- | :--- | :--- |
   | 5     | 4     | 5.10   | 2.60     | 3.60 | 3.00 |
   | 6     | 6     | 7.30   | 4.90     | 4.50 | 3.50 |
   | 8     | 8     | 12.70  | 6.20     | 6.60 | 4.70 |
   | 10    | 10    | 15.90  | 6.80     | 6.10 | 7.20 |

   - The scripted agent is in the range of PC and GES, and all three beat random,
     so the reward separates good answers from bad ones
   - Command: `python research/agentic_data_science/RL_for_auto_EDA_benchmark.py`
     with `pgmpy 1.1.2` and `causal-learn`, rerun on 2026-11-07

4. Claude Code (Claude Sonnet 5) on the Milestone 1 sample, scored with each
   benchmark's own rules (95% bootstrap confidence intervals):

   | Benchmark      | Tasks | Accuracy | 95% CI | Cost ($) | Time/task (s) |
   | :------------- | :---- | :------- | :----- | :------- | :------------ |
   | DABench        | 50    | 78%      | 66-88% | 10.85    | 39            |
   | QRData         | 50    | 70%      | 56-82% | 13.13    | 88            |
   | DABstep (dev)  | 10    | 60%      | 30-90% | 3.99     | 114           |
   | DA-Code (text) | 50    | 52%      | 38-66% | 11.74    | 58            |

   - An account usage limit made 72 tasks fail instantly in the first run; the
     numbers come from the rerun of those tasks with `--retry-errors`
   - Command: `python research/agentic_data_science/bakeoff/run_benchmarks.py
     --agents claude_code`, run on 2026-11-16

5. Setup check of the three new agents on the free model
   `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`, 1 task per benchmark
   (not a comparison, only that every agent runs end to end):

   | Agent      | DABench | QRData | DA-Code       | DABStep            |
   | :--------- | :------ | :----- | :------------ | :----------------- |
   | smolagents | right   | right  | right         | right              |
   | DA-Agent   | right   | right  | right         | right              |
   | OpenDsStar | right   | right  | wrong answer  | ran out of steps   |

   - The check found four bugs, all fixed with tests: OpenDsStar had no tool to
     read files; smolagents could not read text files; QRData added "answer with
     a letter" to the 46 questions that ask for a word; OpenDsStar running out of
     steps was saved as an error
   - OpenDsStar's DA-Code miss is a data-cleaning error (numbers with thousands
     separators), the kind of failure `PR_M5` counts
   - Cost: $0; run on 2026-12-05 and 2026-12-06

6. First comparison of the three new agents (2026-12-11): 10 tasks per
   benchmark, all on the same free model
   (`openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`), priced at the paid
   rate of that model; Claude Code (Claude, Finding 4) for reference:

   | Agent       | DABench | QRData | DA-Code | DABStep | Correct        | $/task | $/correct |
   | :---------- | :------ | :----- | :------ | :------ | :------------- | :----- | :-------- |
   | smolagents  | 0.80    | 0.90   | 0.60    | 0.50    | 28/40 (0.70)   | 0.029  | 0.042     |
   | DA-Agent    | 1.00    | 0.80   | 0.50    | 0.20    | 25/40 (0.63)   | 0.012  | 0.020     |
   | OpenDsStar  | 0.70    | 0.80   | 0.30    | 0.10    | 19/40 (0.48)   | 0.015  | 0.031     |
   | Claude Code | 0.78    | 0.70   | 0.52    | 0.60    | 106/160 (0.66) | 0.25   | 0.37      |

   - smolagents is the most accurate; DA-Agent is the cheapest per correct
     answer; OpenDsStar is neither
   - DABStep separates the agents and drives the cost: smolagents uses about
     246k tokens per DABStep task against 12k on DABench
   - Claude Code costs about 10x more per correct answer, but it runs a
     different model, so agent and model are mixed; one paid model for all
     agents separates them
   - 10 tasks per benchmark is too few to rank: most 95% CIs overlap
   - Cost $0; results also on #1006

7. What the agents lack, read from the logs of Finding 6 (not yet counted;
   `PR_M5` counts them on the full sample):
   - **Messy values**: numbers with thousands separators (`26,337`) broke
     OpenDsStar's cleaning on DA-Code, so it answered the wrong country
   - **Guessing the schema**: code used columns that do not exist
     (`merchant_name` for `merchant`, `id` for `ID`) instead of reading the
     column list first
   - **Nested values**: list-valued fields in DABStep's `fees.json` (e.g. `aci`
     is `['C', 'B']`) broke `unique()` and matching
   - **Long, multi-file tasks**: DABStep needs a manual plus several files; all
     agents score lowest there and spend most tokens there
   - **Working within the environment**: OpenDsStar's code broke its own
     sandbox rules (`open`, `__import__`, `locals`, missing `re`), which ended 6
     of its 40 tasks

## Next

1. Merge #1097 (record only real errors) and #1099 (cost per task, `PR_M7`)
2. `PR_M5`: the full sample for the three agents (running), then one paid model
   for all agents, then the failure counts by category (#1006),
   on the OpenRouter key GP is funding
3. `PR_M6`: Milestone 1 paper with all four agents

## History

| Date       | Done                                                                                              |
| :--------- | :------------------------------------------------------------------------------------------------ |
| 2026-08-14 | Merged #527: RL-for-EDA prototype with the Claude Code agent and SHD scoring                      |
| 2026-08-14 | Merged #531: SOTA review and benchmark scoping for issue #506                                     |
| 2026-10-14 | Merged #587: benchmark of the scripted agent against PC and GES                                   |
| 2026-10-14 | Merged #620: track plan with the Bake-off and Meta-Dataset projects                               |
| 2026-11-07 | Merged `gpsaggese/tutorials#706`: Bake-off harness skeleton; replaces the split PRs #704 and #705 |
| 2026-11-07 | Moved the plan to `docs/plan.md` in the planning-guide format (#880); decisions D-1 to D-7        |
| 2026-11-14 | Moved the Bake-off to `research/agentic_data_science/bakeoff/` (`tutorials` archived, D-3)        |
| 2026-11-19 | Merged #941: Bake-off moved here; benchmark loaders and scorers (`PR_M1`)                         |
| 2026-11-20 | Merged #955: Milestone 1 paper draft with Claude Code results (`PR_M6`, draft)                    |
| 2026-11-27 | Merged #1008: Milestone 1 entries in the plan (`PR_M1` to `PR_M6`)                                |
| 2026-11-27 | Merged #1009: benchmark runner with Claude Code and smolagents (`PR_M2`)                          |
| 2026-11-30 | Plan agreed with GP: Milestone 1 by 2026-12-10, then task groups 2 and 3; cost per task (D-8, D-9) |
| 2026-12-01 | Opened #1030: free LLM tokens for the runs                                                        |
| 2026-12-06 | Setup check of the three new agents on a free model; four bugs fixed (Finding 5)                  |
| 2026-12-10 | Merged #1054 (plan), #1055 (DA-Agent and OpenDsStar), #1057 (QRData answer format)                |
| 2026-12-11 | GP funded an OpenRouter key ($100); 10-task comparison of the three agents (Finding 6)            |
| 2026-12-11 | Opened #1097 (record only real errors) and #1099 (cost per task, `PR_M7`)                         |
| 2026-12-12 | Research outputs agreed with GP: benchmark, scorecard, what agents lack (`plan.md`)               |

## Open Work

- #879: align on the dev process (thin env, Docker, coding rules)
- #880: this plan, the progress log, and the decisions log
- #1030: free LLM tokens for the runs
- #859: class project `Comparison_of_Data_Science_Agents`; overlaps with the Bake-off
- #865: Tukey class project; builds the trained RL policy on our prototype
