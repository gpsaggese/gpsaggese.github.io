# Trace of the Real-Data Section of the Milestone 4 Report

- Every number of the section "Real Data and the Two Reference Graphs" of
  [`docs/05-sim-to-real.md`](../docs/05-sim-to-real.md) (at commit `795932e`),
  traced to the file and key it comes from
- How each value was obtained: `checks/check_sachs.py` recomputes the Sachs
  references and agreement values from the stored graphs and the two edge
  lists, prints every other value of the table from the stored files, and
  recounts the diabetes violations from the stored split-0 graphs
- Abbreviations: `RF` is `results/m4/real_final.json`, `DV` is
  `results/post_audit/diabetes_violations.json`; "agents" are the 17 of `RF`
  (6 methods and 11 policy seeds); a range is the minimum and maximum over
  them, rounded as the report rounds
- Result: 56 numbers traced, 0 mismatches; four notes below the tables say
  where a sentence holds only in a sense it does not state

## Sachs

| Sentence | Number | File and key | Match |
| :--- | :--- | :--- | :--- |
| "Data: Sachs et al. (2005)" | 2005 | `data/README.md`, "Original study" (Science 308(5721), 2005) | Yes |
| "(853 cells, 11 proteins)" | 853 | `data/sachs/cd3cd28.csv`: 853 data rows | Yes |
| same | 11 | `data/sachs/cd3cd28.csv`: 11 columns | Yes |
| "log after a floor at 1" | 1 | `data/sachs/cd3cd28.csv`: smallest value 1.0; `data/README.md`, "Preprocessing" | Yes |
| "(0.4% of the values are at the floor)" | 0.4% | `RF` `sachs.share_at_detector_limit` = 0.00416; recount from `cd3cd28.csv` gives the same | Yes |
| "each agent's graph on split 0" | 0 | `RF` `sachs[<agent>].graph_split0` | Yes |
| "bnlearn's 17 arcs" | 17 | `data/sachs/bnlearn_arcs.csv`: 17 rows | Yes |
| "the Zenodo record's 20 directed edges" | 20 | `data/sachs/zenodo_ground_truth.csv`: 20 rows | Yes |
| "(19 pairs, ...)" | 19 | `zenodo_ground_truth.csv`: 19 unordered pairs | Yes |
| "one of them a 2-cycle" | 1 | `zenodo_ground_truth.csv`: PIP3 -> PKA and PKA -> PIP3 | Yes |
| "share 15 adjacencies" | 15 | both edge lists: 15 common pairs | Yes |
| "2 are only in bnlearn" | 2 | `bnlearn_arcs.csv`: Erk - Akt, PKC - PKA | Yes |
| "4 only in Zenodo" | 4 | `zenodo_ground_truth.csv`: PIP3 - Akt, PIP2 - PKC, PIP3 - PKA, Plcg - PKC | Yes |
| "one shared pair has opposite directions" | 1 | Plcg -> PIP3 in bnlearn, PIP3 -> Plcg in Zenodo | Yes |
| "Every agent scores SHD 15 to 17" | 15-17 | `RF` `sachs[<agent>].agreement.bnlearn.shd`: 15 (`m3_s2`) to 17 (`direct_lingam`, `ges`, `m3_s4`); see note 1 | Yes |
| "against bnlearn's 17 arcs" | 17 | `bnlearn_arcs.csv`: 17 rows | Yes |
| "the empty graph scores 17" | 17 | `RF` `sachs.empty.agreement.bnlearn.shd` = 17.0 | Yes |
| "Most agents find 6 edges" | 6 | `RF` `agreement.bnlearn.n_edges` = 6 for 12 of the 17 agents | Yes |
| "(precision 1.0)" | 1.0 | `RF` `agreement.bnlearn.skeleton_precision` = 1.0 for all 12 | Yes |
| "only 6 of its 17" | 6 | `RF` `agreement.bnlearn.n_edges` = 6, precision 1.0 | Yes |
| same | 17 | `bnlearn_arcs.csv`: 17 pairs | Yes |
| "(recall 0.35, ...)" | 0.35 | `RF` `agreement.bnlearn.skeleton_recall` = 0.353 (6 / 17) | Yes |
| "(..., F1 0.52)" | 0.52 | `RF` `agreement.bnlearn.skeleton_f1` = 0.522 | Yes |
| "and orient 1 of them correctly" | 1 | `RF` `agreement.bnlearn.orientation_accuracy` x `n_oriented_shared` = 1 for 10 of the 12; see note 2 | Yes |
| "the skeleton F1 is 0.45 to 0.58" | 0.45-0.58 | `RF` `agreement.bnlearn.skeleton_f1`: 0.455 (`no_curriculum_s1`, `_s2`) to 0.583 (`pc`, `m3_s2`) | Yes |
| "the held-out gains are 1.23-1.25 nats per sample" | 1.23-1.25 | `RF` `sachs[<agent>].gain_mean`: 1.228 to 1.250 | Yes |

## The Sim-to-Real Gap

| Sentence | Number | File and key | Match |
| :--- | :--- | :--- | :--- |
| "200 sealed simulated graphs" | 200 | `RF` `sim_matched.n_graphs` = 200, `sim_matched.set` = `T_sachs_matched`; `configs/m4_plan.json` `addenda[0]` | Yes |
| "(11 variables, ...)" | 11 | `configs/m4_plan.json` `addenda[0]`; `configs/sets/V_sachs_matched.json` `instances[*].n_nodes` | Yes |
| "(..., 17 edges, ...)" | 17 | same, `instances[*].n_edges` | Yes |
| "(..., 853 rows)" | 853 | `configs/m4_plan.json` `addenda[0]` | Yes |
| "skeleton F1 0.71 to 0.87" | 0.71-0.87 | `RF` `sim_to_real[<agent>].bnlearn.skeleton_f1.sim_mean`: 0.710 (`scripted_plus`) to 0.874 (`direct_lingam`); equal to `sim_matched.agents[<agent>].skeleton_f1` | Yes |
| "against 0.45 to 0.58 on Sachs" | 0.45-0.58 | `RF` `sim_to_real[<agent>].bnlearn.skeleton_f1.sachs`: 0.455 to 0.583 | Yes |
| "at most 2% of the simulated graphs" | 2% | `RF` `sim_to_real[<agent>].bnlearn.skeleton_f1.share_sim_at_or_below`: largest 0.020 (`scripted_plus`, `pc`) | Yes |
| "GES 0.86" | 0.86 | `RF` `sim_to_real.ges.bnlearn.skeleton_f1.sim_mean` = 0.864 | Yes |
| "DirectLiNGAM 0.87" | 0.87 | `RF` `sim_to_real.direct_lingam.bnlearn.skeleton_f1.sim_mean` = 0.874 | Yes |
| "fall to 0.52" | 0.52 | `RF` `sim_to_real.{ges,direct_lingam}.bnlearn.skeleton_f1.sachs` = 0.522; their losses (0.342, 0.353) are the two largest | Yes |
| "orientation accuracy falls from 0.62-0.81" | 0.62-0.81 | `RF` `sim_to_real[<agent>].bnlearn.orientation_accuracy.sim_mean`: 0.616 (`proto_scripted`) to 0.814 (`direct_lingam`); see note 3 | Yes |
| "to 0.00-0.29" | 0.00-0.29 | `RF` `sim_to_real[<agent>].bnlearn.orientation_accuracy.sachs`: 0.000 (`direct_lingam`) to 0.286 (`m3_s2`) | Yes |

## Diabetes

| Sentence | Number | File and key | Match |
| :--- | :--- | :--- | :--- |
| "Diabetes (Efron et al. 2004, ...)" | 2004 | `data/README.md`, "References" (Annals of Statistics 32(2), 2004) | Yes |
| "442 patients" | 442 | `data/README.md`, "Diabetes"; `sklearn.datasets.load_diabetes(scaled=False)`: 442 rows (not a results file) | Yes |
| "11 variables" | 11 | `RF` `diabetes[<agent>].graph_split0`: 11 x 11 (10 features and `y`) | Yes |
| "the held-out log-likelihood gain over 20 splits" | 20 | `RF` `n_splits` = 20 | Yes |
| "on split 0 the edges that domain knowledge rules out" | 0 | `RF` `diabetes[<agent>].graph_split0`; `DV` `evidence_status` | Yes |
| "GES, DirectLiNGAM and sort-by-relatives ... (3.9 nats per sample)" | 3.9 | `RF` `diabetes.{ges,direct_lingam,rel_sort_regress}.gain_mean` = 3.908, 3.939, 3.941 | Yes |
| "than the policies (arm means 2.6-2.7)" | 2.6-2.7 | `RF` `diabetes[<seed>].gain_mean`, mean per arm: `no_curriculum` 2.566, `m3` 2.630, `curriculum` 2.700 | Yes |
| "and the rule (2.8)" | 2.8 | `RF` `diabetes.proto_scripted.gain_mean` = 2.772 | Yes |
| "PC fits better too (3.0)" | 3.0 | `RF` `diabetes.pc.gain_mean` = 2.971 | Yes |
| "the policies break a rule 2-6 times" | 2-6 | `DV` `agents[<seed>].definite_total`: 2 (`m3_s1`) to 6 (`no_curriculum_s2`); `possible_total` 0 | Yes |
| "the prototype's rule 4 times" | 4 | `DV` `agents.proto_scripted.definite_total` = 4 | Yes |
| "DirectLiNGAM 11 times" | 11 | `DV` `agents.direct_lingam.definite_total` = 11 | Yes |
| "with 10 of its ..." | 10 | `RF` `diabetes.direct_lingam.graph_split0`: 10 edges break at least one rule (recount) | Yes |
| "... 31 edges" | 31 | `RF` `diabetes.direct_lingam.graph_split0`: 31 directed edges | Yes |
| "(`y -> age` breaks two rules)" | 2 | `graph_split0` has `y -> age`: "into age or sex" and "out of y" (`DV` `definitions`) | Yes |
| "PC's 3 are undirected edges" | 3 | `DV` `agents.pc`: `definite_total` 0, `possible_total` 3 | Yes |
| "GES has 4 definite" | 4 | `DV` `agents.ges.definite_total` = 4 | Yes |
| "and 1 possible" | 1 | `DV` `agents.ges.possible_total` = 1 | Yes |

## Notes

1. The report does not define SHD for a graph with undirected edges. PC (3
   undirected edges) and GES (6) are stored at 16 and 17; these values are
   reproduced when each undirected edge on a reference pair counts as one
   error, the same as a reversed edge. Counting only the fully directed
   agents, the range is still 15 to 17
2. "orient 1 of them correctly" holds for 10 of the 12 agents with 6 edges:
   DirectLiNGAM orients 0 of its 6 the reference's way, and GES leaves all 6
   undirected
3. GES has no directed edge on Sachs, so it has no orientation accuracy there
   and `sim_to_real.ges.bnlearn` has no `orientation_accuracy` entry; the two
   orientation ranges are over the other 16 agents
4. "with denser graphs" (GES, DirectLiNGAM, sort-by-relatives) and PC "with
   fewer edges" hold for the mean edge count over the 20 splits
   (`RF` `diabetes[<agent>].stability.mean_edges`: 22.95, 32.1 and 28.6, PC
   15.35, the policy seeds 17.25-21.9). On split 0 alone GES has 21 pairs,
   fewer than `m3_s0` (22)

## Recount of the Diabetes Violations

- From `RF` `diabetes[<agent>].graph_split0` with the variable order of
  `DIABETES_VARIABLES` in `tukey_real_data.py` and the three rules and the
  definitions of "definite" and "possible" in `DV` `definitions`; the
  recount equals `DV` `agents[<agent>].definite` and `.possible` for all 17
  agents
