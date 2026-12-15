# Tukey Progress

## Status

| Part                         | Status                                   | PR               |
| :--------------------------- | :--------------------------------------- | :--------------- |
| Plan and docs                | Merged (#865)                            | `PR_P1`          |
| M1-M2: environment, scoring  | Merged (#962)                            | `PR_B1`          |
| M3: RLVR training            | In review (#1017)                        | `PR_R1`          |
| M4: curriculum, sim-to-real  | First version built; to revalidate       | `PR_G1`, `PR_G2` |
| Open research questions      | `PR_X1` result in `PR_R1`; `PR_X2` open  | `PR_X1`, `PR_X2` |
| Final submission (Dec 7)     | Not started                              | `PR_F1`          |

- Research doc (results, raw log, questions for the reviewers):
  [Tukey (#628): research doc](https://docs.google.com/document/d/1jK9Hno6n9CiMgZiQcIRLo33VZ1GbcO6ZYfk-ZTYGlC8/edit)

## Built

- 13 generator families, a train/test split, training-only standardization, an
  environment that hides the true graph and the test rows
- Tools with a call budget; the prototype's rule; PC, GES, DirectLiNGAM and
  sorting baselines; scoring per [`D1`](03-decisions.md#d1-score-against-the-graph-the-data-can-identify)
- A tool policy and graph decoder trained per
  [`D8`](03-decisions.md#d8-behaviour-cloning-then-reinforce); the curriculum,
  noise and real-data studies
- Last full check of all four milestones: Oct 16, fresh clone, 371 tests
  passed, notebooks ran; Milestones 1-2 rechecked Nov 15 for `PR_B1` (169 tests,
  both notebooks); Milestones 1-3 rechecked Nov 28 and 29 for `PR_R1` on the
  current master (349 tests, both notebooks, a smoke training of about 2
  minutes; `helpers` at the commit that master pins, `63bb4dc8`)

## Findings

- Preliminary; each data file arrives with the PR in brackets

1. Raw simulated data leak the causal order through variance (var-sortability
   0.73-1.00; iSCM 0.49); training-only standardization brings it to 0.50
   - `results/m1/sortability.json` (`PR_B1`)
2. The scripted rule reproduces the prototype within 0.1 SHD
   - `results/m2/proto_check.json` (`PR_B1`)
3. On 600 sealed graphs (5 seeds) the policy beats the rule: -0.275 vs -0.413,
   +0.138 [0.125, 0.151]; SHD 4.25 vs 5.86. The policy is capped per
   [`D6`](03-decisions.md#d6-the-policy-runs-under-a-call-budget); the rule is
   not. On the prototype's own setting (`T_proto`, 200 sealed graphs) the gain
   is +0.031 [0.017, 0.044], with no resolved difference from the tuned rule
   - `results/m3/confirmatory.json` (`PR_R1`)
4. GES (-0.211, SHD 3.76) and DirectLiNGAM (-0.184, SHD 3.28) beat the policy;
   PC is about level (-0.296, SHD 4.22)
   - `results/m3/confirmatory.json` (`PR_R1`)
5. The policy mostly calls independence tests (53.3 per graph) and regressions
   (15.4), almost never the direction test (0.0007); its gain over the rule is
   +0.194 and +0.202 on Gaussian and uniform noise but +0.027 on exponential
   - `results/m3/confirmatory.json` (`PR_R1`)
6. An RL decoder fed random tool calls already gains +0.075 over the rule on
   development graphs (+0.119 with the cloned policy's calls), so the role of
   test selection is unresolved; the random-tools interval is too narrow (one
   tool sequence reused across seeds)
   - `results/m3/dev_random_tools.json`, `dev_bc_tools_rl_decoder.json` (`PR_R1`)
7. A decoder-only control (the cloned tool head; decoder RL and the decoder
   refresh, no tool RL) gains +0.137 [0.124, 0.150] over the rule on the same
   600 validation graphs, against +0.141 [0.128, 0.154] for the full recipe:
   the decoder accounts for almost all of the gain, and a gain from learned test
   selection is not shown (`PR_X1`)
   - `results/m3/dev_bd.json`, `dev_bd50.json` (`PR_R1`)
8. Training on prediction alone (`lam = 0`) collapses: -0.952, 0.537 below the
   rule, with SHD 16.8 against 5.9
   - `results/m3/dev_lam0.json` (`PR_R1`)
9. Staged training vs training on the last stage only: +0.024 [0.015, 0.032];
   a recipe comparison, not proof that stage order helps
   - `results/m4/confirmatory_report.json` (`PR_G1`)
10. Noise ordered low to high vs shuffled: -0.025 [-0.039, -0.013], all 5 seeds
   negative
    - `results/noise_v1/report.json` (`PR_G1`)
11. Sachs (853 cells, one condition): the policy's skeleton F1 falls from 0.74 on
    matched simulated graphs to 0.53; GES, DirectLiNGAM and the rule 0.52, PC 0.58
    - `results/m4/real_final.json`, `results/post_audit/sachs_agreement.json` (`PR_G2`)

## Next

1. `PR_G1` and `PR_G2` (Milestone 4), with their tests and the Docker build
   rerun
2. Reviewers' answer on `D1` and `D2`; team roles confirmed

## History

| Date (UTC) | Done                                                       |
| :--------- | :--------------------------------------------------------- |
| 2026-10-13 | Opened #628; opened and closed #629 (93 files, too large)  |
| 2026-10-16 | First version of M1-M4 runs locally; 371 tests passed      |
| 2026-11-04 | Drafted `PR_P1`; decisions `D1`-`D9`                       |
| 2026-11-09 | `PR_P1` merged (#865)                                      |
| 2026-11-11 | `PR_B1` revalidated on current master: 144 tests passed,   |
|            | both notebooks ran in a fresh image                        |
| 2026-11-12 | `PR_B1` trimmed after a code review: 151 tests passed,     |
|            | both notebooks ran; torch and later-milestone manifests    |
|            | move to the PRs that use them                              |
|            | `tukey_results.py` regenerates the manifests and           |
|            | `results/m1`, `results/m2`                                 |
| 2026-11-13 | `PR_R1` (Milestone 3) built on `PR_B1`: 223 tests passed,  |
|            | both notebooks ran, smoke training in 3 minutes            |
| 2026-11-15 | `PR_B1` fixed after a second code review: 169 tests        |
|            | passed, both notebooks ran; current master merged in       |
| 2026-11-15 | `PR_R1` reviewed and fixed: 317 tests passed, both         |
|            | notebooks ran, smoke training in 100 seconds               |
| 2026-11-19 | `PR_R1` fixed after a second code review: 333 tests        |
|            | passed, both notebooks ran                                 |
| 2026-11-19 | `PR_B1` merged (#962)                                      |
| 2026-11-21 | `PR_R1` rebased onto the merged master, 7 tests added: 340 |
|            | tests passed, both notebooks ran, smoke training in about  |
|            | 2 minutes (`helpers` at `ddbf1dda`, the tip of its master) |
| 2026-11-28 | `PR_R1` rebased onto the current master, whose `helpers`   |
|            | pin can be fetched again (`63bb4dc8`); the demo checkpoint |
|            | moved out of the repository (downloaded and checked on     |
|            | first use), 5 tests added: 345 tests passed, both          |
|            | notebooks ran, smoke training in about 2 minutes           |
| 2026-11-29 | `PR_R1` opened (#1017). After an independent review the    |
|            | checkpoint download gives the same hint for every failure, |
|            | writes the file with the usual permissions and leaves no   |
|            | temporary file, 4 tests added: 349 tests passed, both      |
|            | notebooks ran                                              |

- Note: the docs were drafted with AI assistance; the authors check and explain
  every line
