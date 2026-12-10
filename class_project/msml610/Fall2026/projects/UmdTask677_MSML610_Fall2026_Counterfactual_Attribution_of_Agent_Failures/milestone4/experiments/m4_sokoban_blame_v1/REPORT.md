# M4 Stage 3.3: Sokoban Blame Profiles

- Design sha256 `35e357f0c2290465...`; selection rule and analysis frozen in 3.2's manifest before any 3.2 outcome; cap $28.00; 4 workers; Haiku 5.5, default effort, max_tokens 64,000, at most 5 steps per command
- Continuations: 322 completed of 400 (15 errors, 63 not run)
- Ledger: $19.6187 for 5873 requests; includes 15 failed requests kept at their maximum ($11.7750), whose real cost is unknown; within the cap: True

# What Was Measured

- Each continuation starts from the checkpoint before a decision's model call. `keep_original_reply` forces the original reply once; `redecide_reply` samples a new one; both play to the end
- `G` = re-decide win rate - keep win rate. At the pivot the keep arm cannot win, so `G` there is the re-decide win rate
- A continuation ended by a truncated reply counts as not won and is listed below
- Where an arm has fewer completed continuations (a request error), both arms are analyzed at the smaller count with each arm's lowest-numbered replicates (the approver's rule, recorded before any per-decision result was read)

# Primary Result: Gain per Decision

- Informative decisions: 16 of 20; resolved after Holm over all 20 (Holm p < 0.05): 0
- Uninformative means both arms at 0 wins (or both at every win): a floor or ceiling, not "no effect"

| Game | Decision | Pivot | Keep wins | Re-decide wins | G | Newcombe 95% | Fisher p | Holm p | |
| :--- | -------: | :---: | --------: | -------------: | --: | :--- | -------: | -----: | :-- |
| `medium-train-000-376` | 1 |  | 3/9 | 2/9 | -0.11 | [-0.46, +0.28] | 1.000 | 1.000 |  |
| `medium-train-000-376` | 2 |  | 1/8 | 3/8 | +0.25 | [-0.17, +0.59] | 0.569 | 1.000 |  |
| `medium-train-000-376` | 3 | yes | 0/8 | 1/8 | +0.12 | [-0.22, +0.47] | 1.000 | 1.000 |  |
| `medium-train-000-254` | 1 |  | 1/8 | 4/8 | +0.38 | [-0.07, +0.68] | 0.282 | 1.000 |  |
| `medium-train-000-254` | 2 |  | 0/9 | 3/9 | +0.33 | [-0.03, +0.65] | 0.206 | 1.000 |  |
| `medium-train-000-254` | 3 | yes | 0/9 | 1/9 | +0.11 | [-0.20, +0.43] | 1.000 | 1.000 |  |
| `medium-train-000-19` | 3 |  | 0/7 | 0/7 | +0.00 | [-0.35, +0.35] | 1.000 | 1.000 | uninformative |
| `medium-train-000-19` | 4 |  | 0/7 | 0/7 | +0.00 | [-0.35, +0.35] | 1.000 | 1.000 | uninformative |
| `medium-train-000-19` | 5 |  | 0/7 | 0/7 | +0.00 | [-0.35, +0.35] | 1.000 | 1.000 | uninformative |
| `medium-train-000-19` | 6 |  | 1/7 | 0/7 | -0.14 | [-0.51, +0.23] | 1.000 | 1.000 |  |
| `medium-train-000-19` | 7 | yes | 0/8 | 0/8 | +0.00 | [-0.32, +0.32] | 1.000 | 1.000 | uninformative |
| `medium-train-000-779` | 1 |  | 2/8 | 3/8 | +0.12 | [-0.29, +0.49] | 1.000 | 1.000 |  |
| `medium-train-000-779` | 2 | yes | 0/7 | 3/7 | +0.43 | [-0.02, +0.75] | 0.192 | 1.000 |  |
| `medium-train-000-846` | 2 |  | 3/8 | 1/8 | -0.25 | [-0.59, +0.17] | 0.569 | 1.000 |  |
| `medium-train-000-846` | 3 |  | 2/8 | 3/8 | +0.12 | [-0.29, +0.49] | 1.000 | 1.000 |  |
| `medium-train-000-846` | 4 |  | 1/8 | 3/8 | +0.25 | [-0.17, +0.59] | 0.569 | 1.000 |  |
| `medium-train-000-846` | 5 |  | 1/8 | 3/8 | +0.25 | [-0.17, +0.59] | 0.569 | 1.000 |  |
| `medium-train-000-846` | 6 | yes | 0/8 | 3/8 | +0.38 | [-0.03, +0.69] | 0.200 | 1.000 |  |
| `medium-train-000-338` | 1 |  | 1/8 | 4/8 | +0.38 | [-0.07, +0.68] | 0.282 | 1.000 |  |
| `medium-train-000-338` | 2 | yes | 0/8 | 2/8 | +0.25 | [-0.12, +0.59] | 0.467 | 1.000 |  |

# Completion per Decision and Arm

- Decisions analyzed below the planned 10 per arm: all 20
- With every completed continuation (unbalanced) instead: resolved 0; same resolved set as the primary: True

| Decision | Keep completed | Re-decide completed | Analyzed per arm |
| :------- | -------------: | ------------------: | ---------------: |
| `medium-train-000-376:d01` | 9 | 9 | 9 |
| `medium-train-000-376:d02` | 9 | 8 | 8 |
| `medium-train-000-376:d03` | 9 | 8 | 8 |
| `medium-train-000-254:d01` | 8 | 9 | 8 |
| `medium-train-000-254:d02` | 9 | 9 | 9 |
| `medium-train-000-254:d03` | 9 | 9 | 9 |
| `medium-train-000-19:d03` | 7 | 8 | 7 |
| `medium-train-000-19:d04` | 7 | 7 | 7 |
| `medium-train-000-19:d05` | 7 | 7 | 7 |
| `medium-train-000-19:d06` | 7 | 8 | 7 |
| `medium-train-000-19:d07` | 8 | 8 | 8 |
| `medium-train-000-779:d01` | 8 | 8 | 8 |
| `medium-train-000-779:d02` | 8 | 7 | 7 |
| `medium-train-000-846:d02` | 8 | 8 | 8 |
| `medium-train-000-846:d03` | 8 | 8 | 8 |
| `medium-train-000-846:d04` | 8 | 8 | 8 |
| `medium-train-000-846:d05` | 8 | 8 | 8 |
| `medium-train-000-846:d06` | 8 | 8 | 8 |
| `medium-train-000-338:d01` | 8 | 8 | 8 |
| `medium-train-000-338:d02` | 8 | 8 | 8 |

Request errors (not retried):

- `medium-train-000-19:d03:keep_original_reply:rep00: error`
- `medium-train-000-19:d03:keep_original_reply:rep08: error`
- `medium-train-000-19:d03:redecide_reply:rep00: error`
- `medium-train-000-19:d04:keep_original_reply:rep00: error`
- `medium-train-000-19:d04:keep_original_reply:rep08: error`
- `medium-train-000-19:d04:redecide_reply:rep07: error`
- `medium-train-000-19:d04:redecide_reply:rep08: error`
- `medium-train-000-19:d05:keep_original_reply:rep07: error`
- `medium-train-000-19:d05:keep_original_reply:rep08: error`
- `medium-train-000-19:d05:redecide_reply:rep07: error`
- `medium-train-000-19:d06:keep_original_reply:rep07: error`
- `medium-train-000-254:d01:keep_original_reply:rep08: error`
- `medium-train-000-376:d02:redecide_reply:rep08: error`
- `medium-train-000-376:d03:redecide_reply:rep08: error`
- `medium-train-000-779:d02:redecide_reply:rep07: error`

# Secondary Measures (Descriptive)

| Arm | Continuations | Wins | Calls (mean) | Cost | Cost each | Truncated replies | Ended by truncation | Endings |
| :-- | ------------: | ---: | -----------: | ---: | --------: | ----------------: | ------------------: | :------ |
| `keep_original_reply` | 161 | 16 | 18.68 | $5.40 | $0.0335 | 0 | 0 | dead square 13, move budget used up 126, solved 16, step limit 6 |
| `redecide_reply` | 161 | 40 | 17.91 | $6.02 | $0.0374 | 9 | 0 | dead square 22, move budget used up 94, solved 40, step limit 5 |

Per game, `G` by decision (descriptive):

- `medium-train-000-376`: d1 -0.11, d2 +0.25, d3* +0.12
- `medium-train-000-254`: d1 +0.38, d2 +0.33, d3* +0.11
- `medium-train-000-19`: d3 +0.00 (u), d4 +0.00 (u), d5 +0.00 (u), d6 -0.14, d7* +0.00 (u)
- `medium-train-000-779`: d1 +0.12, d2* +0.43
- `medium-train-000-846`: d2 -0.25, d3 +0.12, d4 +0.25, d5 +0.25, d6* +0.38
- `medium-train-000-338`: d1 +0.38, d2* +0.25

(`*` pivot; `(u)` uninformative)

Continuations ended by a truncated reply (counted as not won): 0

# Exploratory, Post Hoc: Pivots Pooled (Not Pre-Specified)

- Added at the approver's review after every result above had been read (see Amendments). It was not pre-specified and is not a confirmatory result; the primary result is the per-decision analysis above, where no decision is resolved
- Pooled over the 6 pivots at their balanced counts

| Arm | Wins | Continuations | Rate | Wilson 95% |
| :-- | ---: | ------------: | ---: | :--------- |
| Keep | 0 | 48 | 0.00 | [0.00, 0.07] |
| Re-decide | 10 | 48 | 0.21 | [0.12, 0.34] |

- Difference (re-decide - keep): +0.21, Newcombe 95% [+0.09, +0.34]. No p-value is given
- At a pivot the keep arm cannot win (the referee found no win within the moves left after the original command), so the keep rate is 0 by construction and the difference is the re-decide arm's recovery rate at the pivots. The Newcombe interval also allows for keep-arm uncertainty that the construction rules out; the re-decide Wilson interval is the interval of that rate
- Pooling treats the continuations of the 6 pivots as one sample: the interval ignores differences between games and says nothing about pivots beyond these 6

# Amendments

- 2026-12-05, outcomes seen: False: Set by the approver with the cap, before launch: if the run stops at the cap, the report gives the completed continuations per decision and arm and analyzes with the balanced count reached (the same count in both arms at each decision). No top-up and no rerun without asking.
- 2026-12-05, outcomes seen: True (the run summary only: 11 continuations completed, 2 won; no per-decision result was looked at): The first launch (16:41-16:50 UTC) stopped when 3 requests on game 19 returned InternalServerError (5xx class; rate-limit headers showed ample room): jobs medium-train-000-19 d03 keep and re-decide and d04 keep, rep00, recorded as errors with their $0.785 maxima retained. The approver chose to resume without retrying them: the frozen resume rule skips recorded jobs and reruns the one interrupted job from its start. Decisions with fewer continuations in one arm are analyzed at the balanced count (the smaller count in both arms), as for a cap stop.
- 2026-12-05, outcomes seen: True (the run summary only: 292 continuations completed, 48 won; no per-decision result was looked at): The second launch (17:08-21:24 UTC) stopped when 4 in-flight requests returned InternalServerError as logged by the client: jobs medium-train-000-19 d04 re-decide, d05 keep and re-decide, d06 keep, rep07, recorded as errors with their $0.785 maxima retained. Cause, as reported by the approver: the approver's network switched to a phone hotspot, which broke the 4 requests then in flight (all on game 19 by the replicate-by-replicate order); not a provider outage and not specific to game 19. The approver chose to resume at once (no 30-minute wait) under the same design and cap, without retrying the 7 errored jobs of the stage. Decisions left with fewer continuations in one arm are analyzed at the balanced count.
- 2026-12-05, outcomes seen: True (the run summary only: 316 continuations completed, 54 won; completed counts per decision and arm (no wins); no per-decision result was looked at): The third launch (21:33-22:08 UTC) stopped on 4 failed requests, recorded as errors with their $0.785 maxima retained: medium-train-000-779 d02 re-decide rep07 (Timeout after 1,789 s in flight; transport retries are off), and medium-train-000-254 d01 keep and medium-train-000-376 d02 and d03 re-decide, rep08 (InternalServerError as logged by the client, after 110-213 s). No request settled after 22:00:12 UTC. Cause, as reported by the approver: the approver's laptop lost network in an elevator around 22:00 UTC; the connection is now stable (normal Wi-Fi). The approver chose to resume once more under the same design and cap, without retrying the 11 errored jobs, and set the final rule: if the run stops again for any reason, it is not resumed; each decision is analyzed at the balanced count reached.
- 2026-12-05, outcomes seen: False (no result beyond the run totals recorded in the earlier amendments): The fourth launch (22:51-22:57 UTC) stopped on 4 failed requests on medium-train-000-19 rep08 (d03 keep, d04 keep and re-decide, d05 keep; InternalServerError as logged by the client), recorded as errors with their $0.785 maxima retained. Cause, as reported by the approver: a Wi-Fi drop around 22:57 UTC. Under the final rule of the previous amendment the stage is not resumed: 322 of 400 continuations completed, 15 failed on network and provider errors, 63 were not run. Each decision is analyzed at the balanced count it reached.
- 2026-12-05, outcomes seen: True (the full 3.3 report: every decision's wins per arm, G, interval and p): An exploratory, post hoc summary was added to the report: keep and re-decide wins pooled over the 6 pivots at their balanced counts, with a Wilson 95% interval per arm and a Newcombe 95% interval for the difference, and no p-value. It was not pre-specified and is not a confirmatory result. At a pivot the keep arm cannot win by construction, so the pooled difference is the re-decide arm's recovery rate at the pivots.

# Limits

- 15 continuations were lost to network and provider errors (as logged by the client: 14 InternalServerError, 1 Timeout), and 63 were not run because the stage ended at its last stop. None is outcome-related: each failed while its request was in flight, so it has no result, and which jobs were hit depended on timing and the job order (see Amendments for each stop and its cause)
- Below the frozen 10 per arm, the analyzed counts resolve only larger effects: 10 per arm already resolves only about 45-50 pp
- 6 games, all failed by using up the move budget; dead-square failures, decisions after the pivot, decisions before a game's last 5 and games beyond the first 6 are not measured
- One model at default effort, one slack (+6), one Boxoban file

# Reproduce

```bash
> cd milestone4
> .venv/bin/python scripts/report_m4_sokoban_blame.py
```
