# Counterfactual Attribution of Agent Failures: Progress

## Status

| Milestone | Target date | Status | PR |
| :-------- | :---------- | :----- | :- |
| M1: Checkpoint and Resume | - | Done (2026-11-11), merged 2026-11-14 | #917 |
| M2: Blame Profiles | December 1, 2026 (project) | Done (2026-11-19) | #977 |
| M3: Taxonomy and Transfer | December 1, 2026 (project) | Pilot, confirmation and effort screen done (2026-11-23); taxonomy review done (2026-11-29); effort-transfer confirmation done (2026-11-30); Sokoban environment built, not run; merged 2026-12-06 | #1027 |
| M4: Cheap Surrogate and Feedback Loop | December 1, 2026 (project) | Done (2026-12-05): surrogate (no better than chance), Sokoban pilots, natural runs, blame profiles (none resolved) and taxonomy (pending Linu's review), chess scaffold A/B (no measured effect); Phase 5 dropped; revised after the PR review (2026-12-09): stage 3.3b completed the blame profiles (none resolved), second taxonomy review, test layout and evidence | #1046 (draft) |

- Tracking: GitHub project board and milestones on the fork
  (`linuteresa/gpsaggese.github.io`, issues #1-#16)

## Built

- Checkpoint store, tapes and spending ledger: `caaf_store.py`
- Board environment, tablebase referee and start positions: `caaf_chess.py`
- Recording agent, `record_run`, `fork` and `run_to_end`: `caaf_agent.py`
- Parallel forks and statistics: `caaf_utils.py`
- Milestone 1 experiments: `caaf_m1.py`
- Unit tests, no API calls: `test/test_caaf.py` (11 tests)
- What each file holds and how to run it: `README.md`

## Findings

1. Checkpoint and resume is exact: every replay check passes at every
   checkpoint, one step ahead (model input hash, command output, environment and
   conversation after the step) and to the end of the game (moves, outcome,
   final environment)
   - 37/37 checkpoints (thinking off), 62/62 (thinking on)
   - Data: `results/m1/replay.json`, `results/m1_think/replay.json`
2. With thinking off, Haiku 5.5 won 0 of 10 pilot games; in 9 it left the rook
   undefended next to Black's king within its first 3 moves
   - Data: `results/m1/pilot.json`
3. With thinking on, Haiku 5.5 won 3 of 10 pilot games; 5 of the 7 failures are
   the fifty-move rule (no progress), 2 a lost rook
   - Data: `results/m1_think/pilot.json`
4. With thinking on, 12 of 30 still-won checkpoints have `V` in [0.3, 0.7] (10
   continuations each); with no spare half-moves `V` is 0 (0/30), with any
   slack about 0.3-0.45
   - Data: `results/m1_think/screen.json`
5. The A/A noise floor is a half-width of about 0.19 in `V` at 50 vs 50
   continuations: the gaps at two checkpoints near `V` = 0.5 are +0.10 and
   -0.14, both 95% intervals contain 0, Fisher p = 0.42 and 0.23
   - At 20 and 30 continuations per group the half-width is 0.28 and 0.24
   - Data: `results/m1_think/aa.json`
6. A continuation costs about $0.005 with thinking on; Milestone 1 cost $2.59 in
   total
   - Data: `results/m1_think/summary.json`

## Next

This is the only list of open work. The milestones M1 to M4 are done and
merged; what remains is the submission and one blocked experiment.

1. Write the paper, in LaTeX under `paper/`, from the four milestone write-ups
2. Write the blog from the paper
3. Record the submission video. Its Step 7 requires showing the paper and the
   blog, so it cannot be recorded before 1 and 2
4. Add the M4 archive's Google Drive link to the README. `milestone4.md` names
   the folder (`m4_archive`) but no link, and the class rules want large files
   linked from the README
5. Blocked, waiting on Aahan: re-run the Sokoban blame profiles at the 6 pivots
   with 50 replicates per arm instead of 10. 3.3's power to resolve its own
   pooled effect was 0.001, so nothing could have resolved. Needs
   `m4_sokoban_runs_v1_store_ledger.tar.gz` to fork from, and an API key.
   About $18, cap $30

## History

| Date | Done |
| :--- | :--- |
| 2026-11-10 | Task changed to chess endgames, see [`D1`](03-decisions.md#d1-chess-endgames-replace-swe-rebench-as-the-task); runner, store, tests and the Milestone 1 experiments written; unit tests 11/11 and a mock-model dry run pass |
| 2026-11-10 | Pilot, replay checks and screening with thinking off: 0/10 won, 37/37 replay checks, no mixed checkpoint, so no A/A check ($0.12) |
| 2026-11-10 | GitHub project, milestones M1-M4 and issues #1-#16 created on the fork |
| 2026-11-11 | Policy changed to thinking on, see [`D4`](03-decisions.md#d4-haiku-55-plays-with-thinking-on); pilot 3/10 won, 62/62 replay checks, 12 mixed checkpoints, A/A within noise at both checkpoints ($2.47); Milestone 1 complete, write-up in `milestone1.md` |
| 2026-11-11 | Docs renamed to the class layout (`04-plan.md`); `03-decisions.md` and this log added; SWE-based Milestone 1 handoff deleted |
| 2026-11-11 | Docker setup changed for chess: Docker CLI, host-socket mount, SWE evaluator and `requirements.eval.txt` removed; the image builds natively on arm64 and the 11 unit tests pass inside it |
| 2026-11-11 | Reproduction notes added to `milestone1.md` (environment, tablebase hashes, seeds and positions, model settings, commands, ledger by phase in `results/ledger_summary.json`); checked: tasks regenerate byte-identically from the seeds and the 62 replay checks pass again on a copy of the store with no API calls |
| 2026-11-11 | PR 2 opened (#917) and merged with upstream master; `docker_jupyter.sh` tested on the new image; checkpoint stores and ledger archived (66 MB, sha256 recorded) and put on the project's UMD Google Drive folder, one subfolder per run, with instructions in `milestone1.md` for getting them and for running with your own API key |
| 2026-11-22 | M3 moved to `milestone3/`; five runner defects fixed before any outcome; transfer pilot run: 160/160 jobs, every call on the pinned Haiku 4.5, $2.25 settled; Haiku 4.5 is at the floor (1/160 wins, 156 rook losses), so transfer is not measurable with it; write-up in `milestone3.md` |
| 2026-11-23 | M3 confirmation run: 1,256/1,260 continuations (4 lost to a provider outage, not retried), $14.80 ledger total; the three M2 Holm-resolved Haiku 5.5 gains replicate (+63, +53, +33 pp); Haiku 4.5 at the floor again (1/478 wins); a runner defect that recorded never-dispatched jobs as errors was fixed and the run resumed |
| 2026-11-23 | M3 effort screen: Haiku 5.5 at effort high continuing Haiku 5.5 checkpoints, 156/160 continuations (4 lost to a provider outage, cap raised from $5 to $8 to finish); 7 of 8 decisions informative, so it passes the go rule for a transfer confirmation; 24 of 729 replies cut off at max_tokens; $4.96 ledger total |
| 2026-11-29 | M3 taxonomy reviewed independently by Linu: 44/48 decisions agree on labels with the first review, 4 disagreements kept side by side (`milestone3/review/REVIEW_AGREEMENT.md`); Sokoban built as the second task family (`D8`): environment, exact solver, referee and seeded tasks in `milestone3/sokoban/`, checked against exhaustive search, no model calls |
| 2026-11-30 | M3 effort-transfer confirmation: Haiku 5.5 at effort high (max_tokens 64,000), 479/480 continuations (1 request timeout, not retried; timeout raised to 900 s for long-output policies), $8.26 ledger total of $15; the ranking of blamed decisions transfers (Spearman 0.77, same sign at 5 of 6 informative decisions), but the size differs at all three Holm-resolved decisions (Ke2 +27 vs +63 pp; the other two +83 vs +53 and +33); M3 tab added to the research doc; M4 handoff bundle built and put on Linu's Google Drive (`caaf_m4_handoff_20261130`), not in git |
| 2026-12-05 | M4 in `milestone4/`, write-up in `milestone4.md`: the surrogate for `G` on the 48 M2 decisions ranks no better than chance (pooled leave-one-position-out Spearman -0.14 to +0.06) while the labels reproduce (+0.91); Sokoban wired through a generic runner (`D11`), two pilots set 64,000 output tokens (`D9`), at most 5 steps per command (`D12`) and slack +6 (`D13`); natural runs failed 20 of 30 games; blame profiles 322 of 400 continuations (15 lost to network and provider errors, not retried; 63 not run), 16 of 20 decisions informative, none resolved after Holm; exploratory, post hoc pooled pivots: a fresh reply recovered 10 of 48 games; taxonomy (unreviewed) finds all four general categories and proposes `premature_resignation`; chess scaffold A/B on 480 games +5.8 pp [-2.8, +14.3], the agent used `play replies` once in 1,494 commands; Phase 5 dropped (`D18`); $13.14 billed (the ledger held $11.78 as a worst case for 15 failed requests, which cost about $0.04) |
| 2026-12-09 | M4 PR review (#1046): rebased onto master after #1027's merge (no conflicts); tests moved to `milestone4/test/` and run per milestone from the project root (`D20`; the repo's CI skips MSML610 projects by design); an Evidence section lists what is in git, the 8 store archives on the project Google Drive (m4_archive folder) and how to rebuild every report without API calls (checked byte-identical in a fresh checkout); wording checked so every result reads as negative or inconclusive; the teammates' second taxonomy review applied next to the first (18 of 127 false claims, revisits split 9 / 58, resignation 8 + 3, one reason disputed and open for the teammate); stage 3.3b ran the 78 continuations 3.3 did not complete (`D19`, $2.05, cap $8): at 10 per arm no decision is resolved after Holm |
| 2026-12-10 | Submission branch: one command runs every milestone's tests (`run_all_tests.sh`, with `classify_failures.py` attributing each failure to a reason) and one command places every artifact (`fetch_artifacts.sh`, sha256-checked before unpacking). Four portability defects fixed, each of which would have failed live in the video: `httpx` was never pinned though M3 imports it; `data/fetch_tablebases.sh` died on its first line in a fresh clone; `milestone4/test/test_m4_stage.py` hardcoded `.venv/bin/python`; `tmux` was missing from the image, which the stage CLI calls even on a dry run. Also: the tables are needed in two places and `milestone3/inputs` dangles until `milestone2/inputs/` exists, both now handled; a test no longer overwrites the dated records in `m3_offline_v1/`; `docker_build.version.log` untracked. Docs 08, 09, 10 and the `docs/README.md` index added. Measured in the image: M1 11, M2 19, M3 59, M4 108 passed with 11 skipped |
