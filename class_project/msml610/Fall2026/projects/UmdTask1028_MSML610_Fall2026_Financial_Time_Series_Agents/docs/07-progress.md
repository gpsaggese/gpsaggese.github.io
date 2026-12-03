# Financial Time-Series Agents Progress

- Written by hand at project initialization, following
  `.claude/templates/project_progress.template.md`

## Status

| Milestone              | Target date | Status | PR   |
| :--------------------- | :---------- | :----- | :--- |
| Project initialization | 2026-12-03  | done   | none |
| Commit-check setup     | 2026-12-03  | done   | none |
| Research requirements  | 2026-12-03  | done   | none |
| Technical design       | 2026-12-03  | done   | none |
| Implementation plan    | 2026-12-03  | done   | none |

- The milestones `M1` to `M7` of the build, from 2026-12-03 to 2026-12-12, are in
  `04-plan.md`, section "Milestones"

## Built

- The project dir, created from `class_project/project_template` with
  `class_project/create_project.py`
- The project docs: `CLAUDE.md`, `idea.md`, and this `docs/` dir
- The tools of the course commit checks: `ruff` 0.17.1 and `gitleaks` 8.30.1, see
  `D6` in `03-decisions.md`
- The template copies pass `ruff`
  - `ruff check --fix` removed unused imports and `pass` statements, and the same
    `pass` lines were removed from the 2 paired notebooks
  - An unused `global _LOG` was removed from `fin_ts_agents_utils.py`
- The research requirements: `01-prd.md`, with 41 requirements and 1 open question
  - The answers of the user to the open questions 1 to 10 are decisions `D8` to
    `D17`, and `D18` drops survivorship bias
- `idea.md` and `CLAUDE.md` follow the PRD: family names, research questions, no
  survivorship bias
- The design: `02-design.architecture.md` and the component docs `02.1` to `02.8`,
  approved by the user, with the decisions `D19` to `D42`
- The implementation plan: `04-plan.md`, with 39 plan PRs in 7 versions, the file
  owners, the writer slots, the dependency graph, and the critical path

## Findings

- Harbor 0.27.0 has built-in adapters for all 6 target frameworks, and a separate
  verifier mode that keeps the tests out of the agent container (docs only, not yet
  run here)
- Harbor's agent timeout defaults to none, so every task must set it
- The free tiers differ: Gemini CLI allows 1,000 requests per day with Google login
  and 250 with an unpaid API key; OpenCode Zen and Cline free models are
  limited-time or rotating

## Next

1. The user approves the plan and the first local commit of the docs
2. `M1` of `04-plan.md`: `PR_S1` and `PR_I1` to `PR_I4`, by the coordinator
3. The user approves the installs of `PR_S1` and `PR_H1`
4. Ask the instructor whether hosted model inference is allowed: PRD open question 1
5. Confirm the title of issue #1028

## History

| Date (UTC) | Done                                                                    |
| :--------- | :---------------------------------------------------------------------- |
| 2026-12-03 | Created the project dir from the course template, without a commit      |
|            | Decisions `D1` to `D5` in `03-decisions.md`                             |
| 2026-12-03 | Installed `ruff` 0.17.1 and `gitleaks` 8.30.1, decision `D6`            |
|            | Commit checks: 9 enabled, 8 passed, 1 skipped, 0 failed                 |
|            | The skipped check is `check_merged_branch`, decision `D7`               |
|            | The script prints "passed" for all 9, including the skipped check       |
|            | `check_words` is disabled in `pre-commit.py`                            |
| 2026-12-03 | Verified that `CLAUDE.md` of this dir loads in a fresh context, `D3`    |
| 2026-12-03 | Committed the initialization as `22e055b`, not pushed                   |
| 2026-12-03 | Wrote `01-prd.md` from the agreed research blueprint, not committed     |
| 2026-12-03 | Updated `01-prd.md` with the answers of the user, decisions `D8`-`D18`  |
|            | Aligned `idea.md` and `CLAUDE.md` with the PRD                          |
| 2026-12-03 | Wrote the proposed design docs and decisions `D19`-`D35`, not committed |
| 2026-12-03 | The user approved the design; decisions `D19` to `D42` accepted         |
| 2026-12-03 | Wrote `04-plan.md` and decisions `D43`, `D44`, not committed            |
