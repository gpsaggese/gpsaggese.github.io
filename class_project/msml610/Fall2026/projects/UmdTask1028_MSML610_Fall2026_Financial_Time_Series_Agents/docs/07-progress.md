# Financial Time-Series Agents Progress

- Written by hand at project initialization, following
  `.claude/templates/project_progress.template.md`

## Status

| Milestone              | Target date | Status | PR   |
| :--------------------- | :---------- | :----- | :--- |
| Project initialization | 2026-12-03  | done   | none |
| Commit-check setup     | 2026-12-03  | done   | none |

- The other milestones come from `04-plan.md`, once it is written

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

## Findings

- None yet

## Next

1. Confirm that the title of issue #1028 is the project tag
   `MSML610_Fall2026_Financial_Time_Series_Agents`
2. Write `docs/01-prd.md` from `idea.md` with `/project.write_prd`
3. Write the design docs with `/architecture.write_design`
   - Decide where Harbor runs: on the Mac host or in a container
   - Decide how to run the tests of this dir, since
     `class_project/msml610/conftest.py` stops repo-level collection
4. Write `docs/04-plan.md` with `/project.create_plan`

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
