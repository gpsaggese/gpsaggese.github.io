# How We Work on Financial Time-Series Agents

- Written by hand at project initialization, following
  `.claude/templates/project_how_we_work.template.md`
- **Goal**: a new student or RA reads this file and knows how we work on the project
- **Process**:
  [`all.plan_work.how_to_guide.md`](/helpers_root/docs/planning/all.plan_work.how_to_guide.md)

## Resources

- **GitHub issue**:
  [gpsaggese/gpsaggese.github.io#1028](https://github.com/gpsaggese/gpsaggese.github.io/issues/1028)
- **Course guidelines**:
  [`class_project/README.md`](/class_project/README.md)
- **Docker guide**:
  [`docker_scripts.README.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docker_scripts.README.md)

## Master Plan

- File: `04-plan.md`, written by `.claude/skills/project.create_plan/SKILL.md` after
  the PRD and the design docs

## Log

- **File**:
  [`07-progress.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/07-progress.md)
- **Format**: history table, one row per date

## Git Rule

- Work only on the branch `UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents`
  - No other branch and no Git worktree
- Add files only under the project dir
- Commit only after the user approves, with a message that references the issue:
  ```bash
  > git commit -m "<message> (gpsaggese/gpsaggese.github.io#1028)"
  ```
- Name the PR like the branch, and start a line of its description with
  `Fixes gpsaggese/gpsaggese.github.io#1028`
- Run the commit checks before each commit and never bypass them:
  ```bash
  > PYTHONPATH=helpers_root python3 \
      helpers_root/dev_scripts_helpers/git/git_hooks/pre-commit.py
  ```

## Roles Rule

- The main Claude session is the coordinator
  - It owns the shared interfaces, the dependencies, the docs, and the Git state
- Agents A, B, and C own 2 benchmark categories each, and Agent D owns the Harbor
  execution and agent-integration files
- A reviewer does read-only scientific and code verification
- The full rules are in
  [`CLAUDE.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/CLAUDE.md)
  and
  [`D5`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/03-decisions.md#d5-one-branch-with-a-coordinator-and-file-owners)

## AI Rule

- Skills to use in each step:
  [`all.ai_workflows.how_to_guide.md`](/helpers_root/docs/tools/ai/all.ai_workflows.how_to_guide.md)
- Using AI is fine, but the author must be able to explain every line of the
  AI-written code

## Research Integrity Rule

- Never fabricate results and never change grading because an agent fails
- Use no additional paid API, and record the exact agent and model configuration of
  each run
- The full rules are in
  [`CLAUDE.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/CLAUDE.md)

## Records Rule

- Keep every decision in
  [`03-decisions.md`](/class_project/msml610/Fall2026/projects/UmdTask1028_MSML610_Fall2026_Financial_Time_Series_Agents/docs/03-decisions.md)
  and every finished task in `07-progress.md`
- Discuss research questions in the GitHub issue
  - See
    [`all.document_research.how_to_guide.md`](/helpers_root/docs/planning/all.document_research.how_to_guide.md)
