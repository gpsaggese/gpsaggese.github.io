# `set_perms.py` Command Plan

- This file applies
  [`all.plan_work.how_to_guide.md`](/docs/planning/all.plan_work.how_to_guide.md)
  to `set_perms.py`, command by command
- Issue: [#1140](https://github.com/gpsaggese/gpsaggese.github.io/issues/1140)
- Branch: `UmdTask1140_Sync_project_permissions_1`
- Specs dir: `dev_scripts_umd_classes/set_perms/specs/`
- Commit after each step, so that each skill gives a separate diff
- A "Gate" is a human check: do not go on until it passes

## 0. Set Up

- [x] Move the idea to
      [`idea.md`](/dev_scripts_umd_classes/set_perms/idea.md)
- [x] Create the issue and the branch

## 1. Define

- [x] Write the PRD,
      [`01-prd.md`](/dev_scripts_umd_classes/set_perms/specs/01-prd.md)
- [ ] Answer the open questions of the PRD (1 and 2 are answered)
  - Questions 4, 6, and 7 decide who can lose access: answer them with care
- [ ] Give each project a short name in
      [`contributors.md`](/research/contributors.md), per answer 1
- [ ] Add `riyaapuri` and `stupatel17` to the Contributors table, or confirm that
      they are not on the CAASL team
- [ ] Move the answers into the requirements
  ```text
  prompt> Apply the answers under "Open Questions" in
          dev_scripts_umd_classes/set_perms/specs/01-prd.md to its requirements
  ```
- [ ] Review the PRD and pick the fixes (Gate: approve the scope)
  ```text
  claude> /text.criticize dev_scripts_umd_classes/set_perms/specs/01-prd.md
  ```
- [ ] Write the design and confirm the component split
  ```text
  claude> /sw_project.write_design dev_scripts_umd_classes/set_perms/specs/01-prd.md
  ```
- [ ] Review the design (Gate: approve the design)
  ```text
  claude> /text.criticize dev_scripts_umd_classes/set_perms/specs/02-design.architecture.md
  ```

## 2. Plan

- [ ] Write the end-to-end plan
  ```text
  claude> /sw_project.create_plan dev_scripts_umd_classes/set_perms/specs/02-design.architecture.md
  ```
  - Ask for these versions, so that nothing changes access until reading it works:
    - `v0.1`: list the access
    - `v0.2`: back up and update, with `--dry_run`
    - `v0.3`: restore from a backup
- [ ] Review the plan (Gate: teammate OK)
  ```text
  claude> /task.criticize dev_scripts_umd_classes/set_perms/specs/04-plan.md
  ```
- [ ] Break `v0.1` into PRs
  ```text
  claude> /task.create_plan_for_feature dev_scripts_umd_classes/set_perms/specs/04-plan.md v0.1
  ```
- [ ] Review the tasks (Gate: confirm the specs)
  ```text
  claude> /task.criticize dev_scripts_umd_classes/set_perms/specs/05-tasks.v0.1.md
  ```
- [ ] Merge the specs in their own PR, before building

## 3. Build

- [ ] Execute one task at a time, and review each one
  ```text
  claude> /task.execute_interactively dev_scripts_umd_classes/set_perms/specs/05-tasks.v0.1.md
  ```
  - The skill creates its own issue, branches, and draft PRs

## 4. Test and Document Each PR

- [ ] Test
  ```text
  claude> /testing.write_unit_tests dev_scripts_umd_classes/set_perms/set_perms.py
  claude> /github_pr.pass_local_tests
  claude> /github_pr.pass_ci_tests
  ```
- [ ] Document
  ```text
  claude> /readme_file.create dev_scripts_umd_classes/set_perms/set_perms.py
  claude> /readme_dir.create dev_scripts_umd_classes/set_perms
  ```
- [ ] Get the PR ready
  ```text
  claude> /github_pr.get_ready_to_merge
  claude> /github_pr.write_title_and_description
  ```
- Use `/github_pr.split_branch` if a PR is too big
- Use `/task.restack` after a change to a lower PR of the stack

## 5. Review and Close Each PR

- [ ] Review (Gate: a human reviews and merges)
  ```text
  claude> /github_pr.describe <PR_NUM>
  claude> /code-review <PR_NUM>
  ```
- [ ] After the merge, update the docs in a small follow-up PR
  ```text
  claude> /sw_project.update_progress <PR_ID> <PR_NUM> dev_scripts_umd_classes/set_perms/specs
  ```
- For the next version, start again from `/task.create_plan_for_feature`

## Check Before the Design

- The GitHub GraphQL API can set the collaborators of a Project, but cannot list
  them
  - It has the `updateProjectV2Collaborators` mutation
  - The `ProjectV2` type has no field for collaborators
- This blocks these requirements for the GitHub project:
  - [`R5`](/dev_scripts_umd_classes/set_perms/specs/01-prd.md#r5-list-the-access):
    list the access
  - [`R8`](/dev_scripts_umd_classes/set_perms/specs/01-prd.md#r8-remove-only-with-a-switch):
    find who to remove
  - [`R9`](/dev_scripts_umd_classes/set_perms/specs/01-prd.md#r9-backup-before-update):
    back up the access
  - [`R10`](/dev_scripts_umd_classes/set_perms/specs/01-prd.md#r10-restore-a-backup):
    restore the access
- Decide how to change the PRD, e.g., the tool only adds members to a GitHub
  project, and you check and remove them by hand
