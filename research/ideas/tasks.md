# BACKLOG

### [ ] Update the some work done

- Find pointers for each of these ideas to what was done and update / add references

Analysis_of_Apple_Containers
Blog_Cross_Posting_and_Engagement_System
Track_Agents_in_Tmux
Code_Visualization
Codebase_autocleanup
Codebase_automerge
Use_agents_to_update_repo_doc

### [ ] Mark as high priority

Closed_Form_Formula_Discovery
Spurious_Correlations_in_Long_Economic_Time_Series
Complete_blogs
Causal_Analysis_of_GPs_law
Causal_Analysis_of_Hedge_Fund_Performance
Symbolic_regression
How_alpha_evolve

### [ ] Rename

Intelligence_Market -> Noesis_ ...
Intelligence_Server -> Noesis_ ...

# DONE

### [x] Rename the proposal files in research/ideas

- Remove draft, in progress, done since the state should be only captured in STATUS
  from the table in research/ideas/README.md
- Update all the references

### [x] Update the schema in research/ideas/README.md

| File | Links | Status | Assignee | Specs Complete | GitHub Issue | Result |

- Remove "Result"
- Rename "Specs Complete" -> "Specs Reviewed" (yes, no) depending if a human has
  reviewed them or not (and we are ready to start working)
- Add priority (high, "") assigned by GP to mark the ones that are more interesting
  and relevant to current research

- Use this to update research/ideas/README.md

- **Notes**:
  - New table schema in `research/ideas/README.md`:
    `| File | Links | Status | Priority | Assignee | Specs Reviewed | GitHub Issue |`
  - `Specs Reviewed` is `yes` for the 7 rows `in progress` or `done`, `no` for the
    other 118; `Priority` is empty for all rows
  - Rows sorted by `Priority`, then `Specs Reviewed`, then file name
  - Described the two columns in the README text and updated the closing note
  - Updated `helpers_root/.claude/skills/research_idea.rules.md` and
    `research_idea.update_readme/SKILL.md` with the new columns, fill rules, and
    sort order

### [x] Move the proposal from research/ideas/to_review to research/ideas

Update the research/ideas/README.md with the new content

- **Notes**:
  - Moved the 9 idea files from `research/ideas/to_review/` to `research/ideas/`
    with `git mv` and removed the empty `to_review/` dir
  - Replaced the `## Status` block of each file with
    `## Specs` / `- **Complete Specs**: N%`, since the status lives only in the
    README table
  - Added 9 rows to the table in `research/ideas/README.md` (`draft`, empty
    `Priority`, `Specs Reviewed` = `no`) and re-sorted it
  - `herdr_approach_for_tmux.md` and
    `Spurious_Correlations_in_Long_Economic_Time_Series.md` still have no row:
    left to the task "Update the table research/ideas/README.md"

### [x] Move to tutorials

Move class_project/project_descriptions/all_projects.md
class_project/project_descriptions/README.md to tutorials
and update all the references

- **Notes**:
  - Moved both files with `git mv` to `tutorials/README.md` and
    `tutorials/all_projects.md`, keeping the names
  - Rewrote the 551 relative links of `tutorials/README.md` to point to
    `../class_project/project_descriptions/{DATA605,MSML610}/` and
    `../class_project/{data605,msml610}/`: all targets exist on disk
  - Updated the references, including the GitHub URLs, in `class_project/`
    (`README.md`, `gp/README.md`, `gp/email.*.md`, `tasks.md`,
    `project_descriptions/prompt.*.md`),
    `msml610/lectures_source/Class_Mechanics.aux.md`, and
    `research_policies/how_to_join_the_research_team.md`
  - Fixed the stale link `class_project/all_projects.md` in
    `class_project/gp/email.project.md`
  - Updated 5 files in `helpers_root/.claude/` (`tutorial_specs.rules.md`,
    `tutorial_in_60_mins.rules.md`, `related_python_packages.rules.md`,
    `related_python_packages.create/SKILL.md`,
    `templates/tutorial_specs.template.md`)
  - Left the old URL in the binary PDFs `{data605,msml610}/lectures_pdf/Lesson01.1-Intro.pdf`
    until they are regenerated
  - The other tasks of this file still name the old path
    `class_project/project_descriptions/README.md`

### [x] Update files

Update

research/ideas/README.md and class_project/project_descriptions/README.md

with the content of

./class_project/data605/Fall2026/chosen_projects.csv
./class_project/msml610/Fall2026/chosen_projects.csv

Also check the GitHub issues to make sure they are all in sync

- **Notes**:
  - `class_project/project_descriptions/README.md` is now `tutorials/README.md`
  - Took the projects from `chosen_projects.csv` and the students and issues from
    `class_project.csv`, also adding DATA605 River (#834) and igraph (#822), which
    are missing from `chosen_projects.csv`
  - Ran `/class_project.update_gh_issues Fall2026`: filled the issue columns of
    15 rows of `class_project.csv` (DATA605 G1, G3, G4, G6; MSML610 G8 with
    #854, G24, G25, G26, G30)
  - `tutorials/README.md`: added the 25 Fall2026 tool tutorials to their rows,
    appended with `<br>` to the rows already used, with `In_progress` on the
    blank rows and the `Result` dir when it exists
  - `research/ideas/README.md`: set `in progress` and filled `Assignee` and
    `GitHub Issue` for the 21 research ideas of Fall2026
  - Still open, in `class_project.update_gh_issues.Fall2026.md` (not in git):
    - No issue for MSML610 G14 (#934 is from the G8 team), G20 (#992 closed,
      #924 asks for a switch), G37 AutoGluon, G38 trl
    - G28 `research/Causal_Analysis_of_Agent_Skill_And_Luck/` has no idea file
    - GitHub project #8: 12 issues of the tables are missing from it
  - Set `Done` / `done` in the READMEs for the 5 projects `Done` in project #8:
    MLlib (#656), Polars (#751), Gensim (#782),
    `Counterfactual_Attribution_of_Agent_Failures.md` (#677),
    `Mean_Variance_Optimization_with_NN.md` (#760)

### [x] Where to move class_project/how_to_contribute.md

- Is it redudant?
- Does it apply to both class projects and research?

- **Notes**:
  - Redundant in part: `class_project/README.md`,
    `research_policies/pr_process.how_to_guide.md`, and `research/Noesis/docs/08-how_we_work.md`
    repeat its branch and PR steps; only the fork and `upstream` sync steps were
    unique to it
  - It applies to both: nothing in it is class specific, and both class docs and
    research docs (onboarding issue template, `pr_process.how_to_guide.md`, Noesis)
    link to it
  - Moved it with `git mv` to `research_policies/fork_and_pr.how_to_guide.md`, next to
    `pr_process.how_to_guide.md`, and added an intro on who uses it
  - Fixed the stale repo name `umd_classes` -> `gpsaggese.github.io` in the clone,
    `upstream`, and commit examples, and replaced `Fixes ...` with
    `Closes #{issue_number}`, as in `pr_process.how_to_guide.md`
  - `class_project/README.md` section "Create a Local Branch to Work in" now links
    to the guide for the fork steps instead of cloning upstream
  - Updated the references in `README.md`, `CLAUDE.md` (it named a root
    `how_to_contribute.md` that did not exist), `.github/ISSUE_TEMPLATE/research_onboarding.md`,
    `research_policies/pr_process.how_to_guide.md`, `class_project/gp/README.md`,
    `class_project/gp/email.MSML610_Fall2026.md`, and `research/Noesis/docs/`
  - Left as is: `research/Noesis/docs/08-how_we_work.md` still uses
    `Fixes gpsaggese/umd_classes#N` (it has its own `TODO(javin)`), and about 60
    other files still name the old repo `umd_classes`

### [x] 

Move the `## Projects Not Yet Covered` that are not tutorials but research
projects to research/ideas/README.md

- **Notes**:
  - Per GP, all the 19 rows of the table in `tutorials/README.md` section
    `## Projects Not Yet Covered` are research projects (DATA605 Spring2023
    `ml_projects/` and Spring2026); the 4 bullets stay there as tutorials
  - Created 15 idea files in `research/ideas/` from the content of the result
    dirs: `Implement_Avellaneda_model.md`, `Predict_*.md` (3),
    `Implement_sandbox_for_*.md` (10), and
    `Benchmarking_in_Agentic_Reasoning_for_Data_Science.md`
    - `Blockchain` and `Blockchain_2` (same team, Issue23) share
      `Implement_sandbox_for_Blockchain.md`; `GitHub_2` became
      `Implement_sandbox_for_GitHub.md`
    - `SorrIssue3_Implement_Avellaneda_model` and
      `SorrIssue4_Predict_bid_ask_movements_with_order_book_data` have no code,
      so their files are stubs (10% specs)
  - `research/ideas/README.md`: added the 15 rows (`done`, empty `Priority`,
    `Specs Reviewed` = `no`) with `[result]` links in `Links`, and re-sorted
  - The 3 projects with an idea file (`Benchmarking_Data_Science_Agents`,
    `Build_A_Conversational_Diagram_Designer`, `Comparison_of_Data_Science_Agents`)
    keep their Fall2026 values and got `[Spring2026 result]` links in `Links`
  - `tutorials/README.md`: removed the table and added a pointer to
    `research/ideas/README.md`

### [x] Update and sync

Update the table research/ideas/README.md with /research_idea.update

tutorials/README.md

with 

research/ideas/README.md

- **Notes**:
  - Update: added the `draft` row of
    `Spurious_Correlations_in_Long_Economic_Time_Series.md` to
    `research/ideas/README.md`
    - Per GP, `herdr_approach_for_tmux.md` has no row: it is a supporting note of
      `Track_Agents_in_Tmux.md`, not an idea
  - Sync: no project is in both `tutorials/README.md` and `research/ideas/README.md`
  - Per GP, only added `[result]` links to the `Links` column of the 11 research
    rows with a Fall2026 result dir on disk (`[Fall2026 result]` for
    `Comparison_of_Data_Science_Agents.md`, which already had a Spring2026 one)
  - Left as is:
    - `Cross_exchange_arbitrage_CEX_CEX` (Spring2023 `ml_projects/`) is still in
      the DATA605 table of `tutorials/README.md`
    - `Causal_analysis_of_deal_or_no_deal.md` is `draft` with no assignee, but has
      issue #672 and the result dir `UmdTask672_Fall2026_CAASL_...`

### [x] 

research/ideas/README.md and tutorials/README.md have a different schema, like

| Project name | Status | Authors | GitHub Issue | Result | Session |

| File | Links | Status | Priority | Assignee | Specs Reviewed | GitHub Issue |

Instead they need to have the same schema like

| Project name | Link | Priority | Status | GitHub Issue | Session | Result |

- Project name: the name of the md file or of the package (AWS_Glue) without `
- Link: link to the description as a clickable link [link](https://github....
- Priority: high or ""

- Status: status should be
01.draft
02.ready
03.in_progress
04.done

- GitHub issue: all the ones with 04.done need to have a link with 

- Remove "specs reviewed" since 02.ready, 03.in_progress and 0.4 done must have specs
  already reviewed, while the ones in 01.draft need to be reviewed so they can pass
  to "0.2ready" state

- Session: when the work was done (e.g., DATA605_Fall2026)
- Result: a link to the repo with the result

- All the rows with 04.done need to have GitHub Issue, Session, Result set

- Change the skills and the document

- **Notes**:
  - Per GP, both READMEs now use
    `| Project name | Link | Priority | Status | Authors | GitHub Issue | Session | Result |`
    (`Authors` kept, merging the old `Assignee`)
  - `research/ideas/README.md` (150 rows): `draft`/`ready`/`in progress`/`done` ->
    `01.draft`/`02.ready`/`03.in_progress`/`04.done`; dropped `Specs Reviewed`;
    moved the result links out of `Links` into `Result`, with `Session` taken from
    the result path
  - `tutorials/README.md` (328 rows): empty status -> `02.ready` (per GP),
    `In_progress` -> `03.in_progress`, `Done` -> `04.done`; sessions now have the
    course prefix (e.g., `DATA605_Spring2025`)
  - `Link` and `Result` use absolute `.../tree/master/...` URLs; all 726 links
    resolve to paths on disk; empty cells replace `-` and `—`
  - Rows sorted by `Priority`, then `Status`, then project name
  - `Causal_Analysis_of_Success_in_Modern_Society`: added issue #200 and its result
    `msml610/Fall2025/projects/UmdTask200_..._Success_in_Modern_Society`
    (`MSML610_Fall2025`)
  - `TODO` marks the 04.done values still to find:
    - `GitHub Issue` of the 14 Spring2023 research rows (`SorrIssue*`, `Issue2*`:
      the Sorrentum repo is not reachable)
    - `GitHub Issue` of 11 tutorial rows (Avro, Spring2024 Redis / Rapidminer /
      ORM, Cross_exchange_arbitrage_CEX_CEX, Redis_Cache_Optimization,
      CausalInference, SBert, Weights & Biases) and `Result` of Polars (#751)
    - Some multi-result cells still have `—` for one of their results (e.g.,
      EconML, Apache_Kafka)
  - Rules: the shared schema is in `research_idea.rules.md`
    `# README Tracking Table`; `tutorial_specs.rules.md` points to it
  - Updated `research_idea.update_readme`, `research_idea.format`,
    `research_idea.write_draft_paper`, `tutorial_in_60_mins.rules.md`, and
    `class_project/project_descriptions/prompt.update_README.md`

### [x]

In research/ideas/README.md 

if Authors	or GitHub Issue	or Session	or Result is set then it's in 03.in_progress or
04.done

If Session or Result it must 04.done

If there is a result dir, you can extract the Session from that file

- **Notes**:
  - `research/ideas/README.md`: moved 6 rows from `01.draft` to `03.in_progress`
    and re-sorted the table
    - 5 with only a GitHub issue (per GP): `AI_Technical_Debt_Management` (#409),
      `Analysis_of_Venture_Capital_Predictive_Power` (#385),
      `Causal_Analysis_of_Age_and_Startup_Success` (#542),
      `Causal_Analysis_Planning_vs_execution` (#418),
      `Comparison_of_Refactoring_Agents` (#426)
    - `Causal_analysis_of_deal_or_no_deal` (#672, Fall2026 result dir)
  - Per GP, relaxed "Session or Result means `04.done`": a row in `03.in_progress`
    can have `Session` and `Result` of the ongoing work, so the 10 `03.in_progress`
    rows with a result dir keep their status
  - Every row with a `Result` has the `Session` of its result dir, in both READMEs;
    `tutorials/README.md` needed no change to its rows
  - Wrote the rules in `research_idea.rules.md` `## Cell Values` and
    `## Who Sets the Values`, the fill steps and checks in
    `research_idea.update_readme/SKILL.md`, and the column notes of both READMEs
