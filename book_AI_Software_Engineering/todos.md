# IN PROGRESS

### [.] Merge Into the TOC

- Merge the topics from
  helpers_root/papers/AIgentic_Development_System
  into
  book_AI_Software_Engineering/resources.md

- Merge the resulting 
  helpers_root/papers/AIgentic_Development_System
  into
  book_AI_Software_Engineering/book_map.md

### [.] Review current content

```
> gen_slides.py -i book_AI_Software_Engineering/00.01
```

- [x] Lesson00.01_History_of_Software_Engineering.smd
- [ ] Lesson01.01_LLM_Assisted_Code_Generation.smd
- [ ] Lesson02.01_AI_Harness.smd
- [ ] Lesson03.01_AI_Pair_Programming_Workflows.smd
- [ ] Lesson04.01_Prompt_Engineering_for_Code.smd
- [ ] Lesson05.01_Skills_Organization_and_Management.smd
- [ ] Lesson06.01_Human_AI_Collaboration_Patterns.smd
- [ ] Lesson07.01_Code_Cosmetics.smd
- [ ] Lesson08.01_Documenting_Code.smd
- [ ] Lesson11.01_Planning_Software.smd
- [ ] Lesson12.01_Software_Architecture_Guidelines.smd
- [ ] Lesson13.01_Principles_of_Good_Software_Design.smd
- [ ] Lesson15.01_GitHub_Projects_and_Workflows.smd
- [.] Lesson16.01_Reviewing_Pull_Requests.smd

# BACKLOG

###

- The body text of the AI Software Engineering book still says "this lesson" (22 lines).

### [ ] Add a compilation date in the first slide
- Compiled: use current timestamp (Date + Time in local time with time zone)

### [ ] Add a last file modification in the first slide
- Last modified: use the timestamp of the smd file (Date, Time in local time with
  time zone)

### [ ] For books rename Lesson -> Chapter
- Use metadata to specify this?

### [ ] For books rename Instructor -> Authors
- Use metadata to specify this?

### [ ] Allow a version to be specified
- Version: ...

## Chap 8

### [ ] Create a State-of-the-art review for Chap 8

### [ ] Update Chap 8 and 16 with other authors

## Chap 16

### [.] Create a State-of-the-art review for Chap 16

book_AI_Software_Engineering/sota.ai_code_review.md

- Find 

/sota....
/academic_papers.find "<QUERY>"
/published_books.find "<QUERY>" (related_books)
/text.search_hn "Tools for AI code review" --save=hn.md

### [.] Generate slides for Chapter 16

- [x] Execute book_scripts/prompt.slides.create_from_book_map.md with
  DIR="/Users/saggese/src/umd_classes2_911", BOOK="book_AI_Software_Engineering",
  CHAP="## 16: Reviewing Pull Requests".

- [.] Skeleton approved. Run the "Create Slides" step of
  book_scripts/prompt.slides.create_common.md on
  book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd,
  using its // From: files as the material. Edit that file in place.

F=book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd
gen_slides.py -i book_AI_Software_Engineering/16.01
lint_text.py -i $F --check

/slides.review book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd
/slides.add_visuals book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd
/slides.add_references book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd

> gen_slides.py -i book_AI_Software_Engineering/16.01 --action release

Commit the slides, finish reviewing them, then run gen_book_chapter.py, which writes the Typst chapter. The steps come from book_scripts/all.create_book_chapters.how_to_guide.md.

1. Settle the slides first
- Resolve the TODO(gp) comments, because the chapter turns each slide's claims into prose. The most important are "Advisory or Blocking" (no source), the prices, and the pyramid orientation.
- Run the review skills, and pick which fixes to apply:
claude> /slides.review book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd
claude> /slides.add_visuals <same file>
claude> /slides.add_references <same file>
- Commit the .smd. The chapter header records a git hash, and /book_chapter.update_from_source later uses it to find what changed in the slides.

### [ ] Merge in the slides
- This can 
- 1451: Implement tools to automate PR review (helpers)
- https://github.com/gpsaggese/helpers/issues/1550
- book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd

### [ ] Write paper "A workflow for AI code review"

- We can use the chapter 16
  book_AI_Software_Engineering/book/Lesson16.01_Reviewing_Pull_Requests.pdf
  book_AI_Software_Engineering/book/Lesson16.01_Reviewing_Pull_Requests.typ
- [ ] Add authors

2. Generate the chapter
> gen_book_chapter.py -i book_AI_Software_Engineering/16.01 --mode typst_aima \
    --llm_backend hllm_cli_exec \
    --model openrouter/anthropic/claude-opus-4.6
- This writes book_AI_Software_Engineering/book/Lesson16.01_Reviewing_Pull_Requests.typ, fixes compile errors, and renders the PDF.
- It is a paid call that sends the slides to OpenRouter. Your API key is set.
- I left out the guide's --no_incremental, since no chapter exists yet. Add it only to regenerate, because it overwrites hand edits.

3. Polish the chapter
claude> /text.humanize <TYP_FILE>
claude> /book_chapter.fix_headings <SMD_FILE> <TYP_FILE>
claude> /book_chapter.improve_text_tags <TYP_FILE>
claude> /book_chapter.fix_rendered_pdf <TYP_FILE>
Run fix_headings before you edit the slides again, since it matches headings by line number.

### [ ] Implement gcd
- Implement a Python script gcd that
  - Uses a coding agent to creates a one line description of the current change using
    the semantic commit
  - Create a commit message using a template
  - Create a command line to commit

### [ ] Handle the multi-repo
- Reorg the scripts to use --submodule or not consistently

### [ ] Document and build various GH workflows
- Given a single branch
  - Peel off one PR and merge it
    `/github_branch.copy`
  - Split in PRs and merge them
  - Merge as it is and move to the next one

### [ ] Improve Review Flow

- Merge in `/github_pr.describe`
  /review.create_demo                             Write code_demo.md, a short demo of a tool: what to run and what it generates (project)
  /review.create_code_tour                        Write code_tour.md, a leveled checklist to understand the code, docs, and tests of a dir (project)

### [ ] Clean up the github_pr targets

> mdm skill des github_pr
github_pr.audit_open ..................... List the open PRs of one or more repos in a markdown table, with their issue and size
github_pr.create_child ................... Write instructions to build a child PR from a branch or PR
github_pr.describe ....................... Describe one or more PRs in a fixed format, score complexity and quality, and suggest a review order
github_pr.get_ready_to_merge ............. Get a PR to a state where it can be reviewed and merged
github_pr.pass_ci_tests .................. Monitor GitHub CI checks for a PR and fix any failures until they pass
github_pr.pass_local_tests ............... Make the local unit tests pass for a PR
github_pr.run_related_tests .............. Find and run the tests related to the code changed by a PR
github_pr.split_branch ................... Split current Git changes into small, cohesive PRs to simplify merging
github_pr.write_title_and_description .... Find a title and a description for a Pull Request, and the command to apply them

### [ ] Add info about workflows

- Add workflows for PR review
  - Workflows for specs
  - Workflows for markdown
  - Workflows for lint
  - Workflows for review
  - Workflows for setting up GitHub / project
  - Workflows for setting up permissions GitHub / Googledrive

### [ ] Consolidate book_scripts into helpers / research

> ls book_scripts/
prompt.book_chapter.create_latex_from_slides.md     prompt.slides.create_common.md                      prompt.slides.fill_skeleton_from_slides.md
prompt.book_chapter.create_typst_from_slides.md     prompt.slides.create_from_book_map.md               README.md
prompt.book_chapter.update_from_slides.md           prompt.slides.create_from_topics.md                 README.md.figs
prompt.book_map.find_references.md                  prompt.slides.extract_skeleton.md
prompt.pipeline.review_slides_and_create_chapter.md prompt.slides.fill_skeleton_from_files.md

- Understand what are the prompts indespensible

- Move the prompts to skill

README -> Workflow document

### [ ] Write AI_Sw_Eng_Book

~/src/umd_classes2_911

- Repos: umd_classes, helpers
  - [x] 'UmdTask911_Write_AI_Sw_Eng_Book_1'
  - [ ] 'UmdTask911_Write_AI_Sw_Eng_Book_2'

### [ ] Test and document skills

[ ] Superpowers                                          Anthropic Directory · 1.1M installs
Core skills library for Claude Code: TDD, debugging, collaboration patterns, and proven techniques
[ ] code-review                                          Anthropic Directory · 477.6K installs
Automated code review for pull requests using multiple specialized agents with confidence-based scoring
[ ] context7                                             Anthropic Directory · 441.5K installs
Upstash Context7 MCP server for up-to-date documentation lookup. Connects to Context7's hosted remote MCP server (https://mcp.context7.com/mcp) — no local Node.js or…
[ ] skill-creator                                        Anthropic Directory · 429K installs
Create new skills, improve existing skills, and measure skill performance. Use when users want to create a skill from scratch, update or optimize an existing skill, …
[ ] code-simplifier                                      Anthropic Directory · 371.4K installs
Agent that simplifies and refines code for clarity, consistency, and maintainability while preserving functionality

[ ] claude-md-management                                 Anthropic Directory · 314K installs
Tools to maintain and improve CLAUDE.md files - audit quality, capture session learnings, and keep project memory current.

[ ] feature-dev                                          Anthropic Directory · 269.2K installs
Comprehensive feature development workflow with specialized agents for codebase exploration, architecture design, and quality review

[ ] claude-code-setup                                    Anthropic Directory · 221.5K installs
Analyze codebases and recommend tailored Claude Code automations such as hooks, skills, MCP servers, and subagents.
[ ] ralph-loop                                           Anthropic Directory · 199.3K installs
Continuous self-referential AI loops for interactive iterative development, implementing the Ralph Wiggum technique. Run Claude in a while-true loop with the same pr…

✔ anthropic-skills:computer-use                 Skill   claude.ai sync · ~241 tok · never used
✔ anthropic-skills:deep-research                Skill   claude.ai sync · ~150 tok · never used

### [ ] Generate Slides

// From book_scripts/README.md
```
claude> /model opus

- Modify book_scripts/prompt.slides.create_from_book_map.md to generate
claude> Execute book_scripts/prompt.slides.create_from_book_map.md without asking for confirmation

> gen_slides.py -i book_AI_Software_Engineering/15.01
> gen_slides.py -i book_AI_Software_Engineering/15.01 --action release

> lint_text.py -i book_AI_Software_Engineering/lectures_source/Lesson05.01*.smd --check

claude> /slides.review Lesson01.01_LLM_Assisted_Code_Generation.smd
claude> /slides.add_visuals Lesson01.01_LLM_Assisted_Code_Generation.smd
claude> /slides.add_references Lesson01.01_LLM_Assisted_Code_Generation.smd
```

- Create slides and book chapter
```
claude> Execute book_scripts/prompt.pipeline.review_slides_and_create_chapter.md book_AI_Software_Engineering/lectures_source/Lesson05.01_Skills_Organization_and_Management.smd

> run_typst.py --input msml610/book/Lesson01.2-AI_and_Machine_Learning.typ

> /text.humanize
> /book_chapter.fix_headings
> /book_chapter.improve_text_tags

Edit book chapter

run_typst.py --compress_pdf
> compress_pdf.py --input msml610/book/Lesson01.3*.pdf
```

###
- [ ] Template
  - [ ] book_scripts/prompt.slides.create_from_book_map.md
  - [ ] /slides.review <smd>
  - [ ] /slides.add_visuals <smd>
  - [ ] /slides.add_references <smd>
  - [ ] book_scripts/prompt.pipeline.review_slides_and_create_chapter.md

- [ ] Lesson01.01_LLM_Assisted_Code_Generation.smd
  - [x] book_scripts/prompt.slides.create_from_book_map.md
  - [ ] /slides.review
  - [.] /slides.add_visuals
  - [x] /slides.add_references
  - [x] book_scripts/prompt.pipeline.review_slides_and_create_chapter.md

- [ ] Lesson05.01_Skills_Organization_and_Management.smd
  - [ ] book_scripts/prompt.slides.create_from_book_map.md
  - [ ] /slides.review
  - [ ] /slides.add_visuals
  - [ ] /slides.add_references
  - [ ] book_scripts/prompt.pipeline.review_slides_and_create_chapter.md

- [ ] Lesson11.01_Planning_Software.smd
  - [x] book_scripts/prompt.slides.create_from_book_map.md
  - [ ] /slides.review
  - [ ] /slides.add_visuals
  - [ ] /slides.add_references
  - [ ] book_scripts/prompt.pipeline.review_slides_and_create_chapter.md

### [ ] Rename chapters

- In book_AI_Software_Engineering/book_map.md
  - Rename / reorg chapters

### [ ] Rename book_AI_Software_Engineering -> book_AI_Sw_Eng

### [ ] Download Books and Add Them to Kindle

- Book_AI_Software_Engineering/book_info.md

### [ ] Use example as unit test
- This example should be also used as "unit tests", e.g., running
  prompts to see what is generated

### [ ] Changes to L11.01

- Change "Capturing an Idea" to a slide about describing the idea as an informal
  natural language description

### [ ] Generate a Typst

From book_scripts/README.md
- book_scripts/prompt.book_chapter.create_typst_from_slides.md

### [ ] Align book_map.md with book_map.rules.md

- In `book_AI_Software_Engineering/book_map.md`
  - [ ] Use `NN:` instead of `NN,` in the Short TOC
  - [ ] Remove the `Part <N>:` prefix from the part rows of the Roadmap
  - [ ] Add `## Tutorials` after the Roadmap table
  - [ ] Chapters 14 and 19: keep only the `// TODO(gp)` line in
        `### Lesson Materials`, without `[100%]`

# DONE

### [x] Come up with example
- Read book_AI_Software_Engineering/book_map.md and come up with 3 potential running
  example of a software system that can be used for the entire book
- Output: book_AI_Software_Engineering/running_example.md
- Decision: use `shortlink` (URL shortener service)

### [x] Update with running example
- Add a reference to book_AI_Software_Engineering/running_example.md as running
  example to book_AI_Software_Engineering/book_map.md
- Update Lesson12.01_Planning_Software.smd with book_AI_Software_Engineering/running_example.md
  instead of the pipeline to download and process papers

### [x] Merge Chapters

Why there are two chapters that seem to be overlapping

- 10: Reviewing Existing Code

- 16, Reviewing Pull Requests

Should they merged?

- **Notes**:
  - Decision: keep both chapters, since 10 is about understanding code and 16 is
    about gating a PR
  - Renamed chapter 10 to "Understanding Existing Code" in `book_map.md`
  - No renumbering and no file renames, since chapter 10 has no deck

### [x] Extend Review Flow

- Improve `/github_pr.describe` adding a section describing cohesive changes with
  - Description for each chunk of changes
  - Involved files for each file
  - A script to review the chunks one by one with i git_branch_diff --files ...

- **Notes**:
  - Added a `Change Chunks` section to the skill and its review template in
    `helpers_root`, with a description and files for each chunk
  - The skill writes `github_pr.describe.<PR_NAME>.review_chunks.sh` from the new
    template `github_pr_review_chunks.template.sh`
  - Updated `docs/coding/all.review_pr.how_to_guide.md`
  - Tested the script template with stubbed `git` and `i`, not on a real PR
