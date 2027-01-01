# Documentation Chapter Implementation Plan

- Follows `.claude/skills/sw_project.rules.md`

## Goal

- Extend Lesson 08, "Documenting Code", with how to keep markdown and docs clean and
  up to date with scripts and agents
- It answers four questions:
  1. How do we document software in the age of AI?
  2. Which tools exist in open source, and which have we developed?
  3. How do we keep the docs updated?
  4. Which template does each doc use?

## Plan Hierarchy

- This file: the new slides, and the PRs
- [`03-decisions.md`](/specs/UmdTask1142_Plan_the_chapter_on_maintaining_markdown_and_documentation/03-decisions.md):
  why the chapter is organized this way
- `- [ ]` is an unmerged PR and `- [x]` is a merged PR

## Roadmap

- `v0.1`: The book map describes the new content of the chapter
  - [ ] `PR_A1`
- `v0.2`: A student learns how to keep markdown clean
  - [ ] `PR_B1`
- `v0.3`: A student learns how to find and update a stale doc
  - [ ] `PR_C1`
- `v0.4`: A student picks the right template for a doc
  - [ ] `PR_D1`
- `v1.0`: The claims and the references of the lesson are checked
  - [ ] `PR_E1`

# Component Specs

## What Lesson 08 Has Today

- Slides:
  [`Lesson08.01_Documenting_Code.smd`](/book_AI_Software_Engineering/lectures_source/Lesson08.01_Documenting_Code.smd)

| Question                  | Covered                                                    | Missing                                                      |
| :------------------------ | :--------------------------------------------------------- | :----------------------------------------------------------- |
| Document in the age of AI | Two readers, Diataxis, `CLAUDE.md`                         | Files for people and files for agents follow different rules |
| Open-source and our tools | Vale, lychee, levels of the AI doc tools                   | Formatters, `lint_text.py`, `cc_lint.py`, one comparison     |
| Keep the docs updated     | Docs in the same PR, READMEs with an agent, the stale idea | Numbers from a real repo, a script                           |
| Templates                 | The project docs                                           | Which doc uses which template                                |

## Two Readers

- 1 new slide, after "CLAUDE.md as the Agent's Manual"

1. **One Rule per Reader**
   - The same reference is written in two ways: a link in a file for people, a plain
     path in a file for agents
   - Why: a person clicks, an agent opens the path, and a link costs tokens
   - Number: `helpers` has 290 markdown files for people and 295 for agents

## Keeping Markdown Clean

- New section, 7 slides, before "Maintaining Docs"

1. **Markdown Drifts Too**
   - Many authors and agents: bullets, headers, quotes, and line lengths all differ
   - The cost: a diff full of format changes hides the change that matters
2. **Code for the Format, an LLM for the Judgment**
   - A table with some rules, and who checks each one
   - E.g., title case: a script; "the text is clear": an LLM
3. **Formatters**
   - What `prettier`, `mdformat`, and `flowmark` do, and what they do not: the house
     rules
   - Example: a messy file before and after `lint_text.py`
4. **Do Not Lose Content**
   - `lint_text.py --check` compares the text before and after the format
   - A fixer must pass two tests: the rendered text is the same, and a second run
     changes nothing
5. **Written Rules Checked by an LLM**
   - `cc_lint.py` reads the `*.rules.md` files and applies them
   - When to use it: after the scripts, on the files that changed
6. **Links as a Check**
   - A path that is a link can be tested, a path in plain text cannot
   - Report instead of guessing: `README.md` in a post is not the `README.md` of the
     repo
   - Number: 1,501 paths in `helpers` can become links
7. **The Pipeline**
   - The phases: format, links, written rules, update of the content
   - One config file, as in `ruff`, and each phase runs by itself
   - Specs: [gpsaggese/helpers#1563](https://github.com/gpsaggese/helpers/pull/1563)

## Maintaining Docs

- 2 new slides after "Finding Stale Docs Incrementally", and changes to 2 slides

1. **How Stale Are Our Docs?**
   - Compare the last commit of each README with the one of its code, in `helpers`,
     on Dec 31, 2026:

     | What                       | Total | Older than the code |
     | :------------------------- | ----: | ------------------: |
     | READMEs of a script        |    16 |                   8 |
     | READMEs of a dir with code |    24 |                  12 |

   - Without the commits that touch more than 100 files, the 8 become 3
   - Lesson: the date finds the candidates, and does not prove that a doc is wrong

2. **From a Skill to a Script**
   - The script picks the stale docs, and the LLM updates only those:
     `update_md.py --action update_content`
   - A person reviews the diff
3. "Finding Stale Docs Incrementally": link it to the numbers above
4. "Checks That Catch Drift": add the check of the paths, and answer its two
   `TODO(gp)`

## Templates

- New section, 2 slides, after "Maintaining Docs"

1. **Start From a Template**
   - A template gives the same structure to people and agents, and a skill can fill
     it
2. **Which Doc Uses Which Template**

   | Doc                                      | Template                                         |
   | :--------------------------------------- | :----------------------------------------------- |
   | README of a script, of a dir             | `readme_file`, `readme_dir`                      |
   | Architecture                             | `architecture_doc`                               |
   | Specs, task, workflow                    | `specs`, `task`, `workflow`                      |
   | Issue, PR                                | `todo_issue`, `github_pr_description`            |
   | Tutorial, how-to, reference, explanation | `docs/documentation_meta/all.*_template.md`      |
   | Project docs                             | `docs/planning/template/`                        |
   | Slides, book map, research idea          | `slides`, `book_map`, `research_idea`            |
   | Blog post                                | Missing: the structure is in the `blog.*` skills |
   | `CLAUDE.md`                              | Missing                                          |
   - The templates with only a name are in `.claude/templates/`

## Open Source and Our Tools

- One table, used in "Keeping Markdown Clean"

| Kind        | Open source                        | Ours                                | Code or LLM |
| :---------- | :--------------------------------- | :---------------------------------- | :---------- |
| Formatter   | `prettier`, `mdformat`, `flowmark` | `lint_text.py`, on top of them      | Code        |
| Linter      | `markdownlint-cli2`, `rumdl`       | `lint_text.py`                      | Code        |
| Prose rules | Vale                               | `cc_lint.py`                        | Code, LLM   |
| Links       | lychee, `markdown-link-check`      | `check_links.py`, `fix_md_links.py` | Code        |
| Doc agent   | readme-ai                          | `readme_*` skills, `update_md.py`   | LLM         |
| Doc site    | MkDocs, Sphinx, Docusaurus         | None                                | Code        |

- `fix_md_links.py` is only in the specs, see
  [gpsaggese/helpers#1562](https://github.com/gpsaggese/helpers/issues/1562)

## Changes to the Book Map

- In `## 08` of [`book_map.md`](/book_AI_Software_Engineering/book_map.md)
- Goals, add:
  - Keep markdown consistent, with scripts for the format and an LLM for the judgment
  - Find the stale docs and update them with a script
  - Start every doc from a template
- Topics, add:
  - "Keeping Markdown Clean" and "Templates", with the slides above
  - In "Maintaining Docs": measuring the drift, and the update script
- Lesson materials, add:
  - [`in_30_mins.helpers_cc_lint.md`](/website/docs/blog/posts/in_30_mins.helpers_cc_lint.md)
  - [`draft.in_30_mins.helpers_lint_text.md`](/website/docs/blog/posts/draft.in_30_mins.helpers_lint_text.md)
  - `helpers_root/docs/documentation_meta/all.markdown_tools.explanation.md`
  - `helpers_root/dev_scripts_helpers/documentation/lint_text.README.md`

## Open Questions

1. Which skill keeps the docs updated today? Is
   `update_md.py --action update_content` the one to build the script on?
2. Is a section of Lesson 08 fine, or should it be its own chapter?
3. What else should the chapter cover? Some candidates:
   - Docs of notebooks and tutorials
   - How to measure if a doc is useful, beyond being up to date
   - The cost of an LLM check per file

# PRs

## `PR_A1`: [ ] Update the Book Map

- Depends on the answer to the second open question
- **Result**: the map describes the new content

## `PR_B1`: [ ] Add the Section "Keeping Markdown Clean"

- The 7 slides above, the slide "One Rule per Reader", and the table of the tools
- Depends on `PR_A1`
- **Result**: a student can choose between a script and an LLM for a rule

## `PR_C1`: [ ] Extend "Maintaining Docs"

- Depends on `PR_A1`, and on the first open question for the slide on the script
- Add the script that counts the stale READMEs, so that the numbers can be repeated
- **Result**: a student can find the stale docs of a repo

## `PR_D1`: [ ] Add the Section "Templates"

- Depends on `PR_A1`
- **Result**: a student picks the template of a doc

## `PR_E1`: [ ] Check the Claims and the References

- Go through the `TODO(gp)` left in the slides, e.g., the years and the papers
- **Result**: each claim has a source that was checked

## Conventions

- **Slides**: `.claude/skills/slides.rules.md`, with a `// From:` line for each
  source
- **Each PR with slides**: rebuild the PDF of the lesson, and look at the new slides
