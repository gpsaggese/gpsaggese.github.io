# Goal
- Create the slides of one lesson from a chapter TOC of a book map
- For lessons from an ad-hoc list of topics (no book map) use
  `book_scripts/prompt.slides.create_from_topics.md`
- The steps shared with that prompt are in
  `book_scripts/prompt.slides.create_common.md`

# Parameters
- The user passes the parameters as options when executing this prompt:
  ```text
  claude> Execute book_scripts/prompt.slides.create_from_book_map.md
          --dir <DIR> --book <BOOK> --chap "<CHAP>" [--id <ID>]
  ```
- The required options have no default:
  - `--dir <DIR>`: root of the repo
  - `--book <BOOK>`: book directory
  - `--chap "<CHAP>"`: H2 chapter of `<DIR>/<BOOK>/book_map.md`
    - The topics come from `### Topics` of that chapter
- The optional options are:
  - `--id <ID>`: lesson index inside the chapter, two digits (default: `01`, the
    first lesson)
- E.g.,
  ```text
  claude> Execute book_scripts/prompt.slides.create_from_book_map.md
          --dir /Users/saggese/src/umd_classes2
          --book book_AI_Software_Engineering
          --chap "## 13: Software Architecture Guidelines"
  ```
- If a required option is missing, stop and ask for it
  - Do not guess it, and do not take it from an example in this file
- If `<DIR>/<BOOK>/book_map.md` or `<CHAP>` does not exist, stop and report it

- Derive the other variables of the output file from `<CHAP>`
  - `<CHAP_NUM>`: chapter number from `<CHAP>`, two digits
  - `<TITLE>`: chapter title from `<CHAP>` with words joined by `_`
  - E.g., `## 01: Why Decisions, Not Predictions` becomes
    `book_springer/lectures_source/Lesson01.01_Why_Decisions_Not_Predictions.smd`

<!--
// Examples of parameters (to ignore)
// --dir /Users/saggese/src/umd_classes2
// --book book_AI_Software_Engineering
// --chap "## 13: Software Architecture Guidelines"
//
// --dir /Users/saggese/src/umd_classes1
//
// --book book_AI_Software_Engineering
// --chap "## 01: LLM-Assisted Code Generation"
// --chap "## 02: AI Pair Programming Workflows"
// --chap "## 03: Prompt Engineering for Code"
// --chap "## 04: Retrieval-Augmented Generation for Codebases"
// --chap "## 14: Human-AI Collaboration Patterns"
//
// --book book_Decentralized_AI
// --chap "## 01: Blockchain Consensus Foundations"
-->

# Workflow

## Understand the Plan
- The format of a book map is in `.claude/skills/book_map.rules.md`
- Read carefully the entire table of content `<DIR>/<BOOK>/book_map.md`
- Read the target chapter `<CHAP>` that you need to convert from TOC into
  slides

## Collect the Related Material
- Read
  - `### Goals` and `### Topics` of `<CHAP>`
  - The slide material pointed by `### Lesson Materials`, if present
  - The papers and books pointed by `### Papers` and `### Books`
  - The pointers in `<DIR>/<BOOK>/resources.md`, if present
- Read the lessons already generated in `<DIR>/<BOOK>/lectures_source/Lesson*`
  and make sure that
  - There is a single logic flow with the rest of the lessons
  - There is no repetition with respect to the rest of the lessons
    - A lesson can point back to another lesson (see
      `.claude/skills/slides.rules.md`, "Do Not Cross-Reference Other
      Lessons")

## Create the Lesson
- Execute `book_scripts/prompt.slides.create_common.md`
  - The topics are `### Topics` of `<CHAP>`
  - The material read is `### Lesson Materials`, `### Papers`, `### Books`,
    and `<DIR>/<BOOK>/resources.md`
