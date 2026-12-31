# Documentation Chapter Decisions

- Follows `.claude/skills/sw_project.rules.md`

### `D1` (A section of Lesson 08, not a new chapter)

- **Decision**: markdown maintenance is a new section of Lesson 08, "Keeping Markdown
  Clean"
- **Why**: it has the same goal as the lesson, docs that people and agents can trust,
  and it needs only about 7 slides
- **Alternatives**: its own chapter: it would repeat the two readers, the drift, and
  the READMEs of Lesson 08
- **Status**: proposed

### `D2` (Code for the format, an LLM for the judgment)

- **Decision**: the section is built on one idea: a script fixes what a rule can
  decide, and an LLM checks only the rest
- **Why**: a script gives the same result each time, and costs no tokens
- **Alternatives**: a list of tools, one per slide: it goes out of date, and does not
  say when to use each one
- **Status**: proposed

### `D3` (Our pipeline is the example)

- **Decision**: the new section uses the markdown pipeline of `helpers` as its
  example, and the other sections keep the "Estimate Paper Quality" one
- **Why**: the pipeline has real numbers, tests, and problems to show
- **Alternatives**: the "Estimate Paper Quality" example: it has few markdown tools
- **Status**: proposed

### `D4` (Measure the drift on our own repos)

- **Decision**: the claims on drift use numbers measured on `helpers`
- **Why**: the lesson says that docs rot, but has no number from our repos
- **Alternatives**: only cite the papers: their claims are still to check, see the
  `TODO(gp)` in the slides
- **Status**: proposed

### `D5` (One PR per section)

- **Decision**: first the map, then one PR per section of slides
- **Why**: each PR is easy to review
- **Alternatives**: one PR with all the slides
- **Status**: proposed
