# BACKLOG

### [ ] Create workflow skill

/workflow.create

### [ ] Create workflow for a book

- Create "book_map → slides → chapter"

book_scripts/all.create_book_chapters.how_to_guide.md

### [ ] Refactor existing workflows using the rules

Propose how to refactor the workflows below according to
./helpers_root/docs/tools/ai/all.workflows.explanation.md

Is there something that is not compatible with the workflow rules?

- Mostly skills

│ tools/ai/all.ai_workflows.how_to_guide.md                │ Index of AI workflows by topic (start here)
│ tools/ai/all.task.how_to_guide.md                        │ Task list to merged PR
│ tools/ai/all.create_pr_with_claude_code.how_to_guide.md  │ Creating a PR
│ planning/all.plan_work.how_to_guide.md                   │ Idea to merged PR
│ work_organization/all.todo_files.how_to_guide.md         │ TODO queue lifecycle
│ work_organization/all.asana_ai_workflows.how_to_guide.md │ Asana updates and linting
│ coding/all.review_pr.how_to_guide.md                     │ Reviewing a PR

- Mostly scripts

│ class_scripts/how_to.Work_on_slides.md                                 │ Lecture slides                  │
│ book_scripts/README.md                                                 │ Book and chapter creation       │
│ tutorials/README.gp.md                                                 │ Creating a tutorial             │
│ website/blog_publishing.how_to_guide.md                                │ Reviewing and publishing a blog │
│ prompts/docs/all.lor_ai_workflows.md                                   │ Letters of recommendation       │
│ helpers_root/docs/tools/git/all.git_manual_flow.how_to_guide.md        │ Git and GitHub                  │
│ helpers_root/docs/tools/git/all.issue_to_tmux_workflow.how_to_guide.md │ Issue to tmux session           

### [ ] Add refs to course slides / tutorials

- For each chapter, add references to the slides of my class for more in-depth
  treatment and references to the tutorials
- How to make it easy to point to that content?
  - Maybe use a simple URL shortner?

### [ ] Convert gsheet to CSVs in the repo

https://docs.google.com/spreadsheets/d/1dU3crReWWLcSG8jI4jTvA4430-yMkqvdOEXEIbmktPQ/edit?gid=831837256#gid=831837256

Merge with the other files in the repo

### [ ] Finish Bandits

```
msml610/lectures_source/Lesson09.3-Multi_Armed_Bandits.txt
book_springer/lectures_source/Lesson10.01.algo_info.md `## 3. Bandit Algorithms`
msml610/tutorials/L09_multi_armed_bandits/
./msml610/tutorials/L09_multi_armed_bandits/L09_03_multi_armed_bandits.md
```

- Lesson08.7-Causal_experiments.txt

- Add links to code

### [ ] Fill the skeleton slide decks

- Write the content of `Lesson06.1`, `Lesson07.1`, and `Lesson08.1` in
  `book_springer/lectures_source/`, from the sources cited in each deck
- Finish `Lesson01.1`, which has only 4 slides
- Update `Slides %` in the Roadmap of `book_springer/book_map.md`

### [ ] Create slides
- `Execute /Users/saggese/src/notes1/book_proposals/prompt.springer.from_toc_to_slides.md`

- [x] Remove ###### from files
- [.] Convert old slides to typst
- [ ] Compare the TOC book_springer/decision_making_categories_with_examples.md
  to AIMA
  https://docs.google.com/spreadsheets/d/1MSpnfnFz4JZXEnn_fd3QPkjtZmHhol-AJOO_kguO7Bg/edit?gid=1589123179#gid=1589123179
- [ ] http://localhost:8888/lab/tree/git_root/book_springer/tutorials/Lesson10_01_q_learning

- [ ] Review `book_springer/lectures_source/Lesson02.01_From_Data_Science_To_Decision_Science.txt`
- [ ] Review `book_springer/lectures_source/Lesson02.02_Integrating_Causality_And_Probability_in_ML.txt`
- [ ] Review `book_springer/lectures_source/Lesson02.03_Integrating_Business_Objective_And_Real_World_Dynamics.txt`
- [ ] Review `book_springer/lectures_source/Lesson10.01_Taxonomy_of_Decision_Problems.txt`
- [ ] Review `book_springer/lectures_source/Lesson11.01_Simple_Decisions.txt`
- [ ] Review `book_springer/lectures_source/Lesson12.01_Complex_Decisions.txt`
- [ ] Review `book_springer/lectures_source/Lesson15.01_Deployment_Monitoring_And_Adaptation.txt`

- [?] Tutorial msml610/tutorials/L03_tutorial_specs.md

# DONE

### [x] Check if book_springer/book_map.md follows rules

- Check if book_springer/book_map.md follows the book_map rules
- Does it have a roadmap (like other books) to check if the slides
  exists, if the book was generated, etc

- Find problems and propose updates

- **Notes**:
  - Wrote the problems, 12 proposed updates, and a new Roadmap table in
    `book_springer/book_map.review.md`
  - `book_map.md` is unchanged, since the user asked for a report only
  - A Roadmap exists, but it is stale: no row for chapter 03, shifted titles, and
    no columns for the slide, tutorial, and chapter files
  - Not checked: coverage percentages, and whether the slides and `.tex` files
    compile
