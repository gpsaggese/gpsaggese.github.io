# BACKLOG

### [ ] Use different style for links

- The note should be underlined / blue (like a link) and on top of it
  ```
  spurious or not [1]
  ```

### [ ] Use all capitalized words in pics

### [ ] 

- Create a script to check if something is not rendered in a single slide
- Should it be merged somewhere else? E.g., in gen_slides.py with a --check
  option

### [ ] Epistemic vs Aleatoric Uncertainty Conflated

- Any definition is always bold
- E.g., aleatoric ... -> bold

### [ ] 

- Use lighter gray for Italic quotes?
- Maybe add a step in the automatic formatting

### [-] Reorg the book workflow

- `book_scripts/all.create_book_chapters.how_to_guide.md`
  - For the slides-to-chapter step, see its "Create the Chapter" section.
  - TODO: `book_scripts/create_book_chapters.how_to_guide.md`
- `book_scripts/README.md`: inputs and outputs of each prompt
  - Maybe a reference?
- `book_scripts/prompt.book_chapter.create_latex_from_slides.md`: the LaTeX route, for the Springer book you're on.
- `book_scripts/prompt.book_chapter.create_typst_from_slides.md`: the Typst route.
- `book_springer/README.md`: commands to render the Springer slides and the book
  (specialized version)
  - Clean up and add pointers to workflows

- Related todos
```
- Convert the book prompts into skills
  book_scripts/todos.md:3
  Also merge the how-to guide, README.md and how_to.Work_on_slides.md
- Consolidate book_scripts into helpers / research
  book_AI_Software_Engineering/todos.md:45
  Keep only the essential prompts and turn them into skills
- Refactor existing workflows using the rules
  helpers_root/docs/documentation_meta/todos.md:5
  Includes reorganizing the book chapter docs
```

### [ ] Reorg the documentation scripts

- Rename lessons -> slides (unless there is something specific)

- helpers_root/dev_scripts_helpers/documentation/ ->
  - helpers_root/markdown
  - helpers_root/documentation
  - helpers_root/slide (from //research/class_scripts/)
  - helpers_root/book (from //research/book_script/)

- Leave class / lessons (e.g., publish_class_links.py) in the dir

### [ ] Rename

class_scripts/how_to.Work_on_slides.md

-> 

class_scripts/work_on_smd_slides.how_to_guide.md

- Remove the all.XYZ ... and use only <what>.<diataxis>.md

### [-] Browse all the slides

> ls -1 book_springer/lectures_pdf/*.pdf
- [.] book_springer/lectures_pdf/Lesson01.1_Introduction.pdf
- [.] book_springer/lectures_pdf/Lesson02.1_From_Data_Science_To_Decision_Science.pdf
- [ ] book_springer/lectures_pdf/Lesson03.1_Integrating_Causality_And_Probability_in_ML.pdf
- [ ] book_springer/lectures_pdf/Lesson03.2_Integrating_Business_Objective_And_Real_World_Dynamics.pdf
- [ ] book_springer/lectures_pdf/Lesson04.1_Knowledge_Representation.pdf
- [ ] book_springer/lectures_pdf/Lesson05.1_Probabilistic_ML.pdf
- [ ] book_springer/lectures_pdf/Lesson06.1_Causal_ML.pdf
- [ ] book_springer/lectures_pdf/Lesson07.1_Building_Probabilistic_And_Causal_Knowledge.pdf
- [ ] book_springer/lectures_pdf/Lesson08.1_Causal_Data_Pipelines.pdf
- [ ] book_springer/lectures_pdf/Lesson10.1_Taxonomy_of_Decision_Problems.pdf
- [ ] book_springer/lectures_pdf/Lesson11.1_Simple_Decisions.pdf
- [ ] book_springer/lectures_pdf/Lesson12.1_Complex_Decisions.pdf
- [ ] book_springer/lectures_pdf/Lesson15.1_Deployment_Monitoring_And_Adaptation.pdf

### [-] Criticize slides

### [-] Create tutorial for slides

### [-] Generate book for slides

### [ ] Fix Lesson01.1_Introduction.tex

- **Description**:
  - Lesson01.1 has 4 slides and no chapter; its part list differs from `book_map.md`
  - Pipeline and roadmap sit in Lesson02.1; audience and approach are in no chapter
- **Solution**:
  - Fix parts, move pipeline and roadmap from Lesson02.1, add a "what breaks" slide
  - Audience and approach to `preface.tex`; add chapter to `book.tex`, `book_map.md`

### [ ] Simpson’s Paradox

Switch w <-> w/o
Add bold for best
Add another column for ratio vs %

### [?] Use a makefile

- Use a makefile instead of a README.md
  - make book
  - make slides
  - ...

### [?] Use run_latex.py 

- Can we replace book_springer/book/run_latex.sh with using run_latex.py?
- Do we need the Makefile approach?
- Understand what is the new way to perform this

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

### [x] Regenerate the slides

- Regenerate / read slides
  ```
  > gen_slides.py -i book_springer/02.1
  ```

- Generate all slides
  ```
  > gen_slides.py --files "$(echo book_springer/lectures_source/Lesson*.smd)" \
    --action release \
    --notes_to_pdf_args="--skip_action open_pdf" \
    --no_abort_on_error
  ```

- Slides generated
  ```
  for_loop_lessons.py --class book_springer \
    --action generate_slides_pdf --action release_slides_pdf
  ```

- [x] Create a script to do this like book_AI_Software_Engineering/generate_slides_pdf.sh

- **Notes**:
  - Created `book_springer/generate_slides_pdf.sh` (executable, `git add`ed)
  - It runs the `gen_slides.py --files ... --action release` command, with
    `--notes_to_pdf_args="--skip_action open_pdf"` and `--no_abort_on_error`
  - The `for_loop_lessons.py` command is a commented alternative, to avoid
    building every PDF twice
  - The user asked for the script only: the PDFs in `book_springer/lectures_pdf/`
    were not rebuilt, and the script was not run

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

### [x] Create workflow skill

/workflow.create

### [x] Create workflow for a book

- Create "book_map → slides → chapter"

book_scripts/all.create_book_chapters.how_to_guide.md

### [x] Add control for size of each column in the table in typ

- **Notes**:
  - `styled-table` already had `col-widths`; its default is now `auto`, so each
    column fits its content (was equal `1fr` columns)
  - Changed `pandoc_touying.typ` and `slides.rules.md` in `helpers_root`
  - Added `dev_scripts_helpers/documentation/gallery.smd` and its test
    `test/test_gallery.py`
  - Tested on `Lesson02.1` with the host `pandoc` and `typst` (Docker was off):
    slide 4 no longer wraps; `book_springer/lectures_pdf/` was not rebuilt
