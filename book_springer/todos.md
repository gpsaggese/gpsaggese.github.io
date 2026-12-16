# BACKLOG

### [x] Create workflow skill

/workflow.create

### [x] Create workflow for a book

- Create "book_map → slides → chapter"

book_scripts/all.create_book_chapters.how_to_guide.md

###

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

- 
  ```
  for_loop_lessons.py --class book_springer \
    --action generate_slides_pdf --action release_slides_pdf
  ```

- Browse all the slides

### [ ] Use run_latex.py 

- Can we replace book_springer/book/run_latex.sh with using run_latex.py?
- Do we need the Makefile approach?
- Understand what is the modern way to perform this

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
