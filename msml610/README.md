# Summary

This directory contains course materials for MSML610, including lecture content,
tutorials, book chapters, and supporting infrastructure for building and
deploying course materials

# Commands

- Run `invoke --list` in this dir to list all the tasks
- From the root of the repo, use `invoke -r msml610 <task>`, where `-r` selects
  the dir whose `tasks.py` to load
  ```bash
  > invoke -r msml610 --list
  > invoke -r msml610 slides_watch --lid 08.1
  ```
- The options and more examples are in
  [`lib_tasks_class.README.md`](/class_scripts/lib_tasks_class.README.md)

| Command                                | Purpose                                             |
| :------------------------------------- | :-------------------------------------------------- |
| `invoke slides_watch --lid 08.1`       | Rebuild the slides of one lecture on every save     |
| `invoke release_slides --lid 08.1`     | Build and publish the slides of one lecture         |
| `invoke slides_all`                    | Build all the slides, without publishing            |
| `invoke release_slides_all`            | Publish all the slides, including unreleased ones   |
| `invoke gen_chapter --lid 02.5`        | Generate a book chapter with an LLM (overwrites it) |
| `invoke chapter_watch --lid 02.5`      | Rebuild a chapter on every save                     |
| `invoke chapters_all`                  | Compile all the book chapters                       |
| `invoke book_pdf`                      | Merge the chapter PDFs into one                     |
| `invoke release`                       | Publish the chapters from 01.2 to 02.x              |
| `invoke commentary --lid 01.1`         | Generate the slide commentary of one lecture        |
| `invoke toc`                           | Update `all_tocs.md`                                |
| `invoke sync_figs`                     | Copy the tutorial figures to the lectures           |
| `invoke docker_build_all`              | Build all the tutorial images                       |
| `invoke check_containers`              | Show which tutorial images are built and running    |
| `invoke test`, `invoke test_tutorials` | Run the tests                                       |
| `invoke jupyter_book_serve`            | Preview the Jupyter Book                            |
| `invoke deploy_jupyter_book`           | Deploy the Jupyter Book to the public website       |

# Directory Structure

## Course Content

- `lectures_pdf/`: Final compiled lecture PDFs organized by lesson number
  - Contains all lecture presentations in PDF format
  - Named as `Lesson##.#-Topic.pdf`

- `lectures_source/`: Source text files for lecture content
  - Contains raw text content for lectures
  - Includes `figures/` and `figures.hires/` directories with lecture diagrams
  - Includes `covers/` directory with lesson covers
  - Used as input for generating lecture PDFs

- `lectures_tex/`: LaTeX source files for lectures
  - Contains LaTeX markup for lecture presentations
  - Used for generating final PDF lecture materials

## Book and Publishing

- `book/`: Compiled book chapters and course book materials
  - Contains individual chapter PDFs with `.book_chapter.pdf` suffix
  - Contains text versions of chapters (`.book_chapter.md`)
  - Contains PNG image directories for each chapter

- `jupyter_book/`: Jupyter Book configuration and build files
  - Contains the Jupyter Book project setup for the course
  - Used for generating interactive HTML versions of course materials

## Tutorials

- `tutorials/`: Hands-on tutorial materials organized by topic
  - Contains Jupyter notebooks and Python scripts for each lesson
  - Named as `L##_##_topic.ipynb` and `L##_##_topic.py`
  - See `helpers/htutorial.py` at repository root for tutorial utility functions
  - Includes `notebook_template.ipynb` for creating new notebooks

## Infrastructure

- `devops/`: Development operations automation
  - `docker_build/`: Docker image build configuration
  - `docker_run/`: Docker container runtime scripts
  - `compose/`: Docker Compose multi-container configuration
  - `env/`: Environment variable configuration

## Supporting Materials

- `test/`: Test suite and validation scripts
  - Contains test files for course materials and utilities

## Archives

- `lectures_pdf_Fall2025/`: Archived lecture PDFs from Fall 2025 semester
  - Historical reference materials
