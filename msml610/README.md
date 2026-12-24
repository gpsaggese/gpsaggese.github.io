# Summary

This directory contains course materials for MSML610, including lecture content,
tutorials, book chapters, and supporting infrastructure for building and
deploying course materials

# Commands

- Run `make help` in this dir to list all the targets
- The variables and more examples are in
  [`class_scripts/makefiles/README.md`](/class_scripts/makefiles/README.md)

| Command                                 | Purpose                                              |
| :-------------------------------------- | :--------------------------------------------------- |
| `make slides_watch LID=08.1`            | Rebuild the slides of one lecture on every save      |
| `make release_slides LID=08.1`          | Build and publish the slides of one lecture          |
| `make slides_all`                       | Build all the slides, without publishing             |
| `make release_slides_all`               | Publish all the slides, including unreleased ones    |
| `make gen_chapter LID=02.5`             | Generate a book chapter with an LLM (overwrites it)  |
| `make chapter_watch LID=02.5`           | Rebuild a chapter on every save                      |
| `make chapters_all`                     | Compile all the book chapters                        |
| `make book_pdf`                         | Merge the chapter PDFs into one                      |
| `make release`                          | Publish the chapters from 01.2 to 02.x               |
| `make commentary LID=01.1`              | Generate the slide commentary of one lecture         |
| `make toc`                              | Update `all_tocs.md`                                 |
| `make sync_figs`                        | Copy the tutorial figures to the lectures            |
| `make docker_build_all`                 | Build all the tutorial images                        |
| `make check_containers`                 | Show which tutorial images are built and running     |
| `make test`, `make test_tutorials`      | Run the tests                                        |
| `make jupyter_book_serve`               | Preview the Jupyter Book                             |
| `make deploy_jupyter_book`              | Deploy the Jupyter Book to the public website        |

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
