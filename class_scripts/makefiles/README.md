# Course and Book Makefiles

- **Goal**: Package the typical operations of the courses and books as `make`
  targets
- Run `make help` in a course or book dir, or `make -C <dir> help` from the root
  of the repo, to list its targets
- The scripts that the targets call must be in the `PATH`

## Files

| File                                                            | Targets                                   | Included by                                                                        |
| :-------------------------------------------------------------- | :---------------------------------------- | :--------------------------------------------------------------------------------- |
| [`base.mk`](/class_scripts/makefiles/base.mk)                   | `help`, `lint_md`                         | All the dirs                                                                       |
| [`lectures.mk`](/class_scripts/makefiles/lectures.mk)           | Slides, generated material, statistics    | Dirs with `lectures_source/`                                                       |
| [`typst_book.mk`](/class_scripts/makefiles/typst_book.mk)       | Typst book chapters                       | `msml610`, `book_AI_Software_Engineering`                                          |
| [`tutorials.mk`](/class_scripts/makefiles/tutorials.mk)         | Docker images and tests of the tutorials  | `msml610`, `data605`, `book_springer`, `book_cs_refreshers`, `book_Modern_AI_for_Finance` |
| [`jupyter_book.mk`](/class_scripts/makefiles/jupyter_book.mk)   | Jupyter Book                              | `msml610`, `data605`                                                               |

- The targets of one dir only are in its `Makefile`:
  - [`msml610/Makefile`](/msml610/Makefile): `release`, `sync_figs`, `test`
  - [`data605/Makefile`](/data605/Makefile): `test`
  - [`book_springer/Makefile`](/book_springer/Makefile): `book`, `book_watch`,
    `lint_book` for the LaTeX book

## Variables

| Variable   | Meaning                                  | Example             |
| :--------- | :--------------------------------------- | :------------------ |
| `LID`      | One lesson                               | `LID=01.1`          |
| `GLOB`     | Glob of the lesson number prefix         | `GLOB='0[12]'`      |
| `LECTURES` | Selection of `for_loop_lessons.py`       | `LECTURES='01*:02*'` |
| `MODE`     | Format of `gen_chapter`                  | `MODE=md`           |
| `MODEL`    | LLM of `gen_chapter`                     |                     |
| `ARGS`     | Options of `docker_build_all`            | `ARGS=--no-cache`   |

## Common Commands

- Edit one lecture, rebuilding on every save:
  ```bash
  > make -C msml610 slides_watch LID=08.1
  ```

- Publish the slides of one lecture:
  ```bash
  > make -C msml610 release_slides LID=08.1
  ```

- Build the slides of lessons 01 and 02, without publishing them:
  ```bash
  > make -C msml610 slides_all GLOB='0[12]'
  ```

- Publish the slides of **all** the lectures, including the unreleased ones:
  ```bash
  > make -C msml610 release_slides_all
  ```

- Generate, preview, and publish a book chapter:
  ```bash
  > make -C msml610 gen_chapter LID=02.5
  > make -C msml610 chapter_watch LID=02.5
  > make -C msml610 release_chapter LID=02.5
  ```

- Compile all the chapters and merge them into one PDF:
  ```bash
  > make -C msml610 chapters_all book_pdf
  ```

- Build the LaTeX book:
  ```bash
  > make -C book_springer book
  ```

- Build the images of all the tutorials, then check them:
  ```bash
  > make -C data605 docker_build_all check_containers
  ```

- Update the consolidated syllabus of all the courses:
  ```bash
  > for dir in data605 msml610 book_springer book_Agentic_AI; do make -C $dir toc; done
  ```
