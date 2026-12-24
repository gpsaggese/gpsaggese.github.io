# Course and Book Tasks

- **Goal**: Package the typical operations of the courses and books as `invoke`
  tasks
- The tasks are in [`lib_tasks_class.py`](/class_scripts/lib_tasks_class.py)
- Each course or book dir has a `tasks.py` that selects the tasks that apply to
  it, and an `invoke.yaml` that links to the one at the root of the repo
- The scripts that the tasks call must be in the `PATH`

## How to Run a Task

- From a course or book dir:
  ```bash
  > invoke --list
  > invoke slides_watch --lid 08.1
  ```

- From the root of the repo, select the dir with `-r`:
  ```bash
  > invoke -r msml610 slides_watch --lid 08.1
  ```

- Show the options of a task:
  ```bash
  > invoke --help slides_all
  ```

- Print the commands without running them with `-R`:
  ```bash
  > invoke -R release_slides_all
  ```

- In a dir other than `msml610`, `invoke` sees only the tasks of the dir
  - Run the general tasks of the repo (e.g., `git_branch_create`) from the root

## Task Lists

| List                 | Tasks                                    | Dirs                                                                                      |
| :------------------- | :--------------------------------------- | :---------------------------------------------------------------------------------------- |
| `GENERAL_TASKS`      | `lint_md`                                | All the dirs                                                                              |
| `LECTURES_TASKS`     | Slides, generated material, statistics   | Dirs with `lectures_source/`                                                              |
| `TYPST_BOOK_TASKS`   | Typst book chapters                      | `msml610`, `book_AI_Software_Engineering`                                                 |
| `LATEX_BOOK_TASKS`   | `book`, `book_watch`, `lint_book`        | `book_springer`                                                                           |
| `TUTORIALS_TASKS`    | Docker images and tests of the tutorials | `msml610`, `data605`, `book_springer`, `book_cs_refreshers`, `book_Modern_AI_for_Finance` |
| `JUPYTER_BOOK_TASKS` | Jupyter Book                             | `msml610`, `data605`                                                                      |

- `msml610` has also `release`, `sync_figs`, and `test`
- `data605` has also `test`

## Common Options

| Option       | Meaning                          | Example                |
| :----------- | :------------------------------- | :--------------------- |
| `--lid`      | One lesson                       | `--lid 01.1`           |
| `--pattern`  | Glob of the lesson number prefix | `--pattern '0[12]'`    |
| `--lectures` | Selection of lectures            | `--lectures '01*:02*'` |

## Common Commands

- Publish the slides of one lecture:
  ```bash
  > invoke -r msml610 release_slides --lid 08.1
  ```

- Build the slides of lessons 01 and 02, without publishing them:
  ```bash
  > invoke -r msml610 slides_all --pattern '0[12]'
  ```

- Publish the slides of **all** the lectures, including the unreleased ones:
  ```bash
  > invoke -r msml610 release_slides_all
  ```

- Generate, preview, and publish a book chapter:
  ```bash
  > invoke -r msml610 gen_chapter --lid 02.5
  > invoke -r msml610 chapter_watch --lid 02.5
  > invoke -r msml610 release_chapter --lid 02.5
  ```

- Compile all the chapters and merge them into one PDF:
  ```bash
  > invoke -r msml610 chapters_all book_pdf
  ```

- Build the images of all the tutorials without the cache:
  ```bash
  > invoke -r data605 docker_build_all --args=--no-cache
  ```

- Update the consolidated syllabus of all the courses:
  ```bash
  > for dir in data605 msml610 book_springer book_Agentic_AI; do invoke -r $dir toc; done
  ```

## Test

- Run the tests of the tasks:
  ```bash
  > pytest class_scripts/test/test_lib_tasks_class.py
  ```
