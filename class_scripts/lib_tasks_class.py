"""
`invoke` tasks for the course and book dirs.

Each dir has a `tasks.py` that calls `build_namespace()`. For usage, see
`lib_tasks_class.README.md`.

Import as:

import class_scripts.lib_tasks_class as cslitacl
"""

import glob
import logging
import os
import shlex
import types
from typing import List, Optional

import invoke

import helpers.hdbg as hdbg

_LOG = logging.getLogger(__name__)

# Default LLM to generate a book chapter.
_CHAPTER_MODEL = "openrouter/anthropic/claude-opus-4.6"

# Venv shared by all the Jupyter Books.
_JUPYTER_BOOK_VENV = "~/src/venv/client_venv.jupyter_book2"

_SKIP_OPEN_PDF = '--notes_to_pdf_args="--skip_action open_pdf"'


# #############################################################################
# Helper functions
# #############################################################################


def _get_root_dir(ctx: invoke.Context) -> str:
    """
    Return the root of the repo, which contains the course dirs.
    """
    return os.path.dirname(ctx.class_dir)


def _get_course(ctx: invoke.Context) -> str:
    """
    Return the name of the course or book dir, e.g., `msml610`.
    """
    return os.path.basename(ctx.class_dir)


def _run(ctx: invoke.Context, cmd: List[str]) -> None:
    """
    Run a command from the root of the repo.

    The class scripts resolve paths from there.

    :param ctx: invoke context
    :param cmd: parts of the command line
    """
    _LOG.debug("cmd=%s", cmd)
    with ctx.cd(_get_root_dir(ctx)):
        # A pty keeps colors, progress bars, and Ctrl-C working.
        ctx.run(" ".join(cmd), pty=True)


def _list_files(ctx: invoke.Context, sub_dir: str, pattern: str) -> str:
    """
    Find the files of a course and format them as one argument.

    :param ctx: invoke context
    :param sub_dir: dir under the course dir, e.g., `lectures_source`
    :param pattern: glob of the file names, e.g., `Lesson01*.smd`
    :return: quoted space-separated list of paths from the root of the repo
    """
    full_pattern = os.path.join(ctx.class_dir, sub_dir, pattern)
    files = sorted(glob.glob(full_pattern))
    hdbg.dassert_lte(1, len(files), "No file matches '%s'", full_pattern)
    root_dir = _get_root_dir(ctx)
    files = [os.path.relpath(file_, root_dir) for file_ in files]
    return shlex.quote(" ".join(files))


def _get_lesson(ctx: invoke.Context, lid: str) -> str:
    """
    Return the lesson specification, e.g., `msml610/08.1`.
    """
    return shlex.quote(f"{_get_course(ctx)}/{lid}")


def _for_loop(ctx: invoke.Context, action: str, lectures: str) -> None:
    """
    Run one action of `for_loop_lessons.py`.

    :param ctx: invoke context
    :param action: action to run, e.g., `generate_toc`
    :param lectures: lecture selection, e.g., `01*:02*`, or empty for all
    """
    cmd = ["for_loop_lessons.py", f"--class {_get_course(ctx)}"]
    if lectures:
        cmd.append(f"--lectures {shlex.quote(lectures)}")
    cmd.append(f"--action {action}")
    _run(ctx, cmd)


# #############################################################################
# General
# #############################################################################


@invoke.task
def lint_md(ctx):  # type: ignore
    """
    Lint the top-level markdown files of this dir (edits them).
    """
    files = _list_files(ctx, "", "*.md")
    _run(ctx, ["lint_text.py", f"--files {files}"])


# #############################################################################
# Slides
# #############################################################################


@invoke.task
def slides(ctx, lid):  # type: ignore
    """
    Build the slides of one lecture into `lectures_pdf.tmp/`.

    :param lid: lesson number, e.g., `08.1`
    """
    _run(ctx, ["gen_slides.py", f"-i {_get_lesson(ctx, lid)}"])


@invoke.task
def slides_watch(ctx, lid):  # type: ignore
    """
    Rebuild the slides of one lecture on every save.

    :param lid: lesson number, e.g., `08.1`
    """
    _run(ctx, ["gen_slides.py", f"-i {_get_lesson(ctx, lid)}", "--daemon"])


@invoke.task
def release_slides(ctx, lid):  # type: ignore
    """
    Build the slides of one lecture and publish them to `lectures_pdf/`.

    :param lid: lesson number, e.g., `08.1`
    """
    cmd = ["gen_slides.py", f"-i {_get_lesson(ctx, lid)}", "--action release"]
    _run(ctx, cmd)


@invoke.task
def lint_slides(ctx, lid):  # type: ignore
    """
    Lint the slide source of one lecture (edits it).

    :param lid: lesson number, e.g., `08.1`
    """
    files = _list_files(ctx, "lectures_source", f"Lesson{lid}*.smd")
    _run(ctx, ["lint_text.py", f"--files {files}"])


@invoke.task
def slides_all(ctx, pattern="*"):  # type: ignore
    """
    Build the slides of many lectures into `lectures_pdf.tmp/`.

    :param pattern: glob of the lesson number prefix, e.g., `0[12]`
    """
    files = _list_files(ctx, "lectures_source", f"Lesson{pattern}*.smd")
    cmd = [
        "gen_slides.py",
        f"--files {files}",
        _SKIP_OPEN_PDF,
        "--no_abort_on_error",
    ]
    _run(ctx, cmd)


@invoke.task
def release_slides_all(ctx, pattern="*"):  # type: ignore
    """
    Build and PUBLISH the slides of many lectures, even unreleased ones.

    :param pattern: glob of the lesson number prefix, e.g., `0[12]`
    """
    files = _list_files(ctx, "lectures_source", f"Lesson{pattern}*.smd")
    cmd = [
        "gen_slides.py",
        f"--files {files}",
        "--action release",
        _SKIP_OPEN_PDF,
        "--no_abort_on_error",
    ]
    _run(ctx, cmd)


# #############################################################################
# Generated material
# #############################################################################


@invoke.task
def gen_chapter(ctx, lid, mode="", model=_CHAPTER_MODEL):  # type: ignore
    """
    Generate a book chapter with an LLM (overwrites it).

    :param lid: lesson number, e.g., `08.1`
    :param mode: `typst_aima`, `springer_latex`, or `md`
        - Default: the format of the book of the dir
    :param model: LLM to use
    """
    mode = mode or ctx.chapter_mode
    cmd = [
        "gen_book_chapter.py",
        f"-i {_get_lesson(ctx, lid)}",
        f"--mode {shlex.quote(mode)}",
        "--llm_backend hllm_cli_exec",
        f"--model {shlex.quote(model)}",
        "--no_incremental",
    ]
    _run(ctx, cmd)


@invoke.task
def commentary(ctx, lid):  # type: ignore
    """
    Generate the slide commentary of one lecture with an LLM.

    :param lid: lesson number, e.g., `08.1`
    """
    cmd = [
        "gen_lecture_commentary.py",
        _get_lesson(ctx, lid),
        "--image_type jpg",
    ]
    _run(ctx, cmd)


@invoke.task
def commentary_all(ctx, lectures=""):  # type: ignore
    """
    Generate the slide commentary of many lectures with an LLM.

    :param lectures: e.g., `01*:02*` or `01.1-03.2`, all if empty
    """
    _for_loop(ctx, "generate_lecture_commentary", lectures)


@invoke.task
def commentary_pdf(ctx):  # type: ignore
    """
    Merge the commentary PDFs into one `tmp.*.pdf`.
    """
    course = _get_course(ctx)
    cmd = [
        "concatenate_pdfs.py",
        f'--input_files "{course}/lectures_commentary/Lesson*.pdf"',
        f"--output_file {course}/tmp.{course}.commentary.pdf",
    ]
    _run(ctx, cmd)


@invoke.task
def quizzes(ctx, lectures=""):  # type: ignore
    """
    Generate the multiple choice quizzes.

    :param lectures: e.g., `01*:02*` or `01.1-03.2`, all if empty
    """
    _for_loop(ctx, "generate_class_quizzes", lectures)


@invoke.task
def recap(ctx, lectures=""):  # type: ignore
    """
    Generate the recap questions.

    :param lectures: e.g., `01*:02*` or `01.1-03.2`, all if empty
    """
    _for_loop(ctx, "generate_class_recap", lectures)


@invoke.task
def video_script(ctx, lectures=""):  # type: ignore
    """
    Generate the video scripts.

    :param lectures: e.g., `01*:02*` or `01.1-03.2`, all if empty
    """
    _for_loop(ctx, "generate_script", lectures)


@invoke.task
def toc(ctx):  # type: ignore
    """
    Write `all_tocs.md` from the headers of all the lectures.
    """
    _for_loop(ctx, "generate_toc", "")


@invoke.task
def class_links(ctx):  # type: ignore
    """
    Write the links page under `website/docs/class_links/`.
    """
    course = _get_course(ctx)
    cmd = [
        "publish_class_links.py",
        f"--dir {course}",
        f"--out_file website/docs/class_links/{course}.links.html",
        "--do_not_fail_on_warnings",
        "--use_master",
    ]
    _run(ctx, cmd)


# #############################################################################
# Statistics
# #############################################################################


@invoke.task
def count_slides(ctx):  # type: ignore
    """
    Count slides, headers, and words per lecture.
    """
    _run(ctx, ["count_lecture_slides.py", _get_course(ctx)])


@invoke.task
def count_words(ctx):  # type: ignore
    """
    Count words.
    """
    _run(ctx, ["count_words.py", _get_course(ctx)])


@invoke.task
def count_pages(ctx):  # type: ignore
    """
    Count the pages of the published slide PDFs.
    """
    cmd = ["count_pdf_pages.py", f"--dir {_get_course(ctx)}/lectures_pdf"]
    _run(ctx, cmd)


# #############################################################################
# Typst book chapters
# #############################################################################


@invoke.task
def chapter(ctx, lid):  # type: ignore
    """
    Build one chapter PDF into `book.tmp/`.

    :param lid: lesson number, e.g., `08.1`
    """
    _run(ctx, ["render_book_chapter.py", f"-i {_get_lesson(ctx, lid)}"])


@invoke.task
def chapter_watch(ctx, lid):  # type: ignore
    """
    Rebuild one chapter on every save.

    :param lid: lesson number, e.g., `08.1`
    """
    cmd = [
        "render_book_chapter.py",
        f"-i {_get_lesson(ctx, lid)}",
        "--daemon",
    ]
    _run(ctx, cmd)


@invoke.task
def release_chapter(ctx, lid):  # type: ignore
    """
    Build one chapter PDF and publish it to `book/`.

    :param lid: lesson number, e.g., `08.1`
    """
    cmd = [
        "render_book_chapter.py",
        f"-i {_get_lesson(ctx, lid)}",
        "--action release",
    ]
    _run(ctx, cmd)


@invoke.task
def release_chapters(ctx, lectures):  # type: ignore
    """
    Publish the chapters of many lectures.

    :param lectures: e.g., `01.2:02*`
    """
    _for_loop(ctx, "release_book_chapters_pdf", lectures)


@invoke.task
def chapters_all(ctx):  # type: ignore
    """
    Compile and compress all the chapters into `book/`.
    """
    files = _list_files(ctx, "book", "*.typ")
    cmd = [
        "run_typst.py",
        f"--files {files}",
        "--skip_action open_pdf",
        "--action compress_pdf",
    ]
    _run(ctx, cmd)


@invoke.task
def lint_chapters(ctx, pattern="*"):  # type: ignore
    """
    Lint the chapters (edits them).

    :param pattern: glob of the lesson number prefix, e.g., `0[12]`
    """
    files = _list_files(ctx, "book", f"Lesson{pattern}*.typ")
    _run(ctx, ["lint_text.py", f"--files {files}"])


@invoke.task
def book_pdf(ctx):  # type: ignore
    """
    Merge the chapter PDFs into one `tmp.*.pdf`.
    """
    course = _get_course(ctx)
    cmd = [
        "concatenate_pdfs.py",
        f'--input_files "{course}/book/Lesson*.pdf"',
        f"--output_file {course}/tmp.{course}.book.pdf",
    ]
    _run(ctx, cmd)


# #############################################################################
# LaTeX book
# #############################################################################


@invoke.task
def book(ctx):  # type: ignore
    """
    Build `book/book.pdf`.
    """
    cmd = [
        "run_latex.py",
        f"-i {_get_course(ctx)}/book/book.tex",
        "--num_passes 3",
    ]
    _run(ctx, cmd)


@invoke.task
def book_watch(ctx):  # type: ignore
    """
    Rebuild `book/book.pdf` on every save.
    """
    cmd = [
        "run_latex.py",
        f"-i {_get_course(ctx)}/book/book.tex",
        "--daemon",
    ]
    _run(ctx, cmd)


@invoke.task
def lint_book(ctx):  # type: ignore
    """
    Lint all the `.tex` files of the book (edits them).
    """
    pattern = os.path.join(ctx.class_dir, "book", "*.tex")
    files = sorted(glob.glob(pattern))
    hdbg.dassert_lte(1, len(files), "No file matches '%s'", pattern)
    for file_ in files:
        file_ = os.path.relpath(file_, _get_root_dir(ctx))
        cmd = [
            "lint_text.py",
            f"-i {shlex.quote(file_)}",
            "--use_dockerized_prettier",
        ]
        _run(ctx, cmd)


# #############################################################################
# Tutorials
# #############################################################################


def _find_docker_dirs(ctx: invoke.Context) -> List[str]:
    """
    Find the tutorial dirs that have a `docker_build.sh`.

    Both `tutorials/` and `tutorials/*/` can be a Docker project.
    """
    tutorials_dir = os.path.join(ctx.class_dir, "tutorials")
    files = glob.glob(os.path.join(tutorials_dir, "docker_build.sh"))
    files += glob.glob(os.path.join(tutorials_dir, "*", "docker_build.sh"))
    hdbg.dassert_lte(
        1, len(files), "No Docker project under '%s'", tutorials_dir
    )
    return sorted(os.path.dirname(file_) for file_ in files)


def _get_output(ctx: invoke.Context, cmd: str) -> str:
    """
    Return the output of a command, or an empty string if it fails.
    """
    result = ctx.run(cmd, hide=True, warn=True, echo=False)
    return result.stdout.strip() if result.ok else ""


@invoke.task
def docker_build_all(ctx, args=""):  # type: ignore
    """
    Build all the tutorial images.

    A failed build does not stop the others.

    :param args: options of `docker_build.sh`, e.g., `--args=--no-cache`
    """
    succeeded = []
    failed = []
    for docker_dir in _find_docker_dirs(ctx):
        name = os.path.relpath(docker_dir, _get_root_dir(ctx))
        with ctx.cd(docker_dir):
            result = ctx.run(f"./docker_build.sh {args}", warn=True, pty=True)
        (succeeded if result.ok else failed).append(name)
    # Use `print` since this is the report for the user.
    print("\n##### Summary #####")
    print(f"Succeeded: {' '.join(succeeded) or 'none'}")
    print(f"Failed: {' '.join(failed) or 'none'}")
    if failed:
        raise invoke.Exit(code=1)


@invoke.task
def check_containers(ctx):  # type: ignore
    """
    Show which tutorial images are built and running.

    Check both Apple `container` and Docker.
    """
    apple_images = _get_output(ctx, "container image list --format json")
    apple_containers = _get_output(ctx, "container list --all --format json")
    docker_images = _get_output(
        ctx, "docker images --format '{{.Repository}}'"
    ).splitlines()
    row_format = "{:<55} {:<45} {:<12} {:<12} {:<12} {:<12}"
    # Use `print` since this is the report for the user.
    print(
        row_format.format(
            "TUTORIAL",
            "IMAGE",
            "APPLE_BUILT",
            "APPLE_RUN",
            "DOCKER_BUILT",
            "DOCKER_RUN",
        )
    )
    for docker_dir in _find_docker_dirs(ctx):
        name_file = shlex.quote(os.path.join(docker_dir, "docker_name.sh"))
        image = _get_output(ctx, f". {name_file}; echo $FULL_IMAGE_NAME")
        docker_containers = _get_output(
            ctx,
            f"docker ps -a --filter ancestor={shlex.quote(image)} "
            "--format '{{.ID}}'",
        )
        flags = [
            f'"{image}"' in apple_images,
            f'"{image}"' in apple_containers,
            image in docker_images,
            bool(docker_containers),
        ]
        print(
            row_format.format(
                os.path.relpath(docker_dir, _get_root_dir(ctx)),
                image,
                *["yes" if flag else "no" for flag in flags],
            )
        )


@invoke.task
def test_tutorials(ctx):  # type: ignore
    """
    Run the tutorial tests.
    """
    _run(ctx, ["pytest", f"{_get_course(ctx)}/tutorials"])


# #############################################################################
# Jupyter Book
# #############################################################################


def _run_jupyter_book(ctx: invoke.Context, cmd: str) -> None:
    """
    Run a command in `jupyter_book/` with the Jupyter Book venv.
    """
    jupyter_book_dir = os.path.join(ctx.class_dir, "jupyter_book")
    activate = f". {_JUPYTER_BOOK_VENV}/bin/activate"
    with ctx.cd(jupyter_book_dir), ctx.prefix(activate):
        ctx.run(cmd, pty=True)


@invoke.task
def jupyter_book_venv(ctx):  # type: ignore
    """
    Create the venv to build the Jupyter Book.
    """
    course = _get_course(ctx)
    _run(ctx, ["python3 -m venv", _JUPYTER_BOOK_VENV])
    cmd = [
        f"{_JUPYTER_BOOK_VENV}/bin/pip install",
        f"-r {course}/jupyter_book/requirements.txt",
    ]
    _run(ctx, cmd)


@invoke.task
def jupyter_book(ctx):  # type: ignore
    """
    Build the static HTML of the Jupyter Book.
    """
    _run_jupyter_book(ctx, "jupyter-book build --html")


@invoke.task
def jupyter_book_serve(ctx):  # type: ignore
    """
    Serve the Jupyter Book on localhost with live reload.
    """
    _run_jupyter_book(ctx, "jupyter-book start")


@invoke.task
def publish_jupyter_book(ctx):  # type: ignore
    """
    Build the Jupyter Book and copy it into `website/docs/`.
    """
    cmd = [
        "website/publish_jupyter_books.sh",
        f"--books {_get_course(ctx)}",
    ]
    _run(ctx, cmd)


@invoke.task
def deploy_jupyter_book(ctx):  # type: ignore
    """
    Publish the Jupyter Book and DEPLOY the public website.
    """
    cmd = [
        "website/publish_jupyter_books.sh",
        f"--books {_get_course(ctx)}",
        "--deploy",
    ]
    _run(ctx, cmd)


# #############################################################################
# Tasks of single courses
# #############################################################################


@invoke.task
def release(ctx):  # type: ignore
    """
    Lint chapters 01 and 02, then publish chapters 01.2 to 02.x.
    """
    lint_chapters(ctx, pattern="0[12]")
    release_chapters(ctx, "01.2:02*")


@invoke.task
def sync_figs(ctx):  # type: ignore
    """
    Copy the tutorial PNGs to the lecture figures and `git add` them.
    """
    course = _get_course(ctx)
    figures_dir = f"{course}/lectures_source/figures"
    cmd = [
        f"find {course}/tutorials/figures -maxdepth 1 -name '*.png'",
        f"-exec cp -f {{}} {figures_dir}/ \\;",
    ]
    _run(ctx, cmd)
    _run(ctx, ["git add", figures_dir])


@invoke.task(name="test")
def run_class_tests(ctx):  # type: ignore
    """
    Run the tests of the course.
    """
    _run(ctx, ["pytest", f"{_get_course(ctx)}/test"])


# #############################################################################
# Namespace
# #############################################################################


GENERAL_TASKS = [lint_md]

LECTURES_TASKS = [
    slides,
    slides_watch,
    release_slides,
    lint_slides,
    slides_all,
    release_slides_all,
    gen_chapter,
    commentary,
    commentary_all,
    commentary_pdf,
    quizzes,
    recap,
    video_script,
    toc,
    class_links,
    count_slides,
    count_words,
    count_pages,
]

TYPST_BOOK_TASKS = [
    chapter,
    chapter_watch,
    release_chapter,
    release_chapters,
    chapters_all,
    lint_chapters,
    book_pdf,
]

LATEX_BOOK_TASKS = [book, book_watch, lint_book]

TUTORIALS_TASKS = [docker_build_all, check_containers, test_tutorials]

JUPYTER_BOOK_TASKS = [
    jupyter_book_venv,
    jupyter_book,
    jupyter_book_serve,
    publish_jupyter_book,
    deploy_jupyter_book,
]


def build_namespace(
    tasks_file: str,
    task_lists: List[List[invoke.Task]],
    *,
    module: Optional[types.ModuleType] = None,
    chapter_mode: str = "typst_aima",
) -> invoke.Collection:
    """
    Build the `invoke` namespace of a course or book dir.

    :param tasks_file: path of the `tasks.py` of the dir
    :param task_lists: lists of tasks to expose, e.g., `[GENERAL_TASKS]`
    :param module: module whose own tasks are kept in the namespace
    :param chapter_mode: default format of `gen_chapter`
    :return: namespace for `invoke`
    """
    _LOG.debug("tasks_file='%s'", tasks_file)
    # The `invoke.yaml` of each dir keeps the underscores in the task names.
    if module is None:
        namespace = invoke.Collection()
    else:
        namespace = invoke.Collection.from_module(module)
    for tasks in task_lists:
        for curr_task in tasks:
            namespace.add_task(curr_task)
    namespace.configure(
        {
            "class_dir": os.path.dirname(os.path.abspath(tasks_file)),
            "chapter_mode": chapter_mode,
        }
    )
    return namespace
