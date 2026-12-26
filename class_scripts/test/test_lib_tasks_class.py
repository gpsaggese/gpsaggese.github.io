import json
import os

import invoke

import helpers.hgit as hgit
import helpers.hsystem as hsystem
import helpers.hunit_test as hunitest
import helpers.hunit_test_utils as hunteuti

import book_springer.tasks as bosptask
import class_scripts.lib_tasks_class as cslitacl


def _get_context(namespace: invoke.Collection) -> invoke.Context:
    """
    Build the context that `invoke` passes to the tasks of a namespace.
    """
    config = invoke.Config(overrides=namespace.configuration())
    return invoke.Context(config=config)


def _get_course_context(course: str) -> invoke.Context:
    """
    Build the context of a course dir, e.g., `msml610`.
    """
    root_dir = hgit.get_client_root(super_module=True)
    tasks_file = os.path.join(root_dir, course, "tasks.py")
    namespace = cslitacl.build_namespace(tasks_file, [])
    return _get_context(namespace)


# #############################################################################
# Test_lib_tasks_class
# #############################################################################


class Test_lib_tasks_class(hunitest.TestCase):
    """
    Test the commands that the course and book tasks run.
    """

    def test1(self) -> None:
        """
        Test a task of one lecture.
        """
        # Prepare inputs.
        ctx = _get_course_context("msml610")
        # Prepare outputs.
        expected_sys_calls = r"""
        [
            {
            'function': invoke.run,
            'args': ('cd $GIT_ROOT && gen_slides.py -i msml610/08.1',),
            'kwargs': {'pty': True},
            },
        ]
        """
        # Run test.
        with hunteuti.capture_sys_calls() as sys_calls:
            cslitacl.slides(ctx, "08.1")
        # Check outputs.
        hunteuti.assert_sys_calls(self, sys_calls, expected_sys_calls)

    def test2(self) -> None:
        """
        Test that `pattern` selects the lecture files.
        """
        # Prepare inputs.
        ctx = _get_course_context("msml610")
        # Prepare outputs.
        expected_sys_calls = r"""
        [
            {
            'function': invoke.run,
            'args': ('cd $GIT_ROOT && gen_slides.py --files msml610/lectures_source/Lesson01.1-Intro.smd --notes_to_pdf_args="--skip_action open_pdf" --no_abort_on_error',),
            'kwargs': {'pty': True},
            },
        ]
        """
        # Run test.
        with hunteuti.capture_sys_calls() as sys_calls:
            cslitacl.slides_all(ctx, pattern="01.1")
        # Check outputs.
        hunteuti.assert_sys_calls(self, sys_calls, expected_sys_calls)

    def test3(self) -> None:
        """
        Test that the LaTeX book changes the default format of a chapter.
        """
        # Prepare inputs.
        ctx = _get_context(bosptask.ns)
        # Prepare outputs.
        expected_sys_calls = r"""
        [
            {
            'function': invoke.run,
            'args': ('cd $GIT_ROOT && gen_book_chapter.py -i book_springer/02.1 --mode springer_latex --llm_backend hllm_cli_exec --model openrouter/anthropic/claude-opus-4.6 --no_incremental',),
            'kwargs': {'pty': True},
            },
        ]
        """
        # Run test.
        with hunteuti.capture_sys_calls() as sys_calls:
            cslitacl.gen_chapter(ctx, "02.1")
        # Check outputs.
        hunteuti.assert_sys_calls(self, sys_calls, expected_sys_calls)

    def test4(self) -> None:
        """
        Test the default format of a chapter.
        """
        # Prepare inputs.
        ctx = _get_course_context("msml610")
        # Prepare outputs.
        expected_sys_calls = r"""
        [
            {
            'function': invoke.run,
            'args': ('cd $GIT_ROOT && gen_book_chapter.py -i msml610/02.1 --mode typst_aima --llm_backend hllm_cli_exec --model openrouter/anthropic/claude-opus-4.6 --no_incremental',),
            'kwargs': {'pty': True},
            },
        ]
        """
        # Run test.
        with hunteuti.capture_sys_calls() as sys_calls:
            cslitacl.gen_chapter(ctx, "02.1")
        # Check outputs.
        hunteuti.assert_sys_calls(self, sys_calls, expected_sys_calls)

    def test5(self) -> None:
        """
        Test that the lecture selection is quoted.
        """
        # Prepare inputs.
        ctx = _get_course_context("data605")
        # Prepare outputs.
        expected_sys_calls = r"""
        [
            {
            'function': invoke.run,
            'args': ("cd $GIT_ROOT && for_loop_lessons.py --class data605 --lectures '01*:02*' --action generate_class_quizzes",),
            'kwargs': {'pty': True},
            },
        ]
        """
        # Run test.
        with hunteuti.capture_sys_calls() as sys_calls:
            cslitacl.quizzes(ctx, lectures="01*:02*")
        # Check outputs.
        hunteuti.assert_sys_calls(self, sys_calls, expected_sys_calls)

    def test6(self) -> None:
        """
        Test that a pattern without files fails before running any command.
        """
        # Prepare inputs.
        ctx = _get_course_context("msml610")
        # Run test.
        with (
            hunteuti.capture_sys_calls() as sys_calls,
            self.assertRaises(AssertionError) as cm,
        ):
            cslitacl.slides_all(ctx, pattern="77")
        # Check outputs.
        self.assertIn("No file matches", str(cm.exception))
        self.assertEqual(sys_calls, [])

    def test7(self) -> None:
        """
        Test that all the dirs with a `tasks.py` list only the course tasks.
        """
        # Prepare inputs.
        root_dir = hgit.get_client_root(super_module=True)
        dirs = [
            name
            for name in sorted(os.listdir(root_dir))
            if name.startswith(("book_", "data605", "msml610"))
            and os.path.exists(os.path.join(root_dir, name, "tasks.py"))
        ]
        course_tasks = {
            obj.name
            for obj in vars(cslitacl).values()
            if isinstance(obj, invoke.Task)
        }
        # Run test and check outputs.
        self.assertEqual(len(dirs), 11)
        for dir_ in dirs:
            cmd = f"cd {root_dir} && invoke -r {dir_} --list -F json"
            _, output = hsystem.system_to_string(cmd)
            actual = {task["name"] for task in json.loads(output)["tasks"]}
            self.assertIn("lint_md", actual)
            self.assertEqual(actual - course_tasks, set())
