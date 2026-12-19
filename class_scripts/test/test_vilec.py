"""
Unit tests for vilec.py.

Import as:

import class_scripts.test.test_vilec as csttvile
"""

import os
from typing import List
from unittest import mock

import helpers.hio as hio
import helpers.hunit_test as hunitest
import helpers.hunit_test_utils as hunteuti

import class_scripts.vilec as csvilec

# #############################################################################
# Test_parse
# #############################################################################


class Test_parse(hunitest.TestCase):
    """
    Test `_parse()` function.
    """

    def test1(self) -> None:
        """
        Test parser accepts `-i/--input`, with `--dry_run` off by default.
        """
        # Prepare inputs.
        arg_list = ["-i", "book_AI_Software_Engineering/13.01"]
        # Run test.
        args = csvilec._parse().parse_args(arg_list)
        # Check outputs.
        self.assert_equal(args.input, "book_AI_Software_Engineering/13.01")
        self.assertFalse(args.dry_run)

    def test2(self) -> None:
        """
        Test parser accepts `--files` and `--dry_run`.
        """
        # Prepare inputs.
        arg_list = ["--files", "msml610/08.1 msml610/08.2", "--dry_run"]
        # Run test.
        args = csvilec._parse().parse_args(arg_list)
        # Check outputs.
        self.assert_equal(args.files, "msml610/08.1 msml610/08.2")
        self.assertTrue(args.dry_run)


# #############################################################################
# Test_main
# #############################################################################


class Test_main(hunitest.TestCase):
    """
    Test `_main()` function.
    """

    def helper(self, filenames: List[str]) -> List[str]:
        """
        Create lecture source files in a scratch `lectures_source/` dir.

        :param filenames: names of the lecture files to create
        :return: paths of the created files
        """
        source_dir = os.path.join(self.get_scratch_space(), "lectures_source")
        os.makedirs(source_dir, exist_ok=True)
        lecture_files = []
        for filename in filenames:
            lecture_file = os.path.join(source_dir, filename)
            hio.to_file(lecture_file, "content")
            lecture_files.append(lecture_file)
        return lecture_files

    def run_main(self, arg_list: List[str]) -> List[str]:
        """
        Run `_main()` capturing the commands it would execute.

        :param arg_list: command-line arguments
        :return: the executed commands, each joined in a string
        """
        with (
            hunteuti.capture_sys_calls() as sys_calls,
            mock.patch("sys.argv", ["vilec.py"] + arg_list),
        ):
            csvilec._main(csvilec._parse())
        for sys_call in sys_calls:
            self.assert_equal(sys_call["function"], "subprocess.run")
        actual = [" ".join(sys_call["args"][0]) for sys_call in sys_calls]
        return actual

    def test1(self) -> None:
        """
        Test happy path: opens the matching lecture file in `vi`.
        """
        # Prepare inputs.
        lecture_files = self.helper(["Lesson01-Introduction.smd"])
        arg_list = ["-i", lecture_files[0]]
        # Prepare outputs.
        expected = [f"vi {lecture_files[0]}"]
        # Run test.
        actual = self.run_main(arg_list)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test2(self) -> None:
        """
        Test `--files`: opens all the lecture files in a single `vi` session.
        """
        # Prepare inputs.
        lecture_files = self.helper(
            ["Lesson01-Introduction.smd", "Lesson02-Basics.smd"]
        )
        arg_list = ["--files", " ".join(lecture_files)]
        # Prepare outputs.
        expected = [f"vi {lecture_files[0]} {lecture_files[1]}"]
        # Run test.
        actual = self.run_main(arg_list)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test3(self) -> None:
        """
        Test `--dry_run`: no command is executed.
        """
        # Prepare inputs.
        lecture_files = self.helper(["Lesson01-Introduction.smd"])
        arg_list = ["-i", lecture_files[0], "--dry_run"]
        # Prepare outputs.
        expected: List[str] = []
        # Run test.
        actual = self.run_main(arg_list)
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test4(self) -> None:
        """
        Test edge case: a lecture with no matching file raises.
        """
        # Prepare inputs.
        lecture_files = self.helper(["Lesson02-Basics.smd"])
        missing_file = lecture_files[0].replace("Lesson02", "Lesson01")
        arg_list = ["-i", missing_file]
        # Prepare outputs.
        expected = "Expected exactly one file"
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            self.run_main(arg_list)
        # Check outputs.
        self.assertIn(expected, str(cm.exception))
