import logging
import textwrap

import helpers.hunit_test as hunitest

import checker_lib as chelib

_LOG = logging.getLogger(__name__)


def _src(code: str) -> str:
    """
    Remove the common indent so test sources can be written inline.
    """
    return textwrap.dedent(code).lstrip("\n")


# #############################################################################
# Test_find_bare_excepts
# #############################################################################


class Test_find_bare_excepts(hunitest.TestCase):
    """
    Test that only real bare `except:` handlers are reported.
    """

    def test1(self) -> None:
        """
        Test a file with no `try` at all.
        """
        # Prepare inputs.
        source = _src(
            """
            x = 1
            print(x)
            """
        )
        # Run test.
        actual = chelib.find_bare_excepts(source)
        # Check outputs.
        self.assertEqual(actual, [])

    def test2(self) -> None:
        """
        Test one bare except.
        """
        # Prepare inputs.
        source = _src(
            """
            try:
                x = 1
            except:
                pass
            """
        )
        # Run test.
        actual = chelib.find_bare_excepts(source)
        # Check outputs.
        self.assertEqual(actual, [3])

    def test3(self) -> None:
        """
        Test that typed handlers are not reported, including `BaseException`.
        """
        # Prepare inputs.
        source = _src(
            """
            try:
                x = 1
            except ValueError:
                pass
            except (KeyError, IndexError):
                pass
            except Exception as e:
                pass
            except BaseException:
                pass
            """
        )
        # Run test.
        actual = chelib.find_bare_excepts(source)
        # Check outputs.
        self.assertEqual(actual, [])

    def test4(self) -> None:
        """
        Test that `except:` in strings, comments and docstrings is ignored.
        """
        # Prepare inputs.
        source = _src(
            '''
            def f():
                """
                Never write except: in real code.
                """
                s = "except:"
                # except:
                return s
            '''
        )
        # Run test.
        actual = chelib.find_bare_excepts(source)
        # Check outputs.
        self.assertEqual(actual, [])

    def test5(self) -> None:
        """
        Test a bare except nested inside another bare except handler.
        """
        # Prepare inputs.
        source = _src(
            """
            try:
                x = 1
            except:
                try:
                    y = 2
                except:
                    pass
            """
        )
        # Run test.
        actual = chelib.find_bare_excepts(source)
        # Check outputs.
        self.assertEqual(actual, [3, 6])

    def test6(self) -> None:
        """
        Test bare excepts inside a function and a method.
        """
        # Prepare inputs.
        source = _src(
            """
            def f():
                try:
                    return 1
                except:
                    return 0


            class A:
                def g(self):
                    try:
                        return 1
                    except:
                        return 0
            """
        )
        # Run test.
        actual = chelib.find_bare_excepts(source)
        # Check outputs.
        self.assertEqual(actual, [4, 12])

    def test7(self) -> None:
        """
        Test that `except*` (exception groups) is not reported.
        """
        # Prepare inputs.
        source = _src(
            """
            try:
                x = 1
            except* ValueError:
                pass
            """
        )
        # Run test.
        actual = chelib.find_bare_excepts(source)
        # Check outputs.
        self.assertEqual(actual, [])

    def test8(self) -> None:
        """
        Test that invalid Python raises `SyntaxError`.
        """
        # Prepare inputs.
        source = "try:\n    x = 1\nexcept\n"
        # Run test and check outputs.
        with self.assertRaises(SyntaxError):
            chelib.find_bare_excepts(source)


# #############################################################################
# Test_find_violations
# #############################################################################


class Test_find_violations(hunitest.TestCase):
    """
    Test picking a rule by name.
    """

    def test1(self) -> None:
        """
        Test that a known rule name dispatches to its checker.
        """
        # Prepare inputs.
        source = "try:\n    x = 1\nexcept:\n    pass\n"
        # Run test.
        actual = chelib.find_violations(source, "bare_except")
        # Check outputs.
        self.assertEqual(actual, [3])

    def test2(self) -> None:
        """
        Test that an unknown rule name raises.
        """
        # Run test and check outputs.
        with self.assertRaises(ValueError):
            chelib.find_violations("x = 1\n", "no_such_rule")
