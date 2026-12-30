"""
Test `website/list_live_posts.py`.

The script uses only the standard library, and so does this test, so that the
GitHub Action `check_live_posts.yml` can run it without installing anything:
> python3 -m unittest discover -s website/test -p 'test_list_live_posts.py'
"""

import contextlib
import importlib.util
import io
import pathlib
import sys
import tempfile
import unittest
import unittest.mock

_SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "list_live_posts.py"
_SPEC = importlib.util.spec_from_file_location("list_live_posts", _SCRIPT)
wlilipo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wlilipo)

_URL = "https://gpsaggese.github.io/blog/"


def _get_sitemap(*paths: str) -> str:
    """
    Build a sitemap with the given paths under `/blog/`.
    """
    locs = "\n".join(f"<url><loc>{_URL}{path}</loc></url>" for path in paths)
    return f"<urlset>\n{locs}\n</urlset>"


# #############################################################################
# Test_extract_slugs
# #############################################################################


class Test_extract_slugs(unittest.TestCase):
    def test1(self) -> None:
        """
        Test that only the posts are extracted, and not the index, the
        categories, and the archive.
        """
        # Prepare inputs.
        text = _get_sitemap(
            "", "blog/", "category/LLM/", "archive/2026/", "post-a/", "post-b/"
        )
        # Run test.
        actual = wlilipo._extract_slugs(text)
        # Check outputs.
        self.assertEqual(actual, {"post-a", "post-b"})


# #############################################################################
# Test_format_report
# #############################################################################


class Test_format_report(unittest.TestCase):
    def test1(self) -> None:
        """
        Test the first list, when there is nothing to compare with.
        """
        actual = wlilipo._format_report({"post-a"}, None)
        self.assertIn("**1 posts online** (first list)", actual)
        self.assertNotIn("**New**", actual)

    def test2(self) -> None:
        """
        Test one new and one removed post.
        """
        actual = wlilipo._format_report({"post-a", "post-c"}, {"post-a", "post-b"})
        self.assertIn("1 new, 1 removed since the last list", actual)
        self.assertIn(f"**New**\n- {_URL}post-c/", actual)
        self.assertIn("**Removed**\n- `post-b`", actual)

    def test3(self) -> None:
        """
        Test that a report can be used as the previous list: the removed posts
        are not counted as online.
        """
        slugs = {"post-a", "post-c"}
        report = wlilipo._format_report(slugs, {"post-a", "post-b"})
        self.assertEqual(wlilipo._extract_slugs(report), slugs)

    def test4(self) -> None:
        """
        Test the text of the weekly list.
        """
        actual = wlilipo._format_report({"post-a"}, {"post-a"}, is_weekly=True)
        self.assertIn("0 new, 0 removed since the last weekly list", actual)


# #############################################################################
# Test_main
# #############################################################################


class Test_main(unittest.TestCase):
    def helper(self, sitemap: str, previous: str, *opts: str) -> str:
        """
        Run the script on the given sitemap and previous list.

        :return: What the script prints
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            sitemap_file = pathlib.Path(tmp_dir) / "sitemap.xml"
            sitemap_file.write_text(sitemap, encoding="utf-8")
            previous_file = pathlib.Path(tmp_dir) / "previous.md"
            previous_file.write_text(previous, encoding="utf-8")
            args = ["--sitemap", str(sitemap_file), "--previous", str(previous_file)]
            stdout = io.StringIO()
            with unittest.mock.patch.object(
                sys, "argv", ["list_live_posts.py", *args, *opts]
            ), contextlib.redirect_stdout(stdout):
                wlilipo._main(wlilipo._parse())
        return stdout.getvalue()

    def test1(self) -> None:
        """
        Test that a deploy that starts the workflow twice is reported once.
        """
        # The first run finds a new post.
        sitemap = _get_sitemap("post-a/", "post-b/")
        previous = self.helper(_get_sitemap("post-a/"), "")
        report = self.helper(sitemap, previous, "--only_if_changed")
        self.assertIn("1 new, 0 removed", report)
        # The second run compares with the list of the first one.
        actual = self.helper(sitemap, report, "--only_if_changed")
        self.assertEqual(actual, "")

    def test2(self) -> None:
        """
        Test that the weekly list is printed also when nothing changed.
        """
        sitemap = _get_sitemap("post-a/")
        actual = self.helper(sitemap, self.helper(sitemap, ""), "--weekly")
        self.assertIn("0 new, 0 removed since the last weekly list", actual)

    def test3(self) -> None:
        """
        Test that a broken sitemap is an error, and not an empty blog.
        """
        with self.assertRaises(ValueError):
            self.helper("<html>404</html>", "")


if __name__ == "__main__":
    unittest.main()
