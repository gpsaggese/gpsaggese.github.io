import ast
import json
import logging
import pathlib
import tempfile
import textwrap

import checker_lib as chelib
import inject_lib as injlib

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


def _src(code: str) -> str:
    """
    Remove the common indent so test sources can be written inline.
    """
    return textwrap.dedent(code).lstrip("\n")


def _get_source_with_hosts() -> str:
    """
    Return a clean source with 2 natural hosts and 1 non-host handler.
    """
    source = _src(
        """
        def f(x):
            try:
                y = int(x)
            except ValueError:
                y = 0
            return y


        def g(d):
            try:
                v = d["k"]
            except KeyError:
                v = None
            except TypeError:
                v = None
            return v


        def h(path):
            try:
                text = open(path).read()
            except OSError as e:
                text = str(e)
            return text
        """
    )
    return source


def _get_source_without_hosts() -> str:
    """
    Return a clean source with no `try` and 6 simple statements.
    """
    source = _src(
        """
        a = 1
        b = 2


        def f(x):
            \"\"\"
            Docstring.
            \"\"\"
            y = x + a
            z = y * b
            print(z)
            return z
        """
    )
    return source


def _get_corpus() -> injlib.Corpus:
    """
    Return a small corpus built from the two sources above, repeated.
    """
    sources = [_get_source_with_hosts(), _get_source_without_hosts()] * 20
    corpus = [
        (f"file{i}.py", injlib.split_top_level_chunks(s))
        for i, s in enumerate(sources)
    ]
    return corpus


# #############################################################################
# Test_split_top_level_chunks
# #############################################################################


class Test_split_top_level_chunks(hunitest.TestCase):
    """
    Test splitting a module into top-level chunks.
    """

    def test1(self) -> None:
        """
        Test that chunks rebuild the module and keep decorators.
        """
        # Prepare inputs.
        source = _src(
            """
            # Header.
            import os


            @staticmethod
            def f():
                return 1


            x = 2
            """
        )
        # Run test.
        chunks = injlib.split_top_level_chunks(source)
        # Check outputs.
        self.assertEqual("".join(chunks), source)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(chunks[1].startswith("@staticmethod"))

    def test2(self) -> None:
        """
        Test that `from __future__` imports are dropped.
        """
        # Prepare inputs.
        source = "from __future__ import annotations\nimport os\n"
        # Run test.
        chunks = injlib.split_top_level_chunks(source)
        # Check outputs.
        self.assertEqual(chunks, ["import os\n"])


# #############################################################################
# Test_find_natural_hosts
# #############################################################################


class Test_find_natural_hosts(hunitest.TestCase):
    """
    Test which handlers can become bare.
    """

    def test1(self) -> None:
        """
        Test that only last handlers without `as name` are hosts.
        """
        # Prepare inputs.
        source = _get_source_with_hosts()
        # Run test.
        actual = injlib.find_natural_hosts(source)
        # Check outputs: `except ValueError` and the last `except TypeError`,
        # not `except KeyError` (not last) or `except OSError as e`.
        self.assertEqual(actual, [4, 14])


# #############################################################################
# Test_find_wrappable_lines
# #############################################################################


class Test_find_wrappable_lines(hunitest.TestCase):
    """
    Test which statements can be wrapped in a synthetic block.
    """

    def test1(self) -> None:
        """
        Test that simple statements count and docstrings do not.
        """
        # Prepare inputs.
        source = _get_source_without_hosts()
        # Run test.
        actual = injlib.find_wrappable_lines(source)
        # Check outputs.
        self.assertEqual(actual, [1, 2, 9, 10, 11, 12])

    def test2(self) -> None:
        """
        Test that statements sharing a line or a compound header are skipped.
        """
        # Prepare inputs.
        source = "if True: x = 1\na = 1; b = 2\nc = 3\n"
        # Run test.
        actual = injlib.find_wrappable_lines(source)
        # Check outputs.
        self.assertEqual(actual, [3])


# #############################################################################
# Test_inject
# #############################################################################


class Test_inject(hunitest.TestCase):
    """
    Test injecting violations into one clean source.
    """

    def test1(self) -> None:
        """
        Test that natural hosts are used first.
        """
        # Prepare inputs.
        source = _get_source_with_hosts()
        # Run test.
        doc = injlib.inject(source, 2, seed=0)
        # Check outputs.
        self.assertEqual([s.kind for s in doc.sites], ["natural", "natural"])
        self.assertEqual(chelib.find_bare_excepts(doc.text), [4, 14])
        self.assertEqual(doc.n_lines, source.count("\n"))

    def test2(self) -> None:
        """
        Test synthetic blocks and decoys when there are no hosts.
        """
        # Prepare inputs.
        source = _get_source_without_hosts()
        # Run test.
        doc = injlib.inject(source, 3, seed=0)
        # Check outputs.
        self.assertEqual([s.kind for s in doc.sites], ["synthetic"] * 3)
        self.assertEqual(len(doc.decoy_lines), 3)
        self.assertEqual(
            chelib.find_bare_excepts(doc.text), [s.line for s in doc.sites]
        )
        for line in doc.decoy_lines:
            self.assertIn("except Exception:", doc.text.splitlines()[line - 1])
        # 6 blocks of 3 lines each.
        self.assertEqual(doc.n_lines, source.count("\n") + 18)
        ast.parse(doc.text)

    def test3(self) -> None:
        """
        Test that decoys are capped by the statements left to wrap.
        """
        # Prepare inputs.
        source = _get_source_without_hosts()
        # Run test.
        doc = injlib.inject(source, 5, seed=0)
        # Check outputs.
        self.assertEqual(len(doc.sites), 5)
        self.assertEqual(len(doc.decoy_lines), 1)

    def test4(self) -> None:
        """
        Test that the same seed gives the same document.
        """
        # Prepare inputs.
        source = _get_source_without_hosts()
        # Run test.
        doc1 = injlib.inject(source, 2, seed=7)
        doc2 = injlib.inject(source, 2, seed=7)
        # Check outputs.
        self.assertEqual(doc1, doc2)

    def test5(self) -> None:
        """
        Test that n=0 leaves the source unchanged.
        """
        # Prepare inputs.
        source = _get_source_with_hosts()
        # Run test.
        doc = injlib.inject(source, 0, seed=0)
        # Check outputs.
        self.assertEqual(doc.text, source)
        self.assertEqual(doc.sites, [])

    def test6(self) -> None:
        """
        Test that too many violations raise.
        """
        # Prepare inputs.
        source = _get_source_without_hosts()
        # Run test and check outputs.
        with self.assertRaises(ValueError):
            injlib.inject(source, 7, seed=0)

    def test7(self) -> None:
        """
        Test that a source with a bare except is rejected.
        """
        # Prepare inputs.
        source = "try:\n    x = 1\nexcept:\n    pass\n"
        # Run test and check outputs.
        with self.assertRaises(ValueError):
            injlib.inject(source, 1, seed=0)

    def test8(self) -> None:
        """
        Test that a trailing comment on a host is kept.
        """
        # Prepare inputs.
        source = "try:\n    x = 1\nexcept ValueError:  # note\n    pass\n"
        # Run test.
        doc = injlib.inject(source, 1, seed=0)
        # Check outputs.
        self.assertEqual(doc.text.splitlines()[2], "except:  # note")


# #############################################################################
# Test_make_document
# #############################################################################


class Test_make_document(hunitest.TestCase):
    """
    Test building a full document from a corpus.
    """

    def test1(self) -> None:
        """
        Test that the document fits the length and has exactly n violations.
        """
        # Prepare inputs.
        corpus = _get_corpus()
        # Run test.
        doc = injlib.make_document(corpus, 10, 200, seed=1)
        # Check outputs.
        self.assertEqual(len(doc.sites), 10)
        self.assertLessEqual(doc.n_lines, 200)
        self.assertGreater(doc.n_lines, 150)
        self.assertEqual(
            chelib.find_bare_excepts(doc.text), [s.line for s in doc.sites]
        )

    def test2(self) -> None:
        """
        Test that an impossible cell raises.
        """
        # Prepare inputs.
        corpus = _get_corpus()
        # Run test and check outputs.
        with self.assertRaises(ValueError):
            injlib.make_document(corpus, 50, 50, seed=0)


# #############################################################################
# Test_load_corpus
# #############################################################################


class Test_load_corpus(hunitest.TestCase):
    """
    Test loading a corpus pinned by a manifest.
    """

    def _write(self, root: pathlib.Path, files: dict) -> None:
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def test1(self) -> None:
        """
        Test that only pinned, clean files load and build files are skipped.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            root = pathlib.Path(tmp) / "lib"
            self._write(
                root,
                {
                    "a.py": "x = 1\n",
                    "b.py": "try:\n    x = 1\nexcept:\n    pass\n",
                    "c.py": "y = 2\n",
                    "sitecustomize.py": "z = 3\n",
                    "config-3.15-x/python-config.py": "w = 4\n",
                },
            )
            listing = injlib.list_corpus_files(str(root))
            listing.pop("c.py")
            manifest = pathlib.Path(tmp) / "manifest.json"
            manifest.write_text(
                json.dumps({"python": "3.x", "files": listing}), encoding="utf-8"
            )
            # Run test.
            corpus = injlib.load_corpus(str(root), manifest=str(manifest))
            # Check outputs: b.py has a bare except, c.py is not pinned.
            self.assertEqual(sorted(listing), ["a.py", "b.py"])
            self.assertEqual([name for name, _ in corpus], ["a.py"])

    def test2(self) -> None:
        """
        Test that a pinned file with other content raises.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            root = pathlib.Path(tmp) / "lib"
            self._write(root, {"a.py": "x = 1\n"})
            manifest = pathlib.Path(tmp) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "python": "3.x",
                        "files": injlib.list_corpus_files(str(root)),
                    }
                ),
                encoding="utf-8",
            )
            self._write(root, {"a.py": "x = 2\n"})
            # Run test and check outputs.
            with self.assertRaises(ValueError):
                injlib.load_corpus(str(root), manifest=str(manifest))

    def test3(self) -> None:
        """
        Test that intersecting listings keeps only files equal everywhere.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            a = pathlib.Path(tmp) / "a.json"
            b = pathlib.Path(tmp) / "b.json"
            a.write_text(
                json.dumps(
                    {"python": "3.x", "files": {"p.py": "1", "q.py": "2"}}
                )
            )
            b.write_text(
                json.dumps(
                    {"python": "3.x", "files": {"p.py": "1", "q.py": "9"}}
                )
            )
            # Run test.
            manifest = injlib.intersect_listings([str(a), str(b)])
            # Check outputs.
            self.assertEqual(manifest["files"], {"p.py": "1"})

    def test4(self) -> None:
        """
        Test that the parallel-list manifest loads like the dict form and
        keeps the same corpus id.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            root = pathlib.Path(tmp) / "lib"
            self._write(root, {"a.py": "x = 1\n", "secrets.py": "y = 2\n"})
            files = injlib.list_corpus_files(str(root))
            old = pathlib.Path(tmp) / "old.json"
            old.write_text(
                json.dumps({"python": "3.x", "files": files}, indent=1)
            )
            new = pathlib.Path(tmp) / "new.json"
            new.write_text(injlib.manifest_text("3.x", files))
            # Run test.
            corpus = injlib.load_corpus(str(root), manifest=str(new))
            # Check outputs: no line holds a file name and a hash together.
            for line in new.read_text().splitlines():
                self.assertFalse(
                    ".py" in line and any(h in line for h in files.values())
                )
            self.assertEqual(injlib.read_manifest(str(new)), ("3.x", files))
            self.assertEqual(
                injlib.corpus_id(str(new)), injlib.corpus_id(str(old))
            )
            self.assertEqual(
                [name for name, _ in corpus], ["a.py", "secrets.py"]
            )


# #############################################################################
# Test_inject_params
# #############################################################################


class Test_inject_params(hunitest.TestCase):
    """
    Test the docstring_params injector.
    """

    def _get_source(self) -> str:
        return _src(
            """
            def f():
                \"\"\"Do f.\"\"\"
                return 1


            def g(a: int = 1, *args, b=2):
                \"\"\"Use a, args and b.\"\"\"
                return a


            def h(x, **kw):
                \"\"\"Use x and kw.\"\"\"
                return x


            def k(y):
                return y
            """
        )

    def test1(self) -> None:
        """
        Test that both hosts get a new parameter and the code still parses.
        """
        # Prepare inputs.
        source = self._get_source()
        # Run test.
        doc = injlib.inject_params(source, 2, seed=0)
        # Check outputs: h has **kw and k has no docstring, so only f and g.
        self.assertEqual([s.line for s in doc.sites], [1, 6])
        self.assertEqual(chelib.find_undocumented_params(doc.text), [1, 6])
        self.assertEqual(doc.n_lines, source.count("\n"))
        lines = doc.text.splitlines()
        self.assertRegex(lines[0], r"^def f\(\w+=None\):$")
        self.assertRegex(
            lines[5], r"^def g\(a: int = 1, \*args, b=2, \w+=None\):$"
        )
        ast.parse(doc.text)

    def test2(self) -> None:
        """
        Test that asking for more sites than hosts raises.
        """
        with self.assertRaises(ValueError):
            injlib.inject_params(self._get_source(), 3, seed=0)


# #############################################################################
# Test_rotate_document
# #############################################################################


class Test_rotate_document(hunitest.TestCase):
    """
    Test moving the end of a document to its front.
    """

    def test1(self) -> None:
        """
        Test a cut before `h`: the sites move down by the moved lines.
        """
        # Prepare inputs.
        doc = injlib.inject(_get_source_with_hosts(), 2, seed=0)
        # Run test.
        rotated, cut = injlib.rotate_document(doc, 0.4)
        # Check outputs.
        self.assertEqual(cut, 19)
        self.assertTrue(rotated.text.startswith("def h(path):"))
        self.assertEqual([s.line for s in doc.sites], [4, 14])
        self.assertEqual([s.line for s in rotated.sites], [10, 20])
        self.assertEqual({s.kind for s in rotated.sites}, {"natural"})
        self.assertEqual(chelib.find_bare_excepts(rotated.text), [10, 20])
        self.assertEqual(rotated.n_lines, doc.n_lines)
        self.assertEqual(sorted(rotated.text), sorted(doc.text))

    def test2(self) -> None:
        """
        Test a cut before `g`: a site in the moved part comes to the front.
        """
        # Prepare inputs.
        doc = injlib.inject(_get_source_with_hosts(), 2, seed=0)
        # Run test.
        rotated, cut = injlib.rotate_document(doc, 0.6)
        # Check outputs.
        self.assertEqual(cut, 9)
        self.assertTrue(rotated.text.startswith("def g(d):"))
        self.assertEqual([s.line for s in rotated.sites], [6, 20])

    def test3(self) -> None:
        """
        Test that decoys move with the text in a full document.
        """
        # Prepare inputs.
        doc = injlib.make_document(_get_corpus(), 10, 200, seed=1)
        # Run test.
        rotated, cut = injlib.rotate_document(doc, 0.4)
        # Check outputs.
        n = doc.n_lines
        lines = doc.text.splitlines()
        new_lines = rotated.text.splitlines()
        for old in doc.decoy_lines:
            new = old - cut + 1 if old >= cut else old + n - cut + 1
            self.assertIn(new, rotated.decoy_lines)
            self.assertEqual(new_lines[new - 1], lines[old - 1])
        self.assertEqual(len(rotated.sites), 10)

    def test4(self) -> None:
        """
        Test the errors: a fraction out of range, one top-level statement.
        """
        doc = injlib.inject(_get_source_with_hosts(), 2, seed=0)
        with self.assertRaises(ValueError):
            injlib.rotate_document(doc, 1.0)
        single = injlib.inject(
            _get_source_with_hosts().split("\n\n\n")[0] + "\n", 1, 0
        )
        with self.assertRaises(ValueError):
            injlib.rotate_document(single, 0.4)


# #############################################################################
# Test_split_document
# #############################################################################


class Test_split_document(hunitest.TestCase):
    """
    Test splitting a document into pieces (E4).
    """

    def test1(self) -> None:
        """
        Test piece sizes, that the pieces rebuild the document, and the sites.
        """
        # Prepare inputs.
        doc = injlib.make_document(_get_corpus(), 10, 200, seed=1)
        # Run test.
        pieces = injlib.split_document(doc, 50)
        # Check outputs.
        self.assertGreater(len(pieces), 2)
        self.assertEqual("".join(p.text for _, p in pieces), doc.text)
        self.assertTrue(all(p.n_lines <= 50 for _, p in pieces))
        back = sorted(off + s.line for off, p in pieces for s in p.sites)
        self.assertEqual(back, [s.line for s in doc.sites])
        decoys = sorted(off + x for off, p in pieces for x in p.decoy_lines)
        self.assertEqual(decoys, sorted(doc.decoy_lines))
        offsets = [off for off, _ in pieces]
        self.assertEqual(offsets[0], 0)
        for (off, p), nxt in zip(pieces, offsets[1:]):
            self.assertEqual(off + p.n_lines, nxt)

    def test2(self) -> None:
        """
        Test one piece when it fits, and a bad size.
        """
        doc = injlib.inject(_get_source_with_hosts(), 2, seed=0)
        pieces = injlib.split_document(doc, 1000)
        self.assertEqual(len(pieces), 1)
        self.assertEqual(pieces[0][1].text, doc.text)
        with self.assertRaises(ValueError):
            injlib.split_document(doc, 0)
