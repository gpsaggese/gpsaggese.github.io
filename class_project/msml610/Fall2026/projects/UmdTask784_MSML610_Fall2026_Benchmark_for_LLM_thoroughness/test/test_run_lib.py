import json
import logging
import os
import tempfile
import textwrap

import analysis_lib as analib
import inject_lib as injlib
import llm_client as llmcli
import run_lib as runlib
import score_lib as scolib

import helpers.hunit_test as hunitest

_LOG = logging.getLogger(__name__)


_SOURCE = textwrap.dedent(
    """\
    def f(x):
        try:
            y = int(x)
        except ValueError:
            y = 0
        a = y + 1
        b = a * 2
        return b


    c = 1
    d = 2
    """
)


def _get_corpus() -> injlib.Corpus:
    """
    Return a small corpus made of one clean source repeated.
    """
    return [
        (f"file{i}.py", injlib.split_top_level_chunks(_SOURCE))
        for i in range(40)
    ]


class _ListBackend:
    """
    Answer list-mode prompts with the first violation line only, then
    `suffix`.
    """

    def __init__(self, corpus: injlib.Corpus, suffix: str = "") -> None:
        self.corpus = corpus
        self.suffix = suffix
        self.calls = 0
        self.last_prompt = ""

    def __call__(self, req: llmcli.LLMRequest) -> llmcli.LLMResponse:
        self.calls += 1
        self.last_prompt = req.prompt
        # Find the first numbered line with a bare except.
        first = None
        for line in req.prompt.splitlines():
            num, sep, code = line.partition("| ")
            if (
                sep
                and num.strip().isdigit()
                and code.strip().startswith("except:")
            ):
                first = int(num)
                break
        text = f"ANSWER: [{first}]" if first else "ANSWER: []"
        text += self.suffix
        return llmcli.LLMResponse(
            text=text,
            input_tokens=len(req.prompt),
            output_tokens=5,
            reasoning_tokens=None,
            stop_reason="end",
            served_model=req.model,
            latency_s=0.0,
            created_at="2026-12-01T00:00:00+00:00",
        )


# #############################################################################
# Test_run_grid
# #############################################################################


class Test_run_grid(hunitest.TestCase):
    """
    Test the grid runner with a fake backend.
    """

    def test1(self) -> None:
        """
        Test rows, recall of a model that finds only the first site, the
        output file, and that a second run is fully cached.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            fake = _ListBackend(corpus)
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            out = os.path.join(tmp, "res", "rows.jsonl")
            kwargs = {
                "provider": "anthropic",
                "model": "m",
                "ns": [1, 4],
                "ls": [200],
                "n_docs": 2,
                "modes": ["list"],
                "out_path": out,
            }
            # Run test.
            rows = runlib.run_grid(client, corpus, **kwargs)
            again = runlib.run_grid(client, corpus, **kwargs)
            # Check outputs.
            self.assertEqual(len(rows), 4)
            self.assertEqual(fake.calls, 4)
            recalls = {(r["n"], r["seed"]): r["recall"] for r in rows}
            self.assertEqual(recalls[(1, 0)], 1.0)
            self.assertEqual(recalls[(4, 0)], 0.25)
            self.assertTrue(all(r["cached"] for r in again))
            with open(out, encoding="utf-8") as f:
                self.assertEqual(len([json.loads(x) for x in f]), 4)

    def test2(self) -> None:
        """
        Test that an infeasible cell is recorded as skipped seeds, no calls.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            fake = _ListBackend(corpus)
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            # Run test.
            rows = runlib.run_grid(
                client,
                corpus,
                provider="anthropic",
                model="m",
                ns=[50],
                ls=[50],
                n_docs=1,
                modes=["list"],
            )
            # Check outputs.
            self.assertEqual(fake.calls, 0)
            self.assertEqual({r["status"] for r in rows}, {"skipped"})
            self.assertEqual(len(rows), runlib._MAX_SKIPPED)

    def test3(self) -> None:
        """
        Test that a dry run calls nothing and reports prompt sizes.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            client = llmcli.LLMClient(tmp, offline=True)
            # Run test.
            rows = runlib.run_grid(
                client,
                corpus,
                provider="anthropic",
                model="m",
                ns=[2],
                ls=[200],
                n_docs=2,
                modes=["list", "fix"],
                dry_run=True,
            )
            # Check outputs.
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["status"] == "planned" for r in rows))
            self.assertTrue(all(r["prompt_chars"] > 0 for r in rows))
            self.assertFalse(any(r["cached"] for r in rows))

    def test4(self) -> None:
        """
        Test that a self-report run sends the extra lines and records what
        the model said next to the real size of its list.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            fake = _ListBackend(
                corpus, suffix="\nCOUNT: 1\nCHECKED_ALL: yes\nCONFIDENCE: 90"
            )
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            # Run test.
            rows = runlib.run_grid(
                client,
                corpus,
                provider="anthropic",
                model="m",
                ns=[4],
                ls=[200],
                n_docs=1,
                modes=["list"],
                self_report=True,
            )
            # Check outputs.
            self.assertTrue(fake.last_prompt.endswith(scolib.SELF_REPORT_TEXT))
            row = rows[0]
            self.assertEqual(row["recall"], 0.25)
            self.assertTrue(row["self_report"])
            self.assertEqual(row["n_listed"], 1)
            self.assertEqual(row["sr_count"], 1)
            self.assertTrue(row["sr_checked_all"])
            self.assertEqual(row["sr_confidence"], 90.0)

    def test5(self) -> None:
        """
        Test that self_report refuses fix modes before any call, and that
        plain rows have no self-report fields.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            fake = _ListBackend(corpus)
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            kwargs = {
                "provider": "anthropic",
                "model": "m",
                "ns": [1],
                "ls": [200],
                "n_docs": 1,
            }
            # Run test.
            with self.assertRaises(ValueError):
                runlib.run_grid(
                    client,
                    corpus,
                    modes=["list", "fix"],
                    self_report=True,
                    **kwargs,
                )
            rows = runlib.run_grid(client, corpus, modes=["list"], **kwargs)
            # Check outputs.
            self.assertEqual(fake.calls, 1)
            self.assertNotIn("self_report", rows[0])
            self.assertNotIn("sr_count", rows[0])

    def test6(self) -> None:
        """
        Test that --rotate sends the rotated document and records the cut.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            fake = _ListBackend(corpus)
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            kwargs = {
                "provider": "anthropic",
                "model": "m",
                "ns": [4],
                "ls": [200],
                "n_docs": 1,
                "modes": ["list"],
            }
            # Run test.
            plain = runlib.run_grid(client, corpus, **kwargs)
            plain_prompt = fake.last_prompt
            rotated = runlib.run_grid(client, corpus, rotate=0.4, **kwargs)
            # Check outputs.
            self.assertEqual(fake.calls, 2)
            self.assertNotEqual(fake.last_prompt, plain_prompt)
            self.assertNotIn("rotate", plain[0])
            self.assertEqual(rotated[0]["rotate"], 0.4)
            self.assertGreater(rotated[0]["rotate_cut"], 1)
            self.assertEqual(rotated[0]["doc_lines"], plain[0]["doc_lines"])
            self.assertEqual(rotated[0]["n_sites"], plain[0]["n_sites"])

    def test7(self) -> None:
        """
        Test --chunk_lines: one call per piece, lines moved back, one row.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            fake = _ListBackend(corpus)
            client = llmcli.LLMClient(tmp, backends={"anthropic": fake})
            kwargs = {
                "provider": "anthropic",
                "model": "m",
                "ns": [4],
                "ls": [200],
                "n_docs": 1,
                "modes": ["list"],
            }
            # Run test.
            plain = runlib.run_grid(client, corpus, **kwargs)
            dry = runlib.run_grid(
                client, corpus, chunk_lines=60, dry_run=True, **kwargs
            )
            calls_before = fake.calls
            rows = runlib.run_grid(client, corpus, chunk_lines=60, **kwargs)
            # Check outputs.
            row = rows[0]
            self.assertEqual(len(rows), 1)
            self.assertGreater(row["n_pieces"], 1)
            self.assertEqual(len(dry), row["n_pieces"])
            self.assertEqual(fake.calls - calls_before, row["n_pieces"])
            self.assertEqual(len(row["piece_input_tokens"]), row["n_pieces"])
            self.assertEqual(row["pieces_unparsed"], 0)
            self.assertGreaterEqual(row["recall"], plain[0]["recall"])
            self.assertEqual(row["fp_lines"], [])
            self.assertNotEqual(row["key"], plain[0]["key"])

    def test8(self) -> None:
        """
        Test that --chunk_lines refuses fix modes and self-reports.
        """
        corpus = _get_corpus()
        client = llmcli.LLMClient(offline=True)
        kwargs = {"provider": "anthropic", "model": "m", "ns": [1], "ls": [200]}
        with self.assertRaises(ValueError):
            runlib.run_grid(
                client, corpus, n_docs=1, modes=["fix"], chunk_lines=60, **kwargs
            )
        with self.assertRaises(ValueError):
            runlib.run_grid(
                client,
                corpus,
                n_docs=1,
                modes=["list"],
                chunk_lines=60,
                self_report=True,
                **kwargs,
            )


# #############################################################################
# Test_analysis
# #############################################################################


class Test_analysis(hunitest.TestCase):
    """
    Test the summary and the plot on fake-run rows.
    """

    def test1(self) -> None:
        """
        Test that rows load, summarize per cell, and plot to a file.
        """
        with tempfile.TemporaryDirectory() as tmp:
            # Prepare inputs.
            corpus = _get_corpus()
            client = llmcli.LLMClient(
                tmp, backends={"anthropic": _ListBackend(corpus)}
            )
            out = os.path.join(tmp, "rows.jsonl")
            runlib.run_grid(
                client,
                corpus,
                provider="anthropic",
                model="m",
                ns=[1, 4],
                ls=[200],
                n_docs=2,
                modes=["list"],
                out_path=out,
            )
            png = os.path.join(tmp, "recall.png")
            # Run test.
            df = analib.load_results(out)
            summary = analib.summarize(df)
            analib.plot_recall_vs_n(df, png, "test")
            # Check outputs.
            self.assertEqual(list(summary["docs"]), [2, 2])
            self.assertEqual(list(summary["recall"]), [1.0, 0.25])
            self.assertGreater(os.path.getsize(png), 0)
