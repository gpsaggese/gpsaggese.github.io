import json
import textwrap
import logging
import os
import tempfile

import helpers.hunit_test as hunitest

import analysis_lib as analib
import inject_lib as injlib
import llm_client as llmcli
import run_lib as runlib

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
        (f"file{i}.py", injlib.split_top_level_chunks(_SOURCE)) for i in range(40)
    ]


class _ListBackend:
    """
    Answer list-mode prompts with the first violation line only.
    """

    def __init__(self, corpus: injlib.Corpus) -> None:
        self.corpus = corpus
        self.calls = 0

    def __call__(self, req: llmcli.LLMRequest) -> llmcli.LLMResponse:
        self.calls += 1
        # Find the first numbered line with a bare except.
        first = None
        for line in req.prompt.splitlines():
            num, sep, code = line.partition("| ")
            if sep and num.strip().isdigit() and code.strip().startswith("except:"):
                first = int(num)
                break
        text = f"ANSWER: [{first}]" if first else "ANSWER: []"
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
            kwargs = dict(
                provider="anthropic",
                model="m",
                ns=[1, 4],
                ls=[200],
                n_docs=2,
                modes=["list"],
                out_path=out,
            )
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
                client, corpus, provider="anthropic", model="m",
                ns=[50], ls=[50], n_docs=1, modes=["list"],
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
                client, corpus, provider="anthropic", model="m",
                ns=[2], ls=[200], n_docs=2, modes=["list", "fix"], dry_run=True,
            )
            # Check outputs.
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["status"] == "planned" for r in rows))
            self.assertTrue(all(r["prompt_chars"] > 0 for r in rows))
            self.assertFalse(any(r["cached"] for r in rows))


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
                client, corpus, provider="anthropic", model="m",
                ns=[1, 4], ls=[200], n_docs=2, modes=["list"], out_path=out,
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
