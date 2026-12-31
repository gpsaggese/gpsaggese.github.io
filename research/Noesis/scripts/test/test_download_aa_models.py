"""
Test the Artificial Analysis downloader offline.

All the model data is invented.
Import as:

import research.Noesis.scripts.test.test_download_aa_models as rnsttdaam
"""

import logging
import os

import httpx

import helpers.hio as hio
import helpers.hunit_test as hunitest

import research.Noesis.scripts.download_aa_models as rnsdaamo

_LOG = logging.getLogger(__name__)


# #############################################################################
# Test_fetch_models
# #############################################################################


class Test_fetch_models(hunitest.TestCase):
    def _handle(
        self, request: httpx.Request, *, change_version: bool = False
    ) -> httpx.Response:
        """
        Serve two pages with one model each.
        """
        self.assertEqual(request.headers["x-api-key"], "test_key")
        page = int(request.url.params["page"])
        models = {
            1: {
                "slug": "m1",
                "evaluations": {"artificial_analysis_intelligence_index": 50},
                "artificial_analysis_intelligence_index_cost": {
                    "cost_per_task": {"total_cost": 1.5}
                },
                "pricing": {
                    "price_1m_input_tokens": 2.0,
                    "price_1m_output_tokens": 3.0,
                },
            },
            2: {
                "slug": "m2",
                "evaluations": None,
                "artificial_analysis_intelligence_index_cost": None,
                "pricing": None,
            },
        }
        version = 5.2 if change_version and page == 2 else 5.1
        body = {
            "intelligence_index_version": version,
            "pagination": {"page": page, "has_more": page < 2},
            "data": [models[page]],
        }
        return httpx.Response(200, json=body)

    def test1(self) -> None:
        """
        Test that all pages are read and saved without the key, out of git.

        The second model has no scores, cost, or prices.
        """
        # Prepare inputs.
        transport = httpx.MockTransport(self._handle)
        dir_name = self.get_scratch_space()
        # Run test.
        with httpx.Client(transport=transport) as client:
            rows = rnsdaamo.fetch_models(client, "test_key")
        path = rnsdaamo.save_models(rows, dir_name)
        # Check outputs.
        text = hio.from_file(path)
        self.assertNotIn("test_key", text)
        # Drop the provenance columns, since the time changes at each run.
        actual = [line.split(",")[:6] for line in text.splitlines()]
        expected = [
            rnsdaamo.COLUMNS[:6],
            ["m1", "50", "1.5", "2.0", "3.0", "5.1"],
            ["m2", "", "", "", "", "5.1"],
        ]
        self.assertEqual(actual, expected)
        gitignore = hio.from_file(os.path.join(dir_name, ".gitignore"))
        self.assertEqual(gitignore.strip(), "*")

    def test2(self) -> None:
        """
        Test that pages from different index versions are an error.
        """
        transport = httpx.MockTransport(
            lambda request: self._handle(request, change_version=True)
        )
        with (
            httpx.Client(transport=transport) as client,
            self.assertRaises(AssertionError) as cm,
        ):
            rnsdaamo.fetch_models(client, "test_key")
        self.assertIn("Index version changed", str(cm.exception))
