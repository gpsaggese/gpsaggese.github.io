"""
Test that the order API serves the market page.
"""

import asyncio
import logging
import re
from typing import Any

import httpx

import helpers.hunit_test as hunitest

import research.Noesis.common.test.noesis_test_utils as rnctnteut
import research.Noesis.gateway.gateway_app as rnogaapp

_LOG = logging.getLogger(__name__)


# #############################################################################
# Test_get_page
# #############################################################################


class Test_get_page(hunitest.TestCase):
    """
    Test the page and the files it loads, without a key and without a database.
    """

    def _get_client(self, provider: Any) -> httpx.AsyncClient:
        """
        Return a client of the app; the page reads no database, so none runs.
        """
        app = rnogaapp.create_app(
            rnctnteut.get_test_settings(), provider, environ=rnctnteut.SEED_ENV
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        return client

    def test1(self) -> None:
        """
        Test that every file the page links to is served and locked down.
        """

        async def check() -> None:
            async with self._get_client(None) as http:
                # Prepare inputs.
                page = await http.get("/")
                style = await http.get("/market.css")
                # Match the file paths in `src="/..."`, `href="/..."`, and
                # `url("/...")`, not the `#...` links between screens.
                paths = re.findall(
                    r'(?:src=|href=|url\()"(/[^"]+)"', page.text + style.text
                )
                self.assertEqual(
                    sorted(paths),
                    [
                        "/market.css",
                        "/market.js",
                        "/noesis-wordmark.webp",
                        "/plus-jakarta-sans.woff2",
                    ],
                )
                for path in ["/"] + paths:
                    # Run test.
                    response = await http.get(path)
                    # Check outputs.
                    self.assertEqual(response.status_code, 200)
                    policy = response.headers["Content-Security-Policy"]
                    self.assertIn("default-src 'none'", policy)

        asyncio.run(check())

    def test2(self) -> None:
        """
        Test that the inference gateway does not serve the page.
        """

        async def check() -> None:
            async with self._get_client(object()) as http:
                # Run test.
                response = await http.get("/")
                # Check outputs.
                self.assertEqual(response.status_code, 404)

        asyncio.run(check())
