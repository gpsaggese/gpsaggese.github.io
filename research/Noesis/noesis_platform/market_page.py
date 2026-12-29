"""
Serve the market web page: static files that call the order API.

The page holds no data and no secret, so it needs no key; `GET /market`,
`POST /bids`, and `POST /asks` check the key the user types into it.

Import as:

import research.Noesis.noesis_platform.market_page as rnnpmapa
"""

import logging
import os

import fastapi
from fastapi.responses import FileResponse

_LOG = logging.getLogger(__name__)

_PAGE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "market_page"
)

_HEADERS = {
    # The page handles an API key: run only its own script, send data only to
    # its own server, and never load inside another site.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self';"
        " font-src 'self'; img-src 'self'; connect-src 'self';"
        " form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    # Check for a new version on every load, so an upgrade shows at once.
    "Cache-Control": "no-cache",
}


def _add_file(router: fastapi.APIRouter, url: str, file_name: str) -> None:
    """
    Serve one file of the page at `url`.
    """

    async def get_file() -> FileResponse:
        return FileResponse(os.path.join(_PAGE_DIR, file_name), headers=_HEADERS)

    router.add_api_route(url, get_file, methods=["GET"], response_model=None)


def build_router() -> fastapi.APIRouter:
    """
    Build the routes of the page and of the files it loads.

    :return: router to include in the app
    """
    router = fastapi.APIRouter(include_in_schema=False)
    # A fixed list, so that a request never chooses which file is read.
    _add_file(router, "/", "index.html")
    for file_name in (
        "market.css",
        "market.js",
        "noesis-wordmark.webp",
        "plus-jakarta-sans.woff2",
    ):
        _add_file(router, f"/{file_name}", file_name)
    return router
