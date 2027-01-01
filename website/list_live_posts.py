#!/usr/bin/env python

"""
List the blog posts that are online, and mark what is new since the last list.

The posts are read from the sitemap of the deployed website, not from the repo,
so a post that went online by mistake shows up too.

It uses only the standard library, so the GitHub Action
`.github/workflows/check_live_posts.yml` can run it without installing anything.

# Usage Example

- List the posts that are online:
> website/list_live_posts.py

- Compare with an older list, i.e., the saved output of this script:
> website/list_live_posts.py --previous old_list.md
"""

import argparse
import logging
import pathlib
import re
import urllib.request
from typing import Optional, Set

_LOG = logging.getLogger(__name__)

_BLOG_URL = "https://gpsaggese.github.io/blog/"
_SITEMAP_URL = "https://gpsaggese.github.io/sitemap.xml"

# Pages under `/blog/` that are not posts, e.g., `/blog/category/LLM/` has more
# than one level and is already excluded. `/blog/blog/` is an extra copy of the
# index made by MkDocs.
_NOT_POSTS = {"blog"}


def _extract_slugs(text: str) -> Set[str]:
    """
    Extract the slugs of the posts from the URLs in a text.

    :param text: Sitemap, or a list written by this script
    :return: Slugs, e.g., `{"uv-in-30-mins", "ripgrep-in-30-mins"}`
    """
    slugs = re.findall(re.escape(_BLOG_URL) + r"([^/\s<>()]+)/(?=[\s<>)]|$)", text)
    return set(slugs) - _NOT_POSTS


def _format_report(
    slugs: Set[str],
    previous_slugs: Optional[Set[str]],
    *,
    is_weekly: bool = False,
) -> str:
    """
    Format the list of posts as markdown.

    :param slugs: Posts that are online now
    :param previous_slugs: Posts in the previous list, or `None` if there is no
        previous list
    :param is_weekly: Whether the previous list is the last weekly one
    :return: Markdown text
    """
    txt = []
    if previous_slugs is None:
        txt.append(f"**{len(slugs)} posts online** (first list)")
    else:
        new_slugs = sorted(slugs - previous_slugs)
        removed_slugs = sorted(previous_slugs - slugs)
        previous_name = "last weekly list" if is_weekly else "last list"
        txt.append(
            f"**{len(slugs)} posts online**: {len(new_slugs)} new, "
            f"{len(removed_slugs)} removed since the {previous_name}"
        )
        if new_slugs:
            txt.append("\n**New**")
            txt.extend(f"- {_BLOG_URL}{slug}/" for slug in new_slugs)
        if removed_slugs:
            txt.append("\n**Removed**")
            # Do not print the URL, otherwise the post is counted as online when
            # this report is used as the previous list.
            txt.extend(f"- `{slug}`" for slug in removed_slugs)
    txt.append("\n**All the posts**")
    txt.extend(f"- {_BLOG_URL}{slug}/" for slug in sorted(slugs))
    return "\n".join(txt)


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sitemap",
        help="Sitemap file to read, instead of downloading the live one",
    )
    parser.add_argument(
        "--previous",
        help="Older list to compare with; an empty file means no older list",
    )
    parser.add_argument(
        "--only_if_changed",
        action="store_true",
        help="Print nothing if no post was added or removed",
    )
    parser.add_argument(
        "--weekly",
        action="store_true",
        help="The older list is the last weekly one: say it in the output",
    )
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    # Read the posts that are online.
    if args.sitemap:
        sitemap = pathlib.Path(args.sitemap).read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(_SITEMAP_URL, timeout=30) as response:
            sitemap = response.read().decode("utf-8")
    slugs = _extract_slugs(sitemap)
    if not slugs:
        # An empty list means that something is broken, not that the blog is
        # empty.
        raise ValueError("No posts found in the sitemap")
    # Read the previous list.
    previous_slugs = None
    if args.previous:
        previous = pathlib.Path(args.previous).read_text(encoding="utf-8")
        if previous.strip():
            previous_slugs = _extract_slugs(previous)
    # Report.
    if args.only_if_changed and slugs == previous_slugs:
        _LOG.info("No post was added or removed")
        return
    print(_format_report(slugs, previous_slugs, is_weekly=args.weekly))


if __name__ == "__main__":
    _main(_parse())
