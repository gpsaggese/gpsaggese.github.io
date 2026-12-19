"""
Utilities for the v4 retrieval and fact pair pipeline.

The cluster scripts and the tests import this module; the notebooks do not.
The functions follow the pipeline stages:

- Library: polite crawler, chunking and deduplication
  (`cluster/build_corpus.py`)
- Retrieval: BM25 plus dense search with a reranker (`cluster/build_index.py`
  and the `retrieve` stages)
- Revise and gate: the LLM reviser and gatekeeper (failed attempt)
- Write: grounded teacher answers
- Verify and corrupt: NLI checked sentences and one-fact corruptions

Import as:

import rag_utils as r
"""

import hashlib
import json
import re
import time
import urllib.robotparser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import pandas as pd

try:
    import helpers.hdbg as hdbg
except ImportError:
    hdbg = None


# #############################################################################
# Setup: assertions
# #############################################################################


def _dassert(cond: Any, msg: str, *args: Any) -> None:
    """
    Check a condition with `hdbg.dassert()`, or without `helpers`.

    :param cond: condition that must hold
    :param msg: message format used when it does not hold
    :param args: values for the message format
    :return: None
    """
    if hdbg is None:
        if not cond:
            raise AssertionError(msg % args)
    else:
        hdbg.dassert(cond, msg, *args)


# #############################################################################
# Library: polite crawler (cluster/build_corpus.py)
# #############################################################################


USER_AGENT = "Mozilla/5.0 (compatible; msml610-research-crawler)"


IRS_PUBS = {
    "p590a": "Pub 590-A Contributions to IRAs",
    "p590b": "Pub 590-B Distributions from IRAs",
    "p560": "Pub 560 Retirement Plans for Small Business",
    "p571": "Pub 571 Tax-Sheltered Annuity Plans (403(b))",
    "p575": "Pub 575 Pension and Annuity Income",
    "p969": "Pub 969 Health Savings Accounts",
    "p970": "Pub 970 Tax Benefits for Education",
    "p550": "Pub 550 Investment Income and Expenses",
    "p544": "Pub 544 Sales and Other Dispositions of Assets",
    "p523": "Pub 523 Selling Your Home",
    "p936": "Pub 936 Home Mortgage Interest Deduction",
    "p17": "Pub 17 Your Federal Income Tax",
}


CRAWL_SOURCES = [
    {
        "source": "CFPB",
        "license": "US government work (public domain)",
        "seeds": [
            "https://www.consumerfinance.gov/consumer-tools/fraud/",
            (
                "https://www.consumerfinance.gov/consumer-tools/"
                "credit-reports-and-scores/"
            ),
            "https://www.consumerfinance.gov/consumer-tools/debt-collection/",
            "https://www.consumerfinance.gov/consumer-tools/credit-cards/",
            "https://www.consumerfinance.gov/consumer-tools/student-loans/",
            "https://www.consumerfinance.gov/consumer-tools/retirement/",
            "https://www.consumerfinance.gov/consumer-tools/mortgages/",
            "https://www.consumerfinance.gov/consumer-tools/save-as-you-go/",
        ],
        "prefixes": [
            "https://www.consumerfinance.gov/consumer-tools/",
            "https://www.consumerfinance.gov/ask-cfpb/",
        ],
        "max_pages": 600,
    },
    {
        "source": "US Department of Labor EBSA",
        "license": "US government work (public domain)",
        "seeds": [
            (
                "https://www.dol.gov/agencies/ebsa/about-ebsa/"
                "our-activities/resource-center/publications"
            )
        ],
        "prefixes": [
            (
                "https://www.dol.gov/agencies/ebsa/about-ebsa/"
                "our-activities/resource-center/publications/"
            )
        ],
        "max_pages": 80,
    },
    {
        "source": "FDIC",
        "license": "US government work (public domain)",
        "seeds": ["https://www.fdic.gov/resources/deposit-insurance/"],
        "prefixes": ["https://www.fdic.gov/resources/deposit-insurance/"],
        "max_pages": 60,
    },
    {
        "source": "Saylor Academy Personal Finance (open textbook)",
        "license": "CC BY-NC-SA 3.0",
        "seeds": [
            "https://saylordotorg.github.io/text_personal-finance/index.html"
        ],
        "prefixes": ["https://saylordotorg.github.io/text_personal-finance/s"],
        "max_pages": 120,
    },
]


class PoliteFetcher:
    """
    Fetch web pages while obeying `robots.txt` and a delay between requests.
    """

    def __init__(self, delay: float = 1.0, timeout: int = 30) -> None:
        """
        Open an HTTP session with the research crawler user agent.

        :param delay: smallest number of seconds between two requests
        :param timeout: request timeout in seconds
        :return: None
        """
        import requests

        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delay, self.timeout = delay, timeout
        self.robots, self.last = {}, 0.0

    def allowed(self, url: str) -> bool:
        """
        Check `robots.txt` of the site, read once per site.

        :param url: page to fetch
        :return: whether the crawler may fetch the page
        """
        root = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        if root not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.session.get(root + "/robots.txt", timeout=self.timeout)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except Exception:
                rp.parse([])
            self.robots[root] = rp
        return self.robots[root].can_fetch(USER_AGENT, url)

    def get(self, url: str) -> Optional[str]:
        """
        Fetch an HTML page if allowed, waiting for the delay first.

        :param url: page to fetch
        :return: HTML text, or `None` when the page is blocked, fails or is
            not HTML
        """
        if not self.allowed(url):
            return None
        wait = self.delay - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        try:
            r = self.session.get(url, timeout=self.timeout)
        except Exception:
            return None
        if r.status_code != 200 or "text/html" not in r.headers.get(
            "content-type", ""
        ):
            return None
        return r.text


def html_to_markdown(html: str, url: str) -> str:
    """
    Extract the main text of a page as markdown with `trafilatura`.

    :param html: HTML of the page
    :param url: page URL
    :return: markdown text, empty when nothing is extracted
    """
    import trafilatura

    md = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_tables=True,
        include_links=False,
        include_comments=False,
        favor_recall=True,
    )
    return md or ""


def page_title(html: str) -> str:
    """
    Get the `<title>` of a page.

    :param html: HTML of the page
    :return: title with whitespace collapsed, empty when missing
    """
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.DOTALL | re.IGNORECASE)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def extract_links(html: str, base: str, prefixes: List[str]) -> Set[str]:
    """
    Find links of a page that start with one of the allowed prefixes.

    :param html: HTML of the page
    :param base: page URL, to resolve relative links
    :param prefixes: allowed URL prefixes
    :return: absolute links without query strings or anchors
    """
    links = set()
    for href in re.findall(r'href="([^"#]+)"', html):
        u = urljoin(base, href).split("?")[0]
        if any(u.startswith(p) for p in prefixes):
            links.add(u)
    return links


def crawl_source(
    spec: Dict[str, Any], fetcher: PoliteFetcher, out_dir: str
) -> int:
    """
    Crawl one source breadth first and save each page as JSON.

    Pages with fewer than 80 words of text are skipped.

    :param spec: one entry of `CRAWL_SOURCES`
    :param fetcher: polite fetcher
    :param out_dir: folder that gets a `pages/` subfolder
    :return: number of pages saved
    """
    out = Path(out_dir) / "pages"
    out.mkdir(parents=True, exist_ok=True)
    queue, seen, n = list(spec["seeds"]), set(), 0
    while queue and n < spec["max_pages"]:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        html = fetcher.get(url)
        if not html:
            continue
        queue.extend(sorted(extract_links(html, url, spec["prefixes"]) - seen))
        md = html_to_markdown(html, url)
        if len(md.split()) < 80:
            continue
        rec = {
            "source": spec["source"],
            "license": spec["license"],
            "url": url,
            "title": page_title(html),
            "markdown": md,
        }
        name = hashlib.md5(url.encode()).hexdigest()[:16]
        (out / f"{name}.json").write_text(json.dumps(rec))
        n += 1
    return n


def fetch_irs(
    fetcher: PoliteFetcher, out_dir: str, pubs: Dict[str, str] = IRS_PUBS
) -> int:
    """
    Fetch IRS publications and save each one as JSON.

    :param fetcher: polite fetcher
    :param out_dir: folder that gets a `pages/` subfolder
    :param pubs: publication code to title
    :return: number of publications saved
    """
    out = Path(out_dir) / "pages"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for code, title in pubs.items():
        url = f"https://www.irs.gov/publications/{code}"
        html = fetcher.get(url)
        if not html:
            continue
        md = irs_html_to_markdown(html)
        rec = {
            "source": "IRS",
            "license": "US government work (public domain)",
            "url": url,
            "title": title,
            "markdown": md,
        }
        (out / f"irs_{code}.json").write_text(json.dumps(rec))
        n += 1
    return n


IRS_SKIP = re.compile(
    r"how to get tax help|^index|access your tax information|comments and "
    r"suggestions|getting answers|ordering tax|irs social media|taxpayer "
    r"advocate|understanding an irs notice",
    re.IGNORECASE,
)


def irs_html_to_markdown(html: str) -> str:
    """
    Convert an IRS publication page to markdown with headings and tables.

    Sections about tax help, ordering forms and similar boilerplate
    (`IRS_SKIP`) are dropped.

    :param html: HTML of the publication
    :return: markdown text
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    bodies = soup.find_all("div", class_="field--name-body") or [soup]
    lines, skip = [], False
    levels = {"role-hd1": 2, "role-hd2": 3, "role-hd3": 4, "role-intro": 2}
    for body in bodies:
        for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
            if el.find_parent(["li", "table"]) and el.name in ("p", "li"):
                continue
            text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if not text:
                continue
            cls = el.get("class") or []
            if el.name in ("h1", "h2") or (
                el.name == "h4" and any(c in levels for c in cls)
            ):
                if el.name == "h1":
                    skip = False
                    continue
                level = (
                    2 if el.name == "h2" else max(levels.get(c, 0) for c in cls)
                )
                skip = bool(IRS_SKIP.search(text))
                if not skip:
                    lines.append("#" * level + " " + text)
                continue
            if skip:
                continue
            if el.name == "h3":
                lines.append(f"**{text}**")
            elif el.name == "li":
                lines.append(f"- {text}")
            elif el.name == "table":
                rows = []
                for tr in el.find_all("tr"):
                    cells = [
                        re.sub(r"\s+", " ", c.get_text(" ", strip=True))
                        for c in tr.find_all(["th", "td"])
                    ]
                    if any(cells):
                        rows.append("| " + " | ".join(cells) + " |")
                lines.append("\n".join(rows))
            else:
                lines.append(text)
            lines.append("")
    return "\n".join(lines)


def load_pages(out_dir: str) -> List[Dict[str, Any]]:
    """
    Load the saved pages.

    :param out_dir: folder with a `pages/` subfolder
    :return: one record per page, sorted by file name
    """
    return [
        json.loads(p.read_text())
        for p in sorted((Path(out_dir) / "pages").glob("*.json"))
    ]


# #############################################################################
# Library: chunking and deduplication (cluster/build_corpus.py)
# #############################################################################


GENERIC_HEADINGS = re.compile(
    r"^(introduction|future developments|what.s new|reminders|appendices)$",
    re.IGNORECASE,
)


HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


TIME_SENSITIVE = re.compile(r"\$\s?\d[\d,]*|\b(19|20)\d{2}\b")


def split_sections(md: str) -> List[Tuple[List[str], str]]:
    """
    Split markdown into sections under their heading path.

    E.g., a "# A" line, a "## B" line and a "text" line give
    `[(["A", "B"], "text")]`.

    :param md: markdown text
    :return: heading path and body of each non-empty section
    """
    sections, path, buf = [], [], []
    for line in md.splitlines():
        m = HEADING.match(line.strip())
        if m:
            if buf:
                sections.append((list(path), "\n".join(buf).strip()))
                buf = []
            level, text = len(m.group(1)), m.group(2).strip().strip("*")
            path = path[: level - 1] + [text]
        else:
            buf.append(line)
    if buf:
        sections.append((list(path), "\n".join(buf).strip()))
    return [(p, t) for p, t in sections if t]


def split_blocks(text: str) -> List[str]:
    """
    Split a section body into paragraphs, lists and tables.

    :param text: section body
    :return: blocks in order
    """
    blocks, cur, in_table = [], [], False
    for line in text.splitlines():
        is_table = line.strip().startswith("|")
        is_item = bool(re.match(r"^\s*([-*+]|\d+\.)\s", line))
        if not line.strip():
            if cur and not in_table:
                blocks.append("\n".join(cur))
                cur = []
            continue
        if cur and in_table and not is_table:
            blocks.append("\n".join(cur))
            cur = []
        in_table = is_table
        if (
            is_item
            and cur
            and not re.match(r"^\s*([-*+]|\d+\.)\s", cur[-1])
            and not in_table
        ):
            blocks.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def words(t: str) -> int:
    """
    Count the words of a text, split on whitespace.

    :param t: text to count
    :return: number of words
    """
    return len(t.split())


def pack_blocks(
    blocks: List[str],
    target: int = 300,
    max_words: int = 450,
    overlap: int = 40,
) -> List[str]:
    """
    Pack blocks into chunks of about `target` words.

    - Blocks longer than `max_words` (except tables) are split at sentence
      ends
    - A new chunk starts with the last `overlap` words of the previous one,
      unless it starts with a table
    - Chunks under 25 words and link lists are dropped

    :param blocks: output of `split_blocks()`
    :param target: words per chunk to aim for
    :param max_words: longest block kept whole
    :param overlap: words carried over between chunks
    :return: chunk texts
    """
    chunks, cur = [], []
    for b in blocks:
        bw = words(b)
        if bw > max_words and not b.lstrip().startswith("|"):
            sentences = re.split(r"(?<=[.!?])\s+", b)
            parts, part = [], []
            for s in sentences:
                if words(" ".join(part + [s])) > target and part:
                    parts.append(" ".join(part))
                    part = []
                part.append(s)
            if part:
                parts.append(" ".join(part))
            for p in parts:
                if cur:
                    chunks.append("\n\n".join(cur))
                    cur = []
                chunks.append(p)
            continue
        if cur and words("\n\n".join(cur + [b])) > target:
            chunks.append("\n\n".join(cur))
            tail = (
                " ".join("\n\n".join(cur).split()[-overlap:]) if overlap else ""
            )
            cur = [tail] if tail and not b.lstrip().startswith("|") else []
        cur.append(b)
    if cur:
        chunks.append("\n\n".join(cur))
    return [c for c in chunks if words(c) >= 25 and not is_link_list(c)]


def is_link_list(text: str) -> bool:
    """
    Detect a chunk that is mostly a list of question links.

    :param text: chunk text
    :return: whether the text has many "?" and few "."
    """
    w = max(words(text), 1)
    return text.count("?") / w > 0.04 and text.count(".") / w < 0.03


def chunk_page(
    page: Dict[str, Any],
    target: int = 300,
    max_words: int = 450,
    overlap: int = 40,
    min_section: int = 60,
) -> List[Dict[str, Any]]:
    """
    Split a page into chunks with a breadcrumb header.

    Sections shorter than `min_section` words are merged into the previous
    section with the same top heading.

    :param page: one record of `load_pages()`
    :param target: words per chunk to aim for
    :param max_words: longest block kept whole
    :param overlap: words carried over between chunks
    :param min_section: shortest section kept on its own
    :return: one record per chunk with source, license, URL, title, section,
        header, text and a `time_sensitive` flag (dollar amounts or years)
    """
    sections = split_sections(page["markdown"])
    merged = []
    for path, text in sections:
        if (
            merged
            and words(text) < min_section
            and merged[-1][0][:1] == path[:1]
        ):
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n\n" + text)
        else:
            merged.append((path, text))
    out = []
    for path, text in merged:
        clean = [
            p
            for i, p in enumerate(path)
            if p
            and p != page["title"]
            and (i == len(path) - 1 or not GENERIC_HEADINGS.match(p))
        ]
        crumb = " > ".join([page["title"]] + clean[-3:])
        for body in pack_blocks(split_blocks(text), target, max_words, overlap):
            out.append(
                {
                    "source": page["source"],
                    "license": page["license"],
                    "url": page["url"],
                    "title": page["title"],
                    "section": " > ".join(path),
                    "header": f"[{page['source']}: {crumb}]",
                    "text": body.strip(),
                    "time_sensitive": bool(TIME_SENSITIVE.search(body)),
                }
            )
    return out


def normalize(t: str) -> str:
    """
    Lower case a text and replace runs of non-word characters with a space.

    :param t: text
    :return: normalized text
    """
    return re.sub(r"\W+", " ", t.lower()).strip()


def dedupe_chunks(
    chunks: List[Dict[str, Any]], near_threshold: float = 0.92
) -> List[Dict[str, Any]]:
    """
    Drop exact duplicate chunks, then near duplicates by TF-IDF similarity.

    :param chunks: chunk records
    :param near_threshold: cosine similarity above which a later chunk is
        dropped
    :return: the kept chunks, in order
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    seen, unique = set(), []
    for c in chunks:
        h = hashlib.md5(normalize(c["text"]).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(c)
    if len(unique) < 2:
        return unique
    X = TfidfVectorizer(min_df=1).fit_transform([c["text"] for c in unique])
    keep = [True] * len(unique)
    for i in range(len(unique) - 1):
        if not keep[i]:
            continue
        sims = cosine_similarity(X[i], X[i + 1 :]).ravel()
        for j in (sims > near_threshold).nonzero()[0]:
            keep[i + 1 + j] = False
    return [c for c, k in zip(unique, keep) if k]


def build_chunks(pages: List[Dict[str, Any]], **kwargs: Any) -> pd.DataFrame:
    """
    Chunk all pages, deduplicate and number the chunks.

    :param pages: output of `load_pages()`
    :param kwargs: `chunk_page()` arguments
    :return: one row per chunk with a `chunk_id`
    """
    chunks = [c for p in pages for c in chunk_page(p, **kwargs)]
    chunks = dedupe_chunks(chunks)
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    return pd.DataFrame(chunks)


# #############################################################################
# Retrieval: hybrid search, reranking and passages
# #############################################################################


EMBED_MODEL = "BAAI/bge-base-en-v1.5"


RERANK_MODEL = "BAAI/bge-reranker-base"


QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> List[str]:
    """
    Tokenize a text for BM25, keeping forms such as "401(k)" together.

    :param text: text
    :return: lower case tokens
    """
    return re.findall(r"[a-z0-9]+(?:\([a-z0-9]+\))?", text.lower())


class Retriever:
    """
    Hybrid retriever: BM25 and dense embeddings fused with reciprocal rank
    fusion, then reranked by a cross-encoder.
    """

    def __init__(
        self,
        chunks: pd.DataFrame,
        embeddings: Optional[Any] = None,
        embed_model: str = EMBED_MODEL,
        rerank_model: Optional[str] = RERANK_MODEL,
        device: Optional[str] = None,
    ) -> None:
        """
        Build the BM25 index and load or compute the chunk embeddings.

        :param chunks: output of `build_chunks()`
        :param embeddings: saved chunk embeddings (computed when `None`)
        :param embed_model: sentence embedding model
        :param rerank_model: cross-encoder model (no reranking when empty)
        :param device: torch device
        :return: None
        """
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.chunks = chunks.reset_index(drop=True)
        self.docs = (self.chunks["header"] + "\n" + self.chunks["text"]).tolist()
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs])
        self.embedder = SentenceTransformer(embed_model, device=device)
        self.embeddings = (
            embeddings
            if embeddings is not None
            else self.embedder.encode(
                self.docs,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )
        self.reranker = (
            CrossEncoder(rerank_model, device=device) if rerank_model else None
        )

    def save_embeddings(self, path: str) -> None:
        """
        Save the chunk embeddings as a NumPy file.

        :param path: output file
        :return: None
        """
        import numpy as np

        np.save(path, self.embeddings)

    def candidates(self, query: str, n: int = 40, rrf_k: int = 60) -> List[int]:
        """
        Fuse the top BM25 and dense results with reciprocal rank fusion.

        :param query: search query
        :param n: results taken from each ranking and returned
        :param rrf_k: rank offset of the fusion
        :return: chunk positions, best first
        """
        import numpy as np

        bm = self.bm25.get_scores(tokenize(query))
        q = self.embedder.encode(
            [QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        dense = self.embeddings @ q
        scores = {}
        for ranking in (np.argsort(-bm)[:n], np.argsort(-dense)[:n]):
            for rank, idx in enumerate(ranking):
                scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (
                    rrf_k + rank + 1
                )
        return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:n]]

    def search(
        self, query: str, k: int = 5, n_candidates: int = 30
    ) -> pd.DataFrame:
        """
        Retrieve the top chunks for a query.

        :param query: search query
        :param k: chunks to return
        :param n_candidates: fused candidates passed to the reranker
        :return: the top chunks with a `rank` column
        """
        cand = self.candidates(query, n=n_candidates)
        if self.reranker is not None:
            rs = self.reranker.predict(
                [(query, self.docs[i]) for i in cand], show_progress_bar=False
            )
            order = [
                cand[i] for i in sorted(range(len(cand)), key=lambda j: -rs[j])
            ]
        else:
            order = cand
        out = self.chunks.iloc[order[:k]].copy()
        out["rank"] = range(1, len(out) + 1)
        return out


def format_passages(hits: pd.DataFrame, max_words: int = 220) -> str:
    """
    Format retrieved chunks as numbered passages for a prompt.

    E.g., "[1] [IRS: Pub 590-A > ...] (figures may change yearly; verify
    current values)" followed by the text.

    :param hits: retrieved chunks
    :param max_words: words kept per passage
    :return: passages separated by blank lines
    """
    parts = []
    for i, (_, h) in enumerate(hits.iterrows(), start=1):
        text = " ".join(h["text"].split()[:max_words])
        flag = (
            " (figures may change yearly; verify current values)"
            if h["time_sensitive"]
            else ""
        )
        parts.append(f"[{i}] {h['header']}{flag}\n{text}")
    return "\n\n".join(parts)


RETRIEVAL_CHECKS = [
    (
        (
            "Can I take out my Roth IRA contributions at any time without tax "
            "or penalty?"
        ),
        "Pub 590-B",
    ),
    (
        "Do I have to take required minimum distributions from my own Roth IRA?",
        "Pub 590-B",
    ),
    (
        (
            "Is there a 10% penalty for withdrawing from a traditional IRA "
            "before 59 and a half?"
        ),
        "Pub 590-B",
    ),
    (
        "Can I deduct traditional IRA contributions if I have a 401k at work?",
        "Pub 590-A",
    ),
    ("Can I contribute to a Roth IRA if my income is high?", "Pub 590-A"),
    ("Is a direct rollover from a 401k to an IRA taxable?", "Pub 590-A"),
    (
        "Do I need a high deductible health plan to contribute to an HSA?",
        "Pub 969",
    ),
    ("Are 529 plan withdrawals tax free for college expenses?", "Pub 970"),
    ("What is the wash sale rule when selling stock at a loss?", "Pub 550"),
    (
        "How long must I hold a stock for long term capital gains?",
        "Pub 550|Pub 544",
    ),
    ("How does a 403(b) plan work for teachers?", "Pub 571"),
    ("Does FDIC insurance cover stocks and mutual funds?", "FDIC"),
    (
        "How do series I savings bonds work and how long must I hold them?",
        "IRS|Saylor",
    ),
    (
        "What is an expense ratio and how do fund fees affect my returns?",
        "Saylor|EBSA",
    ),
    ("What is diversification and asset allocation?", "Saylor"),
    ("How can I improve my credit score?", "CFPB|Saylor"),
    ("What should I know about the fees in my 401k plan?", "EBSA"),
    ("How do I spot investment fraud or a Ponzi scheme?", "CFPB|Saylor"),
    ("How much should I keep in an emergency fund?", "CFPB|Saylor"),
    ("What happens to my credit if a debt goes to collections?", "CFPB"),
]


def retrieval_hit_rate(
    retriever: Retriever,
    checks: List[Tuple[str, str]] = RETRIEVAL_CHECKS,
    k: int = 5,
) -> Tuple[float, pd.DataFrame]:
    """
    Check that the expected source appears in the top results.

    :param retriever: retriever to check
    :param checks: query and regex of the expected header
    :param k: results checked per query
    :return:
        - share of queries with a hit
        - one row per query with the hit and the top header
    """
    rows = []
    for q, expected in checks:
        hits = retriever.search(q, k=k)
        found = hits["header"].str.contains(expected, regex=True).any()
        rows.append(
            {
                "query": q,
                "expected": expected,
                "hit": bool(found),
                "top1": hits.iloc[0]["header"][:120],
            }
        )
    df = pd.DataFrame(rows)
    return df["hit"].mean(), df


RAG_SYSTEM_PROMPT = (
    "You are a careful personal finance advisor. You are given reference "
    "passages from official and textbook sources, numbered [1], [2] and so on. "
    "Use them for every rule, limit, tax treatment or product fact, and cite "
    "the passage number in brackets when you rely on it. If the passages do not "
    "cover something, say so and give general guidance instead of inventing "
    "details. Give specific, actionable advice that fits the person's "
    "situation. Only split into scenarios when a missing detail truly changes "
    "the advice. Never promise returns, and tell the person to verify figures "
    "that change yearly."
)


def retrieval_query(question: str, max_words: int = 120) -> str:
    """
    Shorten a question to its first words for retrieval.

    :param question: question
    :param max_words: words kept
    :return: query text
    """
    return " ".join(question.split()[:max_words])


NO_PASSAGES = "(no relevant passages found)"


def build_rag_messages(question: str, passages: str) -> List[Dict[str, str]]:
    """
    Build the chat messages of a student that sees passages.

    :param question: user question
    :param passages: formatted passages (a placeholder is used when empty)
    :return: system and user messages
    """
    passages = passages if passages.strip() else NO_PASSAGES
    user = f"Reference passages:\n\n{passages}\n\nQuestion:\n{question}"
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def select_passages(
    chunks: pd.DataFrame,
    chunk_ids: List[int],
    scores: List[float],
    threshold: float,
) -> Dict[str, Any]:
    """
    Keep the chunks whose reranker score reaches a threshold.

    :param chunks: chunks indexed by `chunk_id`
    :param chunk_ids: candidate chunk ids
    :param scores: reranker probability of each candidate
    :param threshold: smallest score kept
    :return: formatted passages, kept chunk ids and their rounded scores
    """
    keep = [(c, s) for c, s in zip(chunk_ids, scores) if s >= threshold]
    if not keep:
        return {"passages": "", "chunk_ids": [], "scores": []}
    hits = chunks.loc[[c for c, _ in keep]]
    return {
        "passages": format_passages(hits),
        "chunk_ids": [int(c) for c, _ in keep],
        "scores": [round(float(s), 4) for _, s in keep],
    }


def rerank_probs(
    model_name: str,
    pairs: List[Tuple[str, str]],
    batch_size: int = 64,
    device: Optional[str] = None,
) -> List[float]:
    """
    Score query and passage pairs with a cross-encoder.

    :param model_name: cross-encoder model
    :param pairs: query and passage text
    :param batch_size: pairs per batch
    :param device: torch device (GPU when available if `None`)
    :return: relevance probability of each pair
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = (
        AutoModelForSequenceClassification.from_pretrained(model_name)
        .to(device)
        .eval()
    )
    out = []
    for i in range(0, len(pairs), batch_size):
        q, d = zip(*pairs[i : i + batch_size])
        enc = tok(
            list(q),
            list(d),
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[:, 0].float()
        out += torch.sigmoid(logits).cpu().tolist()
    return out


# #############################################################################
# Revise and gate stages: LLM reviser and gatekeeper
# #############################################################################


REVISER_PROMPT = """You are a strict fact checker for personal finance advice. \
Below is a question, numbered reference passages from official and textbook \
sources, and a draft answer written by another advisor.

Your only job is to find claims in the draft that a passage proves wrong.
- A claim is wrong only when a sentence in a passage directly contradicts it.
- Do not flag a claim because the passages do not mention it. Leave it alone.
- Do not use your own memory of rules, limits or amounts. Dollar limits change \
every year and your memory may be out of date. Trust only the passages.
- For a yearly dollar limit, flag it only when the passage states the limit \
for the same tax year that the draft is talking about.
- Do not rewrite style, wording, tone or structure. Do not add new advice.

For each proven error write one edit in this format:
EDIT
OLD: the wrong text copied exactly, character for character, from the draft. \
Keep it short: only the words that must change.
NEW: the corrected replacement text, ending with the passage number in \
brackets, such as [2].
EVIDENCE: one sentence copied exactly, word for word, from that passage, \
that contradicts OLD.
YEAR: the tax year if the claim is a yearly dollar limit, otherwise none

If no claim in the draft is proven wrong by a passage, reply with exactly:
NONE

Question:
{question}

Reference passages:
{passages}

Draft answer:
{draft}"""


EDIT_FIELD = re.compile(
    r"^\s*(?:\d+[.)]\s*)?(?:[-*]\s*)?\**(OLD|NEW|EVIDENCE|YEAR)\**\s*:\s*(.*)$",
    re.IGNORECASE,
)


EDIT_HEADER = re.compile(r"^\s*\**\s*EDIT\b[\s\d:#*.)-]*$", re.IGNORECASE)


PASSAGE_START = re.compile(r"^\[(\d+)\]\s", re.MULTILINE)


CITATION = re.compile(r"\[(\d+)\]")


YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


SINGLE_QUOTES = "".join(map(chr, (0x2018, 0x2019, 0x201A, 0x201B, 0x2032)))


DOUBLE_QUOTES = "".join(map(chr, (0x201C, 0x201D, 0x201E, 0x201F, 0x2033)))


DASHES = chr(0x2013) + chr(0x2014)


QUOTES = str.maketrans(
    {
        **{c: "'" for c in SINGLE_QUOTES},
        **{c: '"' for c in DOUBLE_QUOTES},
        **{c: "-" for c in DASHES},
        chr(0xA0): " ",
    }
)


QUOTE_PAIRS = {'"': '"', "'": "'", "`": "`", chr(0x201C): chr(0x201D)}


MIN_EVIDENCE_WORDS = 5


FUZZY_RATIO = 0.9


def norm_text(t: str) -> str:
    """
    Normalize quotes, dashes, markdown and whitespace, and lower case.

    :param t: text
    :return: normalized text
    """
    t = t.translate(QUOTES).replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", t).strip().lower()


def split_passages(passages: str) -> Dict[int, str]:
    """
    Split formatted passages by their "[N]" numbers.

    :param passages: output of `format_passages()`
    :return: passage number to passage text
    """
    starts = list(PASSAGE_START.finditer(passages))
    out = {}
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(passages)
        out[int(m.group(1))] = passages[m.start() : end].strip()
    return out


def clean_field(v: str) -> str:
    """
    Strip whitespace and surrounding quote pairs from a field value.

    :param v: field value
    :return: cleaned value
    """
    v = v.strip()
    while len(v) >= 2 and QUOTE_PAIRS.get(v[0]) == v[-1]:
        v = v[1:-1].strip()
    return v


def first_line(v: str) -> str:
    """
    Get the first non-empty line of a text.

    :param v: text
    :return: the line, or "" when there is none
    """
    return next((x for x in v.splitlines() if x.strip()), "")


def parse_edits(text: str) -> List[Dict[str, Optional[str]]]:
    """
    Parse the reviser's EDIT blocks.

    :param text: reviser reply
    :return: one record per edit with `old`, `new`, `evidence` and `year`
    """
    edits, cur, field = [], None, None
    for line in text.splitlines():
        if EDIT_HEADER.match(line):
            field = None
            continue
        m = EDIT_FIELD.match(line)
        if m:
            field = m.group(1).lower()
            if cur is None or (field == "old" and "old" in cur):
                cur = {}
                edits.append(cur)
            cur[field] = m.group(2)
        elif cur is not None and field is not None:
            cur[field] += "\n" + line
    out = []
    for e in edits:
        year = YEAR_RE.search(first_line(e.get("year", "")))
        evidence = first_line(e.get("evidence", ""))
        out.append(
            {
                "old": clean_field(e.get("old", "")),
                "new": clean_field(e.get("new", "")),
                "evidence": clean_field(evidence),
                "year": year.group(0) if year else None,
            }
        )
    return out


def flexible_pattern(old: str) -> re.Pattern:
    """
    Build a regex that matches a text with any whitespace, quote or dash
    variants.

    :param old: text to find
    :return: compiled pattern
    """
    parts = []
    for ch in old.translate(QUOTES):
        if ch.isspace():
            if not parts or parts[-1] != r"\s+":
                parts.append(r"\s+")
        elif ch == "'":
            parts.append("['" + SINGLE_QUOTES + "]")
        elif ch == '"':
            parts.append('["' + DOUBLE_QUOTES + "]")
        elif ch == "-":
            parts.append("[-" + DASHES + "]")
        else:
            parts.append(re.escape(ch))
    return re.compile("".join(parts))


def fuzzy_ratio(needle: str, hay: str, threshold: float = FUZZY_RATIO) -> float:
    """
    Find the best similarity of a text to any window of another text.

    :param needle: text to find
    :param hay: text to search
    :param threshold: windows below this quick ratio are skipped
    :return: 1 for an exact normalized match, otherwise the best
        `difflib` ratio found (0 when none reaches the threshold)
    """
    import difflib

    n, h = norm_text(needle), norm_text(hay)
    if not n:
        return 0.0
    if n in h:
        return 1.0
    nw, hw = n.split(), h.split()
    best = 0.0
    for size in range(max(1, len(nw) - 2), len(nw) + 3):
        for i in range(max(1, len(hw) - size + 1)):
            window = " ".join(hw[i : i + size])
            sm = difflib.SequenceMatcher(None, n, window, autojunk=False)
            if sm.real_quick_ratio() < threshold:
                continue
            if sm.quick_ratio() < threshold:
                continue
            best = max(best, sm.ratio())
    return best


def numbers(t: str) -> Set[str]:
    """
    Find the numbers of a text, without thousands separators.

    :param t: text
    :return: numbers as strings
    """
    return {x.replace(",", "") for x in NUMBER_RE.findall(t)}


def check_edit(
    edit: Dict[str, Any], draft: str, passages: Dict[int, str]
) -> Tuple[str, Optional[int]]:
    """
    Validate one reviser edit against the draft and the passages.

    :param edit: output record of `parse_edits()`
    :param draft: draft answer
    :param passages: output of `split_passages()`
    :return:
        - "ok" or the reason the edit is rejected
        - passage number used as evidence, when known
    """
    if not edit["old"]:
        return "missing_old", None
    if not edit["new"]:
        return "missing_new", None
    if not edit["evidence"]:
        return "missing_evidence", None
    if not flexible_pattern(edit["old"]).search(draft):
        return "old_not_in_draft", None
    body = CITATION.sub("", edit["new"])
    if norm_text(body) == norm_text(edit["old"]):
        return "no_change", None
    cited = [int(c) for c in CITATION.findall(edit["new"])]
    if not cited:
        return "no_citation", None
    found = [n for n in cited if n in passages]
    if not found:
        return "citation_out_of_range", None
    if len(edit["evidence"].split()) < MIN_EVIDENCE_WORDS:
        return "evidence_too_short", None
    ratio, n = max(
        (fuzzy_ratio(edit["evidence"], passages[k]), k) for k in found
    )
    if ratio < FUZZY_RATIO:
        return "evidence_not_in_passage", None
    if edit["year"] and edit["year"] not in passages[n]:
        return "year_not_in_passage", n
    if numbers(body) - numbers(edit["old"]) - numbers(passages[n]):
        return "new_number_not_in_passage", n
    return "ok", n


def apply_edits(draft: str, edits: List[Dict[str, Any]]) -> str:
    """
    Apply the valid edits in order.

    An edit whose old text is gone after earlier edits is marked as
    rejected with "overlaps_earlier_edit".

    :param draft: draft answer
    :param edits: checked edits with `ok`
    :return: revised answer
    """
    text = draft
    for e in edits:
        if not e["ok"]:
            continue
        pat = flexible_pattern(e["old"])
        if not pat.search(text):
            e["ok"], e["reason"] = False, "overlaps_earlier_edit"
            continue
        text = pat.sub(lambda m: e["new"], text)
    return text


def parse_revision(
    text: Optional[str], draft: str, passages: str
) -> Dict[str, Any]:
    """
    Parse, validate and apply a reviser reply.

    :param text: reviser reply
    :param draft: draft answer
    :param passages: formatted passages
    :return: status (`none`, `unparsed` or `edits`), checked edits, revised
        answer and whether it changed
    """
    edits = parse_edits(text or "")
    if not edits:
        head = re.sub(r"[^A-Z]", "", (text or "").strip().upper()[:12])
        status = "none" if head.startswith("NONE") else "unparsed"
        return {
            "status": status,
            "edits": [],
            "revised": draft,
            "changed": False,
        }
    chunks = split_passages(passages)
    for e in edits:
        e["reason"], e["passage"] = check_edit(e, draft, chunks)
        e["ok"] = e["reason"] == "ok"
    revised = apply_edits(draft, edits)
    return {
        "status": "edits",
        "edits": edits,
        "revised": revised,
        "changed": revised != draft,
    }


def revision_stats(rev: pd.DataFrame) -> List[str]:
    """
    Summarize reviser results in readable lines.

    :param rev: one row per example with `status`, `edits` and `changed`
    :return: summary lines
    """
    edits = [e for es in rev["edits"] for e in es]
    reasons = pd.Series(
        [e["reason"] for e in edits if not e["ok"]], dtype=object
    ).value_counts()
    lines = [
        f"examples {len(rev)}",
        "reviser status "
        + ", ".join(f"{k} {v}" for k, v in rev["status"].value_counts().items()),
        (
            f"examples with at least one proposed edit "
            f"{int((rev['edits'].map(len) > 0).sum())}"
        ),
        f"proposed edits {len(edits)}",
        f"edits passed validation {sum(e['ok'] for e in edits)}",
        "rejected edit reasons "
        + (", ".join(f"{k} {v}" for k, v in reasons.items()) or "none"),
        f"examples changed {int(rev['changed'].sum())}",
    ]
    return lines


def format_sample(x: Dict[str, Any], passage_chars: int = 300) -> str:
    """
    Format one reviser example for reading by hand.

    :param x: example with question, passages, edits, draft and revision
    :param passage_chars: characters shown per passage
    :return: multi-line text
    """
    out = [
        "=" * 80,
        "ID: " + str(x["example_id"]),
        "Q: " + x["question"][:400],
        "",
        "PASSAGES:",
    ]
    for p in split_passages(x["passages"]).values():
        out.append(" ".join(p.split())[:passage_chars])
    out += ["", f"REVISER STATUS: {x['status']}", "EDITS:"]
    if not x["edits"]:
        out.append("- none proposed")
    for i, e in enumerate(x["edits"], start=1):
        verdict = "PASS" if e["ok"] else "FAIL " + e["reason"]
        out += [
            f"{i}. {verdict} (passage {e['passage']}, year {e['year']})",
            "   OLD: " + e["old"],
            "   NEW: " + e["new"],
            "   EVIDENCE: " + e["evidence"],
        ]
    verdict = x.get("verdict")
    out += [
        "",
        "CHANGED: " + str(bool(x["changed"])),
        "GATE: " + (str(verdict) if isinstance(verdict, str) else "-"),
        "",
        "DRAFT:",
        x["answer"],
        "",
        "REVISED:",
        x["revised"],
        "",
    ]
    return "\n".join(out)


GATE_PROMPT = """You are an impartial reviewer of personal finance advice. \
Compare two answers to the same question, using the reference passages to check \
facts.

Judge, in this order of importance:
1. Accuracy: no false rules, invented numbers or invented products.
2. Helpfulness: answers the actual question with specific, practical steps for \
this person.
3. Clarity: no filler, no boilerplate.

Question:
{question}

Reference passages:
{passages}

Answer A:
{a}

Answer B:
{b}

Reply with exactly one word: A, B or TIE."""


def parse_gate(text: str) -> Optional[str]:
    """
    Parse the gatekeeper verdict.

    :param text: gatekeeper reply
    :return: "A", "B" or "TIE", or `None` when missing
    """
    m = re.search(r"\b(TIE|A|B)\b", text.strip().upper())
    return m.group(1) if m else None


# #############################################################################
# Write stage: grounded teacher answers
# #############################################################################


TEACHER_RAG_PROMPT = (
    "You are an experienced personal finance advisor. Give definitive, "
    "specific, risk aware advice that fits the person's situation: lead with "
    "a clear recommendation, give concrete next steps, and point out the main "
    "risks and trade-offs. You are given numbered reference passages from "
    "official and textbook sources. Use them for rules, limits, tax treatment "
    "and product facts, and cite a passage number in brackets, such as [2], "
    "only when that passage directly states the fact you are citing. If the "
    "passages do not cover something the person needs, answer from general "
    "knowledge without a citation, and do not invent exact figures, limits, "
    "rates or dates; describe them in general terms instead. Never mention "
    "passages, documents, sources or references to the person; write as if "
    "the knowledge is your own. Never promise returns."
)


def build_teacher_messages(question: str, passages: str) -> List[Dict[str, str]]:
    """
    Build the chat messages of the grounded teacher.

    :param question: user question
    :param passages: formatted passages
    :return: system and user messages
    """
    user = f"Reference passages:\n\n{passages}\n\nQuestion:\n{question}"
    return [
        {"role": "system", "content": TEACHER_RAG_PROMPT},
        {"role": "user", "content": user},
    ]


# #############################################################################
# Verify and corrupt stages: sentences and fact types
# #############################################################################


SENT_BREAK = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(*\[]*[A-Z0-9$])")


ABBREV = re.compile(
    r"\b(?:U\.S|e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|No|Inc|Co|Jr|Sr|St|approx"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.[\"')\]]*$",
    re.IGNORECASE,
)


CITE_TAG = re.compile(r"\s*\[\d+(?:\s*[,-]\s*\d+)*\]")


BULLET = re.compile(r"^\s*(?:#+\s*|[-*+]\s+|\d+[.)]\s+)")


def split_sentences(text: str) -> List[str]:
    """
    Split a text into sentences, line by line, keeping abbreviations whole.

    :param text: text
    :return: non-empty sentences
    """
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        start = 0
        for m in SENT_BREAK.finditer(line):
            piece = line[start : m.start()].strip()
            if ABBREV.search(piece):
                continue
            out.append(line[start : m.start()].strip())
            start = m.end()
        out.append(line[start:].strip())
    return [s for s in out if s]


def clean_sentence(s: str) -> str:
    """
    Remove citation tags, markdown and bullet markers from a sentence.

    :param s: sentence
    :return: plain sentence
    """
    s = CITE_TAG.sub("", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = BULLET.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


HALF = r"(?:\.5|\s?1/2|\s?½|\s+and\s+a\s+half)"


MONEY_RE = re.compile(
    r"\$\s?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s?(?:k|K|M|B|million|billion|thousand)\b)?"
)


PERCENT_RE = re.compile(r"(?<![\d.,])(\d+(?:\.\d+)?)\s?(?:%|percent\b)")


NOT_AGE = (
    r"(?!\s*(?:years?(?!\s+old)|months?|days?|weeks?|times|percent"
    r"|%|employees|hours))"
)


AGE_RE = re.compile(
    rf"\b(?:ages?|aged|turns?|turning|reach(?:es|ing)?|until|before|after"
    rf"|over|under)\s+(\d{{2}}{HALF}?)(?![\d%/]|,\d){NOT_AGE}"
    rf"|\b(\d{{2}}{HALF}?)(?=\s*(?:years?\s+old|-year-old|or\s+older"
    rf"|and\s+older|or\s+over|\+))"
    rf"|\b(59{HALF})"
)


YEAR_FACT_RE = re.compile(r"(?<![\d$,.])(19[5-9]\d|20[0-4]\d)(?![\d%]|,\d)")


PERMISSION_RE = re.compile(
    r"\b(?:can(?:not|'t|’t|\s+not)?|must|may\s+not|not\s+allowed"
    r"|penalty[- ]free|tax[- ]free)\b",
    re.IGNORECASE,
)


AGE_MAP = {"59.5": "55", "73": "70", "50": "55", "72": "75", "65": "62"}


TYPE_ORDER = ["dollar", "percent", "age", "year", "negation"]


def candidate_types(s: str) -> List[str]:
    """
    Find which kinds of checkable facts a sentence has.

    :param s: sentence
    :return: types among "dollar", "percent", "age", "year" and "negation"
    """
    checks = [
        ("dollar", MONEY_RE),
        ("percent", PERCENT_RE),
        ("age", AGE_RE),
        ("year", YEAR_FACT_RE),
        ("negation", PERMISSION_RE),
    ]
    return [t for t, pat in checks if pat.search(s)]


# #############################################################################
# Corrupt stage: change one fact in a sentence
# #############################################################################


def stable_flip(s: str) -> bool:
    """
    Get a coin flip that is fixed for a given text.

    :param s: text
    :return: whether the MD5 hash of the text is even
    """
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2 == 0


def shift_number(raw: str, factor: float) -> Optional[str]:
    """
    Scale a number and round it to a plausible step.

    E.g., "7,000" with factor 1.25 gives "8,750".

    :param raw: number as written, possibly with commas or decimals
    :param factor: scale factor
    :return: the new number in the same style, or `None` when not positive
    """
    from decimal import ROUND_HALF_UP, Decimal

    s = raw.replace(",", "")
    dec = len(s.split(".")[1]) if "." in s else 0
    v = Decimal(s)
    if v <= 0:
        return None
    if dec:
        step = Decimal(1).scaleb(-dec)
    else:
        digits = len(s.lstrip("0"))
        trailing = len(s) - len(s.rstrip("0"))
        step = Decimal(10) ** min(trailing, max(0, digits - 2))
    scaled = (v * Decimal(str(factor)) / step).quantize(
        Decimal(1), rounding=ROUND_HALF_UP
    )
    new = scaled * step
    if new == v:
        new = v + step if factor > 1 else v - step
    if new <= 0:
        new = v + step
    whole = s.split(".")[0]
    if "," in raw or len(whole) <= 3:
        return f"{new:,.{dec}f}"
    return f"{new:.{dec}f}"


def replace_span(s: str, m: re.Match, group: int, new: str) -> str:
    """
    Replace one match group in a string.

    :param s: string
    :param m: match in `s`
    :param group: group to replace
    :param new: replacement text
    :return: the new string
    """
    a, b = m.span(group)
    return s[:a] + new + s[b:]


def corrupt_number(s: str, pat: re.Pattern) -> Optional[str]:
    """
    Change the first number that `pat` finds in a sentence.

    :param s: sentence
    :param pat: pattern whose group 1 is the number
    :return: changed sentence, or `None` when nothing changes
    """
    factor = 1.25 if stable_flip(s) else 0.8
    for m in pat.finditer(s):
        new = shift_number(m.group(1), factor)
        if new is not None:
            return replace_span(s, m, 1, new)
    return None


def age_key(raw: str) -> str:
    """
    Normalize "59 1/2" style ages to "59.5".

    :param raw: age as written
    :return: key of `AGE_MAP`
    """
    if re.fullmatch(rf"59{HALF}", raw):
        return "59.5"
    return raw


def corrupt_age(s: str) -> Optional[str]:
    """
    Replace the first known rule age in a sentence (`AGE_MAP`).

    :param s: sentence
    :return: changed sentence, or `None` when no known age appears
    """
    for m in AGE_RE.finditer(s):
        g = next(i for i in (1, 2, 3) if m.group(i))
        new = AGE_MAP.get(age_key(m.group(g)))
        if new:
            return replace_span(s, m, g, new)
    return None


def corrupt_year(s: str) -> Optional[str]:
    """
    Move the first year in a sentence by one.

    :param s: sentence
    :return: changed sentence, or `None` when no year appears
    """
    m = YEAR_FACT_RE.search(s)
    if not m:
        return None
    delta = 1 if stable_flip(s) else -1
    return replace_span(s, m, 1, str(int(m.group(1)) + delta))


PLURAL_SUBJECTS = {"you", "we", "they", "i", "people", "both", "all"}


def must_flip(s: str, m: re.Match) -> str:
    """
    Negate "must" with the verb form that fits the subject.

    :param s: sentence
    :param m: match of "must"
    :return: "do not have to" or "does not have to"
    """
    prev = re.findall(r"[A-Za-z']+", s[: m.start()])
    p = prev[-1].lower() if prev else ""
    plural = p in PLURAL_SUBJECTS or (
        p.endswith("s") and p not in {"is", "this", "us", "plus", "its"}
    )
    return "do not have to" if plural else "does not have to"


def penalty_free_flip(s: str, m: re.Match) -> str:
    """
    Negate "penalty-free" with a form that fits its position.

    :param s: sentence
    :param m: match of "penalty-free"
    :return: "penalized" after an article, otherwise "subject to a penalty"
    """
    prev = re.findall(r"[A-Za-z']+", s[: m.start()])
    p = prev[-1].lower() if prev else ""
    attributive = p in {"a", "an", "the", "your", "this", "that", "any"}
    return "penalized" if attributive else "subject to a penalty"


NEGATION_RULES = [
    (re.compile(r"\bpenalty[- ]free\b", re.IGNORECASE), penalty_free_flip),
    (re.compile(r"\bsubject to an? penalty\b", re.IGNORECASE), "penalty free"),
    (re.compile(r"\btax[- ]free\b", re.IGNORECASE), "taxable"),
    (re.compile(r"\btaxable\b", re.IGNORECASE), "tax-free"),
    (re.compile(r"\bnot allowed\b", re.IGNORECASE), "allowed"),
    (re.compile(r"\bmay not\b", re.IGNORECASE), "may"),
    (re.compile(r"\b(?:cannot|can't|can’t|can not)\b", re.IGNORECASE), "can"),
    (re.compile(r"\bcan\b", re.IGNORECASE), "cannot"),
    (
        re.compile(
            r"\b(?:do|does) not have to\b|\b(?:don't|doesn't|"
            r"don’t|doesn’t) have to\b",
            re.IGNORECASE,
        ),
        "must",
    ),
    (re.compile(r"\bmust\b(?!\s+not)", re.IGNORECASE), must_flip),
    (re.compile(r"\b(?:is not|isn't|isn’t)\b", re.IGNORECASE), "is"),
    (re.compile(r"\bis\b(?!\s+not)", re.IGNORECASE), "is not"),
]


def corrupt_negation(s: str) -> Optional[str]:
    """
    Flip the first permission or tax rule in a sentence (`NEGATION_RULES`).

    :param s: sentence
    :return: changed sentence, or `None` when no rule applies
    """
    for pat, rep in NEGATION_RULES:
        m = pat.search(s)
        if not m:
            continue
        new = rep(s, m) if callable(rep) else rep
        if m.group(0)[0].isupper():
            new = new[0].upper() + new[1:]
        return s[: m.start()] + new + s[m.end() :]
    return None


MONEY_SCALE = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
}


def money_values(s: str) -> List[float]:
    """
    Get the dollar amounts of a sentence as numbers.

    E.g., "$7,000 or $1.5 million" gives `[7000.0, 1500000.0]`.

    :param s: sentence
    :return: amounts in order
    """
    out = []
    for m in MONEY_RE.finditer(s):
        unit = m.group(0)[m.end(1) - m.start(0) :].strip().lower()
        num = float(m.group(1).replace(",", ""))
        out.append(num * MONEY_SCALE.get(unit, 1))
    return out


def money_order(s: str) -> List[List[int]]:
    """
    Compare every pair of dollar amounts in a sentence.

    :param s: sentence
    :return: matrix of -1, 0 and 1 comparisons
    """
    v = money_values(s)
    return [[(a > b) - (a < b) for b in v] for a in v]


def corrupt_dollar(s: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Change the first dollar amount without changing the order of amounts.

    :param s: sentence
    :return:
        - changed sentence, or `None`
        - "order_broken" when both directions change the order, else `None`
    """
    first = 1.25 if stable_flip(s) else 0.8
    second = 0.8 if first == 1.25 else 1.25
    before = money_order(s)
    for m in MONEY_RE.finditer(s):
        if shift_number(m.group(1), first) is None:
            continue
        for f in (first, second):
            new = replace_span(s, m, 1, shift_number(m.group(1), f))
            if money_order(new) == before:
                return new, None
        return None, "order_broken"
    return None, None


def try_corrupt(
    s: str,
) -> Tuple[Optional[Tuple[str, str]], Optional[str]]:
    """
    Change one fact of a sentence, trying fact types in `TYPE_ORDER`.

    :param s: sentence
    :return:
        - changed sentence and fact type, or `None`
        - reason for no change ("order_broken" or "no_rule"), else `None`
    """
    new, why = corrupt_dollar(s)
    if why:
        return None, why
    rules = [
        ("dollar", lambda x: new),
        ("percent", lambda x: corrupt_number(x, PERCENT_RE)),
        ("age", corrupt_age),
        ("year", corrupt_year),
        ("negation", corrupt_negation),
    ]
    for kind, fn in rules:
        out = fn(s)
        if out and out != s:
            return (out, kind), None
    return None, "no_rule"


def corrupt_sentence(s: str) -> Optional[Tuple[str, str]]:
    """
    Change one fact of a sentence.

    :param s: sentence
    :return: changed sentence and fact type, or `None`
    """
    return try_corrupt(s)[0]


# #############################################################################
# Verify and corrupt stages: NLI checks and fact pairs
# #############################################################################


NLI_MAX_LENGTH = 512


NLI_HYP_TOKENS = 96


NLI_WINDOW_TOKENS = NLI_MAX_LENGTH - NLI_HYP_TOKENS - 16


VERIFY_ENTAIL = 0.8


VERIFY_CONTRA = 0.1


CORRUPT_ENTAIL = 0.3


MIN_FACT_WORDS = 5


class NLI:
    """
    Natural language inference model with sentence windows and caching.
    """

    def __init__(
        self, model_name: str, device: Optional[str] = None, batch_size: int = 32
    ) -> None:
        """
        Load the NLI model and find its entailment and contradiction labels.

        :param model_name: sequence classification model trained on NLI
        :param device: torch device (GPU when available if `None`)
        :param batch_size: pairs per batch
        :return: None
        """
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_name)
            .to(self.device)
            .eval()
        )
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        ent = [k for n, k in labels.items() if n.startswith("entail")]
        con = [k for n, k in labels.items() if n.startswith("contradict")]
        _dassert(
            ent and con,
            "No entailment or contradiction label in %s: %s",
            model_name,
            labels,
        )
        self.ent = ent[0]
        self.con = con[0]
        self.batch_size = batch_size
        self.cache = {}

    def n_tokens(self, text: str) -> int:
        """
        Count the tokens of a text without special tokens.

        :param text: text
        :return: number of tokens
        """
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def windows(
        self, key: Any, header: str, text: str, budget: int = NLI_WINDOW_TOKENS
    ) -> List[str]:
        """
        Split a chunk into overlapping windows that fit the NLI input.

        Each window starts with the chunk header; consecutive windows share
        one sentence when it fits. Results are cached by `key`.

        :param key: cache key, e.g., the chunk id
        :param header: chunk header
        :param text: chunk text
        :param budget: tokens per window, header included
        :return: window texts
        """
        if key in self.cache:
            return self.cache[key]
        head = header.strip()
        room = budget - self.n_tokens(head + "\n")
        units = []
        for s in split_sentences(text):
            ids = self.tok(s, add_special_tokens=False)["input_ids"]
            if len(ids) <= room:
                units.append((s, len(ids)))
                continue
            for i in range(0, len(ids), room):
                piece = self.tok.decode(ids[i : i + room]).strip()
                units.append((piece, min(room, len(ids) - i)))
        out, cur, n = [], [], 0
        for s, k in units:
            if cur and n + k > room:
                out.append(" ".join(x for x, _ in cur))
                cur = [cur[-1]] if cur[-1][1] + k <= room else []
                n = sum(x for _, x in cur)
            cur.append((s, k))
            n += k
        if cur:
            out.append(" ".join(x for x, _ in cur))
        self.cache[key] = [head + "\n" + w for w in out]
        return self.cache[key]

    def score(
        self, premises: List[str], hypotheses: List[str]
    ) -> List[Dict[str, float]]:
        """
        Score premise and hypothesis pairs.

        :param premises: evidence texts
        :param hypotheses: sentences to check, one per premise
        :return: rounded entailment and contradiction probability of each pair
        """
        import torch

        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(
                premises[i : i + self.batch_size],
                hypotheses[i : i + self.batch_size],
                truncation="only_first",
                max_length=NLI_MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                probs = self.model(**enc).logits.float().softmax(-1).cpu()
            for p in probs.tolist():
                out.append(
                    {
                        "entail": round(p[self.ent], 4),
                        "contra": round(p[self.con], 4),
                    }
                )
        return out


def fact_candidates(answer: str, nli: NLI) -> List[Dict[str, Any]]:
    """
    Select the sentences of an answer worth checking with NLI.

    A sentence is kept when it is not a question, has at least
    `MIN_FACT_WORDS` words, has a fact type and fits `NLI_HYP_TOKENS`.

    :param answer: answer text
    :param nli: NLI model, for token counts
    :return: sentence, cleaned hypothesis and fact types of each candidate
    """
    out = []
    for s in split_sentences(answer):
        hyp = clean_sentence(s)
        if hyp.endswith("?") or len(hyp.split()) < MIN_FACT_WORDS:
            continue
        types = candidate_types(hyp)
        if not types or nli.n_tokens(hyp) > NLI_HYP_TOKENS:
            continue
        out.append({"sentence": s, "hypothesis": hyp, "types": types})
    return out


VERIFY_YEAR_RE = re.compile(r"(?<![\d$,.])(20[0-3]\d)(?![\d%]|,\d)")


def year_mismatch(sentence: str, window: str) -> bool:
    """
    Check whether a sentence names a year that its evidence does not.

    :param sentence: checked sentence
    :param window: evidence text
    :return: whether both have years and some sentence year is missing
    """
    s = set(VERIFY_YEAR_RE.findall(sentence))
    w = set(VERIFY_YEAR_RE.findall(window))
    return bool(s and w and not s <= w)


def verify_answer(
    answer: str,
    retriever: Retriever,
    nli: NLI,
    k: int = 4,
    entail: float = VERIFY_ENTAIL,
    contra: float = VERIFY_CONTRA,
) -> List[Dict[str, Any]]:
    """
    Check each fact candidate of an answer against retrieved passages.

    A sentence is verified when its best window entails it at least
    `entail`, contradicts it below `contra`, and the years agree.

    :param answer: answer text
    :param retriever: retriever for the evidence
    :param nli: NLI model
    :param k: chunks retrieved per sentence
    :param entail: smallest entailment probability
    :param contra: largest contradiction probability
    :return: one record per candidate with the verdict, reason, evidence
        chunk, window and NLI scores
    """
    rows = []
    for c in fact_candidates(answer, nli):
        hits = retriever.search(c["hypothesis"], k=k)
        wins = [
            (int(h["chunk_id"]), w)
            for _, h in hits.iterrows()
            for w in nli.windows(int(h["chunk_id"]), h["header"], h["text"])
        ]
        if not wins:
            continue
        scores = nli.score([w for _, w in wins], [c["hypothesis"]] * len(wins))
        best = max(range(len(wins)), key=lambda i: scores[i]["entail"])
        ok = scores[best]["entail"] >= entail and scores[best]["contra"] < contra
        reason = "" if ok else "not_entailed"
        if ok and year_mismatch(c["hypothesis"], wins[best][1]):
            ok, reason = False, "year_mismatch"
        rows.append(
            {
                **c,
                "verified": ok,
                "reason": reason,
                "chunk_id": wins[best][0],
                "window": wins[best][1] if ok else "",
                "entail": scores[best]["entail"],
                "contra": scores[best]["contra"],
            }
        )
    return rows


def corrupt_answer(
    answer: str,
    verified: List[Dict[str, Any]],
    nli: NLI,
    max_pairs: int = 2,
    entail: float = CORRUPT_ENTAIL,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Build fact pairs by changing one verified sentence of an answer.

    A pair is kept only when the evidence no longer entails the changed
    sentence (entailment below `entail`).

    :param answer: answer text (the chosen answer)
    :param verified: verified sentences from `verify_answer()`
    :param nli: NLI model
    :param max_pairs: most pairs per answer
    :param entail: largest entailment of the changed sentence
    :return:
        - one record per pair with the change and the rejected answer
        - reasons for sentences that gave no pair
    """
    options, reasons = [], []
    for i, v in enumerate(verified):
        c, why = try_corrupt(v["sentence"])
        if c is None:
            reasons.append(why)
            continue
        options.append((TYPE_ORDER.index(c[1]), i, v, c[0], c[1]))
    options.sort(key=lambda x: (x[0], x[1]))
    reasons += ["over_limit"] * max(0, len(options) - max_pairs)
    chosen = options[:max_pairs]
    if not chosen:
        return [], reasons
    hyps = [clean_sentence(c[3]) for c in chosen]
    scores = nli.score([c[2]["window"] for c in chosen], hyps)
    pairs = []
    for (_, _, v, bad, kind), hyp, sc in zip(chosen, hyps, scores):
        if sc["entail"] >= entail:
            reasons.append("entailment_not_dropped")
            continue
        pairs.append(
            {
                "corruption_type": kind,
                "original_sentence": v["sentence"],
                "corrupted_sentence": bad,
                "evidence": v["window"],
                "chunk_id": v["chunk_id"],
                "entail_before": v["entail"],
                "contra_before": v["contra"],
                "entail_after": sc["entail"],
                "contra_after": sc["contra"],
                "rejected": answer.replace(v["sentence"], bad, 1),
            }
        )
    return pairs, reasons


def format_pair_sample(x: Dict[str, Any], passage_chars: int = 300) -> str:
    """
    Format one fact pair for reading by hand.

    :param x: pair with question, passages, sentences, evidence and scores
    :param passage_chars: characters shown per passage
    :return: multi-line text
    """
    out = [
        "=" * 80,
        f"ID: {x['example_id']}  TYPE: {x['corruption_type']}",
        "Q: " + x["question"][:400],
        "",
        "PASSAGES:",
    ]
    chunks = split_passages(x["passages"])
    if not chunks:
        out.append("- none")
    for p in chunks.values():
        out.append(" ".join(p.split())[:passage_chars])
    out += [
        "",
        "ORIGINAL: " + x["original_sentence"],
        "CORRUPTED: " + x["corrupted_sentence"],
        "EVIDENCE: " + " ".join(x["evidence"].split()),
        (
            f"NLI before: entail {x['entail_before']:.3f} "
            f"contra {x['contra_before']:.3f}  after: entail "
            f"{x['entail_after']:.3f} contra {x['contra_after']:.3f}"
        ),
        "",
    ]
    return "\n".join(out)
