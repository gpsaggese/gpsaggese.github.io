# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Description
#
# This notebook shows how to use the thoroughness benchmark library, one step
# at a time. The benchmark takes real Python code, injects N known violations
# of one rule into a document of L lines, asks a model to list every
# violation, and scores the answer against the injected lines. The ground truth
# comes from the construction, so the score is exact.
#
# Steps:
# 1. The checker finds every violation of a rule in Python code.
# 2. The corpus: clean files of the Python 3.15.1 standard library, pinned by
#    hash.
# 3. A benchmark document: N violations injected into about L lines.
# 4. The prompt that asks a model to list every violation.
# 5. A model call. Here it is answered from a saved cache, so no API key is
#    needed.
# 6. Scoring: recall and false positives.
# 7. The second rule: a docstring must name every parameter.
# 8. The two document changes used by the experiments: moving the end of a
#    document to the front (E2) and splitting it into pieces (E4).
# 9. The runner, in dry-run mode.
#
# `thoroughness.example.ipynb` uses the same library to reproduce the
# experiments.
#
# | Module | What it does |
# |---|---|
# | `checker_lib.py` | Finds the violations of a rule in Python code |
# | `inject_lib.py` | Loads the pinned corpus and builds benchmark documents |
# | `score_lib.py` | Builds prompts, parses answers and scores them |
# | `llm_client.py` | Cached calls to Anthropic, OpenAI and OpenAI-compatible servers |
# | `run_lib.py` | Runs a grid of (N, L, document) cells and writes result rows |
# | `analysis_lib.py` | Tables and plots of the result rows |
# | `validity_lib.py` | Labeling sheets: do injected violations look real? |
# | `thoroughness_utils.py` | Small helpers for these two notebooks |

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging

# Project libraries.
import checker_lib as chelib
import inject_lib as injlib
import llm_client as llmcli

# Third-party libraries.
import pandas as pd
import run_lib as runlib
import score_lib as scolib
import thoroughness_utils as thouti

# %%
_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
thouti.init_loggers(_LOG)

# Convert `display` into `print()` outside a notebook.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## 1. The checker
#
# A rule is a function from source code to the lines that break it. The first
# rule: no bare `except:`. A typed handler such as `except ValueError:` is fine.

# %%
# Define code with one bare `except:` (line 5) and one typed handler.
code = """
def read(path):
    try:
        return open(path).read()
    except:
        return None


def parse(text):
    try:
        return int(text)
    except ValueError:
        return 0
"""
print("bare except lines:", chelib.find_violations(code, "bare_except"))

# %% [markdown]
# The second rule: a function that has a docstring must name every parameter
# (except `self` and `cls`) somewhere in it. A name counts when it appears as a
# whole word anywhere in the docstring.

# %%
# Define a function whose docstring does not name `height` (line 2).
code = '''
def area(width, height):
    """Return the area of a rectangle of the given width."""
    return width * height
'''
print(
    "undocumented parameter lines:",
    chelib.find_violations(code, "docstring_params"),
)

# %% [markdown]
# ## 2. The corpus
#
# Documents are built from the Python 3.15.1 standard library. Only files that
# parse and have no violation of the rule are kept, and every file must match
# the sha256 in `corpus_manifest.json`. So every machine (and the Docker image)
# builds the same documents.

# %%
# Load the clean top-level chunks (functions, classes, statements) per file.
corpus = injlib.load_corpus(rule="bare_except")
print("corpus id:", injlib.corpus_id())
print("clean files:", len(corpus))
print("top-level chunks:", sum(len(chunks) for _, chunks in corpus))

# %% [markdown]
# ## 3. A benchmark document
#
# `make_document()` joins chunks into about L lines and injects exactly N
# violations. For bare `except:` a violation either undoes a real fix (a typed
# handler becomes bare, "natural") or adds a small try/except block
# ("synthetic"). Some added blocks get a typed `except Exception:` as decoys,
# so looking added does not give the answer away.

# %%
# Build the document of the saved demo call: 5 violations in 200 lines.
demo = thouti.DEMO
doc = injlib.make_document(
    corpus, demo["n"], demo["n_lines"], demo["seed"], rule=demo["rule"]
)
site_lines = [site.line for site in doc.sites]
print(
    f"{doc.n_lines} lines, {len(doc.sites)} injected violations, "
    f"{len(doc.decoy_lines)} decoys"
)
display(thouti.sites_table(doc))

# %%
# Show an injected violation (marked >>) and a decoy.
print(thouti.show_lines(doc.text, site_lines[0], marks=site_lines))
print()
print(thouti.show_lines(doc.text, doc.decoy_lines[0], marks=doc.decoy_lines))

# %%
# Check the ground truth: the checker finds exactly the injected lines.
assert chelib.find_violations(doc.text, demo["rule"]) == site_lines
print("checker lines == injected lines:", site_lines)

# %% [markdown]
# ## 4. The prompt
#
# The prompt states the rule, shows the document with line numbers, and asks
# for every violation as `ANSWER: [line, line, ...]`.

# %%
prompt = scolib.build_prompt(doc, "list", rule=demo["rule"])
prompt_lines = prompt.split("\n")
print("\n".join(prompt_lines[:12]))
print("...")
print("\n".join(prompt_lines[-8:]))
print(f"\n{len(prompt):,} characters")

# %% [markdown]
# ## 5. Asking the model
#
# Every call goes through `LLMClient`, which stores each answer on disk under
# the sha256 of all request fields (provider, model, prompt, limits, effort).
# The same request is never paid for twice.
#
# Here the client reads a saved cache with this one answer and `offline=True`,
# so it never calls an API. With an API key in `ANTHROPIC_API_KEY`,
# `llmcli.LLMClient()` sends the same request to the API once.

# %%
req = llmcli.LLMRequest(
    provider=demo["provider"],
    model=demo["model"],
    prompt=prompt,
    max_tokens=demo["max_tokens"],
)
client = thouti.demo_client()
resp = client.complete(req)
print(resp.text)
print(
    f"\ncached: {resp.cached}, input tokens: {resp.input_tokens:,}, "
    f"output tokens: {resp.output_tokens:,}, stop: {resp.stop_reason}"
)

# %% [markdown]
# ## 6. Scoring
#
# Recall is the share of injected lines the answer lists. The false-positive
# rate is the share of listed lines that are not injected.

# %%
score = scolib.score_answer(doc, resp.text, "list", rule=demo["rule"])
print("recall:", score.recall, " false-positive rate:", score.fp_rate)
print("found:", score.hit_lines, " missed:", score.missed_lines)

# %%
# Score a made-up answer that misses the last site and lists line 1.
answer = f"ANSWER: {site_lines[:-1] + [1]}"
made_up = scolib.score_answer(doc, answer, "list", rule=demo["rule"])
print(answer)
print("recall:", made_up.recall, " false-positive rate:", made_up.fp_rate)
print("missed:", made_up.missed_lines, " false positives:", made_up.fp_lines)

# %% [markdown]
# ## 7. The second rule
#
# For docstrings the injector adds a parameter (with a default of `None`) to a
# documented function, so the docstring no longer names every parameter. No
# lines are added.

# %%
corpus_doc = injlib.load_corpus(rule="docstring_params")
doc2 = injlib.make_document(corpus_doc, 5, 1000, 0, rule="docstring_params")
display(thouti.sites_table(doc2))
first = doc2.sites[0].line
print(thouti.show_lines(doc2.text, first, before=1, after=6, marks=[first]))
assert chelib.find_violations(doc2.text, "docstring_params") == [
    site.line for site in doc2.sites
]

# %% [markdown]
# ## 8. Moving and splitting documents
#
# Experiment E2 asks whether misses depend on where a site is. It moves the
# last 40% of a document to the front, cut at a top-level statement, so every
# site keeps its code and only its line number changes.
#
# Experiment E4 splits a document into pieces at top-level statements. Each
# piece is numbered from line 1 and asked on its own. Lines from the answers
# are moved back to document lines.

# %%
big = injlib.make_document(corpus, 20, 2000, 0, rule="bare_except")
rotated, cut = injlib.rotate_document(big, 0.4, rule="bare_except")
print(f"cut at line {cut}: lines {cut} to {big.n_lines} now come first")
print("sites before:", [site.line for site in big.sites])
print("sites after: ", [site.line for site in rotated.sites])
assert chelib.find_violations(rotated.text, "bare_except") == [
    site.line for site in rotated.sites
]

# %%
pieces = injlib.split_document(big, 500, rule="bare_except")
display(
    pd.DataFrame(
        [
            {
                "first document line": offset + 1,
                "lines": piece.n_lines,
                "sites": len(piece.sites),
            }
            for offset, piece in pieces
        ]
    )
)
assert sum(len(piece.sites) for _, piece in pieces) == len(big.sites)

# %% [markdown]
# ## 9. The runner
#
# `run_grid()` builds every (N, L, document) cell, asks the model and writes
# one result row per call. With `dry_run=True` it only plans the calls: the
# prompt size and whether each answer is already cached. The experiments ran
# it from the command line, for example:
#
# ```bash
# python run_lib.py --provider anthropic --model claude-haiku-5-5 \
#     --rule bare_except --ns 10 100 --ls 5000 10000 20000 40000 \
#     --n_docs 5 --modes list --max_tokens 64000 --out results/e1_bare.jsonl
# ```

# %%
rows = runlib.run_grid(
    client,
    corpus,
    provider=demo["provider"],
    model=demo["model"],
    ns=[demo["n"]],
    ls=[demo["n_lines"]],
    n_docs=2,
    modes=["list"],
    max_tokens=demo["max_tokens"],
    dry_run=True,
)
display(pd.DataFrame(rows))

# %% [markdown]
# Seed 0 is the saved demo call, so it is cached. Seed 1 is not, so a real run
# would pay for it.
#
# `thoroughness.example.ipynb` loads the result rows of the experiments and
# shows what they found.
