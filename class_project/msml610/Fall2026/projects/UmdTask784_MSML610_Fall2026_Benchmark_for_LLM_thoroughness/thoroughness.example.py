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
# **Research question:** when a task has many places to act on, does a model
# find all of them, and how does that change with the length of the input (L)
# and the number of places (N)?
#
# We take real Python code (the standard library), inject N known violations of
# one rule into a document of about L lines, ask the model to list every
# violation, and score recall (the share of the N it found) and false
# positives. The ground truth comes from the construction, so the score is
# exact. `thoroughness.API.ipynb` shows the library step by step.
#
# This notebook reproduces the experiments from their saved result rows
# (`saved_results/`), so it needs no API key and makes no model calls.
#
# | Experiment | Question | Owner |
# |---|---|---|
# | E1 | How does recall change with L and N? | Sai |
# | E2 | Do misses depend on where a site is, or on the site? | Sai |
# | E3 | Does more thinking (effort) help? | Sai |
# | E4 | Does splitting the document into pieces fix it? | Sai |
# | A1 | Do other models break too, and where? | package A |
# | B1 | Do models know what they missed? | package B |
# | B2 | Do injected violations look real? | package B |
#
# E1 to E4 used claude-haiku-5-5 in list mode, two rules (no bare `except:`,
# and docstrings must name every parameter), the pinned corpus (Python
# 3.15.1) and 5 documents per cell from seed 0. The A1, B1 and B2 sections
# fill in when their result files are added to `saved_results/`.

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging

# Project libraries.
import analysis_lib as analib

# Third-party libraries.
import pandas as pd
import thoroughness_utils as thouti
from IPython.display import Image, display

# %%
_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
thouti.init_loggers(_LOG)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# %% [markdown]
# ## Saved results
#
# One row per result file. The list price counts every answer in the file at
# Anthropic's list prices for claude-haiku-5-5 ($0.10 / $0.50 per million input
# / output tokens up to 100,000 input tokens, $0.50 / $2.50 above).

# %%
saved = thouti.list_saved()
display(saved)
print(f"total list price: ${saved['list price ($)'].sum():.2f}")

# %% [markdown]
# ## E1. Recall against document length
#
# Cells: L = 5,000 / 10,000 / 20,000 / 40,000 lines, N = 10 and 100 (N = 30
# for docstrings at 5,000 lines, where 100 does not fit), 5 documents each.
# Each point is the mean recall over the documents, with a 95% bootstrap
# interval.

# %%
e1 = thouti.load_experiments("E1")
path = thouti.figure_path("e1_recall_vs_length.png")
e1_table = analib.plot_recall_vs_length(
    e1, path, "Haiku 5.5: recall against document length"
)
display(Image(path))
display(e1_table)

# %% [markdown]
# Bare `except:` stays at 0.936 or higher up to 20,000 lines and drops at
# 40,000 lines (0.880 at N = 10, 0.762 at N = 100). Docstrings at N = 100 stay
# between 0.942 and 0.970. At N = 10 they range from 0.86 to 0.98, where one
# miss in a document moves its recall by 0.1.
#
# Where are the misses? The next plot counts misses per tenth of the
# 40,000-line documents.

# %%
path = thouti.figure_path("e1_miss_positions.png")
positions = analib.plot_miss_positions(
    e1, path, "Where Haiku misses at 40,000 lines", n_lines=40000
)
display(Image(path))
long_cells = e1[(e1["L"] == 40000) & (e1["n"] == 100)]
display(thouti.recall_by_half(long_cells))

# %% [markdown]
# For bare `except:` almost every miss is in the second half: recall is 0.956
# in the first half and 0.601 in the second (109 of 119 misses). For
# docstrings the misses are spread out.

# %% [markdown]
# ## E2. Is it the position or the sites?
#
# The late sites could be missed because of where they are, or because they
# happen to be harder. E2 moves the last 40% of each 40,000-line bare `except:`
# document (N = 100) to the front, cut at a top-level statement, and asks
# again. Every site keeps its code, only its position changes, so the same site
# can be followed from one version to the other.

# %%
e2 = thouti.load_experiments("E1", "E2")
path = thouti.figure_path("e2_rotation.png")
e2_table = analib.plot_rotation(
    e2, path, "Position or sites? Bare except, N = 100, L = 40,000"
)
display(Image(path))
display(e2_table)

# %%
# Show the same comparison for each document.
per_doc = (
    analib.rotation_table(e2)
    .groupby(["seed", "moved"])[["hit_before", "hit_after"]]
    .mean()
    .round(3)
    .rename(columns={"hit_before": "recall before", "hit_after": "recall after"})
)
display(per_doc)

# %% [markdown]
# Sites moved to the front go from recall 0.584 to 0.947, and sites pushed to
# the back fall from 0.909 to 0.737. All five documents go the same way. The
# misses come from where a site sits, not from which site it is.

# %% [markdown]
# ## E3. Does more effort help?
#
# claude-haiku-5-5 takes an effort setting (low, medium, high), and medium is
# its default, so the E1 rows are the medium cell. Same documents (L = 40,000,
# N = 100), both rules. The lower panels show the recall of each call against
# its thinking tokens.

# %%
e3 = thouti.load_experiments("E1", "E3")
path = thouti.figure_path("e3_effort.png")
e3_table = analib.plot_effort(
    e3, path, "Does more effort help? N = 100, L = 40,000"
)
display(Image(path))
display(e3_table)

# %%
# Split recall into the two halves of the documents, per effort level.
e3_cells = e3[(e3["L"] == 40000) & (e3["n"] == 100)]
display(thouti.recall_by_half(e3_cells))

# %% [markdown]
# More effort helps both rules: bare `except:` goes from 0.532 (low) to 0.762
# (medium) to 0.886 (high). It mostly lifts the second half, but at high
# effort 48 of the 57 bare misses are still there. At low effort docstrings
# drop in the second half too (0.704), so the position effect is not tied to
# one rule.

# %% [markdown]
# ## E4. Chunking as the fix
#
# Each 40,000-line document is split at top-level statements into pieces of at
# most 4,000 lines. Each piece is asked on its own and the answers are merged
# into one answer for the whole document. Pieces stay under the 100,000-token
# price step, so each piece is billed at the lower rate. In the table the
# costs are totals over the 5 documents, and the plot shows $ per document.

# %%
e4 = thouti.load_experiments("E1", "E4")
path = thouti.figure_path("e4_chunking.png")
e4_table = analib.plot_chunking(
    e4, path, "Chunking: one call against pieces of 4,000 lines"
)
display(Image(path))
display(e4_table)

# %% [markdown]
# Pieces bring bare `except:` recall at N = 100 from 0.762 to 0.998, at about
# a fifth of the price per document. For docstrings the gain is smaller (0.942
# to 0.964), and the false positives go up: most are functions whose docstring
# has the parameter name only as an ordinary word ("Push more data into the
# parser" for `data`). The checker counts that as naming the parameter, the
# model does not.

# %% [markdown]
# ## A1. Other models (package A)
#
# Sonnet 5.5 and other API models at L = 40,000, and open-weight models on a
# GPU at L = 1,000 / 2,000 / 5,000. The rows go in `saved_results/a1_*.jsonl`.

# %%
if thouti.saved_files("A1"):
    a1 = thouti.load_experiments("E1", "A1")
    display(analib.summarize_by_length(a1))
else:
    print("A1 results are not in saved_results/ yet.")

# %% [markdown]
# ## B1. Do models know what they missed? (package B)
#
# The prompt also asks for the number of violations listed, whether every line
# was checked, and a confidence (0 to 100) that the list is complete. The rows
# go in `saved_results/b1_*.jsonl`.

# %%
if thouti.saved_files("B1"):
    b1 = thouti.load_experiments("B1")
    display(thouti.calibration_table(b1))
else:
    print("B1 results are not in saved_results/ yet.")

# %% [markdown]
# ## B2. Do injected violations look real? (package B)
#
# Two people and claude-haiku-5-5 label 40 pieces of code per rule as "added"
# or "real", without seeing the key. Accuracy near 50% means the injected
# violations cannot be told apart from real ones. The files go in
# `saved_results/b2/`.

# %%
for rule in ("bare_except", "docstring_params"):
    scores = thouti.validity_scores(rule)
    if scores is None:
        print(f"{rule}: not labeled yet.")
        continue
    accuracy, agreement = scores
    print(rule)
    display(accuracy)
    display(agreement)

# %% [markdown]
# ## Summary
#
# - Haiku 5.5 finds almost every violation up to 20,000 lines. At 40,000
#   lines it misses bare `except:` sites, almost all in the second half.
# - Moving the end of the document to the front moves the misses with it, so
#   position, not the sites, drives them (E2).
# - More effort shrinks the drop but does not remove it (E3).
# - Splitting into pieces of 4,000 lines brings recall back to 0.998 for about
#   a fifth of the price (E4).
#
# Limitations: E1 to E4 use one model, two rules, Python code from the
# standard library, list mode only and 5 documents per cell. The docstring
# checker counts a parameter name used as an ordinary word as documented,
# which is looser than a strict reading of the rule.
