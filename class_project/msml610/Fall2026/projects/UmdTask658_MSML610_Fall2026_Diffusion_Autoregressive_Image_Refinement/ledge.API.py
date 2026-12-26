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
# This notebook shows the building blocks of LEDGE, one at a time, on small
# inputs. Everything runs on CPU in a few seconds.
#
# LEDGE corrects a text-to-image generator in three stages:
#
# 1. **Generate**: Stable Diffusion 1.5 makes an image from a GenEval prompt.
# 2. **Critique**: a vision-language critic (Qwen3-VL-8B, fine-tuned with LoRA)
#    compares the image with the prompt and returns a structured JSON
#    diagnosis. A fixed template turns the diagnosis into one edit instruction.
# 3. **Edit**: VAREdit-8B, an autoregressive editor, applies the instruction.
#
# GenEval then checks whether the edited image matches the prompt.
#
# Stages 1 to 3 need a GPU, so this notebook covers the parts that do not:
#
# - how a critic's raw text becomes an edit instruction, or no edit
# - how GenEval results are scored, and how two runs are compared fairly
# - how to look at a saved demo run
#
# The full study is in `ledge.example.ipynb`. The GPU code is in `ledge_demo/`
# (one prompt end to end) and `pipeline/` (the paper's experiments).
#
# References:
# - Paper: see the arXiv link in `README.md`
# - Ghosh et al., GenEval: An Object-Focused Framework for Evaluating
#   Text-to-Image Alignment (2023)
# - Mao et al., VAREdit: Visual Autoregressive Modeling for Instruction-Guided
#   Image Editing (2025)

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

import json
import logging

import pandas as pd

import ledge_utils as utils

_LOG = logging.getLogger(__name__)

# Use the class helpers for logging when they are available.
try:
    import helpers.hdbg as hdbg
    import helpers.hnotebook as hnotebook

    hdbg.init_logger(verbosity=logging.INFO)
    hnotebook.config_notebook()
except ImportError:
    logging.basicConfig(level=logging.INFO)

pd.set_option("display.max_colwidth", 120)

# Convert `display` into `print()`.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # From critic output to edit instruction
#
# The critic does not write the edit instruction itself. It returns a JSON
# diagnosis, and a fixed template renders it. This keeps the instructions in a
# form the editor understands, and makes the critic's errors easy to measure:
# a diagnosis is either right or wrong.
#
# This is the prompt the LEDGE critic receives, followed by the original
# generation prompt.

# %%
print(utils.STRUCTURED_RULES)

# %% [markdown]
# ## An image that needs two edits
#
# The prompt asks for "a photo of three cups and a red bench". Suppose the
# image shows two cups and a blue bench. The critic lists every violation, and
# the template renders them in a fixed order: add, remove, recolor, move.

# %%
raw = json.dumps(
    {
        "decision": "edit",
        "edits": [
            {"type": "add", "object": "cup", "color": None, "count_to_add": 1,
             "total": 3, "relation": None, "reference": None},
            {"type": "recolor", "object": "bench", "color": "red", "total": 1},
        ],
    }
)
out = utils.critic_to_instruction("structured", raw)
print(out["decision"])
print(out["instruction"])

# %% [markdown]
# The last sentence, "Preserve all unrelated objects...", is added to every
# instruction. Without it, the editor often redraws the whole scene and breaks
# requirements that were already met.

# %% [markdown]
# ## A correct image
#
# When every requirement is met, the critic says `keep` and the image is not
# edited. Leaving correct images alone matters as much as fixing wrong ones:
# an edit can break an image that was correct (a *regression*).

# %%
utils.critic_to_instruction("structured", '{"decision": "keep", "edits": []}')

# %% [markdown]
# ## Invalid output
#
# Real critics sometimes return broken JSON or an edit that is missing a field.
# LEDGE never guesses: such output becomes `review`, and the image is kept.

# %%
bad_outputs = [
    "The image looks fine to me.",
    '{"decision": "edit", "edits": [{"type": "move", "object": "cat"}]}',
    '{"decision": "keep", "edits": [{"type": "recolor", "object": "car"}]}',
]
pd.DataFrame(
    [utils.critic_to_instruction("structured", r) for r in bad_outputs]
)[["decision", "status", "diagnosis"]]

# %% [markdown]
# ## The baseline critic
#
# The baseline critic is the same Qwen3-VL-8B without the LoRA adapter, with
# the prompt below. It may report only one error type per image, which is the
# usual design in earlier self-correction work. The paper compares the two.

# %%
raw = json.dumps(
    {"decision": "edit", "edit_type": "position", "target": "the dog",
     "relation": "left of", "reference": "the bicycle"}
)
utils.critic_to_instruction("baseline", raw)["instruction"]

# %% [markdown]
# ## Rendering edits directly
#
# `render_instruction()` validates a list of edits and renders it. It is useful
# to check what the editor receives for a given diagnosis, e.g., for the oracle,
# which builds the edits from the GenEval metadata instead of a critic.

# %%
utils.render_instruction(
    [{"type": "remove", "object": "apple", "count_to_remove": 2, "total": 4},
     {"type": "move", "object": "dog", "relation": "left of",
      "reference": "bicycle", "gap": True}]
)

# %% [markdown]
# # Scoring images with GenEval
#
# GenEval detects the objects in each image and checks them against the
# prompt's requirements. Each image is either correct or not. The results of
# SD1.5 on the 553 GenEval prompts, 4 images each, are in `pipeline/results/`.

# %%
sd15 = utils.load_geneval_results(utils.results_path(utils.ORIGINAL_SD15))
print(f"{len(sd15)} images")
sd15.head()

# %% [markdown]
# The official GenEval score is the **macro** average: the mean of the six task
# accuracies. The **micro** score is the share of all images that are correct.

# %%
utils.geneval_scores(sd15).round(1)

# %% [markdown]
# # Comparing two runs on the same images
#
# Every edited run covers the same 2,212 images as the original. So the right
# comparison is paired: count the images each run repairs (wrong before,
# correct after) and breaks (correct before, wrong after), and test with an
# exact McNemar test whether repairs outnumber regressions by chance.
#
# A small example: 30 repairs and 10 regressions.

# %%
print(f"p = {utils.mcnemar_exact(30, 10):.4f}")
print(f"p = {utils.mcnemar_exact(12, 10):.4f}")

# %% [markdown]
# `paired_comparison()` does the counting on two result tables. Here a copy of
# the SD1.5 results with ten wrong images flipped to correct stands in for an
# edited run.

# %%
edited = sd15.copy()
wrong = edited.index[~edited["correct"]][:10]
edited.loc[wrong, "correct"] = True
utils.paired_comparison(sd15, edited)

# %% [markdown]
# # Looking at a saved demo run
#
# `ledge_demo/run_demo.sh` runs the three stages on a GPU for any prompt, with
# both critics, and saves everything in a folder. A saved run is in
# `demo_outputs/`. Each prompt has the original image, one edit per critic, and
# the critics' raw output.

# %%
jobs = utils.list_demo_jobs()
utils.demo_table(jobs)

# %%
if jobs:
    utils.plot_demo_job(jobs[0])

# %% [markdown]
# # Running the GPU stages
#
# On a machine with two 48 GB GPUs and the three conda environments described
# in `ledge_demo/README.md`:
#
# ```bash
# > cd ledge_demo
# > bash run_demo.sh "a photo of a blue clock and a red car"
# > bash run_demo.sh -f prompts_example.txt
# ```
#
# Then point `utils.list_demo_jobs()` at the new folder in
# `ledge_demo/demo_runs/`.
