# Skills Used to Format the Notebooks

- This note records how `trl.API.ipynb` and `trl.example.ipynb` were brought to
  the course notebook format
  - Rules followed:
    - `.claude/skills/notebook.rules.md`
    - `.claude/skills/tutorial_in_60_mins.rules.md`
    - `tutorials/README.gp.md`
    - `tutorials/tutorials_checklist.md`
  - Reference layout: `msml610/tutorials/L03_knowledge_representation/`
    (`L03_01_*` and `L03_06_*`)
  - `helpers_root` had to be at `causify-ai/helpers` `origin/master`
    (`804ae3e9`) for `helpers/hnotebook.py` and the `notebook.*` skills to exist
    locally
    - The pointer change is local only and is not part of this project's
      changes

## How the Skills Were Run

- The skills ran in the order given in `tutorials/README.gp.md`:
  1. `notebook.fix_logging`
  2. `notebook.split_cells`
  3. `notebook.split_header_cells`
  4. `notebook.format_md_cells`
  5. `notebook.lint_numbered_cells`
- Invocation: Claude Code read each skill's
  `.claude/skills/<skill>/SKILL.md` and applied it to the paired `.py` file of
  each notebook
  - This is what `/notebook.<skill> trl.API.ipynb` and
    `/notebook.<skill> trl.example.ipynb` do in an interactive session
  - The skills were not launched as separate slash commands or subagents
  - The five passes were written as one edit of each `.py` file, with the
    rules applied in skill order; the per-skill changes are listed below
- Every skill ends with a Jupytext sync, done once at the end in the project
  container:
  ```bash
  > ./docker_cmd.sh 'cd /git_root/class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2 && jupytext --sync trl.example.py trl.API.py'
  ```

## `notebook.fix_logging`

- `trl_utils.py`
  - Added `_LOG = logging.getLogger(__name__)` and `QUIET_LOGGERS`
  - Added `init_loggers(notebook_log)`
    - It calls `hnotebook.init_loggers(notebook_log, utils_log=_LOG)`
    - It then sets the third-party loggers in `QUIET_LOGGERS` (`accelerate`,
      `datasets`, `filelock`, `httpx`, `httpx2`, `huggingface_hub`,
      `urllib3`) to `WARNING`, as the old setup cell did
    - It also stops them from propagating to the root logger
      - Otherwise the handler that `hdbg` installs printed the Hugging Face Hub
        token warning a second time
- `trl.API.py` and `trl.example.py`
  - Replaced the `## Setup` header and setup cell with the template's two
    setup cells:
    - `%load_ext autoreload`, `%autoreload 2` and plain third-party imports
    - `import helpers.hnotebook as hnotebook`,
      `import trl_utils as utils`, `hnotebook.config_notebook()`,
      `utils.init_loggers(_LOG)` and the `display` fallback
  - Replaced `logging.basicConfig()` with `hnotebook.config_notebook()`
  - Renamed the utils alias from `u` to `utils` everywhere
  - Replaced `from datasets import Dataset` and
    `from transformers import AutoModelForCausalLM, AutoTokenizer` with
    `import datasets` and `import transformers`
  - Kept `warnings.filterwarnings("ignore")`,
    `transformers.logging.set_verbosity_error()` and
    `huggingface_hub.utils.disable_progress_bars()`, so the output stays as quiet
    as before
  - Replaced `os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"`, which forced an
    assignment between imports
    - The setup cell now calls
      `transformers.utils.logging.disable_progress_bar()`
    - Without it, the first re-run showed 7 "Loading weights" progress bars that
      the old notebook did not have

### Fallback for an Older `helpers` Checkout

- Added by hand at the user's request; the skill does not ask for it
- Setup cell of both notebooks:
  - `import helpers.hnotebook` sits in `try` / `except ImportError`
  - If the import fails, the cell prints
    `hnotebook not found: using the plain logging setup` and calls
    `logging.basicConfig()` with the level each notebook used before
    (`WARNING` in `trl.API`, `INFO` in `trl.example`)
  - `utils.init_loggers()` has the same fallback: without `helpers` it only sets
    the notebook logger to `INFO` and quiets the third-party loggers
- `print_obj_info`:
  - The function lives in `helpers.hintrospection`, not in `hnotebook`
  - `trl.API` calls it through `utils.print_obj_info(obj)`, which has the same
    fallback:
    - If `helpers.hintrospection` is missing, it prints one line saying so
    - Otherwise it calls `hintros.print_obj_info(obj)`
  - The wrapper is also needed with the current `helpers`:
    - `hintros.print_obj_info()` lists the interface, then builds a GitHub link
      by running `git rev-parse` in the object's source directory
    - For `trl` classes that directory is `site-packages`, which is not a git
      repo, so the call raises `RuntimeError` and writes
      `tmp.system_output.txt` and `tmp.system_cmd.sh` into the working directory
    - The wrapper catches the error, prints the local source file instead
      (`source_file= ...`) and deletes the two temporary files
- The repo rule "Do Not Use `try-except`" in `.claude/skills/coding.rules.md` is
  overridden here by the explicit request for a fallback

## `notebook.split_cells`

- `trl.API.py`: each code cell does one task
  - The setup cell became an imports cell plus a helpers / utils / logging cell
  - The versions and the shared `COMMON` settings became Cells 1.1 and 1.2
  - The demo data cell became Cell 1.3 (table) and Cell 1.4 (caution scores)
  - Loading the base model (Cell 1.5) is split from its first answer (Cell 1.6)
  - Each trainer block was split into:
    - Build dataset
    - Configure and train
    - Plot training signals
    - Generate or score an answer
    - Release memory
  - `trainer.train()` now ends its cell, so its result is assigned and its
    `training_loss` printed instead of showing the raw `TrainOutput`
- `trl.example.py`
  - `pair_filter_table` display split into Cell 7.1 (by type) and Cell 7.2
    (drops)
  - The pair check and the example pairs split into Cells 7.3 and 7.4
  - Win / tie / loss table and plot split into Cells 9.2 and 9.3
  - Overconfident table and plot split into Cells 10.2 and 10.3
- Done by hand: `print("name=", value)` style for every inspected value
  (notebook.rules.md `## Print Variable Name with Value`)

## `notebook.split_header_cells`

- `trl.API.py`: each `# Part N:` header is now its own markdown cell, followed by
  the Part's explanation in a separate cell
- `trl.example.py`
  - `### The library` and `### A negative result: the reviser` (Part 6) are now
    separate cells
  - `### What worked`, `### What did not work` and
    `### What we would try next` (Part 14) are now separate cells
  - These became `##` headers under their `# Part` header
- Empty first and last lines of markdown cells removed

## `notebook.format_md_cells`

- Both notebooks
  - Compound bullets that chained clauses with `;` or `,` were split into a
    parent bullet and nested bullets
  - Inline comma lists were turned into bullet lists
  - Markdown is wrapped at 85 characters, including the leading `# `
  - Only the layout changed: no number, table or finding in `trl.example` was
    reworded
    - A script compared every number in the old and new markdown cells
    - The only new numbers are Part, Cell and question ids in the headers
  - "section 10" / "section 11" became "Part 10" / "Part 11" to match the new
    headers
- `trl.API.py`, done by hand from `notebook.rules.md`, which the skill points to:
  - Title changed to `# trl API Overview`
  - First cell rewritten as a scope bullet plus "The pedagogical arc" list
  - Added `## Library Overview`, with:
    - What problem it solves
    - Key abstraction
    - The Object / Description / Comments table
    - Key classes
    - Most of this content moved here from the old intro cell
  - `# Summary` became `# Summary: The Mental Model`, regrouped into 3
    takeaways with the per-trainer bullets nested
  - Added `utils.print_obj_info()` cells for `SFTConfig`, `RewardConfig`,
    `DPOConfig` and `GRPOConfig` (Cells 2.1, 3.1, 4.1, 5.1)
- `trl.example.py`: the first cell got a scope bullet plus "The pedagogical arc"
  list; the title is unchanged
- Left as is: the quoted model output "after age 59½" in Cell 12.1, kept verbatim
  although it is not ASCII
- `README.md`: "section 10 of the notebook" became "Part 10", and the
  `trl.API` title is now "trl API Overview"

## `notebook.lint_numbered_cells`

- `trl.API.py`: Parts 1 to 7 with Cells 1.1 to 6.1, numbered with no gaps; Part 7
  is markdown only
- `trl.example.py`
  - The 14 numbered sections (`## 1.` to `## 14.`) became `# Part 1:` to
    `# Part 14:`
  - Every code cell got a `## Cell N.M:` header (Cells 3.1 to 12.2)
  - Parts 1, 2, 6, 13 and 14 are markdown only
  - The `### v1 and v2`, `### All nine models` and `### Manual audit`
    sub-sections became Cells 10.1, 10.2 and 11.2
- `trl_utils.py`: functions used only by the notebooks, in exactly one cell, were
  renamed to their cell number and all callers updated:

| Old name | New name |
|---|---|
| `demo_sft_df` | `cell2_2_demo_sft_df` |
| `demo_pairs_df` | `cell3_2_demo_pairs_df` |
| `demo_prompts_df` | `cell5_3_demo_prompts_df` |
| `v1_v2_table` | `cell4_1_v1_v2_table` |
| `v3_table` | `cell5_1_v3_table` |
| `pair_filter_table` | `cell7_1_pair_filter_table` |
| `pair_examples` | `cell7_4_pair_examples` |
| `plot_training_curves` | `cell8_1_plot_training_curves` |
| `train_eval_table` | `cell8_2_train_eval_table` |
| `plot_overall_scores` | `cell9_1_plot_overall_scores` |
| `win_tie_loss_table` | `cell9_2_win_tie_loss_table` |
| `plot_win_tie_loss` | `cell9_3_plot_win_tie_loss` |
| `sub_score_table` | `cell9_4_sub_score_table` |
| `plot_quiz` | `cell9_5_plot_quiz` |
| `style_table` | `cell9_6_style_table` |
| `format_overconfident_table` | `cell10_2_format_overconfident_table` |
| `plot_overconfident` | `cell10_3_plot_overconfident` |
| `nli_table` | `cell11_1_nli_table` |
| `audit_summary` | `cell11_3_audit_summary` |

- Not renamed:
  - Names imported by `cluster/` or `test/`: `caution_score`, `load_pairs`,
    `overconfident_table`, `overconfident_matches`,
    `overconfident_term_counts`, `v1_v2_overconfident_table`, `RESULTS_DIR`
  - Helpers used in several cells or by other `trl_utils` code:
    - `chat_answer`, `plot_logs`, `free_memory`, `reward_scores`
    - `caution_reward`, `length_reward`
    - `v1_example`, `show_side_by_side`
  - Loaders: `load_v4_summary`, `load_pair_checks`, `load_pair_examples`,
    `load_manual_audit`, `parse_examples_md`
- `cell8_1_plot_training_curves` was moved above `cell8_2_train_eval_table` so the
  functions follow cell order
- Not done: the `# ####...# Cell N.M` section dividers from `## Organize Code by
  Cell Order`
  - They are comments, and this project keeps no comments in code

## Deviations From the Rules

- No comments in code cells or in `trl_utils.py`, at the user's request
  - The template's `# Comment explaining the goal.` lines were not added
- `config_notebook()` turns on seaborn styling and 14 pt fonts
  - The `trl.example` plots now have the seaborn grid background
  - Their data, colors and labels are unchanged
  - Every table output is byte-identical to the previous run

## Verification

- Re-executed both notebooks in the project container and saved outputs:
  ```bash
  > ./docker_cmd.sh 'cd /git_root/class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2 && jupyter nbconvert --to notebook --execute --inplace trl.example.ipynb'
  > ./docker_cmd.sh 'cd /git_root/class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2 && jupyter nbconvert --to notebook --execute --inplace trl.API.ipynb'
  ```
- Run times (project container, CPU only, Apple Silicon laptop):

| Step | Time |
|---|---|
| `trl.example.ipynb` execution | 5 s |
| `trl.API.ipynb` execution | 1,093 s (about 18 min) |
| `python -m pytest test` (64 tests, both notebooks included) | 1,090 s (about 18 min) |

- Pairing check: each `.ipynb` converted back with
  `jupytext --to py:percent` matches its `.py` file (`PAIRED_OK` for both)
- Tests: 64 passed, 0 failed
- Notebook outputs:
  - No error outputs in either notebook
  - `trl.example` tables are byte-identical to the previous run
  - `trl.API` has no new progress bars or duplicated warnings compared with the
    previous run
- Commit gate `helpers_root/dev_scripts_helpers/git/git_hooks/pre-commit.py`,
  run without staging (it checks modified tracked files):
  - Passed: `master`, `merged_branch`, `merge_conflict_markers`, `author`,
    `file_size`, `tmp_log_files`, `ruff_format` (with `ruff` 0.17.6 via `uvx`),
    `python_compile`
  - `gitleaks` could not run: the gate calls the Apple `container` CLI, which is
    not installed (exit 127)
    - Running the same image and rules with `docker` on each changed project file
      and on `notes/` found no leaks
