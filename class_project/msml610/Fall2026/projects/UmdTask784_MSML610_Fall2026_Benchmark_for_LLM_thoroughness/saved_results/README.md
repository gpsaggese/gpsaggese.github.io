# Saved results

Result rows of the experiments, so both notebooks run offline (no API key, no
model calls). The rows hold scores, line numbers and token counts, not the
documents or the model answers. The full answers are in the cache, which is
kept on Google Drive (see `.gitignore`).

The `key` field of each row is cut to its first 8 characters. The full value
is the sha256 hash of the request, and the secret scanner in the commit hook
(gitleaks) reads a long hash after "key" as an API key. 8 characters still keep
the rows apart (`analysis_lib.load_results` drops rows with the same key). The
demo cache entry has no `key` field, because the client finds it by its file
name.

| File | Experiment |
|---|---|
| `e1_bare.jsonl`, `e1_docparams.jsonl`, `e1_docparams_5k.jsonl` | E1, recall against document length |
| `e2_rotate.jsonl` | E2, the last 40% of each 40,000-line document moved to the front |
| `e3_bare_low.jsonl`, `e3_bare_high.jsonl`, `e3_docparams_low.jsonl`, `e3_docparams_high.jsonl` | E3, effort low and high (medium is E1) |
| `e4_bare.jsonl`, `e4_docparams.jsonl` | E4, pieces of 4,000 lines |
| `b1_bare_except.jsonl`, `b1_docstring_params.jsonl` | B1, the self-report prompt on the E1 documents of 5,000 and 40,000 lines (the plain answers to compare with are the E1 rows) |
| `lb_sonnet_bare.jsonl`, `lb_sonnet_doc5k.jsonl`, `lb_sonnet_doc40k.jsonl` | Leaderboard, claude-sonnet-5-5 on both tracks (5,000 and 40,000 lines), `--max_tokens 64000`, the same documents as Haiku |
| `lb_luna_bare.jsonl`, `lb_luna_doc5k.jsonl`, `lb_luna_doc40k.jsonl` | Leaderboard, gpt-6-luna on both tracks, `--max_tokens 64000`, the same documents as Haiku (12 of the 40 rows are also in `a1_luna.jsonl`) |
| `lb_qwen3_30b.jsonl`, `lb_qwen3_4b.jsonl` | Leaderboard, Qwen3-30B-A3B and Qwen3-4B on the 5,000-line track, `--max_tokens 16000`, the same documents as Haiku (10 of the 20 rows are also in the `a1_qwen3_*` file) |
| `v1_bare_10docs.jsonl`, `v1_doc_10docs.jsonl` | Haiku at 40,000 lines with 10 documents per cell (seeds 0 to 4 are the E1 answers, 5 to 9 are new) |
| `v1_selfreport_high.jsonl` | The B1 self-report prompt at `--effort high --max_tokens 128000`, bare `except:` N = 100, 40,000 lines (compare with `e3_bare_high.jsonl`) |
| `x10_low.jsonl`, `x10_rotate.jsonl`, `x10_split.jsonl`, `x10_selfreport.jsonl` | More documents for bare `except:`, N = 100, 40,000 lines. Low effort, pieces of 4,000 lines and the self-report prompt on seeds 5 to 9, rotation on seeds 5 and 6 |
| `rerun_bare.jsonl`, `rerun_doc5k.jsonl`, `rerun_doc40k.jsonl` | 40 of the E1 prompts sent a second time, to see how much recall changes between two runs. The rows have the same `key` as the E1 rows, and `load_results` keeps one row per key, so load them on their own |
| `demo_cache/` | One cached answer (200 lines, 5 violations, seed 0) for `thoroughness.API.ipynb` |

The paper in `papers/ThoroughBench` uses these files (the notebooks still show
the class version, with 5 documents per cell):

| Experiment in the paper | Files |
|---|---|
| E1, length and count | `e1_*.jsonl`, `v1_bare_10docs.jsonl`, `v1_doc_10docs.jsonl` |
| E2, rotation | `e2_rotate.jsonl`, `x10_rotate.jsonl` |
| E3, effort | `e3_*.jsonl`, `x10_low.jsonl` |
| E4, splitting | `e4_*.jsonl`, `x10_split.jsonl` |
| E5, self-report | `b1_*.jsonl`, `x10_selfreport.jsonl`, `v1_selfreport_high.jsonl` |
| E6, leaderboard | `lb_*.jsonl`, and the Haiku rows of `e1_*.jsonl` |
| Noise between two runs | `rerun_*.jsonl` against the same rows of `e1_*.jsonl` |
| Open models on short documents (appendix) | `a1_qwen3_*.jsonl` |
| Do the violations look real (appendix) | `b2/` |

Experiments of the other packages go here when their runs finish, and the
example notebook picks them up by name:

- A1 (other models): `a1_<model>.jsonl`, the rows written by `run_lib.py`.
- B1 (self-reports): `b1_<rule>.jsonl`, the rows written by `run_lib.py --self_report`.
- B2 (validity): `b2/key_<rule>.csv` and one `b2/labels_<rule>_<rater>.csv` per
  rater, written by `validity_lib.py`. Add the key files only after every
  rater has finished labeling.
  - The B2 sheets now in `b2/` (`sheet_<rule>.md`, 40 items each, raters
    `yash`, `mohan` and `claude-haiku-5-5`) were built before
    `validity_lib.py build` was on this branch, so their pieces are cut a little
    differently: a bare `except:` piece is the `try` up to the marked handler
    plus up to 3 lines before and 2 after, at most 30 lines. Their keys add
    `origin` and `line` to the columns `read_key` expects, and
    `validity_lib.py score` gives `scores_<rule>.csv` and
    `agreement_<rule>.csv`.

Before you commit a new `.jsonl` file here, shorten its keys the same way, or
the commit hook stops the commit:

```bash
perl -pi -e 's/"key": "([0-9a-f]{8})[0-9a-f]{56}"/"key": "$1"/' saved_results/a1_<model>.jsonl
```

Unless the file name says another model (`a1_*`, `lb_*`), all rows were made
with claude-haiku-5-5. All of them use list mode, the pinned corpus (Python
3.15.1, id 7278948205ba) and 5 documents per cell from seed 0 (10 in the
`v1_*_10docs` files, 3 in the 40,000-line `a1_*` files). The `x10_*` files
continue from seed 5.
