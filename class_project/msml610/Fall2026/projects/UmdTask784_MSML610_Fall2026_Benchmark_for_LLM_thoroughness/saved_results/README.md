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
| `demo_cache/` | One cached answer (200 lines, 5 violations, seed 0) for `thoroughness.API.ipynb` |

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

All rows were made with claude-haiku-5-5, list mode, the pinned corpus
(Python 3.15.1, id 7278948205ba) and 5 documents per cell from seed 0.
