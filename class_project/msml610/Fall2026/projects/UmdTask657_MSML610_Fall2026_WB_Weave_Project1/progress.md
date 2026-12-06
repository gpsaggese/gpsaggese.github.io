# Progress Log: Hawkish-Dovish Models for FOMC Text

- **Issue**: [#657](https://github.com/gpsaggese/gpsaggese.github.io/issues/657)
- **Authors**: Mitali Purwar (@MitaliPurwar21), Rachel Bubeck (@rbubeck)
- **Format**: follows `docs/planning/all.document_research.how_to_guide.md`.
  The notebooks hold the details, this log holds the experiments and findings,
  and the Google Doc holds the visual evidence.
- **Google Doc**:
  [MSML610_Fall2026_WB_Weave_Project1](https://docs.google.com/document/d/1fUCoPjF-ltoqz-lriR0u7sPBTEXbc8VjtnVGjBnRYJA/edit?usp=sharing)
- **Tutorial**: [`tutorials/Weave/`](../../../../../tutorials/Weave/)
  ("Learn W&B Weave in 60 Minutes")
- **Dates**: UTC

## Status

| Milestone | Scope | Status | PR |
| :-------- | :---- | :----- | :- |
| 1 | Container and data | Done | [#710](https://github.com/gpsaggese/gpsaggese.github.io/pull/710), [#732](https://github.com/gpsaggese/gpsaggese.github.io/pull/732), [#736](https://github.com/gpsaggese/gpsaggese.github.io/pull/736) |
| 2 | `weave.API.ipynb` | Done | [#837](https://github.com/gpsaggese/gpsaggese.github.io/pull/837) |
| 3 | `weave.example.ipynb` end to end | Done | [#837](https://github.com/gpsaggese/gpsaggese.github.io/pull/837), [#888](https://github.com/gpsaggese/gpsaggese.github.io/pull/888) |
| Tutorial | "Learn W&B Weave in 60 Minutes" and blog post | Done | [#961](https://github.com/gpsaggese/gpsaggese.github.io/pull/961) |

| Task | Status |
| :--- | :----- |
| Ingest the Data | Done |
| Define the Problem | Done |
| Trace the Models | Done |
| Evaluate with Weave | Done |
| Link Tone to Yields | Done |
| Visualize and Report | Done |

## Built

- `weave.example.ipynb` / `.py`: ingestion, problem definition, tracing,
  evaluation, tone and yield analysis, and the tone against yield plot
- `weave.API.ipynb` / `.py`: Weave API tutorial on a toy keyword classifier
- `weave_utils.py`: `TfidfLogRegModel`, `FomcRobertaModel`, `ZeroShotModel`,
  `accuracy_scorer`, `MacroF1Scorer`, and `run_evaluations()`
- `test/test_docker_weave.py`: runs both notebooks inside Docker (marked `slow`)
- `README.md`: setup, run instructions, and Docker changes
- `tutorials/Weave/`: standalone 60-minute tutorial with its own Docker setup,
  notebooks, utilities, and unit tests

## Findings

All model metrics are on `test.csv` (496 sentences: 135 dovish, 114 hawkish,
247 neutral). Code: `weave.example.ipynb`, section "Evaluating the Models with
Weave". Weave project: `msml610-weave-fomc`. The table comes from the run saved
in the notebook: a clean run from a fresh kernel on 2026-12-02, with the public
FOMC-RoBERTa copy. Latencies depend on the machine.

| Model | Macro-F1 | Accuracy | F1 dovish | F1 hawkish | F1 neutral | Latency / sentence |
| :---- | -------: | -------: | --------: | ---------: | --------: | ----------------: |
| FOMC-RoBERTa | 0.695 | 0.716 | 0.683 | 0.624 | 0.780 | 0.25 s |
| TF-IDF + logistic regression | 0.518 | 0.601 | 0.439 | 0.410 | 0.705 | 0.001 s |
| Zero-shot (`facebook/bart-large-mnli`) | 0.344 | 0.375 | 0.478 | 0.393 | 0.161 | 1.18 s |

1. FOMC-RoBERTa is the best model on every metric: macro-F1 0.695 against 0.518
   for the baseline. It is the model selected for the tone analysis, chosen by
   macro-F1 only, as the project requires.
2. The baseline reaches macro-F1 0.518 and accuracy 0.601. Accuracy is flattered
   by the neutral class, which is half of the test set (F1 0.705, against 0.439
   dovish and 0.410 hawkish).
3. The `weave.Evaluation` macro-F1 for the baseline (0.5180) equals the direct
   sklearn result in the "Problem Definition" section (0.5180), which confirms
   that `MacroF1Scorer` and the Weave wrapper do not change the result.
4. The zero-shot model scores below the baseline (macro-F1 0.344). It beats the
   baseline on dovish sentences only (F1 0.478 against 0.439) and has F1 0.161
   on neutral. Its label descriptions were not tuned, since that would mean
   tuning on the test set.
5. Tone and yields: the statement tone is the share of hawkish sentences minus
   the share of dovish sentences (84 statements, 2,276 sentences). Correlating
   the change in tone between consecutive statements with the 2-year yield
   change on the announcement day (83 pairs, 10,000 bootstrap resamples):

   | Tone from | Spearman rho | 95% bootstrap CI |
   | :-------- | -----------: | :--------------- |
   | Baseline | 0.271 | [0.067, 0.458] |
   | FOMC-RoBERTa | 0.150 | [-0.076, 0.360] |

   - Both correlations are weak and positive: a more hawkish change in tone goes
     with a slightly larger rise in the 2-year yield
   - The difference (RoBERTa minus baseline) is -0.121, with a 95% CI of
     [-0.370, 0.127], which includes 0. The better sentence classifier does not
     give a measurably stronger link to yields
   - With 83 announcements, the intervals are wide. A correlation also does not
     show that the statement caused the yield move, since other news on the
     same day can move yields
   - The output saved by PR #888 showed a baseline rho of 0.218 (CI [0.012,
     0.412]) and a difference of -0.068. The clean run reproduces every other
     number exactly (the tone tables, the RoBERTa rho and CI, and all test
     metrics), so the baseline predictions on some statement sentences must
     have differed in that session, most likely from earlier kernel state. The
     clean-run values are the reproducible ones, and the conclusion is the same
6. The fitted line of the yield change on the RoBERTa tone change has slope
   12.3 bp per unit of tone change and intercept -2.2 bp (section "Visualize and
   Report").
7. Latency needs serial execution to be meaningful. With Weave's default of 20
   parallel rows, the zero-shot model reported 10.7 s per sentence on a 30-row
   test, because rows waited on the model lock. With `WEAVE_PARALLELISM=1` the
   latency reflects the model.
8. Data coverage: 85 statements were found for 2015–2024. One was excluded:
   2020-03-31, which announces the FIMA Repo Facility and is not a policy
   statement. That leaves 84.
9. 83 of the 84 announcements have a same-day yield. The exception is 2020-03-15,
   a Sunday, which uses the 2020-03-16 close (`same_day_yield = False`).
10. Over the 84 announcements, the 2-year yield change has mean -2.23 bp,
    standard deviation 7.33 bp, and range -27 bp to +11 bp. Evidence:
    `data/processed/fomc_treasury_aligned_2015_2024.csv`.
11. A statement ingestion bug only showed on a clean machine: all 85 downloads
    failed because a function was missing from the committed notebook, while a
    local cache hid the problem. After the fix, a run from an empty statement
    cache on 2026-11-02 loaded 85 statements with 0 failures.
12. The toy model in `weave.API.ipynb` goes from accuracy 0.833 (v1) to 1.000
    (v2). The v2 keywords were chosen by looking at the same 12 sentences, so
    this score shows how versions are compared and says nothing about new text.
13. Access to the official FOMC-RoBERTa repo is gated and approved by hand.
    Approval for one team member was still pending on 2026-12-02, five weeks
    after the request. The instructor approved a public copy,
    `tim9510019/FOMC-RoBERTa`, on issue #657, and `FomcRobertaModel` now falls
    back to it when the official repo is not readable. Weave records the
    `model_name` in every trace, so each result shows which copy produced it.
    On all 496 test sentences, the public copy reproduces the official run
    exactly (macro-F1 0.6954, accuracy 0.7157, and the same per-class F1), which
    indicates that the weights are the same.

### Reproducing the Results

- **Environment**: Python 3.12, `weave` 0.54.0, `transformers` 5.21.0, `torch`
  2.14.1 (CPU), `scikit-learn` 1.9.1; full list in `docker_build.version.log`
- **Baseline**: TF-IDF with unigrams and bigrams, `max_features=10000`; logistic
  regression with `C=1.0`, `max_iter=1000`, `random_state=42`
- **FOMC-RoBERTa**: `gtfintechlab/FOMC-RoBERTa` with access, otherwise the public
  copy `tim9510019/FOMC-RoBERTa`
- **Zero-shot**: `facebook/bart-large-mnli`, with the label descriptions and
  hypothesis template in `ZeroShotModel`
- **Commands**: `./docker_build.sh`, `./docker_jupyter.sh`, then **Run All Cells**
  in `weave.example.ipynb`. The first run downloads about 3 GB of models. A
  full run took 28 minutes on a MacBook Air (Docker with 4 CPUs), most of it
  in the zero-shot evaluation.

## Next

1. Check the FOMC-RoBERTa model card, once readable, for the data it was trained
   on. If it saw the test sentences, its test score is optimistic
2. Possible extension suggested by the instructor: use the market reaction to
   each statement as a signal to supervise the tone model

## History

| Date | Done |
| :--- | :--- |
| 2026-10-21 | Project skeleton and Weave dependencies. PR #710 merged. |
| 2026-10-23 | Data ingestion and caching. PR #732 merged. |
| 2026-10-27 | Fixed the merge conflict on PR #736. Found the statement ingestion bug. Traced the three models and evaluated baseline and zero-shot. Wrote `weave.API.ipynb` and the README. Removed the unused template files. Requested FOMC-RoBERTa access. |
| 2026-10-28 | Problem definition, baseline, tone definition, and the ingestion fix. PR #736 merged. |
| 2026-11-02 | Merged `master` into `..._Project1_2`. Verified the ingestion fix from an empty cache. Copied the fix to `weave.example.py`, which had only been applied to the `.ipynb`. Created this log and the Google Doc. |
| 2026-11-07 | Tracing, evaluation, `weave.API.ipynb`, README, and this log. PR #837 merged. The instructor approved the public FOMC-RoBERTa copy. |
| 2026-11-10 | Tone and yield analysis and the tone against yield plot, with FOMC-RoBERTa evaluated on the official weights. PR #888 merged. |
| 2026-11-20 | "Learn W&B Weave in 60 Minutes" tutorial and blog post. PR #961 merged. |
| 2026-12-02 | `FomcRobertaModel` falls back to the approved public copy when the official repo is not readable. Synced `weave.example.py` with the `.ipynb`, which PR #888 had changed alone. Re-ran the whole notebook from a fresh kernel (28 minutes, no errors) and saved its outputs. Updated this log with the final results and linked the Google Doc. |
