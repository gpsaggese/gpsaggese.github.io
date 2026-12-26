# GeoEnergy video recording plan — 12–16 minutes

Start only after confirming your current branch and the local data/ and results/v64/ files. Use the course-required 10–20 minute duration. Record the original project, not a new experiment.

| Time | Screen | Explain |
|---|---|---|
| 0:00–0:30 | README | Your name, UID, title, research project type, and the question: whether frozen CLIP news representations improve WTI/Henry Hub next-day returns beyond prices. Brent and longer horizons are extensions. |
| 0:30–0:55 | PR and file list | Show clip.API.ipynb/.py, clip.example.ipynb/.py, clip_utils.py, Dockerfile, scripts, tests, paper, blog, experiments, and demo notebooks. |
| 0:55–1:30 | Terminal | Show successful Docker build/run; if official docker_jupyter.sh reports missing university helpers, explain direct launcher workaround. |
| 1:30–4:00 | clip.API.ipynb | Run tokenization, 768-dimensional embedding, similarity, prompt features and pooling. Explain frozen weights; semantic similarity does not necessarily imply a price direction. Show appended recorded-model bridge. |
| 4:00–7:00 | clip.example.ipynb | Run bounded WTI tutorial with prepared data and cached model. Show price baselines, shuffled semantic control, R²/direction, bootstrap gain, cumulative squared error and largest predicted moves. Show the Henry Hub version or saved executed notebook. |
| 7:00–11:00 | demo/GeoEnergy_Research_Journey.ipynb | Run the archive-only cells. Numerical transformer table; CLIP/CrudeBERT; separate FinBERT/STL comparison; Qwen and design iterations; final verification; paired forest/control plots. Comparisons are within each protocol, not a cross-split leaderboard. |
| 11:00–13:00 | Final replay plots | Show Brent and WTI 126-session and Henry Hub 252-session plots; actual FRED/EIA spot quotes and numerical vs CLIP forecasts. Explain cumulative errors and realized-move subgroup. These are historical forecasts, not live predictions. |
| 13:00–15:00 | README, paper, blog | Show readable documentation, method/architecture, complete quantitative results, limitations and future work. |

## Key result sentences
- One-day gains were essentially zero. That is consistent with the original assignment's explicit warning that daily returns are difficult to predict.
- Selected exploratory longer horizons: Brent at 126 sessions 13.24%, WTI at 126 sessions 9.87%, Henry Hub combined-news at 252 sessions 11.88% improvement vs the same numerical baseline. The annual interval is unavailable.
- The strongest finding is not that news must always help, but that gated residual learning can help on selected assets/horizons while retaining a numerical fallback. The combined model sometimes performs worse, and repeated examination of the test years limits conclusions.
- At 21 sessions the CLIP-plus-counts arm improves relative to counts-only by 0.70% for Brent and 0.73% for WTI, but that does not establish a substantial gain over V9.
- Large-move groups are retrospective and conditional on future realized returns; the diagnostic is not a deployable event detector.
- Do not claim SOTA, causal headline attribution, or external forecast superiority. An external commodity chart may illustrate the historical market context, but the benchmark is matched realized FRED/EIA spot quotes, not an unmatched live chart.

## Before recording
- Rerun the new research notebook and the two appended API cells using the Docker command in the README.
- Keep the prior executed WTI and HenryHub example notebooks ready in .cache/demo_runs/ in case the full example is too slow.
- Use the same Docker image and notebook cache already tested. No GPU or new dataset downloads are needed for this recording.
- If the paper has been updated in a separate editor, merge paper/v64_results_addendum.tex into the Results section rather than replacing the paper. The Markdown counterpart provides the table for manual editing.
- Do not include raw private news corpora, credentials, ZIP files or cache directories in the PR.
