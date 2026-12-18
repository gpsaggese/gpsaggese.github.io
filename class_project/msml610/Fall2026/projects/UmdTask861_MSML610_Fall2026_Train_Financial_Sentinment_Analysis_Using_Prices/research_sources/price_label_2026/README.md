# Scripts of the 2026 price-label study

Run in this order. Data is written to `$NEWS_ALPHA_DATA`, by default
`~/QuantLocal/news_alpha_data`.

| Step | Script | Output |
| --- | --- | --- |
| 1 | `fetch.py news`, `fetch.py bars` | Articles and daily prices, needs Alpaca keys |
| 2 | `build_events.py` | One row per company and session |
| 3 | `embed.py` | MiniLM vectors |
| 4 | `score_finbert.py` | FinBERT probabilities for the latest headline |
| 5 | `score_dictionary.py` | Loughran-McDonald score, needs the word list |
| 6 | `study.py` | Model comparison |
| 7 | `attribution.py` | Move attribution and the blind review sheet |
| 8 | `score_review.py` | Scores the completed review sheet |
| 9 | `export_results.py <project dir>` | Derived files in `data/` |
