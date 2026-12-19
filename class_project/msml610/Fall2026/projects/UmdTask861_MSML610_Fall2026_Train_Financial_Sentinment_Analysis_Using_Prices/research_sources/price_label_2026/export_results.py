"""Export compact derived results for the course package: ranks and daily counts only, no text and no prices."""

import json, shutil, sys
from pathlib import Path
import pandas as pd

here = Path(__file__).parent
out = Path(sys.argv[1]) / "data"
t = pd.read_parquet(here / "test_predictions.parquet")
cols = [
    "gap_ex",
    "o1_ex",
    "ridge_gap_ex",
    "ridge_o1_ex",
    "ridge_unseen_gap_ex",
    "firm_gap_ex",
    "finbert_headline",
    "lm",
    "ret1",
    "ret5",
]
r = t[["symbol", "session"]].copy()
r[[c + "_rank" for c in cols]] = t.groupby("session")[cols].rank()
r.sort_values(["session", "symbol"]).to_csv(
    out / "price_label_test_ranks.csv.gz",
    index=False,
    compression={"method": "gzip", "mtime": 0},
)
u = pd.read_parquet(here / "attribution_panel.parquet")
u = u[u.date >= "2026-07-01"]
z = u.z.abs()
g = pd.DataFrame({"session": u.date, "stock_days": 1})
for name, m in {"large": z >= 3, "calm": z < 1}.items():
    g[name] = m
    g[name + "_with_news"] = m & u.news
    g[name + "_flagged"] = m & u.flag.fillna(False).astype(bool)
g.groupby("session").sum().astype(int).to_csv(
    out / "attribution_daily_counts.csv"
)
shutil.copy(here / "study_results.json", out / "price_label_study.json")
shutil.copy(here / "attribution_results.json", out / "attribution_study.json")
for f in ("price_label_test_ranks.csv.gz", "attribution_daily_counts.csv"):
    print(f, (out / f).stat().st_size)
