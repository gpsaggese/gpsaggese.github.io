"""Loughran-McDonald tone per event: (positive - negative) / tokens, on the same text the other models read."""

import re
from pathlib import Path
import numpy as np, pandas as pd

O = Path(__file__).parent
d = pd.read_csv(
    O / "lm_pkg/x/pysentiment2/static/LM.csv", keep_default_na=False
)
P = set(d.Word[d.Positive.astype(int) > 0])
N = set(d.Word[d.Negative.astype(int) > 0])
t = pd.read_parquet(
    Path.home() / "QuantLocal/news_alpha_data/events.parquet", columns=["text"]
).text


def s(x):
    w = re.findall("[A-Z]{2,}", x.upper())
    return (sum(i in P for i in w) - sum(i in N for i in w)) / max(len(w), 1)


v = t.map(s).to_numpy(np.float32)
np.save(O / "lm.npy", v)
print(len(P), len(N), "no polarity hit", (v == 0).mean().round(3))
