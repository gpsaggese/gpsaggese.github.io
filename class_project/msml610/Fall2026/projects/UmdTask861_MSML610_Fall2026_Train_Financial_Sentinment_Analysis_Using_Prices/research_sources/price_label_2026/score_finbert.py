"""Score the latest headline of each event with FinBERT."""

import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

D = Path.home() / "QuantLocal/news_alpha_data"
O = Path(__file__).parent
torch.set_num_threads(6)
t = pd.read_parquet(D / "events.parquet", columns=["text"]).text
tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
m = AutoModelForSequenceClassification.from_pretrained(
    "ProsusAI/finbert"
).eval()
lab = [m.config.id2label[i].lower() for i in range(3)]
order = [lab.index(x) for x in ("positive", "negative", "neutral")]


def score(s, name, L):
    codes, u = pd.factorize(s)
    o = np.argsort([len(x) for x in u])
    P = np.zeros((len(u), 3), np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(o), 64):
            j = o[i : i + 64]
            P[j] = torch.softmax(
                m(
                    **tok(
                        [u[k] for k in j],
                        padding=True,
                        truncation=True,
                        max_length=L,
                        return_tensors="pt",
                    )
                ).logits,
                -1,
            ).numpy()[:, order]
            if i % 6400 == 0:
                print(name, i, len(u), round(time.time() - t0), "s", flush=True)
    np.save(O / f"finbert_{name}.npy", P[codes])
    print(name, "done", flush=True)


head = (
    t.str.split(" | ", regex=False)
    .str[-1]
    .str.split(". ", regex=False)
    .str[0]
    .str[:250]
)
print(
    head.head(5).tolist(),
    head.str.len().describe().round(0).to_dict(),
    flush=True,
)
score(head, "headline", 64)
