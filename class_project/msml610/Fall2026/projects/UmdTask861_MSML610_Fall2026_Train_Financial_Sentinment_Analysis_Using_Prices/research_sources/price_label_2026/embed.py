#!/usr/bin/env python3
"""Encode each event's news text into a semantic vector (cached).

Model: sentence-transformers/all-MiniLM-L6-v2 (384-d).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA = Path(
    os.getenv("NEWS_ALPHA_DATA", Path.home() / "QuantLocal" / "news_alpha_data")
)
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main(events="events.parquet", out_name="emb.npy"):
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(12)
    df = pd.read_parquet(DATA / events, columns=["symbol", "session", "text"])
    out = DATA / out_name
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = (
        160 if "headline" not in events and "fnspid" not in events else 64
    )
    codes, texts = pd.factorize(df.text)  # encode each distinct text once
    texts = list(texts)
    vecs = []
    step = 4096
    for i in range(0, len(texts), step):
        vecs.append(
            model.encode(
                texts[i : i + step],
                batch_size=128,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        )
        print(
            f"{min(i + step, len(texts))}/{len(texts)} distinct texts",
            flush=True,
        )
    np.save(out, np.vstack(vecs)[codes])
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) > 2 else main()
