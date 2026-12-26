import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_utils as r

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
RAG = f"{OUT}/rag"

chunks = pd.read_json(f"{RAG}/chunks.jsonl", lines=True)
retriever = r.Retriever(chunks)
retriever.save_embeddings(f"{RAG}/embeddings.npy")
print("indexed", len(chunks), "chunks", flush=True)
rate, detail = r.retrieval_hit_rate(retriever)
detail.to_csv(f"{RAG}/retrieval_check.csv", index=False)
print("retrieval hit rate at 5:", round(rate, 3), flush=True)
print(
    detail[["hit", "expected", "query", "top1"]].to_string(index=False),
    flush=True,
)
