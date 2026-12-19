import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_utils as r

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
RAG = f"{OUT}/rag"
fetcher = r.PoliteFetcher(delay=1.0)

print("irs pages", r.fetch_irs(fetcher, RAG), flush=True)
for spec in r.CRAWL_SOURCES:
    print(
        spec["source"], "pages", r.crawl_source(spec, fetcher, RAG), flush=True
    )

pages = r.load_pages(RAG)
chunks = r.build_chunks(pages)
chunks.to_json(f"{RAG}/chunks.jsonl", orient="records", lines=True)
print("pages", len(pages), "chunks", len(chunks), flush=True)
print(
    chunks.groupby("source")
    .agg(
        chunks=("text", "size"),
        words=("text", lambda s: int(s.str.split().str.len().median())),
    )
    .to_string(),
    flush=True,
)
print(
    "time sensitive share", round(chunks["time_sensitive"].mean(), 3), flush=True
)
