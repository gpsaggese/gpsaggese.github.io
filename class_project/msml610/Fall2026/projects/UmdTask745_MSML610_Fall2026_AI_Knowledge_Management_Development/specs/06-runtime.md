# 06. Runtime

**Status:** draft for review.

## Environment

- Windows 11, Python 3.13, CPU only (no GPU found), 15.6 GB RAM.
- C: has about 9 GB free, so the Hugging Face cache goes on D:.
- Docker and the course template layout come after the prototype. Moving into them needs the no-checkout rule to still hold.

## Dependencies

Already installed: `markdown-it-py`, `networkx`, `torch`, `openai`, `tiktoken`, `python-dotenv`, `pandas`, `scikit-learn`, `pytest`, `jsonschema`.

To install in a virtual environment:

| Package | Used for | Fallback |
|---|---|---|
| `chromadb` | Vector store | NumPy cosine, if it fails on Python 3.13 |
| `rank_bm25` | BM25 | |
| `lizard` | Complexity | |
| `transformers` | Running the NLI model | |

The NLI model `cross-encoder/nli-MiniLM2-L6-H768` is a small one-time download, and I confirmed it is reachable.

## Configuration

**Your step before the build:** create `prototype/.env` with the values below. Please do not paste the key into chat. The build adds `.env` to `.gitignore`, and nothing logs it.

```
OPENAI_API_KEY=<your key>
OPENAI_CHAT_MODEL=gpt-5.6-terra
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
OPENAI_BASE_URL=https://us.api.openai.com/v1
HF_HOME=D:/hf-cache
STALE_WARN_THRESHOLD=15
NLI_THRESHOLD=0.5
```

`python -m adrqa doctor` confirms the key works without printing it, lists the chat models it can use, and checks the clone and dependencies. We pick the chat model from that list, so the spec does not assume one that may not be available.

**Data sent to OpenAI:** public, Apache-2.0 record text and code, plus your questions. Nothing else.

## Caching

All in `prototype/.cache/`:

- Embeddings by content hash, and chat responses by a hash of the model and prompt.
- Re-running `eval` costs nothing unless a prompt or the model changes.

## Cost estimate

Estimates only. **Check OpenAI's current prices**, since these are from memory.

| Step | Volume | Rough cost |
|---|---|---|
| Embeddings, once | About 1.3M tokens | A few cents |
| Answers, one full `eval` | 16 questions × 5 configs = 80 calls, up to 6,000 tokens each | Under $1 with a small model |

## Commands

```bash
python -m adrqa doctor
```

```bash
python -m adrqa build
```

```bash
python -m adrqa ask "Why was the Atomikos transaction extension removed?" --config B4
```

```bash
python -m adrqa eval
```

```bash
python -m adrqa explain
```

```bash
python -m adrqa ui
```

```bash
pytest prototype/tests
```

## Layout

```
prototype/
  .env                 your key, never shared
  .env.example
  .gitignore           .env, .cache/, data/
  requirements.txt
  README.md
  specs/               these documents, gold labels, tools
  src/adrqa/
    config.py          settings and B0-B4 flags
    gitstore.py        all reads from git objects
    parser.py  linker.py  graph.py  index.py  staleness.py  gaps.py
    router.py  retrieve.py  expand.py  answer.py  verify.py
    evaluate.py  cli.py
  tests/
  data/                generated: records, links, graph, staleness, gap report
  eval/                generated: results and grading sheets
  .cache/              the clone, index, embeddings and LLM responses
```

## Test plan

| Level | What | Needs a key? |
|---|---|---|
| Unit | Parser, linker rules, staleness (including null), router, fusion, expansion, verifier with fake NLI | No |
| Integration | `build` output against `corpus_measurements.json`; `ask` with a mocked LLM | No |
| End to end | Real `ask` on one question per type, then the full `eval` | Yes |

## Build order, once these specs are approved

1. Environment, `gitstore`, `doctor`.
2. Parser, linker, graph, staleness and gaps. Compare with `01-corpus.md`.
3. Index, retrieval and router. Check retrieval before paying for answers.
4. Expansion, answer and verifier.
5. Evaluation and results.

Blockers come back to you as questions.
