# Architecture

The system builds a knowledge base from decision records and code at a pinned
commit, then uses it to answer developer questions.

Read each diagram from top to bottom. **Solid arrows show the next processing
step or its output. Dashed arrows show supporting data read by a step.** Arrow
labels name the data or the condition that selects a branch. Separate diagrams
keep build dependencies, question routing, and verification paths easy to follow.

## Overview

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 45, "rankSpacing": 65}, "themeVariables": {"lineColor": "#475569"}}}%%
flowchart TB
    repo["Repository at a pinned commit"]
    build["Build knowledge base<br/>Records, links, graph, scores, search index"]
    question["Developer question<br/>CLI or local web UI"]
    pipeline["Route, retrieve, and answer"]
    outcome["Cited answer with warnings<br/>or abstention"]

    repo -->|"Repository contents and history"| build
    question -->|"Question text"| pipeline
    build -.->|"Stored evidence"| pipeline
    pipeline -->|"Result"| outcome
    linkStyle default stroke:#475569,stroke-width:2px;
```

## Build pipeline

PR 2 provides extraction, code linking, the decision graph, and scores. PR 3 adds
the search index and explanations. The first view shows how the shared artifacts
are created; the second shows the independent consumers of those artifacts.

### Extract and link

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 45, "rankSpacing": 65}, "themeVariables": {"lineColor": "#475569"}}}%%
flowchart TB
    repo["eclipse-edc/Connector<br/>10 selected ADRs at one commit"]
    git["GitStore<br/>Read git objects without checkout"]
    parser["Parse ADRs<br/>Titles, sections, references, rule-based relations"]
    relations["Merge replacement relations<br/>Optional model extraction with validated evidence"]
    records["Decision records<br/>records.json"]
    linker["Link decisions to code<br/>Mentions and ADR commit signals"]
    artifacts["Shared artifacts<br/>Records, code links, decision graph"]

    repo -->|"Pinned files and history"| git
    git -->|"ADR text"| parser
    parser -->|"Parsed records"| relations
    relations -->|"Records with replacement edges"| records
    records -->|"Record text and identifiers"| linker
    git -.->|"Code paths and commit signals"| linker
    linker -->|"Governs links joined with record relations"| artifacts
    linkStyle default stroke:#475569,stroke-width:2px;
```

### Score, index, and explain

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 45, "rankSpacing": 65}, "themeVariables": {"lineColor": "#475569"}}}%%
flowchart TB
    artifacts["Shared records, links, and graph"]
    gitData["GitStore<br/>Source files and history"]
    score["Score staleness<br/>Rank documentation gaps"]
    index["Chunk and index<br/>ADR fields, whole ADRs, code, README"]
    explain["Build decision explanations<br/>Model or template fallback"]

    artifacts -->|"Linked files and coverage"| score
    artifacts -->|"ADR text"| index
    artifacts -->|"Decision context"| explain
    gitData -.->|"History and Java complexity"| score
    gitData -.->|"Code and README text"| index
    score -->|"Scores and warnings"| explain
    linkStyle default stroke:#475569,stroke-width:2px;
```

- Staleness is later code commits divided by one plus later ADR edits.
- Gap ranking uses complexity multiplied by one minus coverage.
- Search combines BM25 with embeddings using Chroma or a NumPy fallback.
- Without an API key, relation extraction uses rules, search uses BM25, and
  explanations use templates.
- Generated knowledge base files are stored in `data/`; the clone, embeddings,
  search caches, and model responses are stored in `.cache/`.

## Question pipeline

### Route and retrieve

Graph questions return structured results directly. ADR and code questions
continue into the answer-generation diagram below.

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 45, "rankSpacing": 65}, "themeVariables": {"lineColor": "#475569"}}}%%
flowchart TB
    question["Developer question"]
    router{"Choose route<br/>Model with rule fallback"}
    lookup["Exact graph lookup<br/>Relations, governing decisions, scores"]
    adr["ADR search<br/>Top 8; rationale boost for design intent"]
    code["Code search<br/>Top 6; governing ADR fields"]
    direct["Return structured answer<br/>Citations and warnings"]
    evidence["Retrieved evidence<br/>Continue to answer generation"]

    question -->|"Question text"| router
    router -->|"Relations or lists"| lookup
    router -->|"Why or intent"| adr
    router -->|"Where or how"| code
    lookup -->|"Matching graph facts"| direct
    adr -->|"Ranked ADR passages"| evidence
    code -->|"Ranked code and ADR passages"| evidence
    linkStyle default stroke:#475569,stroke-width:2px;
```

Graph lookups read the decision graph and staleness scores. ADR and code search
read the hybrid index. These dependencies are described here to avoid additional
arrows crossing the routing branches.

### Generate and verify

This view shows B4. B0–B3 return generated answers without the verification step.

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 45, "rankSpacing": 65}, "themeVariables": {"lineColor": "#475569"}}}%%
flowchart TB
    evidence["Retrieved evidence"]
    expand["Expand context<br/>Linked code, replacement chains, warnings"]
    generate["Generate answer<br/>Cite source IDs"]
    rationale{"Model reports<br/>recorded rationale?"}
    verify["Verify cited claims<br/>Source in context and NLI support"]
    supported{"Supported claims remain?"}
    answer["Return supported answer<br/>Citations and warnings"]
    abstain["Abstain<br/>List sources checked"]

    evidence -->|"Selected passages"| expand
    expand -->|"Evidence within token budget"| generate
    generate -->|"Candidate answer"| rationale
    rationale -->|"Yes"| verify
    rationale -->|"No recorded rationale"| abstain
    verify -->|"Remove unsupported claims"| supported
    supported -->|"Yes"| answer
    supported -->|"No"| abstain
    linkStyle default stroke:#475569,stroke-width:2px;
```

Context expansion reads the graph and staleness scores. Defaults are a
6,000-token context budget, three replacement-chain hops, and an NLI threshold
of 0.5. An optional plain-language summary follows a successful answer. The UI
also provides pipeline traces, source excerpts, term definitions, and a verifier
threshold slider.

## Evaluation

Configurations add capabilities cumulatively. Each configuration answers the
same evaluation questions independently.

| Configuration | Added capability |
| :--- | :--- |
| B0 | README and code RAG |
| B1 | Whole ADR documents |
| B2 | Routing and linked code |
| B3 | Replacement chains, warnings, and rationale boost |
| B4 | Citation verification |

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 45, "rankSpacing": 65}, "themeVariables": {"lineColor": "#475569"}}}%%
flowchart TB
    questions["Gold questions"]
    configs["Selected configurations<br/>B0, B1, B2, B3, B4"]
    run["Run each configuration independently"]
    answers["Answers and grading sheets"]
    labels["Gold labels<br/>Extraction, linking, QA, routing, intent, relations"]
    metrics["Compute metrics<br/>Precision, recall, rubric scores, abstention, accuracy"]
    reports["Evaluation reports<br/>eval/ and UI comparisons"]

    questions -->|"Shared question set"| run
    configs -.->|"Feature settings for each run"| run
    run -->|"Per-configuration results"| answers
    answers -->|"Predictions and grades"| metrics
    labels -.->|"Reference answers and annotations"| metrics
    metrics -->|"Aggregated results"| reports
    linkStyle default stroke:#475569,stroke-width:2px;
```

Gold labels in `specs/gold/` are drafts awaiting a second reviewer. Existing
artifacts in `eval/` include prior runs and the historical verifier snapshot.
See [the evaluation spec](../specs/05-evaluation.md).

## Implementation references

| Area | Modules |
| :--- | :------ |
| Repository access and offline build | `gitstore.py`, `parser.py`, `relations.py`, `linker.py`, `graph.py`, `staleness.py`, `gaps.py`, `offline.py` |
| Search and routing | `index.py`, `retrieve.py`, `router.py`, `model_router.py`, `graph_lookups.py` |
| Answers and explanations | `expand.py`, `answer.py`, `verify.py`, `plain.py`, `explain.py`, `llm.py` |
| Interface and evaluation | `cli.py`, `ui.py`, `static/`, `evaluate.py`, `eval_routing.py` |

Module paths are relative to `src/adrqa/`. See also the
[online pipeline spec](../specs/04-online-pipeline.md) and
[UI spec](../specs/07-ui.md).
