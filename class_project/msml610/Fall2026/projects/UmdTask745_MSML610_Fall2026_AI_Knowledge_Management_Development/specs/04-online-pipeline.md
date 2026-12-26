# 04. Online pipeline

**Status:** draft for review. Lane 2 of `workflow.drawio`. Run by `python -m adrqa ask "<question>" --config B4`.

## 1. Query router (`router`, `o1`–`o4`)

Rules first, in this order. The first match wins.

| Rule | Route |
|---|---|
| The question contains a path or `*.java` in the graph, and asks which decisions or records apply | `graph` |
| Contains why, reason, rationale, trade-off, purpose, motivate, evolve; or the word decision or record | `adr` |
| Contains where, how, which class, which SPI, which interface, or a CamelCase identifier | `code` |
| None of the above | One cheap LLM call choosing `adr` or `code`, cached |

Design-intent questions go to `adr`, with Rationale weighted (see below).

The router reports how it chose: the rule and the words that fired it, or that it asked the LLM. Of the 16 test questions only S1 reaches the LLM fallback. This is shown in the UI.

## 2. Retrieval (`r1`, `r2`, `r3`, `x1`)

**`adr` route (`r1`):** embeddings and BM25, top 20 each, merged by reciprocal rank fusion (k = 60). Scores for Rationale chunks are multiplied by 1.2 when the question uses a design-intent word such as prioritise, trade-off, or preserve. Keep the top 8 chunks.

**`code` route (`r2`):** the same fusion over code chunks, top 6. For each resulting file:

1. Follow `governs` edges to find its records, and add their Decision and Rationale.
2. Run `git blame <SHA> -- <file>` over the chunk's lines, and add the most recent commit's subject as provenance. This is context only, and creates no links.

With `decision_aware` on, also add the top 3 record chunks. *Added during the build:* replacement code has no link to the record that named its predecessor (`ParticipantProfileService` has none to 2026-05-11), so `governs` alone never surfaces a record that has drifted, and T1 could not warn.

**`graph` route (`r3`):** a direct lookup of `governs` edges for the file or directory. Returns the records, sorted by date. No retrieval, no LLM and no verifier: the answer is the graph's content, so `claims` is empty.

## 3. Graph expansion (`expand`, `o5`–`o7`, `x2`, `x3`)

For each record in the results:

1. **Supersedes.** If a newer record supersedes it, add the newer record. With `partial` scope, keep both and add this note to the context: `Note: <newer> replaces this statement in <older>: "<statement>"`.
2. **References.** Add the Decision of any record it references, one hop only.
3. **Status.** Rank by status if present. On this corpus it does nothing.
4. **Linked files.** Add the top 3 linked files, by retrieval score, then by shortest path. Cap context at 6,000 tokens, dropping code first.
5. **Warnings.** Attach staleness warnings (rules in `03-offline-pipeline.md`).

Every record carries its date in the context, so the LLM can order events.

## 4. Answer (`llm`, `o8`)

Model from `OPENAI_CHAT_MODEL`, temperature 0, cached by a hash of the prompt and model. System prompt:

```
You answer questions about the design of a software repository using ONLY the sources below.
Each source starts with its ID in square brackets.

Rules:
- Put the IDs of supporting sources in square brackets at the end of each sentence.
- Each sentence makes one claim.
- If sources conflict, prefer the newer one and say that the older one was replaced.
- If a note says a statement was replaced, do not present that statement as current.
- If the sources do not contain the reason asked about, reply with exactly: NO_RECORDED_RATIONALE
- A source that merely mentions a technology does not explain why it was chosen.
```

Warnings are added by the system, after generation. The LLM never writes them, so it cannot leave them out. A warning is shown when its record is cited, when a superseded statement's newer or older record is cited, or (*added during the build*) when a passage from the top-ranked record names a dead identifier, even if uncited.

## 5. Verifier (`verify`, `vnote`, `o9`)

Applies only in config B4. For each sentence in the answer:

0. **What counts as the cited source.** The record's own text, in windows of 3 sentences, plus its title and date, which are also what the model was shown. The title and date are added as extra passages (the header alone, and the header with the first window), never prefixed to the existing ones. A prefix lowered some scores on the real evaluation, and an extra passage can only raise the best score, so nothing supported before can stop being supported. Without this, a sentence about a date or title could never pass.
1. **ID check.** Every cited ID must be in the context. A sentence with no citation fails, except a lead-in of up to two words such as "Yes.", which stays with the next claim (*added during the build*).
2. **Entailment.** Split the cited sources into windows of 3 sentences. Using `cross-encoder/nli-MiniLM2-L6-H768`, run each window as premise and the sentence (citations removed) as hypothesis. `entailment` is the highest score across windows.
3. A sentence is `supported` if the ID check passes and `entailment` ≥ `NLI_THRESHOLD` (default 0.3; the historical evaluation used 0.5).

The model runs locally on CPU. The label order is read from the model's config and never assumed.

## 5b. Plain words (optional, outside the evaluation)

Only when asked for (`ask(..., plain=True)`). One more LLM call rewrites the sentences that passed the checks for a reader who doesn't know the codebase. It sees only those sentences, the question and glossary definitions for the terms in them. A lexical guard flags any number, acronym or name it adds. The evaluation never asks for it, so B0 to B4 results don't change. See `07-ui.md`.

## 6. Outcome (`ans`, `abst`, `o10`, `o11`)

| Situation | Outcome |
|---|---|
| The LLM returned `NO_RECORDED_RATIONALE` | `abstained` |
| B4, and no sentence is supported | `abstained` |
| B4, and some sentences are supported | `answered`, unsupported sentences removed and the removal noted |
| B0–B3 | `answered` as generated, except for an LLM `NO_RECORDED_RATIONALE` |

Abstention text, always with the sources checked:

```
No recorded rationale found.
Sources checked: <record and file IDs from the context>
```

## Example output (B4)

```
Yes. The participant context record said the store and service interfaces would not change, but this
statement was later superseded. [2026-09-22-per-participant-resource-ids]
Lookups now take the participant context id and the resource id.
[2026-09-22-per-participant-resource-ids]

⚠ 2025-08-26-participant-context: linked code changed in 63 commits since this record was written.
⚠ 2025-08-26-participant-context: names RemoteMessageDispatcher, which no longer exists.
```

## Known risks

- **The verifier can't check comparisons.** "The most recent decision is X" passes if X's date and title match, whether or not X is the newest. Questions about newest, oldest or counts need their own route, which doesn't exist yet.
- **The NLI model is small, and trained on everyday English.** It may reject correct paraphrases of technical text. The evaluation reports false abstentions and sweeps the threshold over cached answers (0.3, 0.5, 0.7).
- **Sentence-level claims** depend on the LLM following the one-claim format, so splitting is by sentence and malformed citations count as failures.

## Checks

Unit tests: router rules for all 16 gold questions, fusion on a toy example, expansion on the 09-22 → 08-26 edge, verifier with a fake NLI model, and abstention. Integration tests use a mocked LLM, so they need no key.
