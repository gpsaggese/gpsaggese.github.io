# Seller speed for full-length answers

- Run: 2026-12-28
- Model: `meta-llama/llama-3.3-70b-instruct`
- Calls per seller: 30, three at a time, `max_tokens=256`, one short prompt asking
  for about 400 words, so every answer reached the 256-token limit
- Pinned with `provider.only=[tag]` and `allow_fallbacks=false`
- Total cost: $0.0154

| Seller | Tag | OK/calls | p50 s | p95 s | Slowest s | Listed before, s |
|---|---|---|---|---|---|---|
| Groq | `groq` | 30/30 | 1.09 | 1.37 | 3.05 | 0.57 |
| CoreWeave | `coreweave/fp16` | 30/30 | 2.98 | 3.93 | 4.63 | 0.26 |
| DeepInfra | `deepinfra/turbo` | 30/30 | 9.78 | 17.04 | 19.55 | 1.04 |

Answers that arrived within a buyer's limit:

| Limit | Groq | CoreWeave | DeepInfra |
|---|---|---|---|
| 2 s | 29/30 | 0/30 | 0/30 |
| 5 s | 30/30 | 30/30 | 0/30 |
| 20 s | 30/30 | 30/30 | 30/30 |

## Why the earlier figures were too low

`openrouter_spike.md` stopped answers at 16 tokens. Buyers may ask for 256. In a
live contract with a 5-second limit, DeepInfra answered all 30 requests of about
210 tokens but none in time, and failed. All 10 hidden questions were correct.

## Limits of this measurement

- One short run at one time of day
- DeepInfra varies most. One answer took 26 s in the live contract
- Together and Novita did not offer the model on OpenRouter on this date, so their
  seed values still come from 16-token answers. They get no ask while they are
  missing from the catalog. Measure them before relying on their speed
- One speed per seller describes a full-length answer. DeepInfra answers short
  requests in under a second, but a buyer with a 5 s limit is no longer matched
  with it
