# What Does "$10 of Inference" Mean? (Issue #1254)

- Status: proposed in `D41` of `03-decisions.md`
- Date: 2026-12-25, results added 2026-12-26. Sources were read directly; provider
  prices are a snapshot from 2026-12-25

## Recommendation

**Compare models by equivalent tasks: how many tasks a model gets right for $10.** The $10
is the buyer's maximum budget.

| Option in the issue | Works across models? | Why |
|---|---|---|
| $10 of tokens | No | Models use different numbers of tokens for the same job |
| $10 of "equivalent tasks" | **Yes, best fit** | Every model gets the same tasks, and token use is already in the cost |
| $10 of "virtual" tokens | Partly | Needs an efficiency score per model, which changes with the tasks tested |

**For now, use $10 of provider inference and count API tokens, without normalizing.**

- **Why this is enough**: every MVP seller serves Llama 3.3 70B, so there are no different
  models to compare
- **Money**: each request draws down the $10 by what it costs, as OpenRouter does
- **Usage**: record input and output tokens as reported by the provider, separately, because
  they have different prices
- **Quantity in a contract**: keep the proposed task from D19 (one completion, at most 1,000
  input and 256 output tokens)

**When to switch**: when sellers can offer a second model.

## Decisions

| Question | Decision |
|---|---|
| Unit for comparing models | Quality-adjusted tasks per $10 |
| Data source | Artificial Analysis (AA) free API: Intelligence Index and cost per task |
| Minimum quality | The buyer chooses it, as with the paper's capability tiers. The script's default is an index of 40, which is a judgment call, not a result from the data |
| MVP | Count API tokens, because every seller serves the same model |
| Contract unit | Still the D19 task. AA's tasks are far larger, so they only compare models |
| Llama models, which AA does not score | Test them ourselves when a second model is offered |
| Use of AA's data | Internal only, with attribution. Showing it to customers needs a paid plan |

## Result on Real Data

Run on 2026-12-26 with `scripts/aa_tasks_per_budget.py --min_index 0`
(source: [Artificial Analysis](https://artificialanalysis.ai), Intelligence Index v5.1):

```text
quality-adjusted tasks = 10 / cost_per_task * intelligence_index / 100
```

- 108 of 828 listed models have a score, a cost per task and token prices
- **Cheaper tokens are the worse value in 31% of model pairs** (1,664 of 5,352). With one model
  per lab, the figure is 29% (66 of 229). "Value" here means this measure
- **The minimum quality decides the winner.** Without one, a model scoring 9 out of 100 ranks
  first because it is very cheap. The winner changes again at minimums of 20, 40 and 50

The index is a weighted score, not the share of tasks answered correctly, so this is a proxy.
Per-model results are not in git because of AA's free-tier terms.

## How To Compute It

These are the steps from scratch. The result above reuses Artificial Analysis's published
scores and costs instead of running our own benchmark.

1. Pick a fixed set of tasks with known answers, and record its name and version
2. Run the same tasks through each model
3. Add up the cost: input and output tokens, each times its price
4. Count the correct answers
5. Drop any model below a minimum accuracy, so a cheap but bad model cannot win
6. Compute the result:

```text
correct tasks per $10 = 10 * correct answers / total cost in dollars
```

Example with invented numbers, 100 tasks each and a minimum accuracy of 80%:

| | Model A | Model B |
|---|---|---|
| Tokens used | 100,000 | 500,000 |
| Average price per 1M tokens | $10 | $3 |
| Total cost | $1.00 | $1.50 |
| Correct answers | 80 | 90 |
| **Correct tasks per $10** | **800** | **600** |

Model B's tokens are cheaper, but it uses five times as many, so A gives more for $10. A's
tokens never have to be converted into B's.

This is the inverse of the cost per correct answer in
[Cost-of-Pass](https://arxiv.org/html/2504.13359v2). It fits Noesis: the checker already
scores known-answer questions, and #645 already plans to report cost per correct task.

**Limits**

- The result holds only for the chosen tasks, which sellers could target. Different types of
  task probably need separate scores
- It assumes a wrong answer can be noticed and retried at no extra cost
- It should compare models **within** a capability tier. The tier stays a separate contract
  term, as in the paper
- The scores we would reuse do not cover our models. Artificial Analysis shows "N/A" for both
  the Intelligence Index and cost per task on
  [Llama 3.3 70B](https://artificialanalysis.ai/models/llama-3-3-instruct-70b) and
  [Llama 3.1 8B](https://artificialanalysis.ai/models/llama-3-1-instruct-8b), so we would
  have to run the tasks ourselves. Its website does show a newer Progress Index for both, but we did not find that field in its API reference

## $10 Is a Budget, Not a Quantity

The same $10 buys very different amounts of the *same* model, at OpenRouter
[list prices](https://openrouter.ai/api/v1/models/meta-llama/llama-3.3-70b-instruct/endpoints)
and full-size tasks:

| Provider | Input / output, $ per 1M tokens | Cost per task | Tasks for $10 |
|---|---|---|---|
| DeepInfra | 0.10 / 0.32 | $0.00018 | about 55,000 |
| Parasail | 0.22 / 0.50 | $0.00035 | about 28,700 |
| Groq | 0.59 / 0.79 | $0.00079 | about 12,600 |
| CoreWeave | 0.71 / 0.71 | $0.00089 | about 11,200 |

Cost per task = (1,000 × input price + 256 × output price) / 1,000,000. That fivefold gap is
what the auction should compete on, so a contract needs a quantity as well as a price.

## State of the Art: Five Ways To Measure

| # | Measure | Who uses it | Good | Problem |
|---|---|---|---|---|
| 1 | **Dollars of provider usage** | [OpenRouter](https://openrouter.ai/docs/faq.md): prepaid credits, provider prices with no markup, 5.5% fee on card purchases | Simple, works today | Depends on the seller's price; says nothing about quality |
| 2 | **Raw tokens** | Standard API pricing | Reported by every API | Models [split text differently](https://artificialanalysis.ai/methodology) and use different numbers of tokens for the same job |
| 3 | **Weighted ("virtual") tokens** | [Azure](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/provisioned-throughput) converts output to input tokens, with rates per model. [GitHub Copilot](https://docs.github.com/en/copilot/reference/copilot-billing/request-based-billing-legacy/model-multipliers-for-annual-plans) used a multiplier per model | One unit across models | Measures resources used, not value. Someone must set the weights. GitHub moved to usage-based billing in June 2026 and keeps multipliers only for some older plans |
| 4 | **Cost per task, or per correct task** | [Artificial Analysis](https://artificialanalysis.ai/methodology) (cost per task); [Cost-of-Pass](https://arxiv.org/html/2504.13359v2) (cost per correct answer) | Closest to what a buyer wants | Depends on which tasks are chosen |
| 5 | **Tokens above a quality bar** | [Standard Inference Token](https://arxiv.org/html/2603.21690), a proposal for token futures: a token from any model that passes set benchmark scores | Easy to trade, like a grade of oil | All models above the bar count the same |

## What the Research Warns About

- **A lower token price can cost more.** Across 8 reasoning models and 12 tasks, the model
  with the lower listed price cost more in 32% of comparisons, mostly because models use
  very different numbers of thinking tokens and turns.
  ([Price Reversal](https://arxiv.org/html/2603.23971)) This matters less for Llama 3.3 70B,
  which is not a reasoning model
- **Benchmark weights are fragile.** In one price index, removing six benchmarks with signs
  of contamination left the model ranking almost unchanged, but greatly changed the
  estimated rate of price decline under two of three methods.
  ([Price of Intelligence](https://arxiv.org/html/2608.29843)) Benchmarks may be good
  enough to *rank* models into tiers, but not to set exact exchange rates
- **Benchmarks change.** Artificial Analysis is now on
  [version 5.1.1](https://artificialanalysis.ai/methodology/intelligence-benchmarking), so
  any contract using it must name the version

## Not Verified

- The from-scratch method has not been run. Only the version based on AA's data has
- Whether 40 is the right default minimum
- Whether an older Artificial Analysis index version has scores for the Llama models
- Azure's per-model conversion rates: the page describes the method; the rates were not read
- The Standard Inference Token paper is a theoretical proposal, not a working market
