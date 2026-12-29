# Noesis — Decisions

- Every non-obvious choice in the MVP, why it was made, and what else was
  considered. Newest at the bottom of each section
- Each PR adds its decisions here and links them in its description
- Requirements and plan: `04-plan.md`

## Measurement and Grading

### `D1` (Flag a violation only when the upper confidence bound misses the promise)

- **Decision**: a contract measure (latency reliability, canary accuracy) is a
  violation only if the one-sided 95% Wilson **upper** bound is below the promised
  level (exact Clopper–Pearson for small samples)
- **Why**: the null hypothesis is "seller is compliant"; rejecting it requires even
  the optimistic estimate to miss the promise. Exact binomial rates
  (`scripts/detection_math.py`):

  | Scenario | Flag if lower bound < promise (paper, `PR_S6`) | Flag if upper bound < promise |
  |---|---|---|
  | Healthy latency 0.97 vs promise 0.90, n=50 | 44% of contracts flagged | 0.002% |
  | Healthy canaries 0.98 vs promise 0.85, n=10 | 100% flagged | 0.003% |
  | Slowed seller, latency 0.20, n=50 | caught | caught 100% |
  | Weaker model, canary accuracy 0.5, n=10 | caught | caught 83% per contract |

- **Across contracts**: the same weaker model is caught in at least 97% of cases
  within two contracts
- **Alternatives**: the paper's lower-bound rule (punishes healthy sellers for
  noise); a raw threshold `r_hat < R_min` (`PR_S4`; same problem on small windows)
- **Status**: proposed to GP (changes paper Sec. 5 eq. `reliability_lower_bound`)

### `D2` (Score latency and quality separately)

- **Decision**: per contract, compute latency reliability over all requests and
  canary accuracy over canaries only; fail the contract if either is violated
- **Why**: with ~10% canaries, a single merged success rate dilutes quality
  failures. A swapped weaker model is caught on **2.6%** of contracts merged vs
  **83%** separated (`scripts/detection_math.py`)
- **Alternatives**: `PR_S4`'s merged indicator `capability_ok AND latency_ok`

### `D3` (Canaries come from Noesis's own prober, and are calibrated)

- **Decision**: Noesis injects known-answer questions under each contract; only
  questions every healthy provider gets right and the weaker 8B model mostly misses
  are kept. Calibration runs every candidate three times per target, requires 100%
  healthy-target accuracy and at most 60% weak-target accuracy, and activates a bank
  only when at least 150 candidate canaries survive
- **Why**: real buyers won't label their traffic; uncalibrated questions make the
  checker's own error rate unknown. Evidence: on 10/4 the 8B model answered an easy
  probe ("9.9 vs 9.11") correctly, so easy questions can't expose a model swap
- **Alternatives**: buyer-mixed canaries (PRD v0.1); LLM judge (later)

### `D28` (Canary schedules are secret, deterministic, and server-owned)

- **Decision**: derive balanced canary choices and times from an HMAC secret plus
  contract identity. Send only the ordinary prompt to the provider; keep canary ID,
  expected answer, grade, and grader version in Noesis-owned request evidence
- **Why**: deterministic schedules are reproducible and testable, while the secret
  prevents sellers from predicting which requests are probes. Server-only metadata
  prevents a provider from recognizing a canary from the request envelope
- **Alternatives**: fresh process-local randomness (hard to replay); public seeded
  schedules (predictable); marking probes in provider requests (easy to game)

### `D42` (Probe on buyer progress or elapsed time, whichever comes first)

- **Decision**: divide both the task count and the window into the same ten
  buckets. Reuse the secret HMAC position in each bucket. Round the task
  threshold up to the next admission. A 30-task contract gets one probe in
  each group of three tasks. The existing clock deadline remains a fallback.
- **Why**: only two of the first 30 live probes started before their buyer
  finished. A seller could recover before the clock-only checks reached it.
  The gateway now checks due slots after reserving a task and before dispatch.
  A burst cannot advance the admission counter past unobserved thresholds.
- **Concurrency**: serialize buyer admission and slot claims only. Reserve
  the probe's budget and snapshot the fault settings before enqueueing it.
  A shared dispatcher bounds concurrent probes from both entry points.
  Neither the admission lock nor a database transaction spans provider I/O.
- **Buyer hold**: before dispatch, a buyer call waits until its contract has no
  probe queued for a permit. It does not wait for probe answers or for other
  contracts. The hold ends after 5 seconds, so hung probes cannot block buyers;
  the gateway then logs a warning. The default limit is 32 concurrent probes.
  In an offline test with five buyers sending 30 calls each at once, a seller
  that cheated only during the burst passed 4 of 4 times with 8 permits and no
  hold. With both changes it failed 4 of 4 times, and no probe started late.
- **Recovery**: the unique contract/slot claim survives restart. The gateway
  tracks tasks, logs errors and drains the queue before closing resources.
  Ambiguous calls retain their holds. Finalization checks queued and running
  slots under the contract row lock and retries if evidence missed a result.
  A crash can leave slots unfinished, which would block finalization forever.
  The gateway worker fails slots that it does not own once they are 60 seconds
  past their call timeout. They count as internal failures, not against the
  seller.
- **Measurement**: store buyer handler entry to provider dispatch in
  `requests.gateway_wait_ms` and expose it in the protected pilot trace.
  This includes authentication, routing, admission and queueing overhead.
  `latency_ms` continues to measure the provider call. Historical records
  and canaries have no buyer wait measurement.
- **Trade-off**: probes can finish after the buyer. A burst that fills every
  permit slows its own buyers. The slowest call in that test waited 1.8 seconds.
  At normal pace the median wait stayed at 5 ms. The gateway keeps the selected
  route for each claimed check, even if an operator later clears a simulated
  swap. A real seller changing behavior before a queued call arrives may still
  evade detection if the hold expires first. No schedule data is sent to the
  provider.

### D-29. Standalone monitoring cannot mutate market state

- **Decision**: run longitudinal provider/model monitoring without market orders or
  contracts, and store its observations separately from contract evidence
- **Why**: monitoring must run without buyer traffic, while experimental thresholds
  and monitor failures must not affect fulfillment, verdicts, or seller reputation
- **Boundary**: the monitor can reuse the canary bank, capability measurer, and
  provider interface; it cannot write contracts, contract verdicts, or reputation
- **Alternatives**: synthetic contracts for monitoring (couples research traffic to
  market state); reuse contract evidence tables (risks accidental seller penalties)
- **Status**: proposed in `spec.PR_S13.md`; implementation starts in `PR_S14`

## Gateway

### `D4` (OpenRouter with the provider pinned, fallbacks off)

- **Decision**: reach providers through OpenRouter (`PR_S7`) with
  `provider.only=[tag]`, `allow_fallbacks=false`, and verify the reported provider
- **Why**: one integration gives 10 providers of the same model. Verified 9/30:
  8/11 endpoints usable, 100% of served calls came from the pinned provider
  (`findings/openrouter_spike.md`)
- **Alternatives**:
  - Concentrate AI: fallback can't be disabled per request per its docs, and only one
    host serves our model, so no competing sellers to compare
  - Direct provider APIs: full control and verifiable attribution; planned as the
    side track (`04-plan.md`, Side Track: Provider Independence) behind the same `Provider` interface
- **Known limit**: attribution is OpenRouter's report until direct adapters exist

### `D5` (Blame a seller only for failures OpenRouter attributes to the provider)

- **Decision**: `classify_error()` marks a failure `upstream_error` (seller's fault)
  only if OpenRouter says the provider failed; OpenRouter's own 5xx/429, our
  key/credits/pin errors, and unreachable OpenRouter are `gateway_error` (not the
  seller's fault)
- **Why**: otherwise an OpenRouter outage lowers every seller's reputation. Evidence:
  the real Parasail 429 carried `"Provider returned error"`; a bad pin (Google)
  returned 404 "no endpoints", our configuration error
- **Alternatives**: any 5xx counts against the seller (the first version did this)
- **Trade-off**: timeouts always count against the seller, even though part of the
  delay may be OpenRouter's; latency limits are set from latency measured through
  OpenRouter, so healthy providers rarely time out

### `D6` (OpenAI-compatible API with the contract in a header)

- **Decision**: `POST /v1/chat/completions` in OpenAI's shape (`PR_S8`); the
  contract id travels in `X-Noesis-Contract`
- **Why**: standard SDKs work unchanged (tests drive the app with the real `openai`
  SDK); SDKs can add headers without touching the body
- **Alternatives**: a body field (non-standard); `PR_P1`'s bespoke `/completions`

### `D7` (Someone else's contract is a 404, like a missing one)

- **Decision**: `resolve_route()` returns the same 404 for "doesn't exist" and
  "belongs to another buyer"
- **Why**: a 403 would let anyone probe which contract ids exist
- **Alternatives**: 403 (the first plan)

### `D8` (Log every provider call; flag unverifiable attribution)

- **Decision**: one `requests` row per provider call, including failures; an answer
  from a different or unnamed provider is `attribution_mismatch = true` and excluded
  from scoring
- **Why**: the checker grades only from these rows; `PR_S1`'s `Gateway.call()` lost
  failed calls (an exception skipped the log)
- **Alternatives**: log only successes; trust unnamed answers

### `D9` (Spend cap deferred)

- **Status**: replaced by D40 for pilot traffic
- **Decision**: no gateway-side spend cap yet; the OpenRouter key's credit limit is
  the cap
- **Why**: costs are tiny (220-call spike: $0.0026); the key limit is a hard stop
- **Revisit**: with direct provider keys (no single limit) or the first paying buyer

### `D10` (Demo faults: real delay, same-provider model swap)

- **Decision**: per-seller `extra_latency_s` (a real delay the buyer feels) and
  `model_override` on the same provider
- **Why**: a swap to a different provider would be flagged as an attribution
  mismatch and excluded, hiding the failure the demo must show

### `D19` (Task unit: one capped chat completion (formerly PRD D1))

- **Decision**: a task is one chat completion with at most 256 output tokens and a
  prompt of at most 1,000 input tokens; the gateway clamps larger requests
- **Alternatives**: tokens, wall-clock compute, or a benchmark-normalized
  task-equivalent (`04-plan.md`, NoesisMarket Open Questions 1)
- **Status**: proposed

### `D20` (One open model: Llama 3.3 70B, weak model Llama 3.1 8B (formerly PRD D3))

- **Decision**: every seller serves Llama 3.3 70B Instruct; Llama 3.1 8B Instruct is
  the weaker model for calibration and for the model-swap fault
- **Why**: many hosts serve one open-weight model, so sellers compete. The check
  required at least 4 providers: 8 of 11 endpoints were usable
  (`findings/openrouter_spike.md`)
- **Alternatives**: frontier models, whose vendors (OpenAI, Anthropic, Google) won't
  bid, so the tier would be empty or collusion-prone (`04-plan.md`, Risks)
- **Status**: proposed

### `D36` (Reject a Prompt Over the Cap, Estimated From Its Characters)

- **Decision**: enforce D19's prompt limit by rejecting, not truncating
  - Estimate a prompt's tokens as `ceil(characters / 2)` plus 45 per request plus 6
    per extra message
  - Reject a request above `NOESIS_MAX_PROMPT_TOKENS` (default 1,000) with HTTP 400
    `context_length_exceeded`, before any provider call
  - Log nothing in `requests`, like the other rejections before the provider
    (`02.1-design.gateway.md`)
  - The 1,000 is also `PROMPT_TOKENS_PER_TASK` in `market/supply_adapter.py`, which
    prices asks (D25) and cannot import the setting
- **Why**:
  - The repo has no tokenizer, and Llama 3.3's own tokenizer is a gated download
  - Sellers bill 1.75 (numbers), 2.44 (code), and about 5.1 (prose) characters per
    token, plus 9 to 40 framing tokens per request
    (`notebooks/prompt_tokens.ipynb`)
  - A ratio of 2 keeps code under the cap and number-heavy text within 13% of it,
    so D25's worst-case ask price holds
  - English prompts are capped near 1,900 characters
  - Rejecting matches the default of OpenAI, which fails an over-length request
    with a 400 instead of truncating it, and of OpenRouter for endpoints over
    8,192 tokens of context, which includes every Llama 3.3 70B endpoint
- **Alternatives**:
  - A ratio of 3: code and numbers overshoot by 19% to 68%
  - A ratio of 1.75: never overshoots, but English is capped near 1,700 characters
  - A tokenizer dependency: `tiktoken` only approximates Llama
  - Truncating the prompt: silently changes the buyer's request
  - Logging the refusal as `refused_cap`: that status is reserved for the monthly
    spend cap (PRD G8), and the gateway logs nothing before the provider
    (`02.1-design.gateway.md`)
- **Status**: proposed

## Implementation

### `D11` (Async `psycopg` 3 for the gateway, not `helpers.hsql`)

- **Decision**: `noesis_db.py` uses `psycopg` 3's async pool
- **Why**: the gateway serves concurrent requests on one event loop; `helpers.hsql`
  (`psycopg2`) blocks it. GP's `postgres_store.py` is unchanged and still uses
  `helpers.hsql`
- **Alternatives**: `helpers.hsql` in a thread pool; an ORM

### `D12` (Flat modules next to GP's, original code untouched)

- **Superseded**: one dir per component (`common/`, `gateway/`, `checker/`,
  `market/`, `noesis_platform/`). The file names stay unchanged

- **Decision**: `noesis_*.py` and `gateway_*.py` beside GP's modules; tests in
  `test/` named `test_<module>.py`
- **Why**: matches this directory's layout; prefixes avoid test-file name clashes
  in the monorepo; GP's prototype stays as the reference for the market milestone
- **Alternatives**: a `noesis/` subpackage (the team's backup repo layout)

### `D13` (Test DB: connect to a running Postgres and skip if absent)

- **Decision**: DB tests connect to `NOESIS_TEST_DATABASE_URL` and skip when it's
  unreachable, instead of `helpers.hsql_test`'s per-class docker-compose
- **Why**: works on laptops and in the dev container without Docker-in-Docker;
  tests never fail just because no DB is running
- **Alternatives**: `hsql_test.TestImOmsDbHelper` (sync `psycopg2`, needs
  `requires_docker_in_docker`)

### `D14` (Some `try/except` kept, each where failure is an outcome to report)

- **Decision**: `try/except` only where a failure is data, not a bug: network errors
  in `gateway_openrouter.py` become statuses; `/health` reports an unreachable DB as
  503; non-JSON provider bodies are classified. Request errors use one app-level
  handler (`RoutingError`), like `platform_api.create_app()` does for
  `AssertionError`
- **Why**: the gateway must never crash or skip logging because a provider failed

### `D21` (Stack: Python 3.11, FastAPI, Postgres, Streamlit (formerly PRD D12))

- **Decision**: Python 3.11, FastAPI, Postgres, `httpx`, the `openai` SDK (in the
  simulator), and a Streamlit dashboard
- **Why**: Streamlit is the fastest path to a dashboard; replace it later
- **Status**: proposed

### `D37` (A static market page served by the order API)

- **Decision**: the market page is plain HTML, CSS, and JavaScript served by the
  order API, with no build step and no framework
- **Why**: it adds no dependency and no container to the Compose stack, and the
  browser calls the same API as any other client
- **Alternatives**: Streamlit
  ([`D21`](#d21-stack-python-311-fastapi-postgres-streamlit-formerly-prd-d12)): a
  fourth service and a new dependency, and forms that rerun the whole script; it
  stays an option for the operator dashboard
- **Status**: proposed to GP (question 2 of `idea.md`)

## Market Scenario Families (PR_M11)

### `D15` (Seeded Named Families With Guaranteed Regimes)

- **Decision**: implement five scenario types as parameterized, seeded generators:
  balanced, excess demand, excess supply, multiple tiers, and non-crossing prices.
  Each accepts order counts; seeds vary quantities and prices reproducibly.
- **Why**: the ticket requests coverage of five regimes, not one hardcoded book
  per regime. Families let tests and notebooks explore many examples of each type.
- **Alternatives**: one fixed example per type was the initial implementation;
  it was replaced because it limited variation. Unrestricted random books alone
  cannot guarantee which regime a caller receives.
- **Boundary**: generation returns fresh data only. It does not run an auction,
  touch a database, or establish parity between persistence backends.

### `D16` (Construct Quantities and Price Bands to Preserve Each Regime)

- **Decision**: draw positive quantities, balance totals by increasing the final
  order on the smaller side, and add a random positive excess for demand/supply
  regimes. Use crossing bid/ask price bands, reversing them for no-cross books.
  Offset multi-tier bands so clearing prices cannot coincide between tiers.
- **Why**: equal totals alone do not guarantee matching; compatible prices are
  necessary. Construction guarantees the promised outcome without rejection loops.
- **Performance terms**: retain compatible buyer terms of 2 seconds and 90%
  reliability and seller terms of 1 second and 95%. These isolate the price,
  quantity, and tier behavior. Participant ids remain unique within each side.
- **Scale**: positive integer quantity and price multipliers support larger values
  without changing the regime. Prices are illustrative per-task units. Adjusted
  quantities can exceed the initial random draw range.
- **Alternatives**: reject randomly generated books until the desired regime appears,
  or relax the regime guarantee. Construction is predictable and avoids unbounded
  retries. Performance-aware matching and real provider prices remain out of scope.

### `D17` (Local Randomness and Explicit Parameter Contracts)

- **Decision**: use a local `random.Random(seed)`; identical inputs and ordered
  tiers produce equal values without changing global randomness. Named families
  have positive counts per tier and default to two orders per side and seed 0.
  All optional named-family arguments are keyword-only, following coding rules.
  Multi-tier requires at least two distinct tiers. Default examples are readable;
  counts may be increased for larger demonstrations.
- **Validation**: reject booleans and noninteger seeds/counts/scales. Named counts
  and scales must be positive; tier names must be nonblank. The unrestricted
  random generator retains nonnegative counts, ordered unique tiers, independent
  quantity draws of 1–100 and price draws of 1–20, and no regime guarantee.
- **Alternatives**: global random seeding or unordered tier inputs undermine
  isolation or reproducibility. Fixed prices/quantities across calls do not offer
  the desired range of examples.
- **Boundary**: scales support representative large-value tests, not all numerical
  extremes. Arbitrarily large floats and fractional-price precision are not proven.

### `D18` (Validate Regimes Directly and Through the Market Runner)

- **Decision**: validate each named family across multiple seeds, counts, and
  numeric scales using `OrderBook.clear_round()` and deterministic mock dispatch.
  Check conservation, promised regimes, price limits, fresh objects, and distinct
  tier prices. Retain generated invariant checks for unrestricted books.
- **Test organization**: expose each seed/count/scale case as a numbered test
  method calling shared assertion helpers instead of `subTest()`. Keep the full
  seed matrix and describe each configuration in its method docstring so a failing
  case can be rerun by its pytest node id.
- **Why**: exact outcomes vary with seed, but the scenario's defining properties
  must hold for every supported configuration. These checks exercise the existing
  auction without duplicating M10 orchestration.
- **Status**: focused M10 integration tests exercise all five named families
  through `run_round()`; the larger direct-auction matrix remains unchanged.
  These checks do not establish live-provider delivery or backend parity.

## Market Mechanism (MVP)

### `D22` (Clearing price is a price no matched party refused)

- **Decision**: a bid/ask pair is accepted only if the interval of prices that all
  accepted parties allow stays non-empty; the clearing price is the midpoint of the
  final interval (rule: `04-plan.md`, Market and Reputation Rules)
- **Why**: the latency and reliability filter breaks GP's rule "midpoint of the last
  matched pair", so a matched party could trade at a price it refused
- **Alternatives**: midpoint of the last matched pair

### `D23` (Reputation adds cooldown and probation)

- **Decision**: a blocked seller sits out a fixed number of rounds, then returns on
  probation with its score reset to the block threshold (numbers: `04-plan.md`, Market
  and Reputation Rules)
- **Why**: blocked sellers get no contracts, so under the paper's update formula
  their score can never recover; without this, one block lasts forever
- **Alternatives**: the paper's update formula alone

### `D24` (Contract result comes from a lifecycle, not a synchronous `fulfill()` call)

- **Decision**: a contract moves `PENDING` -> `ACTIVE` -> `CLOSED` -> `PASSED`,
  `FAILED`, or `INSUFFICIENT`; the result is the checker's verdict after the window
  closes. `mock_fulfill()` stays for unit tests only
- **Why**: the buyer sends requests over time, so a contract's result exists only
  after its window closes. GP's `dispatch_contract()` returns a bool right away,
  which doesn't fit
- **Alternatives**: the `random() < 0.9` coin flip of `mock_fulfill()`
- **Status**: planned as `04-plan.md` T3.3 (`PR_M8`, redesigned); not built yet

### `D38` (Reserve a buyer task before provider I/O)

- **Decision**: the first admitted buyer request activates a PENDING contract and
  initializes its measurement window. Each admitted attempt increments
  `buyer_tasks_started` atomically, including provider failures. Internal canaries
  use a separate path.
- **Why**: completed-request counts cannot prevent simultaneous requests from
  exceeding contracted capacity. The database commits admission before provider
  I/O, so no lock is held across a network request.
- **Alternatives**: count only successful calls or lock the contract for the entire
  provider call.
- **Status**: proposed for MVP review. Refund and crash reconciliation remain
  separate policy decisions.

### `D39` (Enable Contract QoS Explicitly)

- **Decision**: run the probe/checker worker inside the gateway only when
  monitoring mode is enabled. Demo mode uses the fake provider and a dedicated
  scripted bank. Live mode requires one completed calibration with at least 150
  active canaries for the configured model.
- **Why**: reuse one provider and fault registry and avoid unapproved paid
  probing or interpreting scripted evidence as calibrated model quality.
- **Alternatives**: a separate worker process with independent fault state;
  automatic probing on every gateway start.
- **Status**: proposed for MVP review; paid calibration remains pending.

### `D40` (Reserve pilot spend before the provider call)

- **Decision**: one PostgreSQL policy row holds the global, buyer and per-call
  limits. Admission locks it, counts prior requests and holds the full per-call
  cap. The request-log transaction replaces the hold with the reported charge
  - A missing charge or interrupted call keeps its full hold
  - A call that never reached a provider settles at $0 and still counts as a
    request: OpenRouter was unreachable, or refused it with 401, 402, 404, 413,
    422 or 429 with no sign of a provider (its name, code, or error type). Other
    errors keep the hold, since they can follow a started generation
  - A charge above the per-call cap stops all further admission
  - Canaries count against the global limits only
  - The gateway sends OpenRouter a price ceiling: half the per-call cap covers
    the largest possible prompt (one token per UTF-8 byte plus template
    overhead), half the completion maximum
  - Buyer text is not stored
- **Why**: concurrent requests and restarts cannot overspend, and an unknown
  charge is never treated as free. Holding refused calls would let one wrong key
  or price ceiling lock out every buyer at $0 spent
- **Alternatives**:
  - Rely on the OpenRouter key's credit limit (D9): no per-buyer limit, and one
    student could use the whole budget. It remains the outer hard stop
  - Counters in memory: lost on restart and wrong with two workers
  - Reserve the estimated charge: the estimate can be low (D36)
- **Consequences**: a per-call cap that is too small makes OpenRouter find no
  eligible provider. For a 1,900-character English prompt and 256 output tokens,
  $0.01 admitted Groq's list price on 2026-12-24; $0.001 did not
- **Status**: proposed for MVP review; replaces D9 for pilot traffic

### `D41` (Separate v2 screening from approval)

- Generate candidates with a private seed outside the repo. Only the last labeled
  answer is graded. Save the grader version with calibration and probe results.
- Screen on DeepInfra Turbo and FP8. Store each attempt in a private journal
  before dispatch and its result on return. A missing result blocks automatic
  retry. Screening does not write to the market or approve a canary.
- Require three attempts on each of the four pinned targets for calibration.
  All healthy answers must be correct. At most one weak answer may be correct.
  Any failed call rejects the candidate. Live startup requires 150 survivors
  from one completed run with the same grader and output limit.
- Mount only the screened bank read-only. Check its checksum and match every
  active record to the calibration database. Keep the answer key and seed
  out of source control and Docker build inputs.
- Use up to 256 output tokens for v2. Give probes at least 15 seconds, matching
  calibration. A timeout counts against quality, but canaries are excluded from
  latency scoring by default. Buyer deadlines and v1 behavior stay unchanged.

## OpenRouter Supply Adapter (PR_S9)

### `D25` (Price an Ask at the Worst-Case Task Cost With Zero Margin)

- **Decision**: `p_min` = `prompt_price * 1000 + completion_price * 256`, i.e., the
  OpenRouter per-token prices times the PRD D1 task caps (≤1,000 prompt and ≤256
  completion tokens), times `1 + margin` with `margin = 0` by default. Prices are
  rounded to 1e-9 USD.
- **Why**: PRD S2 says a seller's `p_min` is the real per-token price times the
  task size plus a margin; the task size is the D1 definition. Pricing the cap
  means a seller never sells a task below what it can cost to serve. No margin is
  specified anywhere in the repo, so the default adds none and the value is a
  parameter.
- **Alternatives**: price the measured average token usage of the spike (cheaper
  asks, but a long prompt would be served at a loss); keep a hardcoded price per
  seller (the status quo this PR removes).

### `D26` (Sellers, Latency, and Reliability Come From the Seed File)

- **Decision**: the adapter builds asks only for the sellers in
  `common/seed.yaml`, matched to OpenRouter endpoints by `provider_slug` (the
  endpoint `tag`). Each seller's `l_typical` and `r_typical` are stored in the
  seed, seeded with the p95 latency and ok-rate of
  `docs/findings/openrouter_spike.md`, until PR_S11's calibration replaces them.
  Endpoints that belong to no seller are ignored; a seller whose endpoint has left
  the catalog gets no ask.
- **Why**: the seed is already the one list of sellers the gateway and checker
  use; OpenRouter's `latency_last_30m` is time-to-first-token, not the end-to-end
  latency the contract measures, and its `status` codes are undocumented, so
  neither is used as a contract term.
- **Alternatives**: create a seller for every endpoint in the catalog (would add
  providers the gateway cannot pin or blame); take latency from OpenRouter's
  30-minute figures (wrong quantity).

### `D27` (Re-post One Ask per Seller Before Each Round)

- **Decision**: each refresh posts one ask per seller for `n_tasks = 60` in the
  single `standard` tier; a seller that already has a pending ask in the current
  round is skipped. The refresh is a function the round scheduler (PR_M7) calls
  before `clear_round()`; it is not a background loop.
- **Why**: `OrderBook.clear_round()` drops every order it processes (no standing
  asks yet, K4), so supply must be re-posted each round; skipping pending sellers
  keeps a second refresh from doubling supply. 60 is the largest bid the PRD S1
  simulator posts in one round, so one seller can fill any single bid; OpenRouter
  publishes no capacity figure to derive it from.
- **Alternatives**: standing asks that survive clearing (K4, not built);
  a thread that polls OpenRouter on a timer (adds a second clock next to the
  scheduler's).

## Library Market Rounds (PR_M10)

### `D29` (Own Round Orchestration and Storage Interfaces in the Market)

- **Decision**: `market/round_runner.py` owns `run_round()`, `RoundResult`,
  `RoundSummary`, `ContractStore`, and `InMemoryContractStore`. The runner reuses
  auction clearing, contract construction, and dispatch rather than duplicating
  those implementations. All three runner arguments are required.
- **Why**: notebooks and Python callers must operate the market without importing
  FastAPI or a concrete database backend. HTTP models stay in `platform_api.py`;
  PostgreSQL implements the plain market interface in the platform component.
- **Round identity**: the store allocates one id after clearing, shared by every
  tier summary. Empty rounds also consume an id, matching the prior API behavior.
- **Residuals**: snapshot orders before clearing; allocate fill totals by tier and
  participant in stable auction price priority. Return copied orders with positive
  remaining quantities. Repeated participant ids do not mix quantities across tiers.
- **Alternatives**: moving HTTP response models into the market retains the
  dependency; reconstructing orchestration separately in notebooks duplicates the
  API workflow; returning original partial orders overstates unmatched volume.
- **Limits**: preserve synchronous fulfillment, store-assigned contract ids,
  exception propagation, and the existing non-atomic sequence of clear, dispatch,
  and saves. This change does not add scheduling, rollback, requeueing, or real
  fulfillment, and retains `build_contracts()`'s buyer-id term assumption.

## Credit Ledger (PR_P4)

### `D30` (A Bid Must Be Covered at Submission, but Credit Is Debited at Clearing)

- **Decision**: `POST /bids` is rejected (HTTP 400) unless the caller's balance
  covers `n_tasks * p_max`; nothing is held. Credit is debited only when a
  contract clears, for `n_tasks * price` at the clearing price, once per contract
  id. Several bids from one account in the same round are each checked against
  the full balance.
- **Why**: `04-plan.md` PR_P4 asks for the PR_P3 gate ("balance >= n * p") with the
  debit on match. The clearing price is at or below `p_max`, so the buyer is never
  charged more than the bid allowed, and the contract id makes a repeated clear a
  no-op. A hold would need an order-cancel path that the order book does not have
  yet.
- **Alternatives**: hold `n_tasks * p_max` at bid time and refund the difference
  on clearing (needs cancels and refunds); debit at `p_max` (overcharges the
  buyer).

### `D31` (The Free Grant Is a Setting, Not a Number in the Repo)

- **Decision**: every account receives the same free credit on its first bid,
  read from `NOESIS_FREE_CREDIT` (default `1.0` in `market/credit_ledger.py`).
  The ledger is in-memory on both backends until PR_P2b adds a Postgres store.
  The ledger charges the account behind the API key, so a `buyer_id` is bound
  to one account per round.
- **Why**: the grant is a deployment parameter, not a market rule, so it lives
  in configuration and the code only has to apply it. Contracts carry only
  `buyer_id`, so the platform keeps the `buyer_id -> account` map for the round
  to know whom to debit.
- **Alternatives**: a grant per tier or per account type (nothing in the PRD
  asks for it); store the account id on the contract (changes the `Contract`
  schema that PR_P2b persists).

## Offline Checker Replay (PR_S6)

### `D32` (Exercise the Production Checker, Not an Experiment-only Copy)

- **Decision**: synthetic observations pass through `build_evidence()`,
  `assess_window_readiness()`, and `decide_verdict()`, the same pure functions used
  by the runtime. Replay code owns only input generation, orchestration, analytic
  prediction, and reporting.
- **Why**: agreement from a second checker implementation would not establish that
  the deployed decision path is correct. Pure production boundaries let the
  experiment test real logic without requiring a database, gateway, or provider.
- **Alternatives**: implement a simplified replay-specific verdict function
  (smaller but capable of agreeing with itself); run the entire service stack
  (adds unrelated I/O failures to a checker-logic experiment).

### `D33` (Make Replay Deterministic and Keep Metric Streams Independent)

- **Decision**: derive versioned latency and quality seeds from SHA-256 over the
  base seed, scenario, and metric. Generate latency and quality with separate
  `random.Random` instances.
- **Why**: Python's `hash()` is process-randomized, and one shared stream would let
  an added latency draw silently change every later canary outcome. Stable,
  independent streams make failures reproducible and separately attributable.
- **Alternatives**: process-global randomness (order-dependent); one seeded stream
  (reproducible but couples the two measures); checked-in observation fixtures
  (large and less useful for varying the protocol).

### `D34` (Compare Monte Carlo Outcomes With an Exact Analytic Oracle)

- **Decision**: enumerate binomial success counts, apply the production confidence
  rule to each count, and sum the exact probability of all failing outcomes. A
  scenario passes only within four standard errors, with a 0.5 percentage-point
  floor, and within the roadmap's five-percentage-point limit.
- **Why**: fixed expected snapshots can preserve an incorrect implementation.
  Exact probabilities provide an independent prediction, while the statistical
  tolerance accounts for finite simulation and the roadmap limit remains easy to
  communicate.
- **Alternatives**: compare only with hard-coded counts (brittle); use only the
  five-point limit (too loose for 5,000 samples); require exact equality
  (incorrect for stochastic simulation).

### `D35` (Publish Reviewable, Reproducible Findings Without Live-I/O Claims)

- **Decision**: the executable experiment writes stable Markdown, CSV, and JSON,
  returns a nonzero exit code on acceptance failure, and checks in the full default
  run. Reports explicitly separate latency, quality, and insufficient-evidence
  outcomes.
- **Why**: reviewers need a concise result, researchers need flat data, and CI
  needs structured output and an exit status. Checked-in artifacts preserve the
  exact evidence behind the technical-report claim.
- **Alternatives**: console output only (not durable); notebooks (harder to test and
  automate); interpret synthetic replay as live nerfing evidence (unsupported).

## M12 Report Tables

- Use explicit nullable column types and stable order for notebook-friendly tables
- Keep buyer limits separate from seller expectations; missing opposite-side terms
  are null rather than zero. Normalize capability field names to `tier`.
- Table helpers perform no I/O; scripts own rendering and exported artifacts
- Summary totals are reconstructed from M10's matched and residual quantities;
  tests independently compare them with the original submitted books
- Plot helpers use original orders, stable price priority, cumulative tasks, and
  post steps. They return standalone figures without changing global backends;
  headless test commands select `MPLBACKEND=Agg`.
>
