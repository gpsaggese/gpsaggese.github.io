# Noesis v0.6 Vertical Slice: Plan from the Papers (DRAFT)

- Status: draft, 2026-12-21. No code written
- **Open for GP's decision**: OD1-OD10 in section 1. The PRs in section 3 start
  only after they are decided (Plan gate of
  `helpers_root/docs/planning/all.plan_work.how_to_guide.md`)
- Spec: the three papers
  - `papers/Noesis/paper.pdf` (white paper, "WP")
  - `papers/Noesis_Server_Evaluation/paper.pdf` ("SE")
  - `papers/Noesis_Market_Evaluation/paper.pdf` ("ME")
- Code baseline: `master` at `6982923a`; docs refresh PR #1197 still open
- Once approved, the version sentence and PR ids go into the Roadmap of
  `04-plan.md`, and the resolved decisions go into `03-decisions.md`

## Version Sentence

- **v0.6 (vertical slice)**: a simulated buyer's bid clears in the auction into a
  contract, the contract's traffic is served and probed through `NoesisServer`, the
  checker's verdict updates the seller's reputation, and a seller that fails is
  excluded from the next round; all of it runs from one command on fake providers
- This is the spine the demo (M4) needs. Real providers, the dashboard, and the
  60-minute recorded run come in the next version (see "After the Slice")
- 10 PRs (the guide's maximum)

# 1. Spec Conflicts to Decide First (OPEN: GP to Decide)

- "Implement the papers exactly" is not yet possible in a few places, because the
  papers disagree with each other or leave the rule open. Each item below blocks or
  changes at least one PR. I list the options and a recommendation; the choice is
  javin's / GP's

| # | Conflict | Papers say | Code / plan does today | Blocks |
|---|---|---|---|---|
| OD1 | Which paper wins where WP and SE differ on monitoring | WP sec:fulfillment_monitoring: one success indicator over service class `(c, l, eta)` incl. throughput `H_min`; capability on a sample via the **product rule** eq:product_reliability (`U_serve * U_cap`), timeouts count only in `r_serve`. SE sec:background_refinements + tab:wp_mapping: prototype has **no service class**, tests latency and canary accuracy **separately** (D2), counts a canary timeout as a quality failure, and says the product rule "is not implemented" | Separate metrics, `l_max_s` + `r_min` + `q_min`, no throughput | PR 3, 5, 6 |
| OD2 | Contract granularity | WP Problem prob:clearing: "each matched bid gives rise to a contract" with `n = sum_alpha x_beta_alpha` (one contract can span several sellers) | One contract per fill (buyer, seller); reputation and attribution are per seller | PR 1, 3 |
| OD3 | Where `q_min` comes from | WP: no `q_min`; quality is the tier `c` in the class, checked by `c_hat(x) >= c` | Checker reads `contracts.q_min`; market `Bid`/`Contract` have no `q_min`, so it is only set by `/admin/dev-contract` | PR 3 |
| OD4 | Reputation remediation and recovery | WP def:reputation + eq:reputation_update: decay update; below `rho_min` the seller is excluded **from the class where the shortfall occurred** (incl. cross-class fill), **or** must ask at a lower class, "until its reputation recovers". No values for `lambda`, `rho_min`, `rho_0`, and no recovery path (an excluded seller gets no new verdicts, so `rho` cannot rise) | D23: global per-seller block, `lambda = 0.3`, `rho_0 = 0.8`, `rho_min = 0.5`, cooldown 6 rounds, probation 1 contract/round until 3 PASSED | PR 5, 7 |
| OD5 | `INSUFFICIENT` verdicts | WP does not define it; SE sec:status notes the design notes skip it | Plan: no update | PR 6 |
| OD6 | Clearing price when the compatibility graph is incomplete | WP sec:clearing_problem: maximize matched volume; `p*` is "a design choice", e.g. the **limit price of the marginal cleared ask** | Midpoint of the marginal bid/ask (D22), greedy walk | PR 2 |
| OD7 | Cross-class fill and bucketing | WP sec:rounds + def:compatibility: buckets per **service class**, `q_alpha >= q_beta`, clear high to low, unsold ask tasks carry to lower buckets | Exact tier string match; `PR_M5` (cross-tier) is out of MVP scope | PR 2 |
| OD8 | Unmatched orders across rounds | WP fig:auction_timeline: the book "accepts bids and asks continuously"; carry-over between rounds is not specified | Everything is dropped each round; plan T3.1 says standing asks persist, bids expire | PR 1 |
| OD9 | Task unit | WP def:task: abstract. ME sec:design_exp3: 1,000 input + 1,000 output tokens | D19: one chat completion, <= 256 output tokens | PR 9 (sim), ME figures |
| OD10 | One database for the slice | (implementation choice) | Two disjoint schemas: `noesis_platform/postgres_store.py` (`noesis_contracts`, used by the market API) and `common/migrations/*.sql` (`contracts`, used by gateway + checker). Market contracts never reach the checker's table today | PR 3 |

- My recommendation, to keep the demo on schedule while staying honest to the
  papers:
  - OD1: follow **SE** (the prototype paper) for the slice, and file the WP product
    rule + throughput band as a tracked follow-up; or ask GP to update WP to say the
    prototype tests two metrics. Do not silently diverge
  - OD2: keep one contract per (bid, ask) fill, and record in `03-decisions.md` that
    a WP contract is the set of fills of one bid (same `bid_order_id`)
  - OD3: derive `q_min` from the tier at contract creation (a per-tier table set from
    calibration), so the bid stays the WP tuple
  - OD4: keep D23 (it is the only version with a recovery path), but scope the block
    **per class** as WP says; ask GP to add cooldown/probation to WP sec:reputation
  - OD5: no update, as now; ask GP to add one sentence to WP
  - OD6: switch to WP's example rule (marginal cleared ask's limit price) only if GP
    wants it; otherwise record D22 as an allowed "design choice" under WP's text
  - OD7: one tier in the demo, so exact match is enough for the slice; implement
    cross-class fill later as `PR_M5`
  - OD8: standing asks persist, bids expire after one round (T3.1)
  - OD9: keep D19 for the live system; note that ME's 2,000-token task is a pricing
    assumption for the experiments only
  - OD10: market writes to the `common/migrations` schema; retire `noesis_contracts`
    after the slice

# 2. Gap Map: Paper Section -> Code

- Legend: ✅ built and tested; 🟨 partial or diverges; ⬜ missing; — out of slice

## WP `papers/Noesis`

| Section / label | What the paper specifies | Code | Status |
|---|---|---|---|
| def:capability_tiers, def:bands, def:service_class | Class `q = (c, l, eta)`, partial order | `Bid.c_level_min`, `l_max`, no throughput band, no order on tiers | 🟨 (OD1, OD7) |
| def:task | Abstract task unit | D19 capped completion | ✅ (OD9) |
| def:contract | `kappa = (n, q, r_min, price)` | `market/contract_dispatch.py::Contract` (no id, no state); `contracts` table has id, state, window | 🟨 |
| def:bid, def:ask | Bid/ask tuples | `market/batch_call_auction.py::Bid/Ask`; no order id, account, timestamp | 🟨 |
| sec:rounds | Every `T` min clear per class, high to low, carry-over to lower buckets | `OrderBook.clear_round()` per tier; no timer (`PR_M7`); no cross-class | 🟨 |
| def:compatibility | `q_alpha >= q_beta`, `r_alpha >= r_beta` | Not applied: matching is price + tier only | ⬜ |
| prob:clearing, eq:buyer_quantity / seller_quantity / price_limit | Volume-max, no fill outside a party's limit | Greedy walk, midpoint price | 🟨 (OD6) |
| prop:existence | Clearing price exists for a complete graph | Covered by `market/test` cases | ✅ |
| sec:reputation, def:reputation, eq:reputation_update, ex:default | Decay score, exclusion below `rho_min` | Nothing in code; `reputation_events` table exists, unused | ⬜ |
| sec:mechanism_design_risks | Risks flagged, not solved | — | — |
| sec:gateway_architecture | Contract tagging, universal log tuple | `gateway/` (`X-Noesis-Contract`, `requests` rows for every outcome); throughput not logged | 🟨 (throughput) |
| sec:fulfillment_monitoring, eq:success_indicator, def:measured_reliability, eq:reliability_upper_bound | One-sided upper-bound test | `checker/checker_statistics.py`, `checker_verdicts.py` (upper bound, Wilson / Clopper-Pearson) | ✅ (rule) |
| eq:product_reliability | `U_serve * U_cap` | Not implemented (SE says so) | ⬜ (OD1) |
| fig:contract_lifecycle | Bid + asks -> contract -> server | `mock_fulfill()` coin flip in `round_runner.run_round()` | ⬜ |
| sec:routing, sec:fusion, sec:distillation | Router, fusion, distillation | `PR_S2/S3/S5/S12` unscheduled | — |
| sec 08 decentralized (staked asks, slashing) | Extension | — | — |

## SE `papers/Noesis_Server_Evaluation`

| Section | Code | Status |
|---|---|---|
| sec 3 architecture, tab:modules, tab:tables | `checker/`, `prober/`, `common/migrations/002_checker.sql` | ✅ |
| sec 4 bank and grading | `checker_canaries.py`, `checker_grading.py`, 300-question bank | ✅ |
| sec 5 calibration (protocol, eq:calibration_decision, runtime, activation) | `checker_calibration*.py` | 🟨 code ✅, **paid run never done** |
| sec 6 selection, schedule, probing | `checker_probe_schedule.py`, `prober/` | ✅ |
| sec 7 evidence, eq:wilson, eq:conclusive_failure, verdict precedence | `checker_evidence.py`, `checker_verdicts.py`, `checker_windows.py` | ✅ |
| sec 7 verdict -> market | `checker_sink.py::VerdictSink` only `RecordingVerdictSink` | ⬜ |
| sec 8-9 drift detectors and experiments | `monitor/` | ✅ (research track, not in slice) |
| sec 10.3 status: minimal evaluation steps 1-4 | Calibration run, planted swap, false-flag rate, canary-vs-buyer classifier | ⬜ |

## ME `papers/Noesis_Market_Evaluation`

| Section | Code | Status |
|---|---|---|
| sec 3 mechanisms (random, posted price, Noesis, optimum) | `OrderBook.clear_round()` exists; comparators and optimum not checked in | ⬜ (`PR_M16`) |
| sec 4 experiments 1-3, sec 5 results, figures `exp2_*`, `exp3_*` | No generating script in `research/Noesis` | ⬜ (`PR_M16`/`PR_M17`) |

# 3. Ordered PRs for the Slice

- Each PR: one branch, tests green locally (`pytest` from `research/Noesis`, see
  `noesis_status` notes), commit gates (`pre-commit.py`) clean, one reviewer
- Complexity: S < 300 lines, M 300-700, L > 700 (incl. tests)
- Owner column follows `04-plan.md` (G market, J gateway/checker, L tooling); to be
  confirmed

| # | PR | Closes | Depends on | Size | Owner |
|---|---|---|---|---|---|
| 0 | Plan docs: this file, then roadmap + decisions OD1-OD10 | guide Plan gate | #1197 merged, decisions | S | J |
| 1 | Order identity and carry-over | T3.1 | 0 | M | G |
| 2 | Compatibility filter + price-limit-safe clearing | T3.2 | 1 | M | G |
| 3 | Market writes contracts to the shared schema | T3.6, OD10 | 1 | M | G/J |
| 4 | Contract lifecycle, no coin flip | T3.3, `PR_M8` (redesigned) | 3 | M | G |
| 5 | Reputation core | T3.4, `PR_M3` | 0 | M | G |
| 6 | Reputation `VerdictSink` wired into the prober | T2.5 | 4, 5 | S | J |
| 7 | Reputation gates the next auction | `PR_M3` | 2, 5 | S | G |
| 8 | Timed market loop | T3.5, `PR_M7` | 4, 7 | M | G |
| 9 | End-to-end slice test + one-command offline demo | M3 exit test | 6, 8 | M | J + L |

- Critical path: 0 -> 1 -> 3 -> 4 -> 6 -> 8 -> 9. PRs 2, 5, 7 run in parallel
  with 3-4

## PR 1: Order Identity and Carry-over (T3.1)

- Paper: WP def:bid, def:ask, prob:clearing eq:buyer_quantity / eq:seller_quantity
  (quantities are per order), fig:auction_timeline (continuous book); OD8
- Changes
  - `market/batch_call_auction.py`: `Bid`/`Ask` gain `order_id`, `account_id`,
    `submitted_at`; `Fill` carries `bid_order_id`, `ask_order_id`
  - `market/contract_dispatch.py::build_contracts()`: look up terms by
    `bid_order_id`, fixing the multi-bid-buyer bug
  - `market/round_runner.py`: residual asks are resubmitted to the book; residual
    bids expire (per OD8)
- Acceptance
  - A buyer with two bids at different `l_max` in one round gets two contracts, each
    with its own bid's terms
  - An ask with 100 tasks, 40 sold, appears with 60 in the next round; an unmatched
    bid does not
  - All existing `market/test` cases pass unchanged in result
- Tests: unit tests for both cases above; regression run of `market/test`,
  `noesis_platform/test`

## PR 2: Compatibility Filter and Price-limit-safe Clearing (T3.2)

- Paper: WP def:compatibility, sec:compatibility (hard filter, not a score),
  prob:clearing eq:price_limit, sec:clearing_problem on `p*`; OD6, OD7
- Changes
  - `market/batch_call_auction.py::_match_orders_in_tier()`: a bid fills only from
    asks with `l_typical <= l_max`, `r_typical >= r_min`, and an eligible seller
    (injected predicate, default all eligible; used by PR 7)
  - Accept a pair only while the price interval `[max p_min, min p_max]` of accepted
    orders stays non-empty; `p*` per OD6
- Acceptance
  - A cheap ask with `r_typical < r_min` is skipped and a dearer compatible ask fills
  - No fill is priced above any matched bid's `p_max` or below any matched ask's
    `p_min` (property test over random books)
  - With a complete graph, matched volume equals `min(D(p*), S(p*))`
    (WP prop:existence)
- Tests: unit + `hypothesis`-style property test (or seeded random loop if
  `hypothesis` is not in the image)

## PR 3: Market Writes Contracts to the Shared Schema (T3.6, OD10)

- Paper: WP def:contract (`n, q, r_min, price`), sec:gateway_architecture
  (requests tagged with `kappa`); SE tab:tables
- Changes
  - New `market/market_store.py`: a `ContractStore` that writes `rounds`, `bids`,
    `asks`, `contracts` of `common/migrations/001_init.sql` (+ `q_min` per OD3,
    window targets from `WindowPolicy`)
  - New migration only if OD3 needs a per-tier quality table
- Acceptance
  - After `run_round()`, each contract row has `bid_order_id`, `ask_order_id`,
    `seller_id`, `l_max`, `r_min`, `q_min`, `price = p* x n`, `state = PENDING`
  - `gateway_routing` resolves that contract id (no `/admin/dev-contract` needed)
- Tests: Postgres-backed store tests (skip without `NOESIS_TEST_DATABASE_URL`, per
  D13) + an in-memory twin for unit tests

## PR 4: Contract Lifecycle, No Coin Flip (T3.3, D24)

- Paper: WP fig:contract_lifecycle, def:measured_reliability (window `W` = life of
  the contract); SE sec 7 window finalization
- Changes
  - Contract state machine `PENDING -> ACTIVE -> CLOSED -> PASSED | FAILED |
    INSUFFICIENT`, one function per legal transition, illegal ones raise
  - Activation sets `window_start`, `window_end`, target requests/canaries
  - `round_runner.run_round()` no longer calls `mock_fulfill()`; it stays only as a
    test helper
- Acceptance
  - The checker's `ACTIVE` contract query picks up market-created contracts
  - `grep mock_fulfill` finds it only under `test/` and the helper
- Tests: transition table test; DB test for activation fields

## PR 5: Reputation Core (T3.4, `PR_M3`)

- Paper: WP sec:reputation, def:reputation, eq:reputation_update, ex:default; SE
  sec:status (PASSED = 1, FAILED = 0); OD4, OD5
- Changes
  - New `market/reputation.py`: pure `update(rho, verdict, params)`; state machine
    `eligible -> blocked -> probation -> eligible` (if OD4 keeps D23), scoped per
    seller x class (OD4)
  - `ReputationStore` (in-memory + Postgres on `reputation_events`, plus a current
    state table or view)
- Acceptance (D23 values; change if OD4 changes them)
  - `rho_0 = 0.8`; one FAILED -> 0.56, not blocked; two FAILED in a row -> 0.392,
    blocked
  - Blocked for `cooldown_rounds`, then probation with `rho = rho_min`; 3 PASSED ->
    eligible
  - INSUFFICIENT changes nothing and writes no event
  - Every change writes one `reputation_events` row with before/after
- Tests: table-driven unit tests for each line above; store tests

## PR 6: Reputation `VerdictSink` Wired into the Prober (T2.5)

- Paper: WP eq:reputation_update indicator = verdict of
  eq:reliability_upper_bound; SE sec 7 verdict precedence, sec:status
- Changes
  - New `ReputationVerdictSink` implementing `checker/checker_sink.py::VerdictSink`;
    calls PR 5 and moves the contract to its final state (PR 4)
  - `prober/prober_worker.py`, `prober/prober_cli.py`: inject it in place of
    `RecordingVerdictSink` (the mock stays for tests)
  - Idempotent: a second publish of the same contract is a no-op
- Acceptance
  - A FAILED report lowers the seller's `rho` once, even if published twice
  - A report for a non-actionable verdict (`is_actionable_report` false) changes
    nothing
- Tests: unit with in-memory stores; one DB test through `checker_runtime`

## PR 7: Reputation Gates the Next Auction (`PR_M3`)

- Paper: WP sec:reputation ("excluded from filling contracts of the class where
  the shortfall occurred, directly or by cross-class fill"), fig:reputation_loop
- Changes
  - `round_runner.run_round()` passes an eligibility predicate built from
    `ReputationStore` into PR 2's filter; probation caps a seller at 1 contract per
    round
- Acceptance
  - A blocked seller's ask, even the cheapest, wins 0 tasks in that class
  - A seller on probation wins at most 1 contract per round
- Tests: unit with a seeded book and a stubbed reputation store

## PR 8: Timed Market Loop (T3.5, `PR_M7`)

- Paper: WP sec:rounds ("every `T` minutes"), fig:auction_timeline
- Changes
  - `asyncio` loop: every `T` s (config, default from `noesis_settings`) run
    `run_round()` -> activate contracts -> advance reputation cooldowns; injectable
    clock; survives empty rounds and exceptions (logged, next tick runs)
  - `POST /rounds/clear` keeps working for tests and debugging
- Acceptance
  - With a fake clock and `T = 10`, 6 ticks give 6 rounds; an exception in round 3
    does not stop round 4
- Tests: fake-clock unit tests (GP's `PR_M7` list)

## PR 9: End-to-end Slice Test and One-command Offline Demo (M3 exit test)

- Paper: WP fig:reputation_loop end to end; SE sec:status step 2 (planted model
  swap) and step 3 (healthy false-flag rate), at small scale and on fake providers
- Changes
  - `test/test_vertical_slice.py`: 3 sellers on `gateway_fake_provider`, 1 buyer;
    seller B gets `model_override` via `gateway_faults`; buyer traffic goes through
    the OpenAI-shaped endpoint with `X-Noesis-Contract`; prober sends canaries;
    windows close; sink updates reputation; next rounds exclude B
  - `scripts/demo_vertical_slice.py` + how-to guide `docs/run_vertical_slice_demo.how_to_guide.md`:
    the same flow printed round by round (prices, contracts, verdicts, `rho`), zero
    paid calls
- Acceptance
  - B gets a FAILED (quality) verdict and is blocked within the configured number
    of rounds; A and C are never blocked over the run
  - After the fault clears, B goes blocked -> probation -> eligible
  - The script runs from a fresh checkout with Postgres in one command and costs $0
- Tests: the integration test itself (Postgres-gated, D13)

# 4. After the Slice (next version, not detailed yet)

- Run the reviewed paid calibration (T2.2; SE sec 5, sec:status step 1). Budget is
  small but it is real money, so it needs an explicit OK
- Real providers in the slice: supply asks from `market/supply_adapter.py` with
  `l_typical`, `r_typical` from calibration (T4.x)
- Simulator (T4.1), dashboard (T4.2), `make demo` (T4.3), rehearsals and recorded
  60-minute run against Success Criteria 1-8 (T4.4, T4.5)
- ME paper figures: check in the generating code for experiments 1-3 (`PR_M16`,
  `PR_M17`)
- WP items outside the slice: throughput band and product rule (if OD1 goes to WP),
  cross-class fill (`PR_M5`), pricing feed (`PR_M4`), routing / fusion /
  distillation, decentralized extension

# 5. Gates (from the how-to guide)

1. javin / GP decide OD1-OD10 (or accept the recommendations)
2. Teammate OK on the version sentence and the 10 PRs
3. PR 0 lands this file, then updates `04-plan.md` and `03-decisions.md` (+ `/task.criticize`)
4. Build one PR at a time; a human merges each
