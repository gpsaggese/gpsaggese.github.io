# PR_M7: Automated Auction on the Shared Order Book

- Issue: #635
- Reference: tracer-bullet step 4 in PR #1198, T3.1, T3.2 and T3.5 in
  `04-plan.md`, D22 and D24 in `03-decisions.md`

## Design

- Run one asynchronous scheduler in the order API with a 10-second default
  configured by `NOESIS_AUCTION_INTERVAL_SECONDS`
- Each tick opens one PostgreSQL transaction
  - Acquire a transaction-scoped advisory lock to serialize clearing even
    if two API instances run
  - Read the pending bids and standing asks in one repeatable-read snapshot
  - Match in memory per exact capability tier, with latency and reliability
    compatibility and a common feasible price interval (D22)
  - Use order ids to associate each fill with its original bid and ask
  - Write rounds and PENDING contracts, mark bids processed and exhausted
    asks non-standing in the same transaction
- Preserve the original ask quantity and calculate available supply from
  original quantity minus all previously contracted tasks
- Bids expire after the round; residual standing asks retain their original
  submission priority
- An empty book generates no per-tier round; one-sided tiers generate a
  round with no price or allocation
- Each contract price is per task, as in the existing contract model
- D24 activation and the gateway fulfillment path are the next tracer-bullet
  step; the auction records PENDING contracts

## Acceptance

- Two bids from one account retain their own latency and reliability terms
- A partially matched ask retains only its unallocated capacity on later ticks
- A non-crossing book persists an unfilled round without contracts
- Concurrent scheduler calls cannot allocate the same order twice
- Failed transactions leave orders and allocations unchanged
- The scheduler continues after a database error, stops with the API and uses
  the configured interval
- The existing market API and gateway tests pass
