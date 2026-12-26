# Noesis Tracer Bullet: The Market Running End to End as a Service

## Discussion (Slack, GP and javin, 2026-12-21)

- Start from the service itself: put the core market online with APIs and a
  front end on top of it
- Build the system with the "tracer bullet" approach, where the system runs end
  to end
- Add the reputation part next, since we first need a skeleton to add things to
- High-level plan:
  1. Create the service that collects the requests
  2. Deploy the system
  3. Add the frontend
  4. Every `N` minutes run the auction
  5. Service the matched requests
  6. Add the QoS
  7. Add the reputation part
- Infrastructure:
  - Avoid AWS (and use something like DigitalOcean or others): AWS is 5-10x more
    expensive and designed to not let you leave
  - Use only basic tech (e.g., raw machines, Postgres) so we are cloud
    independent; S3 is ok since several providers (e.g., Cloudflare) have
    API-compatible blob storage
  - Docker Compose is good (no need for Terraform and k8s yet), so we can run on
    our laptop to develop

## Decisions (GP, PR #1198 review, 2026-12-22)

- Server: DigitalOcean; GP creates and funds the account
- Frontend: static HTML for now, bolted on the APIs
- Auction cadence: 10 seconds, set as a parameter when the service is
  instantiated (not hardcoded)

## Details to Bootstrap the Specs

- Spec: `papers/Noesis/paper.pdf`, `papers/Noesis_Server_Evaluation/paper.pdf`,
  `papers/Noesis_Market_Evaluation/paper.pdf`
- Loop, every `N` seconds:
  ```text
  orders (bids, asks) -> clear_round() -> contracts (ACTIVE)
    -> buyer requests through the gateway under a contract
    -> (later) QoS verdict -> (later) reputation -> eligibility next round
  ```
- What each step reuses and what it needs
  1. **Order service**: extend the market API (`/bids`, `/asks`) with order ids,
     and use one Postgres schema for the market and the gateway (today
     `noesis_platform/postgres_store.py` and `common/migrations/` are separate)
  2. **Deploy**: API, gateway, and Postgres from one Compose file (extend
     `devops/compose/docker-compose.noesis.yml`), on a laptop and then on one
     DigitalOcean machine; secrets from an `.env` file
  3. **Frontend**: static HTML on top of the APIs to post bids and asks and see
     rounds, prices, and contracts
  4. **Auction every `N` seconds**: a timer in the service runs the round and
     stores the contracts; `N` is a service parameter (default 10 s); unmatched
     asks carry over (`PR_M7`, T3.1)
  5. **Serve matched requests**: a contract becomes `ACTIVE` and the buyer calls
     the OpenAI-compatible gateway with the contract id; the gateway sends it to
     the seller's pinned provider, replacing `mock_fulfill()` (`PR_M8`, T3.3)
  6. **QoS**: run the prober and the checker on live contracts so each contract
     gets a `PASSED`, `FAILED`, or `INSUFFICIENT` verdict (needs the paid
     calibration run)
  7. **Reputation**: verdicts update each seller's score, and a seller that fails
     is excluded from the next auction (`PR_M3`, T3.4)
- Steps 1-5 are the skeleton; steps 6-7 add what the papers verify
- Open decisions for steps 6-7: the paper-to-code gap map and OD1-OD10 are in
  `research/Noesis/docs/05-tasks.v0.6.md` at commit `30a7d05` (PR #1198)

## Next Steps

- Turn this idea into a PRD and a design (`/sw_project.write_prd`,
  `/sw_project.write_design`)
- Write the versions in `04-plan.md` and the PRs of the first version in
  `05-tasks.v<X.Y>.md`


## GP Follow-up: Buyer Pilot (2026-12-23)

- The tracer-bullet implementation is merged through PR #1229, including the
  scheduled auction, contract gateway, QoS worker, reputation feedback, automated
  buyers, and operator reputation page. DigitalOcean deployment remains pending.
- GP's immediate priority is a usable end-to-end inference marketplace. Use
  OpenRouter to supply liquidity and invite the research group's students as
  buyers. Real requests must work with QoS monitoring switched off; calibration
  and reputation are later increments to an already functioning market.
- Record the operational lifecycle from orders and matching through provider
  responses, costs, errors, and service health. Extend the existing operator
  dashboard to make those records readable. Use separate keys per buyer and
  agree on prompt-retention/privacy and spend limits before onboarding students.
- Keep the product prototype and video as an animated presentation alongside
  the actual running product. Record the live product once the buyer flow works.
- The ordered implementation specs and acceptance tests for the buyer pilot are
  in `05-tasks.v0.6.md`, section "GP buyer pilot rollout". The previously planned
  calibrated, multi-provider QoS rehearsal remains the verification goal for
  measured delivery (`04-plan.md`, T4.4–T4.6).
