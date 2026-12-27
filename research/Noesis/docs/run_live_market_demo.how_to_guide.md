# Run the Live Market Demo

- Purpose: show Noesis catching a seller that stops delivering what it sold, and
  the next orders moving to another seller
- Cost: free. The providers are scripted and no paid call is made
- Runtime: about 8 minutes to present, after 5 minutes of preparation
- Audience claim: Noesis checks what was delivered, and sellers that miss their
  terms lose access to the next auction

## What Is Real and What Is Scripted

Say this out loud during the demo.

| Part | Status |
| :-- | :-- |
| Auction, contracts, gateway, checks, verdicts, reputation, blocking | The real services and database |
| Groq's and Together's answers and response times | Scripted. No request reaches either company |
| Groq's and Together's prices | Made up for the demo |
| Groq's slowdown | Planted by us. It says nothing about the real Groq |
| Contract window | 60 seconds, shortened from 300 for the demo |
| Auction interval | 5 seconds, shortened from 10 for the demo |

## 1. Prepare (Before the Audience Arrives)

Needs Docker with Compose v2, a clean checkout, and network access for the first
image build. Build the day before: a slow image registry fails the build.

From the repository root (HTTPS avoids needing a GitHub SSH key):

```bash
git -c url."https://github.com/".insteadOf=git@github.com: \
  submodule update --init helpers_root
cd research/Noesis/devops/compose
```

Create private demo credentials once:

```bash
(set -C; umask 077; { for key in POSTGRES_PASSWORD NOESIS_BUYER_1_KEY NOESIS_OPERATOR_KEY NOESIS_CANARY_SCHEDULE_SECRET; do
  printf '%s=%s\n' "$key" "$(openssl rand -hex 32)"
done; printf 'NOESIS_QOS_MODE=demo\nNOESIS_AUCTION_INTERVAL_SECONDS=5\n'; } > .env.presenter)
```

Define a shortcut in the same shell, then start the stack:

```bash
demo() { docker compose -p noesis-presenter --env-file .env.presenter -f docker-compose.noesis.yml "$@"; }
demo up -d --build --wait
```

Shorten the contract window in this demo database only:

```bash
demo exec -T noesis_postgres psql -U noesis -d noesis \
  -c "ALTER TABLE contracts ALTER COLUMN window_max_seconds SET DEFAULT 60"
```

Open `http://localhost:8000` in two browser tabs:

- **Operator tab**: sign in with `NOESIS_OPERATOR_KEY` from `.env.presenter`
- **Buyer tab**: sign in with `NOESIS_BUYER_1_KEY`
- Do not reload either tab: a reload signs you out
- Sign in before sharing the screen, so no key is visible

## 2. Present

### Act 1: A Trade (2 minutes)

1. Operator tab, **Offer capacity**. Choose `Groq`, speed `0.5`, reliability `95`,
   capacity `3000`, minimum price `0.005`. Place the offer
   - Say: "A seller states what it can deliver and the lowest price it accepts."
2. Buyer tab, **Place a buy order**. Speed `1`, reliability `90`, volume `50`,
   maximum price `0.01`. Place the order
   - Say: "The buyer buys an outcome: 90 of 100 answers within one second."
3. Open **Market clears**. The next round matches the order within 5 seconds
   - Say: "Both sides get one price, between what they asked for."
4. Open **Contracts**. The new contract shows 50 of 50 tasks remaining and the
   code a buyer would run
   - Say: "The buyer keeps the OpenAI client and changes the address and key."

Leave this contract unused. Act 2 creates its own contracts.

### Act 2: The Seller Slips and Orders Move (4 minutes)

Start the automated buyer. It also places a dearer offer from Together, `0.008`
against Groq's `0.005`:

```bash
demo --profile simulator run --rm -T \
  -v "$PWD/buyer_simulator.presenter.yaml:/config.yaml:ro" noesis_simulator \
  python -m research.Noesis.noesis_platform.buyer_simulator --config /config.yaml \
  --api-url http://noesis_api:8000 --gateway-url http://noesis_gateway:8000
```

Stay on the operator tab. Open **Seller reputation** and select **Groq** in the
history chart; it opens on another seller. Times count from the first order:

| Time | What happens | What to say |
| :-- | :-- | :-- |
| 0:00 | Orders arrive every 15 seconds | "Every contract gets buyer requests plus hidden test questions." |
| 1:00 | Groq slows from 0.3 to 1.5 seconds | "Groq just got slower. Every answer still arrives, so uptime looks perfect." |
| 1:00-1:45 | Groq's score keeps rising, from 0.800 to about 0.95 | "These contracts were served before the slowdown." |
| 2:05 | First `Failed`, score drops to about 0.67 | "Noesis measured it and failed the contract." |
| 2:25 | Second `Failed`, Groq is **Blocked** below 0.500 | "Two failures and the seller is out of the auction." |
| 2:25 | Open **Contracts**: the newest contract is with **together** | "Nobody intervened. The next order went to a seller that still qualifies." |
| 2:55 | Groq returns on **Probation** at 0.500 | "It must pass three contracts in a row to earn its place back." |
| 3:05 | Groq is **Blocked** again | "A contract from the slowdown was still being checked. It failed too." |
| 3:20 | Together's first contract passes and its score rises | "Together earned a better score by delivering." |
| 3:40 | Groq is on probation again and wins an order | "Groq gets another chance." |

The strongest moment is the switch to Together at about 2:25. If time is short, move to
Act 3 there and let the run finish in the background. Times can shift by about 10
seconds. The slowdown itself ends at 2:30.

### Act 3: The Evidence (2 minutes)

1. Open **Contracts** and scroll the table sideways to reach the state and the
   measured reliability. They are off screen at every window width
2. Open **Operations** and pick a failed contract under **Contract trace**
   - Say: "Every order, call, and verdict is recorded, with who served it."

## 3. Questions to Expect

- **Is this real traffic?** No. The providers are scripted; the market and the checks
  are the real services
- **What happens to buyers when a seller is blocked?** New orders go to other
  eligible sellers, as shown. Contracts already open with the blocked seller stay
  with it until their window ends
- **Why did Together not win from the start?** Its minimum price is higher. Buyers
  go to the cheapest seller that is still allowed to compete
- **Can you catch a cheaper model being swapped in?** The checker supports it, but
  these scripted providers give the same answer for every model. Do not offer to
  show it live

## 4. Reset or Recover

Use a fresh database for every run. The default pilot limit is 1,000 requests per
buyer. One run uses about 800, so a second run would stop part way.

```bash
demo down -v
```

`down -v` deletes this demo's database. Then repeat the start and window steps.

| Problem | Do this |
| :-- | :-- |
| No match | Check that Groq is not blocked and the maximum price is above the minimum |
| `429 buyer_limit_exceeded` | Reset the database |
| Simulator killed part way | Reset the database. The slowdown may still be on |
| Port 8000 or 8001 in use | Set `NOESIS_API_PORT` and `NOESIS_GATEWAY_PORT` in `.env.presenter` |
| Verdicts take 5 minutes | The window step was skipped. Reset and repeat it |
