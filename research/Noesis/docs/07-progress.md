# Noesis MVP — Progress

- What's done, what we learned, what's next. Canonical roadmap:
  `04-plan.md` (roadmap and MVP execution plan); decisions:
  `03-decisions.md`

## Status

| Milestone | Target | Status |
|---|---|---|
| M0 Setup | 10/9 | ✅ 9/30 |
| M1 Gateway | 10/30 | ✅ PR #597 merged 10/10 (spend cap added in #1245, `03-decisions.md` D40) |
| M2 Checker | 11/20 | 🟨 foundation, candidate bank, calibration runtime, probing, window closing (PRs #744, #747, #749), and offline replay (PR #832) merged; the reviewed paid calibration remains |
| M3 Market loop | 11/20 | 🟨 round runner, scenarios, report helpers, in-memory notebook, supply asks, and credit ledger merged; order ids, compatibility filter, contract lifecycle, reputation, scheduler, and real fulfillment remain |
| M4 Demo | 12/11 | Not started |

- Tests: PR #604 added 28 focused checker/database tests; GP's original tests were
  unchanged
- Tests (2026-12-21, master `6982923a`, local run without PostgreSQL or Docker):
  972 passed, 2 failed, 45 skipped (35 need the test PostgreSQL, 10 need Docker)
  - `monitor/test/test_monitor_runtime.py::Test_execute_monitoring::test2` expects
    `runtime timeout` and gets `timeout`
  - `monitor/test/test_monitor_fingerprint_report.py::TestWriteFingerprintArtifacts::test1`
    fails only because `torch` was not installed
- Live-verified: OpenAI SDK -> gateway -> OpenRouter -> Groq / CoreWeave, every
  request logged with contract, seller, served provider, latency, cost

## Built

- Gateway and its database: see the file table in `02.1-design.gateway.md`
- Checker foundation: deterministic grading and selection, evidence classification,
  separate latency/quality confidence bounds, verdicts, and PostgreSQL persistence
  (`02.2-design.checker.md`)
- Checker runtime: versioned 300-question candidate bank, pluggable capability
  measurement, persisted calibration with an activation gate, secret scheduled
  probing, server-owned graded evidence, atomic window finalization, and a mocked
  market-facing verdict boundary
- Offline replay: deterministic scenario generation, production-checker execution,
  exact analytic predictions, and reproducible JSON/CSV/Markdown findings over
  30,000 simulated contracts
- Market reporting: scenarios (`market/scenarios.py`), report tables and plots
  (`market/auction_report.py`, `market/auction_plot.py`), offline demo
  (`scripts/demo_auction_report.py`), in-memory notebook
  (`notebooks/market_in_memory.ipynb`)
- Standalone model monitoring: one-shot monitor (`monitor/`), window metrics, and
  capability-drift, fingerprint, and CUSUM experiments with findings under
  `docs/findings/model_drift_*`
- `scripts/detection_math.py`: exact false-alarm / detection rates for the
  violation rules (`03-decisions.md` D1, D2)
- `scripts/spike_openrouter.py` + `findings/openrouter_spike.md`: real provider
  measurements

## Findings

1. **Pinning works on OpenRouter** (9/30): 8 of 11 Llama 3.3 70B endpoints usable;
   100% of served calls came from the pinned provider; the whole check cost $0.0026
2. **Same model, different quality**: providers serve fp8 / bf16 / fp16 versions;
   Novita (bf16) once answered a math question with `!!!!!!!!`, caught by a
   known-answer probe on the first test
3. **~10x latency spread** for the same model (p95 0.26 s CoreWeave -> 2.44 s
   SambaNova)
4. **The paper's violation rule flags healthy sellers 44–100% of the time**; the
   upper-bound rule ~0.002% (D1). Merging speed and quality catches a model swap
   2.6% of the time, so they're scored separately (D2)
5. **Easy questions can't expose a model swap** (10/4): Llama 3.1 8B answered
   "9.9 vs 9.11" correctly; canaries must be calibrated (D3)
6. **Graders must normalize**: Groq answered `Canberra.`, CoreWeave `Canberra`
7. **Sync folders corrupt git repos**: iCloud duplicated files inside `.git`;
   clone outside synced folders (`09-onboarding.md`)
8. **Offline checker replay matches the analytic model** (10/31): all six scenarios
   passed; healthy produced 0/5,000 false alarms, weak-model detection was 81.76%
   versus 82.81% predicted, and borderline latency was 31.84% versus 33.19%
9. **Sellers bill 1.75 to 5.1 characters per prompt token** (11/12): see the
   [research Gdoc](https://docs.google.com/document/d/1SzrZSrdrpSwFyXWyjdmYOlcaDSjWxw0hXNiI9JkBhmw/edit) and `notebooks/prompt_tokens.ipynb`

## Next

1. Run the reviewed paid calibration (T2.2) and replace the placeholder in
   `findings/calibration.md`
2. Close the market loop with a fake gateway (M3): order ids and standing asks
   (T3.1), compatibility filter on `l_max`/`r_min` (T3.2), contract lifecycle in
   place of `mock_fulfill()` (T3.3), reputation with block, cooldown, and probation
   (T3.4), and the timer scheduler (T3.5)
3. Connect the checker's `VerdictSink` to the reputation adapter
4. Build the integrated demo (M4): simulator, dashboard, one-command start, and the
   recorded 60-minute run
5. Fix the failing `monitor_runtime` test

## History

| Date | Done |
|---|---|
| 9/29 | GP's prototype running; PRD v0.2 + plan; schema; spike script |
| 9/30 | OpenRouter spike: 8 usable providers |
| 10/1 | Settings, async DB pool, migrations |
| 10/4 | Seed data; provider interface + OpenRouter adapter (blame rules) + fake provider; routing; request log; OpenAI-compatible endpoints; demo faults. **M1 complete** |
| 10/6 | Ported into `research/Noesis/` following the repo's conventions; first PR prepared |
| 10/10 | PR #597 merged: setup, persistent gateway, OpenRouter adapter, routing, logging, and fault injection |
| 10/11 | PR #604 merged: checker contracts, deterministic grading, evidence/statistics/verdict logic, and persistence |
| 10/17 | Added the v1 candidate bank, live-calibration runtime and report, pluggable capability measurement, and scheduled prober; paid calibration remains pending review |
| 10/18 | PR_S9: supply adapter turns OpenRouter endpoint prices into one ask per seed seller before each round (`market/supply_adapter.py`, `noesis_platform/supply_feed.py`; D25 to D27) |
| 10/23 | Split standalone model monitoring and nerfing detection into `PR_S13`-`PR_S16`; no runtime behavior changed |
| 10/25 | PR_S4 stacked implementation adds eligible-evidence readiness, atomic window finalization, mocked verdict reporting, and probe-before-checker worker integration |
| 10/25 | PR_M10: extracted the Python-only market runner and contract store; API delegates without response changes; five M11 regimes validated through the runner (D29) |
| 10/28 | PR_P4: free credit ledger gates `POST /bids` on `n_tasks * p_max` and debits each cleared contract once (`market/credit_ledger.py`, `noesis_platform/platform_api.py`; D30, D31) |
| 10/31 | Offline replay runs six checker scenarios over five seeds and 30,000 contracts; all observed rates agree with exact analytic predictions and reproducible JSON/CSV/Markdown findings are generated |
| 11/12 | Prompt-token experiment measures billed tokens per character on the seed sellers (`scripts/experiment_prompt_tokens.py`, `data/prompt_tokens/`) |
| 11/17 | Notebook fits and plots the prompt tokens billed per character (`notebooks/prompt_tokens.ipynb`) |
| 11/17 | Gateway rejects prompts estimated above `NOESIS_MAX_PROMPT_TOKENS` with a 400 `context_length_exceeded` before any provider call (D36) |
| 11/6 | M12 merged in four units (PRs #866, #867, #868, #869); PR_S6 offline replay merged (PR #832); PR_S13 monitoring spec (PR #737) and PR_S14 standalone monitor (PR #739) merged |
| 11/7 | PR_S16 phase 1: offline capability-drift harness merged (PR #884) |
| 11/8 | PR_M13: in-memory market notebook merged (PR #887) |
| 11/18 | Live QoS drift experiments merged: controlled warm-up, Hamming-MMD fingerprint, stability, offline CUSUM pilot (PR #953) |
| 11/21 | Prompt-token cap merged in three parts (PRs #956, #957, #958) |
| 12/21 | Audit of plan versus merged work: `04-plan.md` checkboxes and statuses updated; local test run 972 passed, 2 failed, 45 skipped |

- 11/5: M12 tables, volume summaries, plotting helpers, and an offline reviewer
  demo implemented locally; four small review units prepared (issue #631).
