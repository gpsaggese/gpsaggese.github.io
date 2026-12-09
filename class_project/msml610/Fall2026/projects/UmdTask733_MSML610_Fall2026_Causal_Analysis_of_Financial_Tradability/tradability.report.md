# Which Horizon Can You Trade? Predicting Bitcoin and Ethereum From 5 Minutes to 1 Day After Costs

Renuka Oladri, Sankeerth Billa, Srimlika Nomula

MSML610 Advanced Machine Learning, Fall 2026, University of Maryland. Advisor:
GP Saggese. Issue #733.

## Summary

We asked a simple question: if you try to predict whether Bitcoin (BTC) or
Ethereum (ETH) goes up or down, at which horizon, from 5 minutes to 1 day, can
you make money once you pay for trading?

On average, at none of them. A logistic regression on 17 price features is
right 52% of the time from 5 minutes to 4 hours, which is more than luck
allows. But it is wrong on the bigger moves, so it makes 0 to 2 bp (0.00% to
0.02%) per trade before costs, and nothing survives a 10 bp cost.

The average hides two markets. In calm and normal markets the model has no
edge. In volatile markets (about 30% of 2022-2026) it has one, and it grows
with the horizon: 7.7 to 10.9 bp per trade at 4 hours (about 3 standard errors
from zero) and 28 to 35 bp at 1 day. The result holds with four different
training targets. A backtest that trades only in volatile markets makes money
at 1 day after a 10 bp cost, 25 bp per trade on BTC and 18 bp on ETH, and
still does on BTC when the markets to trade are chosen from earlier years only.

The catch is the number of trades: about 100 a year at 1 day, so no backtest
result is more than 1.7 standard errors from zero, and 2026 lost money on both
coins. It is a lead, not a strategy.

## 1. Why This Matters

Most machine learning papers on price prediction report accuracy. Accuracy is
not money. A trader pays a fee on every trade, and a model that is right a bit
more than half the time can still lose.

The horizon is the main choice a trader makes, and it pulls two ways:
- Short horizons give many trades, so a small edge is easy to tell apart from
  luck. But the price moves little in 5 minutes, so the fee is as big as the
  move
- Long horizons have bigger moves, so the fee matters less. But there are few
  trades, so it is hard to know if a result is real

We wanted to measure this tradeoff on real data, with costs, and without
looking into the future. This is the "what" part of the project: what happens
at each horizon. The "why" (what causes an edge) comes later, as GP suggested
(`D17` in `docs/03-decisions.md`).

## 2. Data

- **Prices**: 5-minute bars for BTCUSDT and ETHUSDT from Binance's public data
  files, 2020-01-01 to 2026-10-01. That is 709,920 bars per coin. Each monthly
  file is checked against the checksum Binance publishes
- **Quality**: no duplicates and 462 missing bars per coin (0.07%). Both coins
  have the same 15 gaps at the same times, so these are Binance outages, not
  problems with one coin. The longest is 5h50m on 2020-02-19, 7 of the 15 start
  at 02:00 UTC, and there is none after 2023-03-24 (`tradability.gaps.ipynb`)
- **Stale bars**: 41 of the 42 bars with zero volume come right before an
  outage. Trading had stopped before the data stopped, so we treat them as part
  of the gap
- **Segments**: we do not fill gaps of 1 hour or more. The data is split into
  16 segments, and every feature and label is computed inside one segment
- **Features**: 17 per bar, all from the past: returns over the last 1 to 48
  bars, volatility over the last hour, day, and week, volume against its last
  day, the bar's range, 1-day and 7-day momentum, the time of day and the day
  of the week, and the other coin's recent returns
- **Equities**: for comparison we also used SPY (the S&P 500 ETF) from Yahoo
  Finance, hourly and daily

Details are in `docs/data_sources.reference.md`.

## 3. How We Measure Tradability

A trade bets on the direction of the next move over one horizon: long if we
expect up, short if we expect down. If the bet is right we earn the size of the
move |r|, if it is wrong we lose it. We use one decision every horizon, so
trades do not overlap (`D11`).

**Hit rate and weighted hit rate.** The hit rate is the share of trades in the
right direction. The weighted hit rate is the share of |r| in the right
direction: big moves count more. The PnL before costs is positive only if the
weighted hit rate is above 0.5. As Section 4.2 shows, the two can disagree.

**The minimum hit rate p\*.** To be 95% sure a hit rate p is not luck after N
trades, the textbook formula is p\* = 1/2 + 1.645 / (2 sqrt(N)). It assumes
every move has the same size. Crypto moves do not: a few large ones dominate
the PnL. We replace N with an effective number of trades,

N_eff = (sum |r|)^2 / sum r^2,

which equals N when all moves have the same size and is smaller when a few
moves dominate (`D6`).

**Costs.** We subtract 10 bp from each trade (a round trip). GP said 10 bp is
on the expensive side, so we also sweep it from 0 to 20 bp (`D13`).

**No look-ahead.** Models are fit walk forward by year: for each test year
from 2022, we fit on all the data before it, with a gap of one horizon before
the test year so no training label overlaps it ("purging", from López de
Prado's book [1]). Unit tests change the future data and check that no feature
or prediction changes.

## 4. What We Tried

### 4.1 How Good Does a Guesser Have to Be?

Before any model, we simulated guessers with a fixed hit rate on real BTC and
ETH returns (Exercise 1 from #381) and counted how often they made money.

![p* against the simulation](tradability.report.figs/p_star_vs_simulation.png)

*Figure 1. Chance of a profit against the hit rate, BTC and ETH, 1h and 1d,
2020-2026. The dotted line is the textbook p\*, the dashed line our corrected
p\*. The red line is 95%.*

- At 1h (59,127 trades) the textbook p\* is 0.5034. At that hit rate a guesser
  makes money only about 80% of the time, not 95%
- With N_eff (21,372 for BTC at 1h, 1,094 at 1d) the corrected p\* is 0.5056 at
  1h and 0.5249 at 1d, which is where the simulation crosses 95%
- The correction also works on SPY: in all five cases we tried, the corrected
  p\* sits where the simulation crosses 95%. SPY needs about 52.5% at 1h against
  51% for BTC, because the stock market is open fewer hours, so there are fewer
  trades

### 4.2 Can a Model Beat That?

We compared three ways of guessing at each horizon, tested on 2022-2026:
- **Always buy**: the simplest baseline
- **Momentum**: bet that the move over the last horizon continues
- **Logistic regression** on the 17 features

| Horizon | Trades | BTC hit rate | BTC weighted | BTC bp/trade | ETH hit rate | ETH weighted | ETH bp/trade |
| :------ | -----: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: |
| 5m | 496,000 | 0.518 | 0.501 | 0.02 | 0.520 | 0.498 | -0.06 |
| 15m | 166,000 | 0.521 | 0.506 | 0.20 | 0.523 | 0.501 | 0.02 |
| 1h | 41,400 | 0.523 | 0.503 | 0.21 | 0.521 | 0.498 | -0.19 |
| 4h | 10,400 | 0.527 | 0.512 | 1.58 | 0.519 | 0.507 | 1.30 |
| 1d | 1,700 | 0.501 | 0.513 | 4.75 | 0.521 | 0.519 | 9.39 |

*Table 1. Logistic regression, test 2022-01-01 to 2026-10-01, before costs.*

- The logistic regression is right 52% of the time from 5m to 4h, above p\*
  (50.2% to 51.3% there). By the usual test it has skill
- But its weighted hit rate is about 0.50. The moves it gets wrong are 5-10%
  bigger than the ones it gets right (BTC at 1h: 35 bp against 32 bp). So it
  makes almost nothing: 0 to 2 bp per trade up to 4h
- Momentum is right only 46% to 49% of the time from 5m to 4h. Short moves
  tend to reverse, not continue
- At 1d the logistic regression is long 90% of the time, so it is close to
  always buying

### 4.3 Costs Decide the Horizon

- The highest cost at which the best of the three models still breaks even is
  0.02 bp at 5m, 0.2 to 0.3 bp at 15m and 1h, 1.3 to 1.6 bp at 4h, and 7.1 bp
  (BTC) and 9.4 bp (ETH) at 1d
- So from 5m to 1h even a 2 bp cost makes every model lose
- At 10 bp nothing makes money at any horizon. The closest is the logistic
  regression on ETH at 1d, at 9.4 bp before costs
- With a 10 bp cost, the hit rate needed for a 95% chance of profit goes from
  over 100% at 5m (impossible) to 55-56% at 1d
- Only 1d survives a 5 bp cost: always buying on BTC (2.1 bp, from the
  2020-2026 uptrend) and the logistic regression on ETH (4.4 bp)

So the answer to "which horizon is best" depends mostly on the cost. With free
trading, short horizons are as good as long ones. With any realistic cost,
only the longest is left.

### 4.4 The Average Hides Two Markets

We labeled every moment by its market condition, from past data only (`D18`):
- **Volatility**: the last 7 days' volatility against its own past year.
  Bottom third is calm, top third is volatile
- **Trend**: the last 7 days' move divided by its volatility. Above 1 is
  rising, below -1 is falling

Then we split the trades of Section 4.2 by condition, without refitting
(`D19`). In 2022-2026 the market was calm about 40% of the time, normal 30%,
and volatile 30%.

| Coin | Condition | 1h bp (t) | 4h bp (t) | 1d bp (t) |
| :--- | :-------- | :-------- | :-------- | :-------- |
| BTC | Calm | -0.27 (-0.8) | -1.36 (-1.0) | -4.1 (-0.5) |
| BTC | Normal | -0.46 (-1.0) | 0.13 (0.1) | -10.8 (-1.0) |
| BTC | Volatile | **1.67 (2.6)** | **7.65 (3.1)** | **35.4 (2.4)** |
| ETH | Calm | -0.86 (-2.0) | -3.39 (-1.9) | -7.4 (-0.6) |
| ETH | Normal | -1.84 (-3.0) | -2.67 (-1.1) | 11.7 (0.7) |
| ETH | Volatile | **2.21 (2.7)** | **10.94 (3.5)** | **28.4 (1.6)** |

*Table 2. Logistic regression PnL per trade before costs, by volatility
condition, with t-stats. Test 2022-2026.*

![Weighted hit rate by regime](tradability.report.figs/weighted_hit_rate_by_regime.png)

*Figure 2. Weighted hit rate of the logistic regression by condition, with
error bars. Top: volatility. Bottom: trend.*

- In calm and normal markets the model has no edge, and loses a little at most
  horizons
- In volatile markets the weighted hit rate climbs with the horizon, from 0.50
  at 5m to 0.54 at 4h and 0.55-0.58 at 1d
- At 4h this is about 3 standard errors from zero on both coins, and positive
  in 9 of 10 coin-years. It shrinks over time: in 2026 it is 1.4 bp on BTC
  and -2.5 bp on ETH
- Always buying does not show the same pattern (at most 1.5 standard errors),
  so the edge comes from the model, not from prices rising more in volatile
  times
- The trend split shows much less: a rising week continues a little, and short
  moves reverse in every condition

We tested 90 groups per condition type (2 coins, 5 horizons, 3 models, 3
conditions), so about 5 would pass 2 standard errors by chance. The
volatile-market edge holds on both coins and at four horizons, which makes
chance unlikely, but it needs new data to confirm.

### 4.5 Is It the Training Target?

GP asked whether the result depends on what the model is trained to predict
(#905). We refit the same linear model on four targets, keeping the same
trades (`D20`):
- **Sign**: up or down (the original)
- **Weighted sign**: up or down, with each sample weighted by |r|
- **Large moves**: up or down, trained only on moves bigger than 10 bp
- **Return**: the return itself (ridge regression), trading its sign

| Target | BTC 4h volatile bp (t) | ETH 4h volatile bp (t) |
| :----- | :--------------------- | :--------------------- |
| Sign | 7.7 (3.1) | 10.9 (3.5) |
| Large moves | 8.1 (3.2) | 11.1 (3.6) |
| Weighted sign | 6.0 (2.4) | 2.0 (0.7) |
| Return | 4.7 (1.9) | 3.9 (1.2) |

*Table 3. PnL per trade before costs at 4h in volatile markets, by training
target. Test 2022-2026.*

- Overall no target does better than the sign. The weighted hit rate stays at
  0.50 +/- 0.01 from 5m to 1h for all four, the best horizon is still 1d, and
  nothing makes money at 10 bp
- We expected weighting by |r| to fix the "wrong on the big moves" problem.
  It did not: the weighted and return targets are worse at 4h and 1d
- All four targets lose in calm markets and make money in volatile ones. At 4h
  in volatile markets each target is positive in 9 of 10 coin-years

So the volatile-market edge is not an accident of how the model was trained.

### 4.6 Backtest: Trade Only in Volatile Markets

Finally we traded the logistic regression from 2022 to 2026, paying 10 bp per
trade, one unit per trade, PnLs added and not compounded (`D22`). Three rules:
- **All**: trade at every decision time
- **Volatile**: trade only in volatile markets. This rule was chosen after
  seeing Section 4.4, so it uses hindsight
- **Walk forward**: in each year, trade a condition only if it made money after
  costs in the earlier years, starting from 2021 (`D21`). No hindsight

| Coin | Horizon | Rule | Trades | bp/trade | t | Sharpe | Total | Max drawdown |
| :--- | :------ | :--- | -----: | -------: | -: | -----: | ----: | -----------: |
| BTC | 1h | Volatile | 11,481 | -8.3 | -12.8 | -5.85 | -957% | -971% |
| BTC | 4h | Volatile | 2,868 | -2.3 | -0.9 | -0.43 | -67% | -136% |
| BTC | 1d | All | 1,725 | -5.2 | -0.8 | -0.38 | -91% | -136% |
| BTC | 1d | Volatile | 475 | **25.4** | 1.7 | 0.78 | +120% | -39% |
| BTC | 1d | Walk forward | 342 | **27.4** | 1.7 | 0.79 | +94% | -39% |
| ETH | 1h | Volatile | 12,938 | -7.8 | -9.7 | -4.42 | -1008% | -1037% |
| ETH | 4h | Volatile | 3,236 | 0.9 | 0.3 | 0.14 | +30% | -105% |
| ETH | 1d | All | 1,725 | -0.6 | -0.1 | -0.03 | -11% | -137% |
| ETH | 1d | Volatile | 539 | **18.4** | 1.0 | 0.47 | +99% | -52% |
| ETH | 1d | Walk forward | 884 | 7.4 | 0.6 | 0.26 | +66% | -89% |

*Table 4. Backtest of the logistic regression at 10 bp per trade, 2022-01-01
to 2026-10-01. Total and drawdown are in units of the position (100% = one
position's value), since PnLs are added and not compounded: at 1h, -957% means
the summed losses of 11,481 trades equal 9.6 times the position. Sharpe is
annualized.*

![Cumulative PnL at 10 bp](tradability.report.figs/cumulative_pnl_10bp.png)

*Figure 3. Cumulative PnL at 10 bp per trade, 4h and 1d, for each rule and for
always buying.*

- 1h loses with every rule. 4h about breaks even at 10 bp, but makes money at
  5 bp: 2.7 bp per trade on BTC and 5.9 bp on ETH in volatile markets
- 1d in volatile markets makes money on both coins: 25.4 bp per trade on BTC
  (Sharpe 0.78) and 18.4 bp on ETH (Sharpe 0.47). It still makes money at
  20 bp (15.4 and 8.4 bp)
- Without hindsight it still works on BTC (27.4 bp per trade; the rule only
  starts in 2024, once volatile markets had made money in the earlier years)
  and less on ETH (7.4 bp)
- Always buying in volatile markets at 1d makes 12.3 bp on BTC and -3.2 bp on
  ETH, so the model adds about 13 to 22 bp per trade on top of the market move

How sure:
- No result is 2 standard errors from zero. The best t-stat is 1.7, because
  there are only about 100 daily trades a year
- The yearly PnL at 1d in volatile markets is positive in 3 of 5 years on each
  coin, and negative in 2026 on both (January to September only)
- Drawdowns are large: 39% to 52% of the position, and 89% on ETH with the
  walk-forward rule

## 5. What Worked and What Did Not

Worked:
- The N_eff correction to p\*. It matches the simulation for BTC, ETH, and SPY,
  at 1h and 1d
- Splitting by volatility. It found an edge that the average hid, on both
  coins and at four horizons
- The volatile-market edge survives a change of training target, a split by
  year, and choosing the condition without hindsight (on BTC)
- Trading only in volatile markets at 1d makes money after a 10 bp cost in the
  backtest

Did not work:
- No model makes money on average at any horizon after a 10 bp cost
- A 52% hit rate did not mean a profit
- Weighting the training by move size did not fix the big-move problem; it made
  4h and 1d worse
- Momentum: short moves reverse
- The trend split found little
- The walk-forward rule picked the wrong condition on ETH at 4h in 2022 (normal
  markets, based on 2021 alone) and lost

## 6. Lessons Learned

1. **Accuracy is not profit.** A model can be right more often and still lose,
   if it is wrong on the big moves. The weighted hit rate is the number to
   compare with 0.5, not the hit rate.
2. **Fat tails break textbook statistics.** The p\* formula assumes equal-size
   moves. With crypto returns it promised 95% confidence and gave 80%. Counting
   effective trades fixed it.
3. **Costs pick the horizon.** Before costs the short horizons looked as good
   as the long ones. A cost of 2 bp removed everything up to 1h.
4. **Averages can hide the signal.** The overall result was "nothing works".
   The same trades, split by market condition, showed an edge 3 standard
   errors from zero.
5. **Hindsight is easy to miss.** "Trade only in volatile markets" sounds like
   a finding, but we chose it after seeing the data. Only the walk-forward rule
   is a fair test, and it is weaker.
6. **Few trades limit what you can claim.** The most profitable horizon is the
   one with the fewest trades. At about 100 trades a year, even 25 bp per trade
   is only 1.7 standard errors.
7. **Data cleaning changes results.** Zero-volume bars before outages are stale
   prices, not trades. Features that span a gap mix two different markets.

## 7. Limitations

- Two coins only, both large, and strongly correlated
- One period (2020-2026), mostly a rising market
- One exchange's prices; the 10 bp cost is a single number for fees and
  spread, with no market impact
- A wrong call is assumed to lose the full move (`D4`). GP is double-checking
  this choice
- The volatile-market rule was found by looking at the test years. Only the
  walk-forward version avoids this
- We measured what happens, not why (`D17`). We do not know yet why the edge
  appears only in volatile markets

## 8. Next Steps

1. Run the same pipeline on more coins (e.g., SOL, BNB, XRP) and on earlier
   years, to get more trades and a true out-of-sample test of the 1d
   volatile-market result
2. Let the 7-day features run across short gaps (forward fill, documented,
   with a warning and an option to turn it off), as agreed on #915
3. Ask why: test what in volatile markets creates the edge (e.g., larger moves
   against a fixed cost, or more trend-following traders), which is the causal
   part of the project

## References

[1] M. López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018.
Chapter 7 (purged cross-validation).

[2] Binance public market data, https://data.binance.vision.

[3] Yahoo Finance, via the `yfinance` Python package.

Every number comes from the notebooks listed in `README.md`, in the same
order as the sections.
