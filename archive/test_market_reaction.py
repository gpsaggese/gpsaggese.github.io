import pandas as pd
from pathlib import Path


def load_prices(ticker):
    """Load yfinance CSV and remove its extra header rows."""

    path = Path(f"data/raw/prices/{ticker}.csv")

    prices = pd.read_csv(
        path,
        skiprows=[1, 2],
        index_col=0
    )

    prices.index = pd.to_datetime(prices.index).normalize()

    # Ensure price columns are numeric
    for col in ["Open", "Close", "Adj Close"]:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")

    # Calculate adjusted opening price
    prices["Adj Open"] = (
        prices["Open"] * prices["Adj Close"] / prices["Close"]
    )

    prices = prices.dropna(
        subset=["Adj Open", "Adj Close"]
    )

    return prices.sort_index()


def calculate_event_return(stock, spy, event):

    filing_date = pd.Timestamp(event["filing_date"])

    # Previous trading session on or before filing date
    previous_sessions = stock.index[stock.index <= filing_date]

    if len(previous_sessions) == 0:
        return None

    start_date = previous_sessions[-1]

    # Second trading session strictly after filing date
    future_sessions = stock.index[stock.index > filing_date]

    if len(future_sessions) < 2:
        return None

    end_date = future_sessions[1]

    # Confirm SPY has matching trading dates
    if start_date not in spy.index or end_date not in spy.index:
        return None

    # Calculate adjusted close-to-close returns
    stock_return = (
        stock.loc[end_date, "Adj Close"]
        / stock.loc[start_date, "Adj Close"]
    ) - 1

    spy_return = (
        spy.loc[end_date, "Adj Close"]
        / spy.loc[start_date, "Adj Close"]
    ) - 1

    abnormal_return = stock_return - spy_return

    return {
        "filing_date": event["filing_date"],
        "accession_number": event["accession_number"],
        "reaction_start": start_date.strftime("%Y-%m-%d"),
        "reaction_end": end_date.strftime("%Y-%m-%d"),
        "stock_return": stock_return,
        "spy_return": spy_return,
        "abnormal_return": abnormal_return,
        "abs_abnormal_return": abs(abnormal_return)
    }

# Load earnings candidates
events = pd.read_csv(
    "data/processed/AAPL_earnings_candidates.csv"
)

# Load AAPL and SPY price data
aapl = load_prices("AAPL")
spy = load_prices("SPY")

results = []

for _, event in events.iterrows():

    result = calculate_event_return(aapl, spy, event)

    if result is None:
        print(
            f"Skipping event on {event['filing_date']}: "
            "insufficient price data"
        )
        continue

    results.append({
        "ticker": "AAPL",
        "filing_date": event["filing_date"],
        "accession_number": event["accession_number"],
        **result,
    })


# Create final DataFrame
output = pd.DataFrame(results)

output_path = Path(
    "data/processed/AAPL_market_reaction.csv"
)

output.to_csv(output_path, index=False)

print("\nMarket reaction results:")
print(output.to_string(index=False))

print(f"\nSaved results to: {output_path}")
