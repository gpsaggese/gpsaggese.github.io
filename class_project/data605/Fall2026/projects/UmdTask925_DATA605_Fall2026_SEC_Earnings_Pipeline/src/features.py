
import pandas as pd
from pathlib import Path

from src.config import PRICE_DIR, PROCESSED_DIR


# --------------------------------------------------
# Load historical stock prices
# --------------------------------------------------

def load_price_history(ticker):

    path = PRICE_DIR / f"{ticker}.csv"

    if not path.exists():
        print(f"Missing price file: {path}")
        return None

    prices = pd.read_csv(
        path,
        skiprows=[1, 2],
        index_col=0
    )

    prices.index = pd.to_datetime(
        prices.index
    ).normalize()

    prices["Adj Close"] = pd.to_numeric(
        prices["Adj Close"],
        errors="coerce"
    )

    prices = prices.dropna(
        subset=["Adj Close"]
    ).sort_index()

    # Daily percentage returns
    prices["daily_return"] = (
        prices["Adj Close"].pct_change(fill_method=None)
    )

    return prices


# --------------------------------------------------
# Feature 1: Trailing 20-day volatility
# --------------------------------------------------

def calculate_volatility(prices, cutoff_date):

    if prices is None:
        return None

    cutoff_date = pd.Timestamp(
        cutoff_date
    ).normalize()

    historical_returns = prices.loc[
        prices.index <= cutoff_date,
        "daily_return"
    ].dropna()

    # Require 20 completed daily returns
    trailing_returns = historical_returns.tail(20)

    if len(trailing_returns) < 20:
        return None

    return trailing_returns.std()

# --------------------------------------------------
# Feature: Trailing 20-day stock momentum
# --------------------------------------------------

def calculate_momentum(prices, cutoff_date):

    if prices is None:
        return None

    cutoff_date = pd.Timestamp(
        cutoff_date
    ).normalize()

    historical_prices = prices.loc[
        prices.index <= cutoff_date,
        "Adj Close"
    ].dropna()

    # Need 21 prices to calculate a 20-session return
    trailing_prices = historical_prices.tail(21)

    if len(trailing_prices) < 21:
        return None

    return (
        trailing_prices.iloc[-1] /
        trailing_prices.iloc[0]
    ) - 1

# --------------------------------------------------
# Feature 2: Previous completed earnings reaction
# --------------------------------------------------

def calculate_previous_reaction(events):

    events = events.copy()

    events["previous_abs_abnormal_return"] = float("nan")

    events["acceptance_time_et"] = pd.to_datetime(
        events["acceptance_time_et"],
        utc=True
    )

    events["reaction_start"] = pd.to_datetime(
        events["reaction_start"]
    )

    events["reaction_end"] = pd.to_datetime(
        events["reaction_end"]
    )

    for ticker, group in events.groupby("ticker"):

        group = group.sort_values(
            "acceptance_time_et"
        )

        previous_events = []

        for idx, event in group.iterrows():

            # Only use earlier announcements whose
            # market-reaction windows have already ended.
            completed = [
                previous
                for previous in previous_events
                if previous["reaction_end"] < event["reaction_start"]
            ]

            if completed:

                most_recent = max(
                    completed,
                    key=lambda x: x["acceptance_time_et"]
                )

                events.loc[
                    idx,
                    "previous_abs_abnormal_return"
                ] = most_recent["abs_abnormal_return"]

            previous_events.append(event)

    return events


# --------------------------------------------------
# Main feature engineering pipeline
# --------------------------------------------------

def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    input_path = (
        PROCESSED_DIR / "earnings_events.csv"
    )

    output_path = (
        PROCESSED_DIR / "earnings_features.csv"
    )

    events = pd.read_csv(input_path)

    print("Loaded earnings events:", len(events))

    # Load each company's price history once
    tickers = events["ticker"].unique()

    price_data = {}

    for ticker in tickers:

        print(f"Loading prices: {ticker}")

        price_data[ticker] = load_price_history(
            ticker
        )

    # Load SPY separately as the market benchmark
    print("Loading SPY benchmark prices")

    spy_prices = load_price_history("SPY")

    # Feature 1: 20-day volatility
    volatility_values = []

    for _, event in events.iterrows():

        prices = price_data[event["ticker"]]

        volatility = calculate_volatility(
            prices,
            event["reaction_start"]
        )

        volatility_values.append(volatility)

    events["volatility_20d"] = volatility_values
        # Feature: 20-day market volatility (SPY)
    market_volatility_values = []

    # Feature: 20-day stock momentum
    momentum_values = []

    for _, event in events.iterrows():

        cutoff_date = event["reaction_start"]

        market_volatility = calculate_volatility(
            spy_prices,
            cutoff_date
        )

        stock_momentum = calculate_momentum(
            price_data[event["ticker"]],
            cutoff_date
        )

        market_volatility_values.append(
            market_volatility
        )

        momentum_values.append(
            stock_momentum
        )

    events["market_volatility_20d"] = (
        market_volatility_values
    )

    events["stock_momentum_20d"] = (
        momentum_values
    )

    # Feature 2: Previous completed earnings reaction
    events = calculate_previous_reaction(events)

    # Feature 3: Announcement timing
    # market_period is already available in the event dataset.

    # Save engineered dataset
    events.to_csv(
        output_path,
        index=False
    )

    print("\nFeature engineering complete.")
    print("Saved:", output_path)

    print("\nDataset shape:", events.shape)

    print("\nFeature missing values:")
    print(
        events[
            [
                "volatility_20d",
                "market_volatility_20d",
                "stock_momentum_20d",
                "previous_abs_abnormal_return"
            ]
        ].isna().sum()
    )


    print("\nFeature summary:")
    print(
        events[
            [
                "volatility_20d",
                "market_volatility_20d",
                "stock_momentum_20d",
                "previous_abs_abnormal_return",
                "abs_abnormal_return"
            ]
        ].describe()
    )

if __name__ == "__main__":
    main()
