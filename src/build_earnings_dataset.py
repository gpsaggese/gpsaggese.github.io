import re
import time
import html
import requests
import pandas as pd

from html.parser import HTMLParser
from pathlib import Path

from src.config import (
    SEC_DIR,
    PRICE_DIR,
    PROCESSED_DIR,
    USER_AGENT,
    COMPANY_FILE,
    START_DATE,
    END_DATE
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ET_TIMEZONE = "America/New_York"
SEC_REQUEST_DELAY = 0.12

CONFIRMED_DUPLICATE_FILINGS = {
    "0001551152-22-000012"
}

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
    "Host": "www.sec.gov"
}

session = requests.Session()
session.headers.update(HEADERS)


# --------------------------------------------------
# HTML text extraction
# --------------------------------------------------

class FilingTextParser(HTMLParser):

    def __init__(self):
        super().__init__()
        self.text_parts = []

    def handle_data(self, data):
        self.text_parts.append(data)

    def get_text(self):
        return " ".join(self.text_parts)


def extract_text(document):

    parser = FilingTextParser()
    parser.feed(document)

    return html.unescape(parser.get_text())


def contains_item_202(document):

    text = extract_text(document).lower()

    pattern = re.compile(
        r"\bitem\s*2[.\s]*02\b"
    )

    for match in pattern.finditer(text):

        context = text[match.start():match.start() + 500]

        if "results of operations and financial condition" in context:
            return True

    return False


# --------------------------------------------------
# SEC filing extraction
# --------------------------------------------------

def get_filing_records(submissions):
    """
    Convert SEC column-oriented submission data into individual records.
    Supports both current and historical submissions.
    """
    if not isinstance(submissions, dict):
        return []

    if "filings" in submissions:
        recent = submissions.get("filings", {}).get("recent", {})
    else:
        recent = submissions

    if not isinstance(recent, dict):
        return []

    forms = recent.get("form", [])
    records = []

    for i in range(len(forms)):
        record = {
            key: values[i]
            for key, values in recent.items()
            if isinstance(values, list) and len(values) > i
        }
        records.append(record)

    return records


def load_all_filings(ticker):

    path = SEC_DIR / f"{ticker}.json"

    if not path.exists():

        print(f"Missing SEC file: {path}")
        return []

    import json

    with open(path, "r") as f:
        data = json.load(f)

    # Your existing FetchFilings task saves this wrapper
    current = data.get("current", data)

    records = get_filing_records(current)

    # Include historical submission pages, if available
    for historical_page in data.get("historical", []):

        historical_data = historical_page.get("data", {})

        records.extend(
            get_filing_records(historical_data)
        )

    # Remove duplicate accessions
    unique_records = {}

    for record in records:

        accession = record.get("accessionNumber")

        if accession:
            unique_records[accession] = record

    return list(unique_records.values())


def download_filing_document(
    cik,
    accession,
    primary_document,
    ticker
):

    """
    Download and cache the primary SEC filing document.
    """

    document_dir = SEC_DIR / "documents" / ticker
    document_dir.mkdir(parents=True, exist_ok=True)

    safe_document = Path(primary_document).name

    filename = (
        f"{accession.replace('-', '')}_{safe_document}"
    )

    document_path = document_dir / filename

    # Reuse previously downloaded documents
    if document_path.exists():

        return document_path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

    accession_clean = accession.replace("-", "")
    cik_clean = str(cik).strip().lstrip("0")

    url = (
        "https://www.sec.gov/Archives/edgar/data/"
        f"{cik_clean}/{accession_clean}/{primary_document}"
    )

    time.sleep(SEC_REQUEST_DELAY)

    response = session.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    document_path.write_text(
        response.text,
        encoding="utf-8"
    )

    return response.text


def parse_acceptance_time(value):

    """
    Convert SEC acceptanceDateTime into Eastern Time.

    Handles ISO timestamps and legacy YYYYMMDDHHMMSS
    timestamps.
    """

    if pd.isna(value) or not str(value).strip():
        return pd.NaT

    value = str(value).strip()

    try:

        if re.fullmatch(r"\d{14}", value):

            timestamp = pd.to_datetime(
                value,
                format="%Y%m%d%H%M%S"
            )

            return timestamp.tz_localize(
                ET_TIMEZONE
            )

        timestamp = pd.to_datetime(
            value,
            utc=True
        )

        return timestamp.tz_convert(
            ET_TIMEZONE
        )

    except (ValueError, TypeError):

        return pd.NaT


def extract_earnings_events(ticker, cik):

    print(f"\nProcessing SEC filings: {ticker}")

    filings = load_all_filings(ticker)

    events = []
    errors = []

    for filing in filings:

        form = filing.get("form", "")

        # Focus on original 8-K filings
        if form != "8-K":
            continue

        filing_date = filing.get("filingDate")

        if not filing_date:
            continue

        filing_date = pd.Timestamp(filing_date)

        # Apply project date range
        if filing_date < pd.Timestamp(START_DATE):
            continue

        if filing_date > pd.Timestamp(END_DATE):
            continue

        accession = filing.get("accessionNumber")
        primary_document = filing.get("primaryDocument")

        if not accession or not primary_document:
            continue

        if accession in CONFIRMED_DUPLICATE_FILINGS:
            print(
                f"Skipping confirmed duplicate: "
                f"{ticker} {accession}"
            )
            continue
        # Check the SEC filing's item metadata first
        items = str(filing.get("items", ""))

        has_item_202 = bool(
            re.search(r"(?<!\d)2\.02(?!\d)", items)
        )

        # If metadata does not identify Item 2.02,
        # inspect the actual primary filing document.
        if not has_item_202:

            try:

                document = download_filing_document(
                    cik,
                    accession,
                    primary_document,
                    ticker
                )

                has_item_202 = contains_item_202(document)

            except requests.RequestException as error:

                errors.append({
                    "ticker": ticker,
                    "filing_date": filing_date.date(),
                    "accession_number": accession,
                    "error": str(error)
                })

                print(
                    f"Could not download {ticker} "
                    f"{accession}: {error}"
                )

                continue

        if not has_item_202:
            continue

        acceptance_time = parse_acceptance_time(
            filing.get("acceptanceDateTime")
        )

        if pd.isna(acceptance_time):

            errors.append({
                "ticker": ticker,
                "filing_date": filing_date.date(),
                "accession_number": accession,
                "error": "Missing or invalid acceptance timestamp"
            })

            continue

        event_time = acceptance_time.time()

        if event_time >= pd.Timestamp("16:00").time():
            market_period = "after_hours"

        elif event_time < pd.Timestamp("09:30").time():
            market_period = "pre_market"

        else:
            market_period = "during_market"

        events.append({
            "ticker": ticker,
            "cik": str(cik).strip().zfill(10),
            "filing_date": filing_date.strftime("%Y-%m-%d"),
            "accession_number": accession,
            "primary_document": primary_document,
            "acceptance_time_et": acceptance_time.isoformat(),
            "market_period": market_period,
            "after_hours": market_period == "after_hours"
        })


    print(
        f"{ticker}: found {len(events)} "
        "potential earnings announcements"
    )

    return events, errors


# --------------------------------------------------
# Stock price loading
# --------------------------------------------------

def load_prices(ticker):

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

    for column in ["Open", "Close", "Adj Close"]:

        if column not in prices.columns:
            raise ValueError(
                f"{ticker}: missing price column {column}"
            )

        prices[column] = pd.to_numeric(
            prices[column],
            errors="coerce"
        )

    prices = prices.dropna(
        subset=["Adj Close"]
    )

    return prices.sort_index()


# --------------------------------------------------
# Market reaction calculation
# --------------------------------------------------

def calculate_event_return(stock, spy, event):

    filing_date = pd.Timestamp(
        event["filing_date"]
    )

    market_period = event["market_period"]

    if market_period == "after_hours":

        # Filing-day close through second subsequent session
        start_sessions = stock.index[
            stock.index <= filing_date
        ]

        end_sessions = stock.index[
            stock.index > filing_date
        ]

    else:

        # Previous session's close through second session
        # on or after filing date.
        start_sessions = stock.index[
            stock.index < filing_date
        ]

        end_sessions = stock.index[
            stock.index >= filing_date
        ]

    if len(start_sessions) == 0:
        return None

    if len(end_sessions) < 2:
        return None

    start_date = start_sessions[-1]
    end_date = end_sessions[1]

    # Require matching benchmark dates
    if (
        start_date not in spy.index
        or end_date not in spy.index
    ):
        return None

    stock_start = stock.loc[start_date, "Adj Close"]
    stock_end = stock.loc[end_date, "Adj Close"]

    spy_start = spy.loc[start_date, "Adj Close"]
    spy_end = spy.loc[end_date, "Adj Close"]

    if min(stock_start, stock_end, spy_start, spy_end) <= 0:
        return None

    stock_return = stock_end / stock_start - 1
    spy_return = spy_end / spy_start - 1

    abnormal_return = stock_return - spy_return

    return {
        "reaction_start": start_date.strftime("%Y-%m-%d"),
        "reaction_end": end_date.strftime("%Y-%m-%d"),
        "stock_return": stock_return,
        "spy_return": spy_return,
        "abnormal_return": abnormal_return,
        "abs_abnormal_return": abs(abnormal_return)
    }


# --------------------------------------------------
# Main dataset builder
# --------------------------------------------------

def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    companies = pd.read_csv(
        COMPANY_FILE,
        dtype=str
    )

    companies["ticker"] = (
        companies["ticker"].str.strip()
    )

    companies["cik"] = (
        companies["cik"].str.strip().str.zfill(10)
    )

    # Load SPY benchmark once
    spy = load_prices("SPY")

    if spy is None:
        raise FileNotFoundError(
            "SPY price file is missing. Run ingestion first."
        )

    all_results = []
    all_errors = []

    for _, company in companies.iterrows():

        ticker = company["ticker"]
        cik = company["cik"]

        # Extract earnings announcements
        events, errors = extract_earnings_events(
            ticker,
            cik
        )

        all_errors.extend(errors)

        if not events:
            continue

        # Load company's stock prices
        stock = load_prices(ticker)

        if stock is None:
            all_errors.append({
                "ticker": ticker,
                "filing_date": None,
                "accession_number": None,
                "error": "Missing stock price file"
            })
            continue

        # Calculate market reaction for each event
        for event in events:

            result = calculate_event_return(
                stock,
                spy,
                event
            )

            if result is None:

                all_errors.append({
                    "ticker": ticker,
                    "filing_date": event["filing_date"],
                    "accession_number": event["accession_number"],
                    "error": "Insufficient or unmatched price data"
                })

                continue

            all_results.append({
                **event,
                **result
            })

        print(
            f"{ticker}: completed "
            f"{sum(r['ticker'] == ticker for r in all_results)} "
            "market reaction calculations"
        )

    # Create final dataset
    output = pd.DataFrame(all_results)

    if not output.empty:

        output = output.drop_duplicates(
            subset=["ticker", "accession_number"]
        )

        output = output.sort_values(
            ["filing_date", "ticker"]
        )

    output_path = (
        PROCESSED_DIR / "earnings_events.csv"
    )

    output.to_csv(
        output_path,
        index=False
    )

    # Save skipped events and processing errors
    errors_path = (
        PROCESSED_DIR / "earnings_event_errors.csv"
    )

    error_columns = [
        "ticker",
        "filing_date",
        "accession_number",
        "error"
    ]

    pd.DataFrame(
        errors,
        columns=error_columns
    ).to_csv(
        errors_path,
        index=False
    )

    print("\n-----------------------------------")
    print("EARNINGS DATASET COMPLETE")
    print("-----------------------------------")

    print(f"Total events: {len(output)}")
    print(f"Companies: {output['ticker'].nunique() if not output.empty else 0}")
    print(f"Errors/skipped events: {len(all_errors)}")

    print(f"\nSaved dataset: {output_path}")
    print(f"Saved error log: {errors_path}")

    if not output.empty:

        print("\nTarget variable summary:")

        print(
            output["abs_abnormal_return"].describe()
        )


if __name__ == "__main__":
    main()
