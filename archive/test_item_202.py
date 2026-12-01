import re
import time
import requests
import pandas as pd

from html.parser import HTMLParser
from pathlib import Path
from src.config import USER_AGENT


class FilingTextParser(HTMLParser):
    """Extract readable text from an HTML filing."""

    def __init__(self):
        super().__init__()
        self.text_parts = []

    def handle_data(self, data):
        text = data.strip()
        if text:
            self.text_parts.append(text)

    def get_text(self):
        return " ".join(self.text_parts)


# Load previously extracted 8-K filings
filings = pd.read_csv("data/processed/AAPL_8K_recent.csv")

# Load CIK from the SEC JSON wrapper
import json

with open("data/raw/sec/AAPL.json", "r") as f:
    sec_data = json.load(f)

cik = str(sec_data["cik"]).strip().lstrip("0")

headers = {
    "User-Agent": USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
    "Host": "www.sec.gov",
}

results = []

for _, row in filings.iterrows():

    accession = row["accession_number"].replace("-", "")
    document = row["primary_document"]

    # Construct SEC filing document URL
    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{cik}/{accession}/{document}"
    )

    print(f"\nChecking {row['accession_number']}")

    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()

        parser = FilingTextParser()
        parser.feed(response.text)
        text = parser.get_text()

        # Search for Item 2.02 references
        matches = list(
            re.finditer(r"Item\s*2\.02", text, flags=re.IGNORECASE)
        )

        has_item_202 = len(matches) > 0

        # Capture a short excerpt around the first match
        snippet = ""

        if has_item_202:
            position = matches[0].start()
            snippet = text[position:position + 400]

        results.append({
            "filing_date": row["filing_date"],
            "accession_number": row["accession_number"],
            "document": document,
            "item_2_02": has_item_202,
            "match_count": len(matches),
            "snippet": snippet,
            "url": url,
            "acceptance_time": row.get("acceptance_time", None),
        })

        print(f"Item 2.02 found: {has_item_202}")

    except requests.RequestException as error:
        print(f"Request failed: {error}")

        results.append({
            "filing_date": row["filing_date"],
            "accession_number": row["accession_number"],
            "document": document,
            "item_2_02": None,
            "match_count": 0,
            "snippet": "",
            "url": url,
            "acceptance_time": row.get("acceptance_time", None),
        })

    # Stay comfortably below the SEC request limit
    time.sleep(0.2)


# Save results
output = pd.DataFrame(results)

output_path = Path("data/processed/AAPL_item_202_test.csv")
output.to_csv(output_path, index=False)

# Convert SEC UTC timestamps to Eastern Time
output["acceptance_time_et"] = (
    pd.to_datetime(output["acceptance_time"], utc=True)
    .dt.tz_convert("America/New_York")
)

# Identify after-hours filings
output["after_hours"] = (
    output["acceptance_time_et"].dt.hour >= 16
)

# Keep likely earnings announcements
earnings = output[output["item_2_02"] == True].copy()

earnings.to_csv(
    "data/processed/AAPL_earnings_candidates.csv",
    index=False
)

print("\nResults:")
print(output[
    ["filing_date", "accession_number", "item_2_02", "match_count"]
].to_string(index=False))

print(f"\nSaved results to {output_path}")
