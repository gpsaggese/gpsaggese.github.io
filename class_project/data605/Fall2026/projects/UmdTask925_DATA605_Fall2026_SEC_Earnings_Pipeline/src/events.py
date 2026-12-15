import json
import pandas as pd

file_path = "data/raw/sec/AAPL.json"

with open(file_path, "r") as f:
    data = json.load(f)

# Extract company information
ticker = data["ticker"]
cik = data["cik"]

# Extract recent SEC filings
recent = data["current"]["filings"]["recent"]

filings = pd.DataFrame({
    "form": recent["form"],
    "filing_date": recent["filingDate"],
    "accession_number": recent["accessionNumber"],
    "primary_document": recent["primaryDocument"],
})

# Include acceptance timestamps if available
if "acceptanceDateTime" in recent:
    filings["acceptance_time"] = recent["acceptanceDateTime"]

print(f"Company: {ticker}")
print(f"CIK: {cik}")
print(f"Total recent filings: {len(filings)}")

filings["form"] = (
    filings["form"]
    .str.upper()
    .str.replace("FORM ", "", regex=False)
    .str.strip()
)

eight_k = filings[filings["form"] == "8-K"].copy()

print(eight_k[
    ["filing_date", "accession_number", "primary_document"]
])