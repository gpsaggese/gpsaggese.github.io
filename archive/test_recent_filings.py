import json
from pathlib import Path

import pandas as pd

# Load the AAPL submissions wrapper
file_path = Path("data/raw/sec/AAPL.json")

with open(file_path, "r") as f:
    data = json.load(f)

# Access the recent filings from the current SEC submissions data
recent = data["current"]["filings"]["recent"]

# Convert the SEC arrays into a DataFrame
filings = pd.DataFrame({
    "form": recent["form"],
    "filing_date": recent["filingDate"],
    "accession_number": recent["accessionNumber"],
    "primary_document": recent["primaryDocument"],
})

# Include acceptance time if SEC provides it
if "acceptanceDateTime" in recent:
    filings["acceptance_time"] = recent["acceptanceDateTime"]

# Normalize form names
filings["form"] = (
    filings["form"]
    .astype(str)
    .str.strip()
    .str.upper()
)

# Keep only 8-K filings
eight_k = filings[filings["form"] == "8-K"].copy()

print(f"Ticker: {data['ticker']}")
print(f"Total recent filings: {len(filings)}")
print(f"Recent 8-K filings: {len(eight_k)}")
print("\nMost recent 8-K filings:")

print(
    eight_k[
        ["filing_date", "accession_number", "primary_document"]
    ].head(10).to_string(index=False)
)

# Save the extracted 8-K filings
output_path = Path("data/processed/AAPL_8K_recent.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

eight_k.to_csv(output_path, index=False)

print(f"\nSaved results to: {output_path}")
