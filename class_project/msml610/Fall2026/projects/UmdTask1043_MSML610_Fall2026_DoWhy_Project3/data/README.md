# Data storage and provenance

Raw and processed research data stay outside Git. The official oil-supply shock
source was inspected from Känzig's public repository; its exact vintage, sheet,
schema, coverage and checksum are recorded in `manifest.json`. The workbook is
small enough to download directly from the linked source and is licensed CC BY
4.0 with attribution. Preserve that vintage for reproducibility; do not silently
replace it with a newer file.

The inspected copy is now in the ignored local `data/raw/` folder. To obtain the
same frozen vintage on another machine, run from the repository root:

```bash
mkdir -p data/raw
curl --fail --location \
  https://raw.githubusercontent.com/dkaenzig/oilsupplynews/master/oilSupplyNewsShocks_2025M12.xlsx \
  --output data/raw/oilSupplyNewsShocks_2025M12.xlsx
shasum -a 256 data/raw/oilSupplyNewsShocks_2025M12.xlsx
```

Retrieve the FRED/EIA daily WTI series used for descriptive context:

```bash
mkdir -p data/raw/market
curl --fail --location \
  'https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO&cosd=2008-01-01&coed=2025-12-31' \
  --output data/raw/market/DCOILWTICO_daily.csv
shasum -a 256 data/raw/market/DCOILWTICO_daily.csv
```

The FRED source marks the series Public Domain: Citation Requested. Preserve the
attribution in `manifest.json`. The daily series includes a negative 2020-04-20
value; retain it in arithmetic monthly averages and do not log-transform WTI.

Every team member must be able to obtain the same inputs without access to
another person's computer. Do not put tokens, account cookies or secrets here.

After retrieving the workbook, create the source-only monthly table with:

```bash
python scripts/prepare_shock_data.py
python scripts/prepare_wti_context.py
```

The script checks the frozen SHA-256, sheet columns, month sequence, row count
and coverage against `manifest.json`. It writes
`data/processed/oil_supply_news_monthly.csv`, which is intentionally ignored by
Git. This is not the joined airline outcome table and supports no market effect
claim by itself.
The second script makes a 216-month shock/WTI context table for 2008-01 through
2025-12. It still has no airline-return outcome and is not the causal-analysis
sample.

Expected ignored local-only directories: `raw/`, `processed/`, `synthetic/`. A
fresh clone must include instructions for regenerating or retrieving all
required artifacts.
