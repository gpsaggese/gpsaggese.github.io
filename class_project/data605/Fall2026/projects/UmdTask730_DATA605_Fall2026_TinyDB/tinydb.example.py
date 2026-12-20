# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # TinyDB: Insider Trading Filing Store vs. SQLite
#
# * This notebook will build, store, aggregate, and test the query capabilities between TinyDB and SQLite on the SEC Insider Trading Filings.
#
# References:
# * [TinyDB Documentation](https://tinydb.readthedocs.io/en/latest/usage.html)
# * U.S. Securities and Exchange Commission. (2024) *Insider Transactions Data Sets: 2024 Q1* (Forms 3, 4, and 5) [Data set]. <br>https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets

# %% [markdown]
# ## Imports and Constants

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging
import sqlite3
import time

# Third-party libraries.
import pandas as pd
import tinydb
from tinydb import TinyDB, Query, where
from tinydb.storages import JSONStorage, MemoryStorage
from tinydb.middlewares import CachingMiddleware

# Local modules.
import tinydb_utils as utils

# File paths of tables we will be joining together.
FILEPATH_SUBMISSION = "data/datasets/SUBMISSION.tsv"
FILEPATH_REPORTINGOWNER = "data/datasets/REPORTINGOWNER.tsv"
FILEPATH_NONDERIVTRANS = "data/datasets/NONDERIV_TRANS.tsv"

# File path various databases used in the notebook.
FILEPATH_DB_TINYDB = "data/databases/insider_trades.json"
FILEPATH_DB_SQLITE = "data/databases/insider_trades.db"
FILEPATH_TEST_TINYDB = "data/databases/query_test_tinydb.json"

# Printing module versions
print("TinyDB Version: " + tinydb.__version__)
print("Pandas Versoin: " + pd.__version__)
print("SQLite3 Version: " + sqlite3.sqlite_version)

_LOG = logging.getLogger(__name__)

# Convert `display` into `print()`.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## Building the Data

# %% [markdown]
# Using the helper function `create_insider_trades_df`, we input the submission, reportingowner, and nonderiv transaction sets into a `Pandas DataFrame` and join them together.

# %%
# #####################################################################################
# Loading the data into Pandas Dataframes.
# #####################################################################################

df = utils.create_insider_trades_df((FILEPATH_SUBMISSION, FILEPATH_REPORTINGOWNER, FILEPATH_NONDERIVTRANS))
display(df.shape)

# %% [markdown]
# ### Extracting the Data into TinyDB

# %% [markdown]
# Using the function `insider_trades_to_documents`, we'll process the Pandas DataFrame into a list of documents to insert into a new instance of TinyDB.
#
# We'll be using the storage type `JSONStorage` wrapped in a `CachingMiddleware` for our database to reduce read/write times. Lastly, we will save our documents to the filepath:
#
# ```python
#  "data/insider_trades.json"
#  ```
# <details>
# <summary>The processed documents will have the following structure:</summary>
#
# ```python
# {
#     'ACCESSION_NUMBER': STRING,
#     'FILING_DATE': STRING,
#     'ISSUER': {
#         'CIK': STRING,
#         'NAME': STRING,
#         'TICKER': STRING
#     },
#     'OWNERS': LIST[
#         {
#             'CIK': STRING,
#             'NAME': STRING,
#             'RELATIONSHIPS': LIST[STRING],
#         },
#     ],
#     'TRADES': LIST[
#         {
#             'SK': STRING,
#             'DATE': STRING,
#             'CODE': STRING,
#             'SHARES': FLOAT,
#             'PRICE_PER_SHARE': FLOAT,
#             'TOTAL_VALUE': FLOAT
#         },
#     ]
# }
# ```
# </details>

# %%
# #####################################################################################
# Extracting the data from the dataframe into a TinyDB instance.
# - We will be wrapping our storage type with a Caching Middleware to speed up 
#   read/write operations!
# #####################################################################################

# We can initialize the TinyDB instance using a utility function that processes the 
# dataframe into documents and inserts them into the TinyDB instance.

data = utils.insider_trades_to_documents(df = df)
tdb = TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage))
tdb.truncate() # Making sure that out database is empty before inserting data.
tdb.insert_multiple(data)

# Displaying the number of documents inserted into the TinyDB instance.
print(f"Number of documents in the database: {len(tdb)}")

# Make sure to close the database after operations!
tdb.close()

# %% [markdown]
# ### Making the Data Load Idempotent

# %% [markdown]
# To ensure our data was loaded correctly, all documents need to be upserted back into the database. There should be no changes in database size after upsertion.

# %%
# #####################################################################################
# Upserting all documents and tracking any difference in the database size.
# - We will be wrapping our storage type with a Caching Middleware in order to speed up read/write operations!
# - This operation may take 10 minutes or more.
# #####################################################################################

# We can use the 'with' keyword to work with a TinyDB instance within a local scope and 
# have it automatically close after all operations!
with TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage)) as tdb:
    # Fetching initial database size.
    db_size = len(tdb)
    
    # Fetching the documents.
    insider_trades = Query()
    records = tdb.all()
    
    # Upserting records to make the database load idempodent.
    for record in records:
        tdb.upsert(record, insider_trades.ACCESSION_NUMBER == record["ACCESSION_NUMBER"])

    # Fetching the new size of the datab`tinydb_utils.py` ase.
    upserted_size = len(tdb)

    # Displaying the new database size and any differences after making the database load idempodent.
    print(f"Number of documents in the database after upserting: {upserted_size}")
    print(f"There is a difference of {abs(db_size - upserted_size)} documents(s) before and after upsertion.")

# %% [markdown]
# ### Removing Redundant Data

# %% [markdown]
# To remove irrelevant information from our database, we will remove documents with the following conditions:
# * Documents that don't contain any transactions records.
# * Documents with missing number of shares within its transactions records.
# * Documents with missing price per share within its transaction records.

# %%
# #####################################################################################
# Removing documents with the at least one of the conditions:
#  - Documents which do not contain any transactions.
#  - Documents which do not involve any shares in a transaction record.
# #####################################################################################

with TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage)) as tdb:
    # Initializing the conditions for the query.
    insider_trades = Query()
    cond_a = insider_trades.TRADES.test(lambda transactions: len(transactions) < 1)
    cond_b = insider_trades.TRADES.test(lambda transactions: all(pd.isna(t["SHARES"]) for t in transactions))
    cond_c = insider_trades.TRADES.test(lambda transactions: all(pd.isna(t["PRICE_PER_SHARE"]) for t in transactions))
    cond = cond_a | cond_b | cond_c

    # Retrieving and removing the queried documents 
    results = tdb.search(cond)
    test = tdb.search(cond_a)
    tdb.remove(cond)

    # Displaying the number of documents after removal of irrelevant documents.
    print(f"We removed {len(results)} documents either having:")
    print(" - No transactions records.")
    print(" - Missing values for the amount of shares involved or the price per share.")
    print(f"\nOur database now holds {len(tdb)} document(s).")

# %% [markdown]
# ## Querying the Trades

# %% [markdown]
# We'll be querying our database to find documents with the following conditions:
# * Filings containint a transaction with code `P`.
# * Filings with a total transaction value over 100,000 USD.
# * Filings that were submitted by either an OFFICER or a DIRECTOR.

# %%
# #####################################################################################
# Querying for filings with the following conditions:
#  - Filings containing a transaction with code 'P'.
#  - Filings with a total transaction value of over 100,000 USD.
#  - Filings that were submitted by either an OFFICER or DIRECTOR.
# #####################################################################################

with TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage)) as tdb:
    # You can also use the 'where' function to create queries TinyDB instances.
    # This can help to make the syntax of queries more legible!
    cond_a = where("TRADES").test(lambda trades: any(t["CODE"] == "P" for t in trades))
    cond_b = where("TRADES").test(lambda trades: any(t["TOTAL_VALUE"] > 100000 for t in trades))
    cond_c = where("OWNERS").test(lambda owners: any("OFFICER" in o["RELATIONSHIPS"] or "DIRECTOR" in o["RELATIONSHIPS"] for o in owners))
    cond = cond_a & cond_b & cond_c

    # Fetching the query results
    results = tdb.search(cond)

    # Logging the number of documents fetched with the query.
    print(f"There are {len(results)} filings in the database with the following conditions:")
    print(" - Filings containing a transaction with code 'P'.")
    print(" - Filings with a total transaction value of over 100,000 USD.")
    print(" - Filings that were submitted by either an OFFICER or DIRECTOR.")

# %% [markdown]
# ## Aggregation

# %% [markdown]
# We'll perform a weekly sum aggregation on the total transaction value accumulated for both open-market purchases and sales for each issuer represented by their ticker/trading symbol. 
#
# To perform this aggregation, we need to:
# * Group our transactions on valid issuer tickers/trading symbols.
# * Group transactions by the current week in the year the transaction occurs in.
# * Calculate the sum of each transaction within the week for each issuer ticker.
#
# For this example, we will be displaying the weekly totals for transactions made by:
# * AMD
# * Nvidia
# * Microsoft 
#
# From our utility module, we'll use `insider_trades_weekly_sum` to perform the aggregation and `comparing_aggregation` to compare the results of the aggregation between TinyDB and Pandas through line graphs.

# %%
# #####################################################################################
# Summarizing the database for open-market purchases/sales grouped by:
# - The Ticker/Trading Symbol of the filling issuer.
# - The week the transactions occured.
# #####################################################################################

# Retrieving the weekly summation of open-market purchases and sales for each ticker.
with TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage)) as tdb:
    # Performing SUM aggregation using a helper funtion.
    weekly_sum = utils.insider_trades_weekly_sum(tdb)

# #####################################################################################
# Displaying results of aggregation.
# #####################################################################################

# Preset examples
example_tickers = [
    "AMD",
    "NVDA",
    "MSFT"
]

# Random Examples
# example_tickers = df["ISSUERTRADINGSYMBOL"].sample(4).unique()

for ticker in example_tickers:
    fig = utils.comparing_aggregation(
        agg = weekly_sum,
        df = df,
        ticker = ticker,
    )
    fig.show()

# %% [markdown]
# ## Database Query and Aggregation Comparison

# %% [markdown]
# We'll be conducting a test to access the performance of queries and aggregations between SQLite, TinyDB with JSONStorage, TinyDB with MemoryStorage.
#
# For this test, we'll be using our previous aggregation involving the sum of the weekly total transaction value for both purchases and sales per issuer represented by their ticker.
#
# To maintain legibility of the test, the following utility functions have been used:
# * `insider_trades_to_sqlite`
# * `query_test_tinydb`
# * `query_test_sqlite`
# * `query_test_bar_plot`
# * `query_test_scatter_plot`

# %%
# #####################################################################################
# Conducting the Query/Aggregation Test.
# #####################################################################################

# Initializing test fields.
NUM_TRIALS = 50
DB_SIZES = [
    5000,
    20000,
    50000
]

# Initializing databases/datasets.
data = None
with TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage)) as tdb:
    data = tdb.all()

utils.insider_trades_to_sqlite(
    filepaths = (FILEPATH_SUBMISSION, FILEPATH_REPORTINGOWNER, FILEPATH_NONDERIVTRANS),
    output_file = FILEPATH_DB_SQLITE
)

# Conducting trials.
df_qtest_tinydbJSON = utils.query_test_tinydb(
    documents = data,
    num_trials = NUM_TRIALS,
    db_sizes = DB_SIZES,
    storage = JSONStorage,
    output_file = FILEPATH_TEST_TINYDB
)
df_qtest_tinydbMEM = utils.query_test_tinydb(
    documents = data,
    num_trials = NUM_TRIALS,
    db_sizes = DB_SIZES,
    storage = MemoryStorage,
)
df_qtest_sqlite = utils.query_test_sqlite(
    filepath = FILEPATH_DB_SQLITE,
    num_trials = NUM_TRIALS,
    db_sizes = DB_SIZES
)
df_qtest = pd.concat([df_qtest_tinydbJSON, df_qtest_tinydbMEM, df_qtest_sqlite])

# Displaying the results.
bars = utils.query_test_bar_plot(test_results = df_qtest)
scatter = utils.query_test_scatter_plot(test_results = df_qtest)

display(df_qtest.groupby(by=["DATABASE SIZE", "DATABASE TYPE"])["QUERY TIME (ms)"].describe().round(2))
bars.show()
scatter.show()


# %% [markdown]
# ## Conclusions

# %% [markdown]
# * When conducting a 50 trialed query test focusing on aggregating the weekly summation of transaction value for each issuer represented by their ticker, We find that both versions of TinyDB have a much poor querying speed in comparison to SQLite3.
#
# * The querying time for SQLite stays within the range of 2ms to 30ms between all the different database sizes. However, for both versions of TinyDB, their querying speeds can jump by the hundreds as the database size grows.
#
# * Between the two TinyDB databases: TinyDB with a JSONStorage and TinyDB with a MemoryStorage, Their querying speeds are relatively comparable throughout the different database sizes. The role of which database has a longer querying time switches between the two when conducting this test numerous times, so it's difficult to determine which storage type is the best for this query test.
