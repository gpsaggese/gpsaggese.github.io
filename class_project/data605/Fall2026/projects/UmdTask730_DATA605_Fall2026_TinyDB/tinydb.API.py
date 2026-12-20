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
# # TinyDB API Overview
#
# * TinyDB is a light weight document-oriented database that was written to be a simple API for data storage.
# * It does not require dependencies nor an external server, as it can be used locally with all modern versions of Python and PyPy. 
#
# Limitations of TinyDB:
# * TinyDB is unable to maintain ACID
# * TinyDB does not natively support multi-processing/mutli-threading.
# * TinyDB does not support relationship management between tables.
# * TinyDB works locally, so it cannot receive data through server communication.
#
# In this notebook, Using the *SEC 2024-Q1 Insider Transaction Data Set*, we will cover:
# * Building data through data wrangling and loading it into a TinyDB instance.
# * Making a TinyDB instance load idempotent.
# * Querying the TinyDB instance to retrieve and remove documents from the database.
# * Performing data aggregation on the documents of a TinyDB instance.
#
# Throughout this notebook, we will be utilizing the utility module `tinydb_utils.py` to shorten the length of code cells and improve interpretability of the overview. If you wish to understand the processes of each function, then it is encouraged to open the utility module in a seperate text editor!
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
from datetime import datetime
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
# ### Loading the Data into Pandas Dataframes and Joining them Together

# %%
# #####################################################################################
# Loading the data into Pandas Dataframes.
#  - We load the data using pd.read_csv with the seperater '\t'
#    to indicate tab seperation.
#  - We input specified data types for each column of each table
#    as well as how null values should be interpreted for each column.
# #####################################################################################

# Fetching the dataframes
df_submission = pd.read_csv(FILEPATH_SUBMISSION, sep="\t", dtype=utils.DTYPES_SUBMISSION).fillna(utils.FILLNA_SUBMISSION)
df_reportingowner = pd.read_csv(FILEPATH_REPORTINGOWNER, sep="\t", dtype=utils.DTYPES_REPORTINGOWNER).fillna(utils.FILLNA_REPORTINGOWNER)
df_nonderivtrans = pd.read_csv(FILEPATH_NONDERIVTRANS, sep="\t", dtype=utils.DTYPES_NONDERIVTRANS).fillna(utils.FILLNA_NONDERIVTRANS)

# Merging the Dataframes together on the ACCESSION_NUMBER.
df = pd.merge(df_submission, df_reportingowner, on="ACCESSION_NUMBER")
df = pd.merge(df, df_nonderivtrans, on="ACCESSION_NUMBER")

# %% [markdown]
# ### Cleaning the Joined Dataframe

# %%
# #####################################################################################
# Cleaning the dataframe.
# #####################################################################################

# Reapplying data type specification and null value interpretation for insurance.
df = df.astype(utils.DTYPES_INSIDERTRADES).fillna(utils.FILLNA_INSIDERTRADES)

# Marking all trading symbols that are empty or "none" as missing.
df["ISSUERTRADINGSYMBOL"] = df["ISSUERTRADINGSYMBOL"].replace(
    to_replace = r"(?i)\bnone\b|^\s*$",
    value = pd.NA,
    regex = True
)

# Filling in missing trading symbols that have a subset of records with a trading valid symbol.
df["ISSUERTRADINGSYMBOL"] = df.groupby("ISSUERCIK")["ISSUERTRADINGSYMBOL"].transform(lambda ticker: ticker.ffill().bfill())

# Capitalizing the report owner relationships for easier querying.
df["RPTOWNER_RELATIONSHIP"] = df["RPTOWNER_RELATIONSHIP"].str.upper()

# Ensuring that all transaction codes are capitalized.
df["TRANS_CODE"] = df["TRANS_CODE"].str.upper()

# Cleaning date strings.
date_cols = [
    "FILING_DATE",
    "PERIOD_OF_REPORT",
    "DATE_OF_ORIG_SUB",
    "TRANS_DATE",
    "DEEMED_EXECUTION_DATE"
]
for col in date_cols:
    # Applying small corrections to the year of mistyped dates. 
    # (Ex: 0023 when the intended date was 2023)
    df[col] = df[col].str.slice_replace(7, 8, "2") 
    # Converting Dates from dd-MON-YYYY to YYYY-MM-DD.
    df[col] = pd.to_datetime(df[col].str.upper(), format="%d-%b-%Y", errors="coerce").dt.strftime("%Y-%m-%d")

# %% [markdown]
# ### Creating a Column for Representing the Total Value of a Transaction

# %%
# #####################################################################################
# Creating the column TRANS_TOTALVALUE.
#  - This column represents the total transaction value of trades in USD 
#    by multiplying the TRANS_SHARES and TRANS_PRICEPERSHARE values together.
# #####################################################################################

df["TRANS_TOTALVALUE"] = df["TRANS_SHARES"] * df["TRANS_PRICEPERSHARE"]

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

data = utils.insider_trades_to_documents(df = df.copy())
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
# To ensure our data was loaded correctly, we will upsert the documents back into the database where only the last iteration of duplicate documents will be saved. If our data was properly loaded, then we should expect no size difference before and after upsertion.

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

    # Fetching the new size of the database.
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
# There are three methods for querying documents using TinyDB:
# * Using a Query object and accessing fields as properties.
# * Using a Query object and accessing fields as a dictionary.
# * Using the `where` keyword.
#
# We'll be querying our database to find documents with the following conditions:
# * Filings containint a transaction with code `P`.
# * Filings with a total transaction value over 100,000 USD.
# * Filings that were submitted by either an OFFICER or a DIRECTOR.
#
# Because we built our documents to have a nested-document structure, we'll need to use the `test` function on our query object. This function allows us to pass a function that accesses the parent document as an object. We then iterate through its nested documents to manually fetch documents matching our conditions.

# %% [markdown]
# ### Querying Using the Query Object and Access Fields as Properties

# %%
# #####################################################################################
# Querying for filings with the following conditions:
#  - Filings containing a transaction with code 'P'.
#  - Filings with a total transaction value of over 100,000 USD.
#  - Filings that were submitted by either an OFFICER or DIRECTOR.
# #####################################################################################

with TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage)) as tdb:
    insider_trades = Query()
    cond_a = insider_trades.TRADES.test(lambda trades: any(t["CODE"] == "P" for t in trades))
    cond_b = insider_trades.TRADES.test(lambda trades: any(t["TOTAL_VALUE"] > 100000 for t in trades))
    cond_c = insider_trades.OWNERS.test(lambda owners: any("OFFICER" in o["RELATIONSHIPS"] or "DIRECTOR" in o["RELATIONSHIPS"] for o in owners))
    cond = cond_a & cond_b & cond_c

    # Fetching the query results
    results = tdb.search(cond)

    # Logging the number of documents fetched with the query.
    print(f"There are {len(results)} filings in the database with the following conditions:")
    print(" - Filings containing a transaction with code 'P'.")
    print(" - Filings with a total transaction value of over 100,000 USD.")
    print(" - Filings that were submitted by either an OFFICER or DIRECTOR.")

# %% [markdown]
# ### Querying Using the Query Object and Access Fields as a Dictionary

# %%
# #####################################################################################
# Querying for filings with the following conditions:
#  - Filings containing a transaction with code 'P'.
#  - Filings with a total transaction value of over 100,000 USD.
#  - Filings that were submitted by either an OFFICER or DIRECTOR.
# #####################################################################################

with TinyDB(FILEPATH_DB_TINYDB, storage = CachingMiddleware(JSONStorage)) as tdb:
    insider_trades = Query()
    cond_a = insider_trades["TRADES"].test(lambda trades: any(t["CODE"] == "P" for t in trades))
    cond_b = insider_trades["TRADES"].test(lambda trades: any(t["TOTAL_VALUE"] > 100000 for t in trades))
    cond_c = insider_trades["OWNERS"].test(lambda owners: any("OFFICER" in o["RELATIONSHIPS"] or "DIRECTOR" in o["RELATIONSHIPS"] for o in owners))
    cond = cond_a & cond_b & cond_c

    # Fetching the query results
    results = tdb.search(cond)

    # Logging the number of documents fetched with the query.
    print(f"There are {len(results)} filings in the database with the following conditions:")
    print(" - Filings containing a transaction with code 'P'.")
    print(" - Filings with a total transaction value of over 100,000 USD.")
    print(" - Filings that were submitted by either an OFFICER or DIRECTOR.")

# %% [markdown]
# ### Querying Using the Keyword `where`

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
# TinyDB does not support aggregations natively, so we will need to perform our aggregations manually. We will be using the function `insider_trades_weekly_sum` from our utility module to generate the results of our aggregation.
#
# For this example, we will be displaying the weekly totals for transactions made by:
# * AMD
# * Nvidia
# * Microsoft 
#
# We'll also compare the results of the aggregation between TinyDB and Pandas using the utility function `comparing_aggregation`.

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
        df = df.copy(),
        ticker = ticker,
    )
    fig.show()

# %% [markdown]
# ## Conclusion

# %% [markdown]
# TinyDB is a light-weight Simple API database storage that aims to keep data operations easy. It can be a useful tool for quick and easy data tasks, as well as to to learn how to work with a database due to its simple data querying syntax. 
