"""
tinydb_utils.py

This file contains utility functions that support the tutorial notebooks.

- Notebooks should call these functions instead of writing raw logic inline.
- This helps keep the notebooks clean, modular, and easier to debug.
- Students should implement functions here for data preprocessing,
  model setup, evaluation, or any reusable logic.

Import as:

import tinydb_utils.py as utils
"""

import logging

from sys import path
from pathlib import Path
import time
from typing import Any, Optional, Tuple
from datetime import datetime
import sqlite3

import pandas as pd
from tinydb import TinyDB, Query, where
from tinydb.storages import Storage, JSONStorage, MemoryStorage
from tinydb.middlewares import CachingMiddleware
import ipywidgets
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
from IPython.display import clear_output, display

#import helpers.hnotebook as hnotebo
#import helpers.htutorial as htuto#     """
#     Create interactive widget to explore Beta and Normal distributions.
# 
#     Demonstrates:
#     - Slider widgets for continuous parameters via build_widget_control()
#     - Dropdown for selecting distribution type
#     - Real-time plot updates using observe() callbacks
#     - Multiple synchronized plots (1x3 layout)
# 
#     :param figsize: Optional figure size (width, height). Defaults to
#         plt.rcParams["figure.figsize"]
#     """ri


_LOG = logging.getLogger(__name__)


def init_loggers(notebook_log: logging.Logger) -> None:
    global _LOG
    hnotebo.init_loggers(notebook_log, utils_log=_LOG)
    
# #############################################################################
# Cell 1: Dataframe Dtype assignment for Sec4Forms dataframes
# #############################################################################

DTYPES_SUBMISSION = {
    "ACCESSION_NUMBER" : str,
    "FILING_DATE" : str,
    "PERIOD_OF_REPORT" : str,
    "DATE_OF_ORIG_SUB" : str,
    "NO_SECURITIES_OWNED" : str,
    "NOT_SUBJECT_SEC16" : str,
    "FORM3_HOLDINGS_REPORTED" : str,
    "FORM4_TRANS_REPORTED" : str,
    "DOCUMENT_TYPE" : str,
    "ISSUERCIK" : str,
    "ISSUERNAME" : str,
    "ISSUERTRADINGSYMBOL" : str,
    "REMARKS" : str,
    "AFF10B5ONE" : str,
}

DTYPES_REPORTINGOWNER = {
    "ACCESSION_NUMBER" : str,
    "RPTOWNERCIK" : str,
    "RPTOWNERNAME" : str,
    "RPTOWNER_RELATIONSHIP" : str,
    "RPTOWNER_TITLE" : str,
    "RPTOWNER_TXT" : str,
    "RPTOWNER_STREET1" : str,
    "RPTOWNER_STREET2" : str,
    "RPTOWNER_CITY" : str,
    "RPTOWNER_STATE" : str,
    "RPTOWNER_ZIPCODE" : str,
    "RPTOWNER_STATE_DESC" : str,
    "FILE_NUMBER" : str,
}

DTYPES_NONDERIVTRANS = {
    "ACCESSION_NUMBER" : str,
    "NONDERIV_TRANS_SK" : int,
    "SECURITY_TITLE" : str,
    "SECURITY_TITLE_FN" : str,
    "TRANS_DATE" : str,
    "TRANS_DATE_FN" : str,
    "DEEMED_EXECUTION_DATE" : str,
    "DEEMED_EXECUTION_DATE_FN" : str,
    "TRANS_FORM_TYPE" : str,
    "TRANS_CODE" : str,
    "EQUITY_SWAP_INVOLVED" : str,
    "EQUITY_SWAP_TRANS_CD_FN" : str,
    "TRANS_TIMELINESS" : str,
    "TRANS_TIMELINESS_FN" : str,
    "TRANS_SHARES": float,
    "TRANS_SHARES_FN": str,
    "TRANS_PRICEPERSHARE": float,
    "TRANS_PRICEPERSHARE_FN": str,
    "TRANS_ACQUIRED_DISP_CD": str,
    "TRANS_ACQUIRED_DISP_CD_FN": str,
    "SHRS_OWND_FOLWNG_TRANS": float,
    "SHRS_OWND_FOLWNG_TRANS_FN": str,
    "VALU_OWND_FOLWNG_TRANS": float,
    "VALU_OWND_FOLWNG_TRANS_FN": str,
    "DIRECT_INDIRECT_OWNERSHIP": str,
    "DIRECT_INDIRECT_OWNERSHIP_FN": str,
    "NATURE_OF_OWNERSHIP": str,
    "NATURE_OF_OWNERSHIP_FN": str,
}

DTYPES_INSIDERTRADES = {
    **DTYPES_SUBMISSION,
    **DTYPES_REPORTINGOWNER,
    **DTYPES_NONDERIVTRANS,
}

# #############################################################################
# Cell 2: Dataframe Dtype assignment for Sec4Forms dataframes
# #############################################################################

FILLNA_SUBMISSION = {
    "ACCESSION_NUMBER" : pd.NA,
    "FILING_DATE" : pd.NA,
    "PERIOD_OF_REPORT" : pd.NaT,
    "DATE_OF_ORIG_SUB" : pd.NaT,
    "NO_SECURITIES_OWNED" : pd.NA,
    "NOT_SUBJECT_SEC16" : pd.NA,
    "FORM3_HOLDINGS_REPORTED" : pd.NA,
    "FORM4_TRANS_REPORTED" : pd.NA,
    "DOCUMENT_TYPE" : pd.NA,
    "ISSUERCIK" : pd.NA,
    "ISSUERNAME" : pd.NA,
    "ISSUERTRADINGSYMBOL" : pd.NA,
    "REMARKS" : pd.NA,
    "AFF10B5ONE" : pd.NA,
}

FILLNA_REPORTINGOWNER = {
    "ACCESSION_NUMBER" : pd.NA,
    "RPTOWNERCIK" : pd.NA,
    "RPTOWNERNAME" : pd.NA,
    "RPTOWNER_RELATIONSHIP" : pd.NA,
    "RPTOWNER_TITLE" : pd.NA,
    "RPTOWNER_TXT" : pd.NA,
    "RPTOWNER_STREET1" : pd.NA,
    "RPTOWNER_STREET2" : pd.NA,
    "RPTOWNER_CITY" : pd.NA,
    "RPTOWNER_STATE" : pd.NA,
    "RPTOWNER_ZIPCODE" : pd.NA,
    "RPTOWNER_STATE_DESC" : pd.NA,
    "FILE_NUMBER" : pd.NA,
}

FILLNA_NONDERIVTRANS = {
    "ACCESSION_NUMBER" : pd.NA,
    "NONDERIV_TRANS_SK" : pd.NA,
    "SECURITY_TITLE" : pd.NA,
    "SECURITY_TITLE_FN" : pd.NA,
    "TRANS_DATE" : pd.NaT,
    "TRANS_DATE_FN" : pd.NA,
    "DEEMED_EXECUTION_DATE" : pd.NaT,
    "DEEMED_EXECUTION_DATE_FN" : pd.NA,
    "TRANS_FORM_TYPE" : pd.NA,
    "TRANS_CODE" : pd.NA,
    "EQUITY_SWAP_INVOLVED" : pd.NA,
    "EQUITY_SWAP_TRANS_CD_FN" : pd.NA,
    "TRANS_TIMELINESS" : pd.NA,
    "TRANS_TIMELINESS_FN" : pd.NA,
    "TRANS_SHARES": np.nan,
    "TRANS_SHARES_FN": pd.NA,
    "TRANS_PRICEPERSHARE": np.nan,
    "TRANS_PRICEPERSHARE_FN": pd.NA,
    "TRANS_ACQUIRED_DISP_CD": pd.NA,
    "TRANS_ACQUIRED_DISP_CD_FN": pd.NA,
    "SHRS_OWND_FOLWNG_TRANS": np.nan,
    "SHRS_OWND_FOLWNG_TRANS_FN": pd.NA,
    "VALU_OWND_FOLWNG_TRANS": np.nan,
    "VALU_OWND_FOLWNG_TRANS_FN": pd.NA,
    "DIRECT_INDIRECT_OWNERSHIP": pd.NA,
    "DIRECT_INDIRECT_OWNERSHIP_FN": pd.NA,
    "NATURE_OF_OWNERSHIP": pd.NA,
    "NATURE_OF_OWNERSHIP_FN": pd.NA,
}

FILLNA_INSIDERTRADES = {
    **FILLNA_SUBMISSION,
    **FILLNA_REPORTINGOWNER,
    **FILLNA_SUBMISSION,
}

# #############################################################################
# Cell 3: Create Insider Trades Dataframe
# #############################################################################

def create_insider_trades_df(
        filepaths: Tuple[str] = None,
) -> pd.DataFrame:
    """
    Creates a Pandas DataFrame of the SEC Insider Trades Dataset.
 
    Process:
    - Joins the Submission, Reporting Owner, and Non Deriv Transaction forms by their ACCESSION NUMBER.
    - Maintain missingness but replaces ensures correct missing value types for data integrity.
    - Cleans and corrects data values.
    - Creates a the new column TRANS_TOTALVALUE representing the total value from a transaction.
 
    :param filepaths: A tuple of filepaths with the order (Submission path, Reporting Owner path, Non Deriv Transaction path).
        Defaults to None.

    :return: A Pandas DataFrame containing all data from each dataset joined by ACCESSION_NUMBER.
    """
    # #####################################################################################
    # Loading the data into Pandas Dataframes.
    #  - We load the data using pd.read_csv with the seperater '\t'
    #    to indicate tab seperation.
    #  - We input specified data types for each column of each table
    #    as well as how null values should be interpreted for each column.
    # #####################################################################################

    path_sub, path_rptown, path_ndt = (Path(fp) for fp in filepaths)

    # Checking if paths are valid.
    if not path_sub.exists():
        raise FileNotFoundError("Invalid Filepath for: Submission Form!")
    elif not path_rptown.exists():
        raise FileNotFoundError("Invalid Filepath for: Reporting Owner Form!")
    elif not path_ndt.exists():
        raise FileNotFoundError("Invalid Filepath for: Non Deriv Transaction Form!")

    df_submission = pd.read_csv(path_sub, sep="\t", dtype=DTYPES_SUBMISSION).fillna(FILLNA_SUBMISSION)
    df_reportingowner = pd.read_csv(path_rptown, sep="\t", dtype=DTYPES_REPORTINGOWNER).fillna(FILLNA_REPORTINGOWNER)
    df_nonderivtrans = pd.read_csv(path_ndt, sep="\t", dtype=DTYPES_NONDERIVTRANS).fillna(FILLNA_NONDERIVTRANS)

    # Merging the Dataframes together on the ACCESSION_NUMBER.
    df = pd.merge(df_submission, df_reportingowner, on="ACCESSION_NUMBER")
    df = pd.merge(df, df_nonderivtrans, on="ACCESSION_NUMBER")

    # #####################################################################################
    # Cleaning the dataframe.
    # #####################################################################################

    # Reapplying data type specification and null value interpretation for insurance.
    df = df.astype(DTYPES_INSIDERTRADES).fillna(FILLNA_INSIDERTRADES)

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

    # #####################################################################################
    # Creating the column TRANS_TOTALVALUE.
    #  - This column represents the total transaction value of trades in USD 
    #    by multiplying the TRANS_SHARES and TRANS_PRICEPERSHARE values together.
    # #####################################################################################

    df["TRANS_TOTALVALUE"] = df["TRANS_SHARES"] * df["TRANS_PRICEPERSHARE"]

    return df

# #############################################################################
# Cell 4: Insider Trades to list of Documents
# #############################################################################
def insider_trades_to_documents(
    df: pd.DataFrame = None,
    debug: Optional[int] = None  
) -> list[dict]:
    """
    Extracts the data from the Insider Trades DataFrame and processes it into a Nested Document Structure.
    
    Final results have the following structure:

    {
        ACCESSION_NUMBER: str,
        FILING_DATE: str,
        ISSUER{
            CIK: str,
            NAME: str,
            TICKER: str
        }
        OWNERS: list[OWNER]
            OWNER{
                CIK: str,
                NAME: str,
                RELATIONSHIPS: list[str]
        }
        TRADES: list[TRADE]
            TRADE{
                SK: str,
                DATE: str,
                CODE: str,
                SHARES: float,
                PRICE_PER_SHARE: float,
                TOTAL_VALUE: float
            }
    }

    Process:
    - Extracts column values from:
        - ACCESSION_NUMBER
        - FILING_DATE
        - ISSUERCIK
        - ISSUERNAME
        - ISSUERTRADINGSYMBOL
        - RPTOWNERCIK
        - RPTOWNERNAME
        - RPTOWNER_RELATIONSHIP
        - NONDERIV_TRANS_SK
        - TRANS_DATE, TRANS_CODE
        - TRANS_SHARES
        - TRANS_PRICEPERSHARE
        - TRANS_TOTALVALUE

    - Groups values by ACCESSION_NUMBER and builts documents using the structure described above.    
 
    :param df: A Pandas DataFrame with representing the Insider Trades Dataset created by the function "create_insider_trades_df".
        Defaults to None.

    :param debug: An optional int value that allows you to convert only the first N documents of the insider trandes dataframe.
        Defaults to None.

    :return: A list[dict] of the data extracted from the Insider Trades dataframe.
    """
    # Checking if parameters are valid.
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Please input a valid Pandas DataFrame instance!")


    # Setting up before data extraction
    cols_issuer = ["ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL"]
    cols_owner = ["RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP"]
    cols_trade = ["NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_TOTALVALUE"]
    m_df = df[["ACCESSION_NUMBER", "FILING_DATE", *cols_issuer, *cols_owner, *cols_trade]].groupby("ACCESSION_NUMBER")
    
    # DEBUG initialization.
    debug_count = 0
    
    # Extracting data from the dataframe.
    data = list()
    for acc_num, rows in m_df:
        # Extracting filing date.
        filing_date = rows["FILING_DATE"].drop_duplicates().iloc[0]
        
        # Extracting the data for the issuer of a form submission.
        issuer_df = rows[cols_issuer].drop_duplicates()
        cik, name, ticker = issuer_df.iloc[0]
        ticker = None if ticker is pd.NA else ticker
        issuer = {
            "CIK" : cik,
            "NAME" : name,
            "TICKER" : ticker
        }
        
        # Extracting the data for owners of a form submission.
        owners_df = rows[cols_owner].drop_duplicates()
        owners = list()
        for id, owner in owners_df.iterrows():
            cik, name, relationship = owner
            owners.append({
                "CIK" : cik,
                "NAME" : name,
                "RELATIONSHIPS" : relationship.split(",") if pd.notna(relationship) else []
            })
            
        # Extracting the data for the transactions of a form submission
        trades_df = rows[cols_trade].drop_duplicates()
        trades = list()
        for id, trade in trades_df.iterrows():
            sk, date, code, shares, pricepershare, totalval = trade
            trades.append({
                "SK" : sk,
                "DATE" : date,
                "CODE" : code,
                "SHARES" : shares,
                "PRICE_PER_SHARE" : pricepershare,
                "TOTAL_VALUE" : totalval
            })
        
        # Building data into JSON format for current form submission.       
        data.append({
            "ACCESSION_NUMBER" : acc_num,
            "FILING_DATE" : filing_date,
            "ISSUER" : issuer,
            "OWNERS" : owners,
            "TRADES" : trades
        })
        
        # DEBUG Limit document count.
        if debug is not None:
            if debug_count > debug:
                break
            debug_count += 1
            
    # Exiting data loop and returning dataframe converted documents.
    return data

# #############################################################################
# Cell 5: Insider Trades to TinyDB
# #############################################################################
def insider_trades_to_tinydb(
    df: pd.DataFrame = None,
    output_file: Optional[str] = None,
    storage: Optional[Storage] = JSONStorage,
    debug: Optional[int] = None
) -> TinyDB:
    """
    Creates a TinyDB instance of the SEC Insider Trades Dataset using a Pandas DataFrame representation.
 
    Process:
    - Converts the dataframe into documents.
    - Creates and inserts documents into a TinyDB instance.
 
    :param df: A Pandas DataFrame representing the SEC Insider Trades.
        Defaults to None.
    :param output_file: An optional String path to save the TinyDB documents.
        Defaults to None.
    :param storage: An optional storage type to use to hold the documents in the TinyDB instance.
        Defaults to JSONStorage
    :param debug: An optional int value that allows you to convert only the first N documents of the insider trandes dataframe.
        Defaults to None.

    :return: A TinyDB instance containing all data converted to documents from the Insider Trades .
    """
    
    # Converting the dataframe into a list of documents
    data = insider_trades_to_documents(df=df, debug=debug)
    
    # Initializing the TinyDB instance.

    result = TinyDB(output_file, storage = storage)
    result.truncate()
    
    # Inserting data into the TinyDB instance.
    result.insert_multiple(data)
    
    # Returning the TinyDB instance.
    return result

# #############################################################################
# Cell 6: Insider Trades Weekly Sum Aggregation
# #############################################################################

def insider_trades_weekly_sum(
    db: TinyDB = None
) -> dict:
    """
    Performns a weekly aggregate summation of transaction types P and S, grouped by each issuers ticker/trading symbol.
 
    Process:
    - Groups transactions by their issuer ticker and the week the transaction occurs.
 
    :param db: A TinyDB instance representing our Insider Trades dataset.
        Defaults to None.

    :return: A list[dict] containing the weekly summation of transactions for each issuer represented by their ticker/trading symbol.
    """

    # Checking if parameters are valid.
    if not isinstance(db, TinyDB):
        raise ValueError("Please input a valid TinyDB instance!")

    # Fetch forms where the issuer has a valid ticker.
    forms = db.search(Query().ISSUER.TICKER != None)
    
    # Performing aggregation
    results = dict()
    for f in forms:
        # Fetching ticker and trades of current form.
        ticker = f["ISSUER"]["TICKER"]
        trades = f["TRADES"]
    
        for t in trades:
            # Checking if the transaction is an open-market purchase or sale.
            code = t["CODE"]
            if code not in ["P", "S"]:
                continue
        
            # Fetching the year and current week of a trade.
            week = datetime.strptime(t["DATE"], "%Y-%m-%d").strftime("%G-W%V")
        
            # Initializing the weekly summation value of trades for the current ticker.
            key = (ticker, week, code)
            if key not in results:
                results[key] = 0
        
            # Compiling total value of trades based on open-market sales and purchases.
            results[key] += np.nan_to_num(t["TOTAL_VALUE"])
    
    # Returning the results of the weekly summation of open-market purchases and sales.
    return results

# #############################################################################
# Cell 7: Comparing Aggregation Results Between TinyDB and Pandas
# #############################################################################

def comparing_aggregation(
        agg: list[dict] = None,
        df: pd.DataFrame = None,
        ticker: str = None,
) -> go.Figure:
    """
    Creates a Scatter Plot representation between the results of aggregation for both TinyDB and Pandas.
    
    Process:
        1. Converts the aggregation results from TinyDB into a dataframe.
        2. Applies the same aggregation to the original Insider Trades dataframe.
        3. Creates scatter plots for both results.

    :param agg: A list[dict] of the results of aggregating using TinyDB.
        Defaults to None.
    :param df: A Pandas DataFrame of the Insider Trades dataset.
        Defaults to None.
    :param ticker: A String representation of the issuer ticker to display their weekly summation.
        Defaults to None.

    :return: A Plotly Figure with scatter plots representing the weekly summation for the ticker between the two databases.
    """

    if isinstance(agg, list) or len(agg) < 1:
        raise ValueError("Please input the aggregation results from TinyDB!")
    elif not isinstance(df, pd.DataFrame):
        raise ValueError("Please input the Insider Trades Pandas DataFrame!")
    elif not isinstance(ticker, str):
        raise ValueError("Please insert a String representation of an issuer ticker")
    
    # Converting our aggregation results from TinyDB to a Pandas DataFrame.
    tdb = pd.DataFrame.from_dict(agg, orient='index', columns=["WEEKLY TOTAL OF TRANSACTIONS (USD)"])
    tdb.index = pd.MultiIndex.from_tuples(tdb.index, names=["ISSUERTRADINGSYMBOL", "WEEK", "TRANS_CODE"])
    tdb = tdb.sort_values(by=["ISSUERTRADINGSYMBOL", "WEEK"], ascending = True)
    tdb = tdb.reset_index()

    # Aggregating our original Pandas DataFrame
    cond_a = df["ISSUERTRADINGSYMBOL"].notna()
    cond_b = df["TRANS_CODE"].between("P", "S")
    p = df[cond_a & cond_b].copy()

    # Removing forms with no trade value.
    p = p[p["TRANS_SHARES"] > 0]

    # Logging the weekly sum of TRANS_TOTALVALUE for each issuer in the Quartile.
    p["WEEK"] = pd.to_datetime(p["TRANS_DATE"], format="%Y-%m-%d", errors="coerce").dt.strftime("%G-W%V")

    p = p.groupby(
        ["ISSUERTRADINGSYMBOL", "WEEK", "TRANS_CODE"]
    )["TRANS_TOTALVALUE"].agg(["sum"]).sort_values(by=["ISSUERTRADINGSYMBOL", "WEEK"], ascending=True)

    p = p.rename(columns={p.columns[0]: "WEEKLY TOTAL OF TRANSACTIONS (USD)"})
    p = p.reset_index()

    # Creating Scatter plots.
    colors = {
        "P" : "red",
        "S" : "green"
    }

    scatter = make_subplots(
        rows = 1,
        cols = 2, 
        subplot_titles=["TinyDB", "Pandas"]
    )

    for i, temp in enumerate([tdb, p]):
        temp = temp[temp["ISSUERTRADINGSYMBOL"] == ticker]
        for j, code in enumerate(["P", "S"]):
            trace = go.Scatter(
                x = temp[temp["TRANS_CODE"] == code]["WEEK"],
                y = temp[temp["TRANS_CODE"] == code]["WEEKLY TOTAL OF TRANSACTIONS (USD)"],
                mode = "lines+markers",
                name = code,
                marker_color = colors[code],
                legendgroup = code,
                showlegend = (i == 0),
                hovertemplate="Code: "+ code +"<br>Total Sum: %{y:.2f} (USD)<extra></extra>",
            )
            scatter.add_trace(trace, row = 1, col = 1 + i)

    # Adding axis labels to the subplots.
    scatter.update_xaxes(title_text = "Week")
    scatter.update_yaxes(title_text = "Total Transaction Sum (USD)")
    scatter.update_layout(
        title=f"A Comparison of the Weekly Sum Results Between TinyDB and Pandas on the Ticker: {ticker}",
        title_x = 0.5,
        legend = {
            "title" : "Transaction Code"
        },
        hovermode="x unified",
        height = 400
    )
    return scatter

# #############################################################################
# Cell 8: Initialize the Insider Trades dataset in SQLite
# #############################################################################

def insider_trades_to_sqlite(
        filepaths: tuple[str] = None,
        output_file: str = "insider_trades.db"
) -> None: 
    """
    Initializes a SQLite database for the Insider Trades dataset.

    :param filepaths: A tuple[str] of the filepaths for the Insider Trades datasets with the order(Submission, Reporting Owner, Non Deriv Transactions)
        Defaults to None.

    :param output_file: A String of the output storage path for SQLite. 
    """

    path_sub, path_rptown, path_ndt = (Path(fp) for fp in filepaths)

    # Checking if paths are valid.
    if not path_sub.exists():
        raise FileNotFoundError("Invalid Filepath for: Submission Form!")
    elif not path_rptown.exists():
        raise FileNotFoundError("Invalid Filepath for: Reporting Owner Form!")
    elif not path_ndt.exists():
        raise FileNotFoundError("Invalid Filepath for: Non Deriv Transaction Form!")

    with sqlite3.connect(output_file) as connection:
        # #####################################################################################
        # Inserting the dataframes into an SQLite database.
        # - We can utilize our original Pandas DataFrames we used to build the TinyDB database
        #   to create a SQLite database for the SEC filings.
        # #####################################################################################

        # Fetching the dataframes.
        df_submission = pd.read_csv(path_sub, sep="\t", dtype=DTYPES_SUBMISSION).fillna(FILLNA_SUBMISSION)
        df_reportingowner = pd.read_csv(path_rptown, sep="\t", dtype=DTYPES_REPORTINGOWNER).fillna(FILLNA_REPORTINGOWNER)
        df_nonderivtrans = pd.read_csv(path_ndt, sep="\t", dtype=DTYPES_NONDERIVTRANS).fillna(FILLNA_NONDERIVTRANS)

        # Applying the dataframes to the SQLite database.
        df_submission.to_sql(name = "SUBMISSION", con = connection, if_exists = "replace", index = False)
        df_reportingowner.to_sql(name = "REPORTINGOWNER", con = connection, if_exists = "replace", index = False)
        df_nonderivtrans.to_sql(name = "NONDERIVTRANS", con = connection, if_exists = "replace", index = False)

        # Joining the Tables.
        cursor = connection.cursor()
        cursor.execute("""
        DROP TABLE IF EXISTS INSIDERTRADES
        """)

        # Creating a function to reprocess dates.
        connection.create_function(
            "CLEAN_DATE",
            1,
            lambda date: datetime.strptime((date[:7] + "2" + date[8:]).upper(), "%d-%b-%Y").strftime("%Y-%m-%d") if date else None
        )

        cursor.execute("""
        CREATE TABLE INSIDERTRADES AS
        SELECT s.*, r.*, n.*
        FROM SUBMISSION AS s
        JOIN REPORTINGOWNER AS r ON s.ACCESSION_NUMBER = r.ACCESSION_NUMBER
        JOIN NONDERIVTRANS AS n ON s.ACCESSION_NUMBER = n.ACCESSION_NUMBER
        """)

        cursor.execute("""
        UPDATE INSIDERTRADES
        SET
            RPTOWNER_RELATIONSHIP = UPPER(RPTOWNER_RELATIONSHIP),
            TRANS_CODE = UPPER(TRANS_CODE),
            FILING_DATE = CLEAN_DATE(FILING_DATE),
            PERIOD_OF_REPORT = CLEAN_DATE(PERIOD_OF_REPORT),
            DATE_OF_ORIG_SUB = CLEAN_DATE(DATE_OF_ORIG_SUB),
            TRANS_DATE = CLEAN_DATE(TRANS_DATE),
            DEEMED_EXECUTION_DATE = CLEAN_DATE(DEEMED_EXECUTION_DATE)
        """)
        cursor.close()

# #############################################################################
# Cell 9: Query Test for TinyDB
# #############################################################################

def query_test_tinydb(
        documents: list[dict] = None,
        num_trials: int = 10, 
        db_sizes: list = None,
        output_file: Optional[str] = "query_test.json",
        storage: Optional[Storage] = JSONStorage
) -> pd.DataFrame:
    """
    Performns a trial test for the querying speed on TinyDB.
 
    Process:
    - Performs T trials on a TinyDB instance with N documents.
 
    :param documents: The data we want to perform the query test on.
        Defaults to None.
    :param num_trials: The number of trials we want to perform.
        Defaults to 10.
    :param num_documents: The number of documents we want to limit the test to.
        Defaults to None.
    :param output_file: An optional file path to store the data testing with a TinyDB instance with a JSON storage type.
        Defaults to "query_test.json".
    :param storage: An optional storage type to use when testing the TinyDB instance.
        Defaults to JSONStorage.

    :return: A Pandas DataFrame of the results of the test with the following structure:
        {
            DATABASE TYPE: str,
            DATABASE SIZE: int,
            TRIAL: int,
            QUERY TIME (ms): float
        }
    """

    # Ensuring parameters are valid.
    if documents is None or len(documents) < 1:
        raise ValueError("Input documents with size greator than 0 to perform query test!")
    elif db_sizes is None or len(db_sizes) < 1:
        raise ValueError("Input a list filled with the number of database sizes you want to test!")

    # Fetching database type
    db_type = "TinyDB"
    if storage is MemoryStorage:
        db_type = db_type + " (MEMORY)"
    elif storage is JSONStorage:
        db_type = db_type + " (JSON)"

    # Fetching the query times.
    results = list()
    
    for size in db_sizes:
        # Loading the data based on the storage type specified.
        temp = None
        if storage == MemoryStorage or storage == CachingMiddleware(MemoryStorage):
            temp = TinyDB(storage = storage)
        else:
            temp = TinyDB(output_file, storage = storage)

        temp.truncate()
        temp.insert_multiple(documents[:size])
    
        # Running tests
        for i in range(num_trials):
            # Timing the query.
            time_start = time.time()
            #temp.search(cond)
            insider_trades_weekly_sum(temp)
            time_end = time.time()
    
            # Saving the query time in milliseconds.
            results.append({
                "DATABASE TYPE" : db_type,
                "DATABASE SIZE" : size,
                "TRIAL" : i,
                "QUERY TIME (ms)" : (time_end - time_start) * 1000
            })
        temp.close()
    return pd.DataFrame(results)

# #############################################################################
# Cell 10: Query Test for SQLite
# #############################################################################

def query_test_sqlite(
        filepath: str = None,
        num_trials: int = None, 
        db_sizes: list = None,
) -> pd.DataFrame:
    """
    Performns a trial test for the querying speed on SQLite.
 
    Process:
    - Performs T trials on a TinyDB instance with N documents.
 
    :param filepath: The filepath to the SQLite database.
        Defaults to None.
    :param num_trials: The number of trials we want to perform.
        Defaults to None.
    :param num_documents: The number of documents we want to limit the test to.
        Defaults to None.

    :return: A Pandas DataFrame of the results of the test with the following structure:
        {
            DATABASE TYPE: str,
            DATABASE SIZE: int,
            TRIAL: int,
            QUERY TIME (ms): float
        }
    """

    # Ensuring parameters are valid.
    if db_sizes is None or len(db_sizes) < 1:
        raise ValueError("Input a list filled with the number of database sizes you want to test!")

    with sqlite3.connect(filepath) as connection:
        # Fetching the query times.
        cursor = connection.cursor()
        results = list()
        for size in db_sizes:
            # Running tests
            for i in range(num_trials):
                # Timing the query.
                time_start = time.time()

                query = """
                SELECT
                    ISSUERTRADINGSYMBOL,
                    strftime('%Y-W%W', TRANS_DATE) AS WEEK,
                    TRANS_CODE,
                    SUM(TRANS_SHARES * TRANS_PRICEPERSHARE) AS TRANS_TOTALVALUE
                FROM (
                    SELECT *
                    FROM INSIDERTRADES
                    LIMIT ?
                )
                WHERE
                    TRANS_CODE IN ('P', 'S') AND
                    ISSUERTRADINGSYMBOL == 'AMD'
                GROUP BY
                    ISSUERTRADINGSYMBOL,
                    WEEK,
                    TRANS_CODE
                """

                cursor.execute(query, (size,))
                cursor.fetchall()
                time_end = time.time()
        
                # Saving the query time in milliseconds.
                results.append({
                    "DATABASE TYPE" : "SQLite",
                    "DATABASE SIZE" : size,
                    "TRIAL" : i,
                    "QUERY TIME (ms)" : (time_end - time_start) * 1000
                })
        cursor.close()
    return pd.DataFrame(results)

# #############################################################################
# Cell 11: Display a Bar Plot for the Average Query Time for Each Database
# #############################################################################
def query_test_bar_plot(
        test_results: pd.DataFrame = None,
) -> go.Figure:
    """
    Creates an interactive graph of bar plots.

    Demonstrates:
    - Compares the average querying time between the TinyDB (JSON), TinyDB(MEMORY), and SQLite.
 
    :param test_results: A Pandas DataFrame representation of the test results from the query test.
        Defaults to None.

    :return: A Plotly Figure with bar subplots for each database size comparing querying speed between each database.
    """

    # Ensuring parameters are valid.
    if type(test_results) is not pd.DataFrame:
        raise ValueError("Please input a valid Pandas DataFrame instance!")

    db_sizes = test_results["DATABASE SIZE"].sort_values(ascending=True).unique()
    subplot_titles = [f"DB Size: {size}" for size in db_sizes]
    colors = {
            "TinyDB (JSON)": "blue",
            "TinyDB (MEMORY)": "red",
            "SQLite": "green"
    }
    # Creating bar graphs for the average query time between each database.
    bars = make_subplots(
        rows = 1,
        cols = len(db_sizes),
        subplot_titles = subplot_titles
    )

    for i, size in enumerate(db_sizes):
        df = test_results[test_results["DATABASE SIZE"] == size]
        for db, group in df.groupby("DATABASE TYPE"):
            avg_time = group["QUERY TIME (ms)"].mean()
            trace = go.Bar(
                x = [db],
                y = [avg_time],
                name = db,
                marker_color = colors[db],
                text = avg_time.round(4),
                textposition = "auto",
                legendgroup = db,
                legendrank = i,
                showlegend = (i == 0),
                hovertemplate="Database: %{x}<br>Time: %{y:.4f} ms<extra></extra>"
            )
            bars.add_trace(trace, row = 1, col = i + 1)

    # Adding axis labels to the subplots.
    bars.update_xaxes(title_text = "Database")
    bars.update_yaxes(title_text = "Query Time (ms)")
    bars.update_layout(
        title="A Comparison of Average Query Times between TinyDB (JSON), TinyDB (MEMORY), and SQLite",
        title_x = 0.5,
        legend = {
            "title" : "Database"
        },
        barmode="group",
        height = 400
    )
    return bars

# #############################################################################
# Cell 12: Display a Scatter Plot for the Query Test Trials for Each Database
# #############################################################################
def query_test_scatter_plot(
        test_results: pd.DataFrame = None,
) -> go.Figure:
    """
    Creates an interactive graph of scatter plots.

    Demonstrates:
    - Compares the querying time throughout trials between the TinyDB (JSON), TinyDB(MEMORY), and SQLite.
 
    :param test_results: A Pandas DataFrame representation of the test results from the query test.
        Defaults to None.

    :return: A Plotly Figure with scatter plot subplots for each database size comparing querying speed between each database.
    """
    
    # Ensuring parameters are valid.
    if type(test_results) is not pd.DataFrame:
        raise ValueError("Please input a valid Pandas DataFrame instance!")

    db_sizes = test_results["DATABASE SIZE"].sort_values(ascending=True).unique()
    subplot_titles = [f"DB Size: {size}" for size in db_sizes]
    colors = {
                "TinyDB (JSON)": "blue",
                "TinyDB (MEMORY)": "red",
                "SQLite": "green"
    }
    # Creating scatter graphs for the average query time between each database.
    scatter = make_subplots(
        rows = 1,
        cols = len(db_sizes),
        subplot_titles = subplot_titles
    )

    for i, size in enumerate(db_sizes):
        df = test_results[test_results["DATABASE SIZE"] == size]
        for db, group in df.groupby("DATABASE TYPE"):
            trace = go.Scatter(
                x = group["TRIAL"],
                y = group["QUERY TIME (ms)"],
                mode="lines+markers",
                name = db,
                marker_color = colors[db],
                legendgroup = db,
                legendrank= i + 1,
                showlegend = (i == 0),
                hovertemplate="Database: "+ db +"<br>Time: %{y:.4f} ms<extra></extra>"
            )
            scatter.add_trace(trace, row = 1, col = i + 1)

    # Adding axis labels to the subplots.
    scatter.update_xaxes(title_text = "Trial")
    scatter.update_yaxes(title_text = "Query Time (ms)")
    scatter.update_layout(
        title="A Comparison of Query Times Between TinyDB (JSON), TinyDB (MEMORY), and SQLite",
        title_x = 0.5,
        legend = {
            "title" : "Database",
        },
        hovermode="x unified",
        height = 400
    )
    return scatter

# #############################################################################
# Cell 1: Interactive Distribution Explorer with Plot Type Selection
# #############################################################################


# def cell1_interactive_distribution_explorer(
#     *,
#     figsize: Optional[Tuple[float, float]] = None,
# ) -> None:
#     """
#     Create interactive widget to explore Beta and Normal distributions.
# 
#     Demonstrates:
#     - Slider widgets for continuous parameters via build_widget_control()
#     - Dropdown for selecting distribution type
#     - Real-time plot updates using observe() callbacks
#     - Multiple synchronized plots (1x3 layout)
# 
#     :param figsize: Optional figure size (width, height). Defaults to
#         plt.rcParams["figure.figsize"]
#     """


# #############################################################################
# Cell 2: Interactive Sampling Visualization
# #############################################################################


# def cell2_interactive_sample_generator(
#     *,
#     figsize: Optional[Tuple[float, float]] = None,
# ) -> None:
#     """
#     Create interactive widget to generate and visualize random samples.
# 
#     Demonstrates:
#     - Multiple linked slider widgets via build_widget_control()
#     - Logarithmic scale slider for sample count via build_log_widget_control()
#     - Histogram visualization with theoretical overlay
#     - Sample statistics display
# 
#     :param figsize: Optional figure size (width, height). Defaults to
#         plt.rcParams["figure.figsize"]
#     """
