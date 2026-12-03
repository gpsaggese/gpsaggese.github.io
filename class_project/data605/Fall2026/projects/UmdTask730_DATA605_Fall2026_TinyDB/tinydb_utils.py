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
from typing import Any, Optional, Tuple
from datetime import datetime
import json

import pandas as pd
from tinydb import TinyDB, Query, where
from tinydb.storages import Storage, JSONStorage, MemoryStorage
from tinydb.middlewares import CachingMiddleware
import ipywidgets
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
from IPython.display import clear_output, display

#import helpers.hnotebook as hnotebo
#import helpers.htutorial as htutori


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
    "PERIOD_OF_REPORT" : pd.NA,
    "DATE_OF_ORIG_SUB" : pd.NA,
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
    "TRANS_DATE" : pd.NA,
    "TRANS_DATE_FN" : pd.NA,
    "DEEMED_EXECUTION_DATE" : pd.NA,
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
# Cell 3: Insider Trades to list of Documents
# #############################################################################
def insider_trades_to_documents(
    df: pd.DataFrame = None,
    debug: Optional[tuple] = (False, 0)    
) -> list[dict]:
    # Setting up before data extraction
    cols_issuer = ["ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL"]
    cols_owner = ["RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP"]
    cols_trade = ["NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_TOTALVALUE"]
    m_df = df[["ACCESSION_NUMBER", "FILING_DATE", *cols_issuer, *cols_owner, *cols_trade]].groupby("ACCESSION_NUMBER")
    
    # DEBUG initialization.
    debug_flag, debug_max_count = debug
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
        if debug_flag:
            if debug_count > debug_max_count:
                break
            debug_count += 1
            
    # Exiting data loop and returning dataframe converted documents.
    return data

# #############################################################################
# Cell 4: Insider Trades to TinyDB
# #############################################################################
def insider_trades_to_tinydb(
    df: pd.DataFrame = None,
    output_file: str = None,
    storage: Optional[Storage] = JSONStorage,
    debug: Optional[tuple] = (False, 0)
) -> TinyDB:
    
    # Converting the dataframe into a list of documents
    data = insider_trades_to_documents(df=df, debug=debug)
    
    # Initializing the TinyDB instance.
    result = TinyDB(output_file, storage=storage)
    result.truncate()
    
    # Inserting data into the TinyDB instance.
    result.insert_multiple(data)
    
    # Returning the TinyDB instance.
    return result

# #############################################################################
# Cell 5: Insider Trades Weekly Sum Aggregation
# #############################################################################

def insider_trades_weekly_sum(
    db: TinyDB = None
) -> dict:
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
            week = datetime.strptime(t["DATE"], "%d-%b-%Y").strftime("%G-W%V")
        
            # Initializing the weekly summation value of trades for the current ticker.
            key = (ticker, week, code)
            if key not in results:
                results[key] = 0
        
            # Compiling total value of trades based on open-market sales and purchases.
            results[key] += np.nan_to_num(t["TOTAL_VALUE"])
    
    # Returning the results of the weekly summation of open-market purchases and sales.
    return results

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
