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
import json

import pandas as pd
from tinydb import TinyDB, Query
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
# Cell 1: TSV to JSON File Converter
# #############################################################################

def tsv_to_json(
        input_file: str = None,
        output_file: Optional[str] = None
) -> str:
    """
    Converts the formatting of a dataset from TSV to JSON.

    :param input_file: File path to the TSV file. 
    :param output_file: Optional file path for outputting JSON file. 
        Defaults to the same name as the input file with a .json extension instead of a .tsv extension.
    """
    # Validating the input file path.
    if input_file is None:
        raise ValueError("Input file path must be provided.")

    # Initialization of the output file path if not provided.
    if output_file is None:
        output_file = input_file.split('.')[0] + '.json'
    results = list()

    # Reading the TSV file and extracting the column structure.
    with open(input_file, 'r') as file:
        columns = file.readline().strip().split('\t')

        for line in file:
            values = line.strip().split('\t')
            entry = dict(zip(columns, values))
            results.append(entry)

    # Writing the results to a JSON file.
    json_string = json.dumps(results, indent=4)

    with open(output_file, 'w') as json_file:
        json_file.write(json_string)

    return output_file

# #############################################################################
# Cell 2: TSV to TinyDB File Converter
# #############################################################################
def tsv_to_tinydb(
        input_file: str = None,
        output_file: Optional[str] = None
) -> TinyDB:
    """
    Extracts the data from a TSV file and inserts it into a TinyDB instance.

    :param input_file: File path to the TSV file.
    :param output_file: Optional file path for outputting the JSON file used by the new TinyDB instance.
        Defaults to the same name as the input file with a .json extension instead of a .tsv extension.

    :return: A TinyDB instance containing the data from the TSV file.
    """
    # Validating the input file path.
    if input_file is None:
        raise ValueError("Input file path must be provided.")
    
    # Initialization of the output file path if not provided.
    if output_file is None:
        output_file = input_file.split('.')[0] + ".json"

    # Initialization of the TinyDB instance and clearing any existing data.
    result = TinyDB(output_file)
    result.truncate()

    # Extracting data from the TSV file and converting it into a list of dictionaries for insertion into TinyDB.
    data = list()
    with open(input_file, "r") as file:
        columns = file.readline().strip().split('\t')

        for line in file:
            values = line.strip().split('\t')
            entry = dict(zip(columns, values))
            data.append(entry)

    # Inserting the data into the TinyDB instance.
    result.insert_multiple(data)

    return result


# #############################################################################
# Cell 3: 
# #############################################################################
def test(
        df: pd.Dataframe = None,
        output_file: str = None,
) -> TinyDB:

    # Initializing our TinyDB instance.
    result = TinyDB(output_file)
    result.truncate()

    # Extracting data from our dataframe by converting it into a nested JSON document.
    data = list()
    acc_nums = df["ACCESSION_NUMBER"].unique().tolist()
    for acc_num in acc_nums:
        # Filtering the dataframe for the current ACCESSION_NUMBER.
        df_filtered = df[df["ACCESSION_NUMBER"] == acc_num]

        # Extracting the columns associated with the issuer
        # Since there should only be one issuer, we can represent this as a document as well.
        issuers = df_filtered[["ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL"]].drop_duplicates().to_dict(orient="records")

        # Extracting the columns associated with the owners
        owners = df_filtered[["RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP"]].drop_duplicates().to_dict(orient="records")
    
        # Extracting the columns associated with the transactions
        transactions = df_filtered[["NONDERIV_TRANS_SK", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"]].drop_duplicates().to_dict(orient="records")

        entry = dict()
        entry["ACCESSION_NUMBER"] = acc_num
        entry["ISSUERS"] = issuers
        entry["OWNERS"] = owners
        entry["TRADES"] = transactions
        #entry = json.dumps(entry)
        data.append(entry)

    # Inserting the extracted data into our TinyDB instance.
    result.insert_multiple(data)
    return result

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
