"""
Download and clean the real datasets.

> python -m experiments.download_data
"""

import logging

import tsshift.data as tdata

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tdata.build_all()
