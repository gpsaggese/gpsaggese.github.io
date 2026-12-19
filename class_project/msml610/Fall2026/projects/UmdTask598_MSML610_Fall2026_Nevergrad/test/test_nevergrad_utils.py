"""
Unit tests for `nevergrad_utils.py`.

The tests never touch the network: `yf.download()` and
`urllib.request.urlretrieve()` are mocked, and every file is written to the
scratch space of the test.

Import as:

import test.test_nevergrad_utils as ttenevut
"""

import contextlib
import datetime
import hashlib
import logging
import os
import pprint
import shutil
import unittest.mock as umock
import zipfile
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.collections as mcollections
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import nevergrad as ng
import numpy as np
import pandas as pd

import helpers.hio as hio
import helpers.hprint as hprint
import helpers.hunit_test as hunitest
import nevergrad_utils as nvutils

_LOG = logging.getLogger(__name__)


# #############################################################################
# Fixtures
# #############################################################################


def _get_prices() -> pd.DataFrame:
    """
    Build daily prices for `nvutils.TICKERS` on four trading days.

    Every ticker moves by +10%, +10%, -10%, so the returns are easy to check.
    DBC has no price on the first day, like before its launch in February 2006.
    """
    dates = pd.DatetimeIndex(
        ["2006-02-03", "2006-02-06", "2006-02-07", "2006-02-08"], name="Date"
    )
    growth = np.array([1.0, 1.1, 1.21, 1.089])
    data = {
        ticker: 10.0 * (i + 1) * growth
        for i, ticker in enumerate(nvutils.TICKERS)
    }
    prices = pd.DataFrame(data, index=dates)
    prices.loc[dates[0], "DBC"] = np.nan
    return prices


def _get_yahoo_download(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Build a frame shaped like the output of `yf.download()` for `prices`.

    The columns are a (`Price`, `Ticker`) MultiIndex with an extra `Open` level,
    and the tickers are sorted alphabetically rather than in `nvutils.TICKERS`
    order.
    """
    close = prices[sorted(prices.columns)]
    open_ = close * 0.99
    df = pd.concat({"Close": close, "Open": open_}, axis=1)
    df.columns.names = ["Price", "Ticker"]
    return df


def _get_french_daily_csv() -> str:
    """
    Return a small CSV shaped like the Ken French 10-industry daily file.

    It has two industries, dates on both sides of the project window, and a
    second (equal-weighted) table that the parser must ignore.
    """
    csv_text = """
    This file was created using the 202608 CRSP database.
    Missing data are indicated by -99.99 or -999.


      Average Value Weighted Returns -- Daily
    ,NoDur,Durbl
    20051230,   -0.50,    1.00
    20060103,    1.20,   -0.40
    20060104,   -0.30,    0.60
    20251231,    0.10,    0.20
    20260102,    0.30,    0.10

      Average Equal Weighted Returns -- Daily
    ,NoDur,Durbl
    20060103,    9.99,    9.99
    """
    return csv_text


def _get_french_monthly_csv() -> str:
    """
    Return a small CSV shaped like the monthly Fama-French factors file.

    It has months on both sides of the project window and a second (annual)
    table that the parser must ignore.
    """
    csv_text = """
    This file was created using the 202608 CRSP database.
    The 1-month TBill rate data until 202405 are from Ibbotson Associates.

    ,Mkt-RF,SMB,HML,RF
    200512,   0.50,  -0.30,   0.20,   0.32
    200601,   3.03,   5.46,   0.99,   0.35
    200602,  -0.30,  -0.40,   0.10,   0.34
    202512,  -0.36,  -1.04,   2.40,   0.34
    202601,   1.00,   0.50,  -0.20,   0.31

     Annual Factors: January-December
    ,Mkt-RF,SMB,HML,RF
      2006,  10.57,   0.11,  11.72,   4.80
    """
    return csv_text


def _write_french_zip(zip_path: str, csv_text: str) -> None:
    """
    Write `csv_text` as the single CSV file of a zip, like a Ken French download.

    :param zip_path: path of the zip to write
    :param csv_text: content of the CSV file, indented like the code
    """
    csv_text = hprint.dedent(csv_text)
    # Use Windows line endings, like the files from the Ken French library.
    csv_text = csv_text.replace("\n", "\r\n")
    hio.create_dir(os.path.dirname(zip_path), incremental=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("data.csv", csv_text)


def _mock_urlretrieve(src_path: str) -> Any:
    """
    Mock `urllib.request.urlretrieve()` to "download" the local file `src_path`.

    :param src_path: file copied to the destination of every download
    :return: patcher to use as a context manager
    """

    def _copy(url: str, dst_path: str) -> None:
        shutil.copyfile(src_path, dst_path)

    patcher = umock.patch.object(
        nvutils.urllib.request, "urlretrieve", side_effect=_copy
    )
    return patcher


def _mock_yf_download(prices: pd.DataFrame) -> Any:
    """
    Mock `yf.download()` to return `prices` shaped like a Yahoo download.

    :param prices: prices that the mocked download returns
    :return: patcher to use as a context manager
    """
    yahoo_df = _get_yahoo_download(prices)
    patcher = umock.patch.object(nvutils.yf, "download", return_value=yahoo_df)
    return patcher


def _compute_sha256(path: str) -> str:
    """
    Compute the SHA-256 checksum of a file, independently of `nvutils`.
    """
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return digest


def _get_daily_returns(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Build constant returns for one asset on every business day in a range.

    :param start_date: first date, included
    :param end_date: last date, included
    :return: returns indexed by date
    """
    dates = pd.bdate_range(start_date, end_date, name="Date")
    returns = pd.DataFrame({"SPY": 0.001}, index=dates)
    return returns


def _summarize_fold(
    train: Union[pd.DataFrame, pd.Series], test: Union[pd.DataFrame, pd.Series]
) -> str:
    """
    Describe the first date, last date, and size of both slices of a fold.

    E.g., `train 2006-01-02..2010-12-31 (1305), test 2011-01-03..2011-12-30 (260)`
    """
    txt = (
        f"train {train.index.min().date()}..{train.index.max().date()}"
        f" ({len(train)}), "
        f"test {test.index.min().date()}..{test.index.max().date()}"
        f" ({len(test)})"
    )
    return txt


def _get_two_asset_returns() -> pd.DataFrame:
    """
    Build the returns of two assets on three trading days across a month end.

    On both January days asset A gains 1% and asset B loses 0.5%, so a 60/40
    portfolio drifts toward A; nothing moves on 2011-02-01, so that day's return
    is only the cost of any trade.
    """
    dates = pd.DatetimeIndex(
        ["2011-01-03", "2011-01-04", "2011-02-01"], name="Date"
    )
    returns = pd.DataFrame(
        {"A": [0.01, 0.01, 0.0], "B": [-0.005, -0.005, 0.0]}, index=dates
    )
    return returns


def _summarize_simulation(
    net: pd.Series, turnover: pd.Series, end_weights: np.ndarray
) -> str:
    """
    Describe the daily net returns, daily turnover, and end weights of a run.

    Values are printed with 7 decimals, enough to check returns to 0.00001%.
    """
    df = pd.DataFrame({"net": net, "turnover": turnover})
    txt = df.to_string(float_format="{:.7f}".format)
    txt += "\nend_weights " + " ".join(f"{w:.7f}" for w in end_weights)
    return txt


def _format_weights(weights: np.ndarray) -> str:
    """
    Print weights with 6 decimals, showing a solver's -1e-17 as 0.

    E.g., `0.800000 0.000000 0.200000`
    """
    # Adding 0.0 turns the -0.0 of a rounded tiny negative into 0.0.
    rounded = np.round(weights, 6) + 0.0
    txt = " ".join(f"{w:.6f}" for w in rounded)
    return txt


def _get_hedge_returns(num_years: int = 1) -> pd.DataFrame:
    """
    Build three assets whose closed-form minimum-variance portfolio goes short.

    The returns repeat the zero-mean, mutually uncorrelated patterns
    `u1 = [1, -1, 1, -1]`, `u2 = [1, 1, -1, -1]`, and `u3 = [1, -1, -1, 1]` on
    the first 4 business days of each year from 2010:
    - A = 0.1 * u1
    - B = 0.2 * u1 + 0.1 * u2: moves with A, but is more volatile
    - C = 0.2 * u3: uncorrelated with A and B
    So the sample covariance is (4 / 3) * [[0.01, 0.02, 0], [0.02, 0.05, 0],
    [0, 0, 0.04]] in every year.

    :param num_years: number of calendar years of data
    :return: returns indexed by date
    """
    dates = pd.DatetimeIndex(
        [
            day
            for year in range(2010, 2010 + num_years)
            for day in pd.bdate_range(f"{year}-01-04", periods=4)
        ],
        name="Date",
    )
    u1 = np.tile([1, -1, 1, -1], num_years)
    u2 = np.tile([1, 1, -1, -1], num_years)
    u3 = np.tile([1, -1, -1, 1], num_years)
    returns = pd.DataFrame(
        {"A": 0.1 * u1, "B": 0.2 * u1 + 0.1 * u2, "C": 0.2 * u3}, index=dates
    )
    return returns


def _get_frontier_returns() -> pd.DataFrame:
    """
    Build two uncorrelated assets with equal volatility and different returns.

    The means are 2% (C) and 6% (D) a year. Both volatilities are 10% a year:
    the patterns have a sample variance of 4 / 3, and 336 = 252 * 4 / 3.

    With weights (1 - d, d), the return is 2% + 4% * d and the variance is
    0.01 * ((1 - d)^2 + d^2), which is lowest at d = 0.5: a return of 4%.
    """
    scale = 0.10 / np.sqrt(336)
    returns = pd.DataFrame(
        {
            "C": 0.02 / 252 + scale * np.array([1, 1, -1, -1]),
            "D": 0.06 / 252 + scale * np.array([1, -1, 1, -1]),
        },
        index=pd.bdate_range("2010-01-04", periods=4, name="Date"),
    )
    return returns


# #############################################################################
# Test_download_data
# #############################################################################


class Test_download_data(hunitest.TestCase):
    """
    Test `nevergrad_utils.download_data()`.
    """

    def test1(self) -> None:
        """
        Test that the `Close` prices are selected in `nvutils.TICKERS` order.
        """
        # Prepare inputs.
        prices = _get_prices()
        # Prepare outputs.
        expected_prices = """
        Ticker       SPY   EFA   EEM   TLT   IEF   LQD   GLD   VNQ   DBC
        Date
        2006-02-03 10.00 20.00 30.00 40.00 50.00 60.00 70.00 80.00   NaN
        2006-02-06 11.00 22.00 33.00 44.00 55.00 66.00 77.00 88.00 99.00
        2006-02-07 12.10 24.20 36.30 48.40 60.50 72.60 84.70 96.80 108.90
        2006-02-08 10.89 21.78 32.67 43.56 54.45 65.34 76.23 87.12 98.01
        """
        expected_call = (
            "call(tickers=['SPY', 'EFA', 'EEM', 'TLT', 'IEF', 'LQD', 'GLD',"
            " 'VNQ', 'DBC'], start='2006-01-01', end='2026-01-01',"
            " auto_adjust=True, progress=False)"
        )
        # Run test.
        with _mock_yf_download(prices) as mock_download:
            actual = nvutils.download_data()
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected_prices, dedent=True, fuzzy_match=True
        )
        self.assert_equal(str(mock_download.call_args), expected_call)


# #############################################################################
# Test_download_french_data
# #############################################################################


class Test_download_french_data(hunitest.TestCase):
    """
    Test `nevergrad_utils.download_french_data()`.
    """

    def test1(self) -> None:
        """
        Test that the zip is downloaded from `url` and its provenance recorded.
        """
        # Prepare inputs.
        scratch_dir = self.get_scratch_space()
        src_path = os.path.join(scratch_dir, "remote", "factors.zip")
        _write_french_zip(src_path, _get_french_monthly_csv())
        url = nvutils.RF_URL
        french_path = os.path.join(scratch_dir, "data", "factors.zip")
        provenance_path = os.path.join(scratch_dir, "provenance.json")
        # Prepare outputs.
        expected_call = f"call('{url}', '{french_path}')"
        expected_provenance = {
            "source": "Ken French",
            "url": url,
            "fetch_date": datetime.date.today().isoformat(),
            "file": french_path,
            "sha256": _compute_sha256(src_path),
        }
        # Run test.
        with _mock_urlretrieve(src_path) as mock_urlretrieve:
            nvutils.download_french_data(
                url=url, french_path=french_path, provenance_path=provenance_path
            )
        # Check outputs.
        actual_provenance = hio.from_json(provenance_path)
        self.assert_equal(str(mock_urlretrieve.call_args), expected_call)
        self.assert_equal(
            pprint.pformat(actual_provenance),
            pprint.pformat(expected_provenance),
        )


# #############################################################################
# Test_align_and_clean_data
# #############################################################################


class Test_align_and_clean_data(hunitest.TestCase):
    """
    Test `nevergrad_utils.align_and_clean_data()`.
    """

    def test1(self) -> None:
        """
        Test that rows where any ticker has no price are dropped.
        """
        # Prepare inputs.
        dates = pd.DatetimeIndex(
            ["2006-02-03", "2006-02-06", "2006-02-07"], name="Date"
        )
        prices = pd.DataFrame(
            {"SPY": [100.0, 101.0, np.nan], "DBC": [np.nan, 25.0, 25.5]},
            index=dates,
        )
        # Prepare outputs.
        expected = """
                      SPY   DBC
        Date
        2006-02-06  101.0  25.0
        """
        # Run test.
        actual = nvutils.align_and_clean_data(prices)
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected, dedent=True, fuzzy_match=True
        )

    def test2(self) -> None:
        """
        Test that an error is raised when no date has a price for every ticker.
        """
        # Prepare inputs.
        dates = pd.DatetimeIndex(["2006-02-03", "2006-02-06"], name="Date")
        prices = pd.DataFrame(
            {"SPY": [100.0, np.nan], "DBC": [np.nan, 25.0]}, index=dates
        )
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.align_and_clean_data(prices)


# #############################################################################
# Test_compute_returns
# #############################################################################


class Test_compute_returns(hunitest.TestCase):
    """
    Test `nevergrad_utils.compute_returns()`.
    """

    def test1(self) -> None:
        """
        Test that simple returns are computed and the first date is dropped.
        """
        # Prepare inputs.
        dates = pd.DatetimeIndex(
            ["2006-02-06", "2006-02-07", "2006-02-08"], name="Date"
        )
        prices = pd.DataFrame(
            {"SPY": [100.0, 102.0, 96.9], "DBC": [25.0, 25.0, 26.0]},
            index=dates,
        )
        # Prepare outputs.
        expected = """
                     SPY   DBC
        Date
        2006-02-07  0.02  0.00
        2006-02-08 -0.05  0.04
        """
        # Run test.
        actual = nvutils.compute_returns(prices)
        # Check outputs.
        self.assert_equal(
            actual.round(6).to_string(), expected, dedent=True, fuzzy_match=True
        )


# #############################################################################
# Test_parse_french_returns
# #############################################################################


class Test_parse_french_returns(hunitest.TestCase):
    """
    Test `nevergrad_utils.parse_french_returns()`.
    """

    def helper(self, csv_text: str, date_format: str, expected: str) -> None:
        """
        Write `csv_text` into a zip, parse it, and compare with `expected`.

        :param csv_text: content of the CSV file in the zip
        :param date_format: format of the dates in the first column
        :param expected: expected parsed returns
        """
        # Prepare inputs.
        zip_path = os.path.join(self.get_scratch_space(), "french.zip")
        _write_french_zip(zip_path, csv_text)
        # Run test.
        actual = nvutils.parse_french_returns(zip_path, date_format=date_format)
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected, dedent=True, fuzzy_match=True
        )

    def test1(self) -> None:
        """
        Test that only the first table of a daily file is parsed, as decimals.
        """
        # Prepare inputs.
        csv_text = _get_french_daily_csv()
        date_format = "%Y%m%d"
        # Prepare outputs.
        expected = """
                    NoDur  Durbl
        Date
        2005-12-30 -0.005  0.010
        2006-01-03  0.012 -0.004
        2006-01-04 -0.003  0.006
        2025-12-31  0.001  0.002
        2026-01-02  0.003  0.001
        """
        # Run test.
        self.helper(csv_text, date_format, expected)

    def test2(self) -> None:
        """
        Test that the missing-value codes -99.99 and -999 become NaN.
        """
        # Prepare inputs.
        csv_text = """
        Missing data are indicated by -99.99 or -999.

        ,NoDur,Durbl
        20060103,    1.20,  -99.99
        20060104, -999.00,    0.60

        Copyright 2026 Eugene F. Fama and Kenneth R. French
        """
        date_format = "%Y%m%d"
        # Prepare outputs.
        expected = """
                    NoDur  Durbl
        Date
        2006-01-03  0.012    NaN
        2006-01-04    NaN  0.006
        """
        # Run test.
        self.helper(csv_text, date_format, expected)

    def test3(self) -> None:
        """
        Test that a first table running to the end of the file is parsed.
        """
        # Prepare inputs.
        csv_text = """
        ,NoDur,Durbl
        20060103,    1.20,   -0.40
        """
        date_format = "%Y%m%d"
        # Prepare outputs.
        expected = """
                    NoDur  Durbl
        Date
        2006-01-03  0.012 -0.004
        """
        # Run test.
        self.helper(csv_text, date_format, expected)

    def test4(self) -> None:
        """
        Test that a monthly file is parsed with `YYYYMM` dates.
        """
        # Prepare inputs.
        csv_text = _get_french_monthly_csv()
        date_format = "%Y%m"
        # Prepare outputs.
        expected = """
                    Mkt-RF     SMB     HML      RF
        Date
        2005-12-01  0.0050 -0.0030  0.0020  0.0032
        2006-01-01  0.0303  0.0546  0.0099  0.0035
        2006-02-01 -0.0030 -0.0040  0.0010  0.0034
        2025-12-01 -0.0036 -0.0104  0.0240  0.0034
        2026-01-01  0.0100  0.0050 -0.0020  0.0031
        """
        # Run test.
        self.helper(csv_text, date_format, expected)


# #############################################################################
# Test_check_returns
# #############################################################################


class Test_check_returns(hunitest.TestCase):
    """
    Test `nevergrad_utils.check_returns()`.
    """

    def helper(self, values: list) -> pd.DataFrame:
        """
        Build daily returns for one asset with the given values.

        :param values: one return per business day, starting on 2006-02-07
        :return: returns indexed by date
        """
        dates = pd.bdate_range("2006-02-07", periods=len(values), name="Date")
        returns = pd.DataFrame({"SPY": values}, index=dates)
        return returns

    def test1(self) -> None:
        """
        Test that complete, ordered returns within the limit pass.
        """
        # Prepare inputs.
        returns = self.helper([0.01, -0.02, 0.25])
        # Run test and check outputs.
        nvutils.check_returns(returns)

    def test2(self) -> None:
        """
        Test that a return beyond `max_abs_return` raises an error.
        """
        # Prepare inputs.
        returns = self.helper([0.01, -0.30])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.check_returns(returns)

    def test3(self) -> None:
        """
        Test that a custom `max_abs_return` is applied.
        """
        # Prepare inputs.
        returns = self.helper([0.004, 0.012])
        max_abs_return = 0.01
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.check_returns(returns, max_abs_return=max_abs_return)


# #############################################################################
# Test_save_data
# #############################################################################


class Test_save_data(hunitest.TestCase):
    """
    Test `nevergrad_utils.save_data()`.
    """

    def test1(self) -> None:
        """
        Test that the prices are cached and the provenance matches the cache.
        """
        # Prepare inputs.
        prices = _get_prices().iloc[1:]
        scratch_dir = self.get_scratch_space()
        prices_path = os.path.join(scratch_dir, "data", "etf_prices.csv")
        provenance_path = os.path.join(scratch_dir, "provenance.json")
        # Run test.
        nvutils.save_data(
            prices, prices_path=prices_path, provenance_path=provenance_path
        )
        # Check outputs.
        actual_provenance = hio.from_json(provenance_path)
        expected_provenance = {
            "source": "yfinance",
            "fetch_date": datetime.date.today().isoformat(),
            "tickers": nvutils.TICKERS,
            "start_date": "2006-01-01",
            "end_date": "2026-01-01",
            "first_date": "2006-02-06",
            "last_date": "2006-02-08",
            "num_rows": 3,
            "file": prices_path,
            "sha256": _compute_sha256(prices_path),
        }
        self.assert_equal(
            pprint.pformat(actual_provenance),
            pprint.pformat(expected_provenance),
        )


# #############################################################################
# Test_load_data
# #############################################################################


class Test_load_data(hunitest.TestCase):
    """
    Test `nevergrad_utils.load_data()`.
    """

    def helper(self) -> Any:
        """
        Return the cache and provenance paths in the scratch space.

        :return: `(prices_path, provenance_path)`
        """
        scratch_dir = self.get_scratch_space()
        prices_path = os.path.join(scratch_dir, "data", "etf_prices.csv")
        provenance_path = os.path.join(scratch_dir, "provenance.json")
        return prices_path, provenance_path

    def test1(self) -> None:
        """
        Test that an existing cache is loaded without downloading.
        """
        # Prepare inputs.
        prices = _get_prices().iloc[1:]
        prices_path, provenance_path = self.helper()
        nvutils.save_data(
            prices, prices_path=prices_path, provenance_path=provenance_path
        )
        # Prepare outputs.
        expected = prices.to_string()
        # Run test.
        with _mock_yf_download(prices) as mock_download:
            actual = nvutils.load_data(
                prices_path=prices_path, provenance_path=provenance_path
            )
        # Check outputs.
        self.assert_equal(actual.to_string(), expected)
        self.assertEqual(mock_download.call_count, 0)

    def test2(self) -> None:
        """
        Test that a missing cache is downloaded, cleaned, cached, and loaded.
        """
        # Prepare inputs.
        prices = _get_prices()
        prices_path, provenance_path = self.helper()
        # Prepare outputs.
        # The first date is dropped since DBC has no price on it.
        expected = prices.iloc[1:].to_string()
        # Run test.
        with _mock_yf_download(prices) as mock_download:
            actual = nvutils.load_data(
                prices_path=prices_path, provenance_path=provenance_path
            )
        # Check outputs.
        self.assert_equal(actual.to_string(), expected)
        self.assertEqual(mock_download.call_count, 1)
        self.assertTrue(os.path.exists(prices_path))

    def test3(self) -> None:
        """
        Test that a cache that no longer matches its provenance is rejected.
        """
        # Prepare inputs.
        prices = _get_prices().iloc[1:]
        prices_path, provenance_path = self.helper()
        nvutils.save_data(
            prices, prices_path=prices_path, provenance_path=provenance_path
        )
        # Edit the cache after its checksum was recorded.
        txt = hio.from_file(prices_path)
        hio.to_file(prices_path, txt.replace("2006-02-08", "2006-02-09"))
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.load_data(
                prices_path=prices_path, provenance_path=provenance_path
            )


# #############################################################################
# Test_load_french_returns
# #############################################################################


class Test_load_french_returns(hunitest.TestCase):
    """
    Test `nevergrad_utils.load_french_returns()`.
    """

    def helper(self) -> Any:
        """
        Write the remote zip and return the paths used by the loader.

        :return: `(src_path, french_path, provenance_path)`
        """
        scratch_dir = self.get_scratch_space()
        src_path = os.path.join(scratch_dir, "remote", "industries.zip")
        _write_french_zip(src_path, _get_french_daily_csv())
        french_path = os.path.join(scratch_dir, "data", "industries.zip")
        provenance_path = os.path.join(scratch_dir, "provenance.json")
        return src_path, french_path, provenance_path

    def test1(self) -> None:
        """
        Test that a missing cache is downloaded and cut to the project window.
        """
        # Prepare inputs.
        src_path, french_path, provenance_path = self.helper()
        # Prepare outputs.
        # 2005-12-30 and 2026-01-02 are outside the project window.
        expected = """
                    NoDur  Durbl
        Date
        2006-01-03  0.012 -0.004
        2006-01-04 -0.003  0.006
        2025-12-31  0.001  0.002
        """
        expected_call = f"call('{nvutils.FRENCH_URL}', '{french_path}')"
        # Run test.
        with _mock_urlretrieve(src_path) as mock_urlretrieve:
            actual = nvutils.load_french_returns(
                french_path=french_path, provenance_path=provenance_path
            )
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected, dedent=True, fuzzy_match=True
        )
        self.assert_equal(str(mock_urlretrieve.call_args), expected_call)

    def test2(self) -> None:
        """
        Test that an existing cache is loaded without downloading.
        """
        # Prepare inputs.
        src_path, french_path, provenance_path = self.helper()
        with _mock_urlretrieve(src_path):
            nvutils.download_french_data(
                french_path=french_path, provenance_path=provenance_path
            )
        # Prepare outputs.
        expected = """
                    NoDur  Durbl
        Date
        2006-01-03  0.012 -0.004
        2006-01-04 -0.003  0.006
        2025-12-31  0.001  0.002
        """
        # Run test.
        with _mock_urlretrieve(src_path) as mock_urlretrieve:
            actual = nvutils.load_french_returns(
                french_path=french_path, provenance_path=provenance_path
            )
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected, dedent=True, fuzzy_match=True
        )
        self.assertEqual(mock_urlretrieve.call_count, 0)


# #############################################################################
# Test_load_returns
# #############################################################################


class Test_load_returns(hunitest.TestCase):
    """
    Test `nevergrad_utils.load_returns()`.

    `load_returns()` reads the default cache paths, which are relative, so each
    test runs from the scratch space.
    """

    def test1(self) -> None:
        """
        Test the ETF source end to end: download, clean, cache, and returns.
        """
        # Prepare inputs.
        scratch_dir = self.get_scratch_space()
        prices = _get_prices()
        data_source = "etf"
        # Prepare outputs.
        expected = """
                    SPY  EFA  EEM  TLT  IEF  LQD  GLD  VNQ  DBC
        Date
        2006-02-07  0.1  0.1  0.1  0.1  0.1  0.1  0.1  0.1  0.1
        2006-02-08 -0.1 -0.1 -0.1 -0.1 -0.1 -0.1 -0.1 -0.1 -0.1
        """
        # Run test.
        with contextlib.chdir(scratch_dir), _mock_yf_download(prices):
            actual = nvutils.load_returns(data_source)
        # Check outputs.
        self.assert_equal(
            actual.round(6).to_string(), expected, dedent=True, fuzzy_match=True
        )

    def test2(self) -> None:
        """
        Test the Ken French source end to end: download, cache, and returns.
        """
        # Prepare inputs.
        scratch_dir = self.get_scratch_space()
        src_path = os.path.join(scratch_dir, "remote", "industries.zip")
        _write_french_zip(src_path, _get_french_daily_csv())
        data_source = "french"
        # Prepare outputs.
        expected = """
                    NoDur  Durbl
        Date
        2006-01-03  0.012 -0.004
        2006-01-04 -0.003  0.006
        2025-12-31  0.001  0.002
        """
        # Run test.
        with contextlib.chdir(scratch_dir), _mock_urlretrieve(src_path):
            actual = nvutils.load_returns(data_source)
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected, dedent=True, fuzzy_match=True
        )


# #############################################################################
# Test_load_risk_free_rate
# #############################################################################


class Test_load_risk_free_rate(hunitest.TestCase):
    """
    Test `nevergrad_utils.load_risk_free_rate()`.
    """

    def test1(self) -> None:
        """
        Test that the monthly `RF` column is downloaded, cut, and converted.
        """
        # Prepare inputs.
        scratch_dir = self.get_scratch_space()
        src_path = os.path.join(scratch_dir, "remote", "factors.zip")
        _write_french_zip(src_path, _get_french_monthly_csv())
        rf_path = os.path.join(scratch_dir, "data", "factors.zip")
        provenance_path = os.path.join(scratch_dir, "provenance.json")
        # Prepare outputs.
        # 2005-12 and 2026-01 are outside the project window.
        expected = """
        Date
        2006-01-01    0.0035
        2006-02-01    0.0034
        2025-12-01    0.0034
        Name: RF, dtype: float64
        """
        expected_call = f"call('{nvutils.RF_URL}', '{rf_path}')"
        # Run test.
        with _mock_urlretrieve(src_path) as mock_urlretrieve:
            actual = nvutils.load_risk_free_rate(
                rf_path=rf_path, provenance_path=provenance_path
            )
        # Check outputs.
        self.assert_equal(str(actual), expected, dedent=True, fuzzy_match=True)
        self.assert_equal(str(mock_urlretrieve.call_args), expected_call)


# #############################################################################
# Test_get_test_years
# #############################################################################


class Test_get_test_years(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_test_years()`.
    """

    def test1(self) -> None:
        """
        Test that the 2006 to 2025 window gives the 15 test years 2011 to 2025.
        """
        # Prepare inputs.
        index = pd.bdate_range("2006-02-07", "2025-12-31")
        # Prepare outputs.
        expected = str(list(range(2011, 2026)))
        # Run test.
        actual = nvutils.get_test_years(index)
        # Check outputs.
        self.assert_equal(str(actual), expected)

    def test2(self) -> None:
        """
        Test a custom `num_train_years` with a single test year.
        """
        # Prepare inputs.
        index = pd.bdate_range("2000-01-03", "2002-12-31")
        num_train_years = 2
        # Prepare outputs.
        expected = "[2002]"
        # Run test.
        actual = nvutils.get_test_years(index, num_train_years=num_train_years)
        # Check outputs.
        self.assert_equal(str(actual), expected)

    def test3(self) -> None:
        """
        Test that data spanning only `num_train_years` years raises an error.
        """
        # Prepare inputs.
        index = pd.bdate_range("2006-01-02", "2010-12-31")
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.get_test_years(index)

    def test4(self) -> None:
        """
        Test that a calendar year with no data raises an error.
        """
        # Prepare inputs.
        index = pd.bdate_range("2000-01-03", "2007-12-31")
        index = index[index.year != 2003]
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.get_test_years(index)


# #############################################################################
# Test_split_fold
# #############################################################################


class Test_split_fold(hunitest.TestCase):
    """
    Test `nevergrad_utils.split_fold()`.
    """

    def helper(
        self,
        df: Union[pd.DataFrame, pd.Series],
        test_year: int,
        num_train_years: int,
        expected: str,
    ) -> None:
        """
        Split `df` and compare the fold summary with `expected`.

        :param df: data indexed by date
        :param test_year: calendar year of the test slice
        :param num_train_years: number of calendar years in the training slice
        :param expected: expected output of `_summarize_fold()`
        """
        # Run test.
        train, test = nvutils.split_fold(
            df, test_year, num_train_years=num_train_years
        )
        # Check outputs.
        actual = _summarize_fold(train, test)
        self.assert_equal(actual, expected)

    def test1(self) -> None:
        """
        Test that daily data outside the fold's years is left out of both slices.
        """
        # Prepare inputs.
        df = _get_daily_returns("2000-01-03", "2004-12-31")
        test_year = 2003
        num_train_years = 2
        # Prepare outputs.
        expected = (
            "train 2001-01-01..2002-12-31 (522), "
            "test 2003-01-01..2003-12-31 (261)"
        )
        # Run test.
        self.helper(df, test_year, num_train_years, expected)

    def test2(self) -> None:
        """
        Test that a monthly series is cut at the same year boundaries.
        """
        # Prepare inputs.
        dates = pd.date_range("2006-01-01", "2025-12-01", freq="MS", name="Date")
        df = pd.Series(0.001, index=dates, name="RF")
        test_year = 2011
        num_train_years = 5
        # Prepare outputs.
        expected = (
            "train 2006-01-01..2010-12-01 (60), test 2011-01-01..2011-12-01 (12)"
        )
        # Run test.
        self.helper(df, test_year, num_train_years, expected)


# #############################################################################
# Test_generate_folds
# #############################################################################


class Test_generate_folds(hunitest.TestCase):
    """
    Test `nevergrad_utils.generate_folds()`.
    """

    def helper(
        self, returns: pd.DataFrame, num_train_years: int, expected: str
    ) -> None:
        """
        Summarize every fold of `returns` and compare with `expected`.

        :param returns: daily returns indexed by date
        :param num_train_years: number of calendar years in each training window
        :param expected: expected summaries, one fold per line
        """
        # Run test.
        folds = nvutils.generate_folds(returns, num_train_years=num_train_years)
        # Check outputs.
        actual = "\n".join(_summarize_fold(train, test) for train, test in folds)
        self.assert_equal(actual, expected, dedent=True)

    def test1(self) -> None:
        """
        Test that the folds are contiguous, non-overlapping, and rolled yearly.
        """
        # Prepare inputs.
        returns = _get_daily_returns("2000-01-03", "2004-12-31")
        num_train_years = 2
        # Prepare outputs.
        expected = """
        train 2000-01-03..2001-12-31 (521), test 2002-01-01..2002-12-31 (261)
        train 2001-01-01..2002-12-31 (522), test 2003-01-01..2003-12-31 (261)
        train 2002-01-01..2003-12-31 (522), test 2004-01-01..2004-12-31 (262)
        """
        # Run test.
        self.helper(returns, num_train_years, expected)

    def test2(self) -> None:
        """
        Test that the project window from 2006-02-07 gives 15 five-year folds.
        """
        # Prepare inputs.
        returns = _get_daily_returns("2006-02-07", "2025-12-31")
        num_train_years = nvutils.NUM_TRAIN_YEARS
        # Prepare outputs.
        # The first training window starts on 2006-02-07, like the ETF returns,
        # so it is about 4.9 years long.
        expected = """
        train 2006-02-07..2010-12-31 (1279), test 2011-01-03..2011-12-30 (260)
        train 2007-01-01..2011-12-30 (1305), test 2012-01-02..2012-12-31 (261)
        train 2008-01-01..2012-12-31 (1305), test 2013-01-01..2013-12-31 (261)
        train 2009-01-01..2013-12-31 (1304), test 2014-01-01..2014-12-31 (261)
        train 2010-01-01..2014-12-31 (1304), test 2015-01-01..2015-12-31 (261)
        train 2011-01-03..2015-12-31 (1304), test 2016-01-01..2016-12-30 (261)
        train 2012-01-02..2016-12-30 (1305), test 2017-01-02..2017-12-29 (260)
        train 2013-01-01..2017-12-29 (1304), test 2018-01-01..2018-12-31 (261)
        train 2014-01-01..2018-12-31 (1304), test 2019-01-01..2019-12-31 (261)
        train 2015-01-01..2019-12-31 (1304), test 2020-01-01..2020-12-31 (262)
        train 2016-01-01..2020-12-31 (1305), test 2021-01-01..2021-12-31 (261)
        train 2017-01-02..2021-12-31 (1305), test 2022-01-03..2022-12-30 (260)
        train 2018-01-01..2022-12-30 (1305), test 2023-01-02..2023-12-29 (260)
        train 2019-01-01..2023-12-29 (1304), test 2024-01-01..2024-12-31 (262)
        train 2020-01-01..2024-12-31 (1305), test 2025-01-01..2025-12-31 (261)
        """
        # Run test.
        self.helper(returns, num_train_years, expected)


# #############################################################################
# Test_get_fold_table
# #############################################################################


class Test_get_fold_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_fold_table()`.
    """

    def test1(self) -> None:
        """
        Test that the table lists the boundaries and sizes of every fold.
        """
        # Prepare inputs.
        returns = _get_daily_returns("2000-01-03", "2004-12-31")
        num_train_years = 2
        # Prepare outputs.
        expected = """
                  train_start   train_end  train_days  test_start    test_end  test_days
        test_year
        2002       2000-01-03  2001-12-31         521  2002-01-01  2002-12-31        261
        2003       2001-01-01  2002-12-31         522  2003-01-01  2003-12-31        261
        2004       2002-01-01  2003-12-31         522  2004-01-01  2004-12-31        262
        """
        # Run test.
        actual = nvutils.get_fold_table(returns, num_train_years=num_train_years)
        # Check outputs.
        self.assert_equal(
            actual.to_string(), expected, dedent=True, fuzzy_match=True
        )


# #############################################################################
# Test_check_weights
# #############################################################################


class Test_check_weights(hunitest.TestCase):
    """
    Test `nevergrad_utils.check_weights()`.
    """

    def test1(self) -> None:
        """
        Test that weights off by floating-point error pass.
        """
        # Prepare inputs.
        # Ten weights of 0.1 sum to 0.9999999999999999 in floating point.
        weights = np.full(10, 0.1)
        # Run test and check outputs.
        nvutils.check_weights(weights, 10)

    def test2(self) -> None:
        """
        Test that a tiny negative weight, like a solver's rounding, passes.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.5 + 1e-12, -1e-12])
        # Run test and check outputs.
        nvutils.check_weights(weights, 3)

    def test3(self) -> None:
        """
        Test that a number of weights different from the assets raises an error.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.5])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.check_weights(weights, 3)

    def test4(self) -> None:
        """
        Test that a short position raises an error, even if the sum is 1.
        """
        # Prepare inputs.
        weights = np.array([1.2, -0.2])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.check_weights(weights, 2)

    def test5(self) -> None:
        """
        Test that weights summing to 0.9 raise an error.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.4])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.check_weights(weights, 2)


# #############################################################################
# Test_compute_turnover
# #############################################################################


class Test_compute_turnover(hunitest.TestCase):
    """
    Test `nevergrad_utils.compute_turnover()`.
    """

    def test1(self) -> None:
        """
        Test that moving 10% from one asset to another counts both sides: 0.2.
        """
        # Prepare inputs.
        target_weights = np.array([0.5, 0.3, 0.2])
        current_weights = np.array([0.4, 0.4, 0.2])
        # Prepare outputs.
        expected = "0.2000000"
        # Run test.
        actual = nvutils.compute_turnover(target_weights, current_weights)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)

    def test2(self) -> None:
        """
        Test that switching every dollar to another asset gives the maximum, 2.
        """
        # Prepare inputs.
        target_weights = np.array([0.0, 1.0])
        current_weights = np.array([1.0, 0.0])
        # Prepare outputs.
        expected = "2.0000000"
        # Run test.
        actual = nvutils.compute_turnover(target_weights, current_weights)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)

    def test3(self) -> None:
        """
        Test that weight vectors of different lengths raise an error.
        """
        # Prepare inputs.
        target_weights = np.array([0.5, 0.5])
        current_weights = np.array([0.4, 0.3, 0.3])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.compute_turnover(target_weights, current_weights)


# #############################################################################
# Test_get_rebalance_days
# #############################################################################


class Test_get_rebalance_days(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_rebalance_days()`.
    """

    def helper(self, rebal_freq: str, expected: str) -> None:
        """
        Flag the rebalance days of five dates and compare with `expected`.

        The dates start a month, stay in it, start another month, stay in it, and
        then start a new quarter.

        :param rebal_freq: rebalancing frequency
        :param expected: expected flags, one per date
        """
        # Prepare inputs.
        index = pd.DatetimeIndex(
            [
                "2011-01-03",
                "2011-01-04",
                "2011-02-01",
                "2011-02-02",
                "2011-04-01",
            ]
        )
        # Run test.
        actual = nvutils.get_rebalance_days(rebal_freq, index)
        # Check outputs.
        self.assert_equal(str(actual.tolist()), expected)

    def test1(self) -> None:
        """
        Test that monthly rebalancing trades on the first trading day of a month.
        """
        # The first rebalance is on 2011-01-03, the first trading day of 2011,
        # not on January 1.
        expected = "[True, False, True, False, True]"
        self.helper("monthly", expected)

    def test2(self) -> None:
        """
        Test that quarterly rebalancing skips the start of February.
        """
        expected = "[True, False, False, False, True]"
        self.helper("quarterly", expected)

    def test3(self) -> None:
        """
        Test that annual rebalancing trades only on the first day.
        """
        expected = "[True, False, False, False, False]"
        self.helper("annual", expected)

    def test4(self) -> None:
        """
        Test that an unknown frequency raises an error.
        """
        # Prepare inputs.
        index = pd.DatetimeIndex(["2011-01-03", "2011-01-04"])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.get_rebalance_days("daily", index)

    def test5(self) -> None:
        """
        Test that never rebalancing flags no day, not even the first.
        """
        expected = "[False, False, False, False, False]"
        self.helper("never", expected)


# #############################################################################
# Test_simulate_portfolio
# #############################################################################


class Test_simulate_portfolio(hunitest.TestCase):
    """
    Test `nevergrad_utils.simulate_portfolio()`.

    Every test holds a 60/40 target on `_get_two_asset_returns()`. The expected
    values come from tracking the dollars in each asset by hand, not from the
    weight formulas in the code:
    - Day 1: $60 + $40 grows to $60.60 + $39.80 = $100.40, a 0.4% return
    - Day 2: it grows to $61.206 + $39.601 = $100.807, a 0.40538% return, and
      the weights drift to 0.6071602 / 0.3928398
    - 2011-02-01: trading back to 60/40 has turnover 2 * 0.0071602 = 0.0143204,
      which costs 0.0143204 * 10 bps = 0.0000143
    """

    def helper(
        self,
        rebal_freq: str,
        cost_bps: float,
        initial_weights: Optional[np.ndarray],
        expected: str,
    ) -> None:
        """
        Simulate the 60/40 portfolio and compare the run with `expected`.

        :param rebal_freq: rebalancing frequency
        :param cost_bps: cost in basis points per unit of turnover
        :param initial_weights: weights held before the first day
        :param expected: expected output of `_summarize_simulation()`
        """
        # Prepare inputs.
        returns = _get_two_asset_returns()
        target_weights = np.array([0.6, 0.4])
        # Run test.
        net, turnover, end_weights = nvutils.simulate_portfolio(
            returns,
            target_weights,
            rebal_freq=rebal_freq,
            cost_bps=cost_bps,
            initial_weights=initial_weights,
        )
        # Check outputs.
        actual = _summarize_simulation(net, turnover, end_weights)
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test1(self) -> None:
        """
        Test drift, a monthly rebalance, and its cost, starting at the target.
        """
        # With no initial weights the portfolio starts at its target, so the
        # first day has no trade.
        expected = """
                          net  turnover
        Date
        2011-01-03  0.0040000 0.0000000
        2011-01-04  0.0040538 0.0000000
        2011-02-01 -0.0000143 0.0143204
        end_weights 0.6000000 0.4000000
        """
        self.helper("monthly", 10.0, None, expected)

    def test2(self) -> None:
        """
        Test that the first day trades from the initial weights to the target.
        """
        # Moving from 50/50 to 60/40 has turnover 0.2, which costs 0.0002, so
        # day 1 nets 0.004 - 0.0002 = 0.0038. Later days match `test1()`.
        expected = """
                          net  turnover
        Date
        2011-01-03  0.0038000 0.2000000
        2011-01-04  0.0040538 0.0000000
        2011-02-01 -0.0000143 0.0143204
        end_weights 0.6000000 0.4000000
        """
        self.helper("monthly", 10.0, np.array([0.5, 0.5]), expected)

    def test3(self) -> None:
        """
        Test that annual rebalancing lets the weights drift past a month end.
        """
        # No trade on 2011-02-01, so the end weights are the drifted ones that
        # the next fold would start from.
        expected = """
                         net  turnover
        Date
        2011-01-03 0.0040000 0.0000000
        2011-01-04 0.0040538 0.0000000
        2011-02-01 0.0000000 0.0000000
        end_weights 0.6071602 0.3928398
        """
        self.helper("annual", 10.0, None, expected)

    def test4(self) -> None:
        """
        Test that a zero cost leaves the turnover but removes its charge.
        """
        expected = """
                         net  turnover
        Date
        2011-01-03 0.0040000 0.0000000
        2011-01-04 0.0040538 0.0000000
        2011-02-01 0.0000000 0.0143204
        end_weights 0.6000000 0.4000000
        """
        self.helper("monthly", 0.0, None, expected)

    def test5(self) -> None:
        """
        Test that target weights summing to 0.9 raise an error.
        """
        # Prepare inputs.
        returns = _get_two_asset_returns()
        target_weights = np.array([0.5, 0.4])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.simulate_portfolio(returns, target_weights)

    def test6(self) -> None:
        """
        Test that initial weights for a different number of assets raise an error.
        """
        # Prepare inputs.
        returns = _get_two_asset_returns()
        target_weights = np.array([0.6, 0.4])
        initial_weights = np.array([0.4, 0.3, 0.3])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.simulate_portfolio(
                returns, target_weights, initial_weights=initial_weights
            )

    def test7(self) -> None:
        """
        Test that never rebalancing holds the initial weights and lets them drift.
        """
        # Unlike `test2()`, nothing trades: $50 + $50 grows to $50.50 + $49.75
        # = $100.25, then to $51.005 + $49.50125 = $100.50625, a 0.25561%
        # return. The 60/40 target is never reached, even on 2011-02-01.
        expected = """
                         net  turnover
        Date
        2011-01-03 0.0025000 0.0000000
        2011-01-04 0.0025561 0.0000000
        2011-02-01 0.0000000 0.0000000
        end_weights 0.5074809 0.4925191
        """
        self.helper("never", 10.0, np.array([0.5, 0.5]), expected)


# #############################################################################
# Test_annualized_return
# #############################################################################


class Test_annualized_return(hunitest.TestCase):
    """
    Test `nevergrad_utils.annualized_return()`.
    """

    def test1(self) -> None:
        """
        Test that the average daily return is scaled by 252 trading days.
        """
        # Prepare inputs.
        returns = pd.Series([0.01, -0.005, 0.0, 0.003])
        # Prepare outputs.
        # The average day returns 0.008 / 4 = 0.002, and 0.002 * 252 = 0.504.
        expected = "0.5040000"
        # Run test.
        actual = nvutils.annualized_return(returns)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)

    def test2(self) -> None:
        """
        Test that a bumpy series with the same average gets the same return.
        """
        # Prepare inputs.
        # Alternating +2.04% and -1.96% averages +0.04% a day, like a steady
        # +0.04% a day; the arithmetic average ignores the volatility drag.
        returns = pd.Series([0.0204, -0.0196] * 126)
        # Prepare outputs.
        expected = "0.1008000"
        # Run test.
        actual = nvutils.annualized_return(returns)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)


# #############################################################################
# Test_annualized_volatility
# #############################################################################


class Test_annualized_volatility(hunitest.TestCase):
    """
    Test `nevergrad_utils.annualized_volatility()`.
    """

    def test1(self) -> None:
        """
        Test that the sample standard deviation is scaled by the root of 252.
        """
        # Prepare inputs.
        returns = pd.Series([0.01, -0.01])
        # Prepare outputs.
        # The sample variance is (0.01^2 + 0.01^2) / (2 - 1) = 0.0002 a day, so
        # the annual volatility is sqrt(0.0002 * 252) = 0.2244994. The
        # population standard deviation would give 0.1587451 instead.
        expected = "0.2244994"
        # Run test.
        actual = nvutils.annualized_volatility(returns)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)

    def test2(self) -> None:
        """
        Test that a constant daily return has zero volatility.
        """
        # Prepare inputs.
        returns = pd.Series([0.0004] * 252)
        # Prepare outputs.
        expected = "0.0000000"
        # Run test.
        actual = nvutils.annualized_volatility(returns)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)


# #############################################################################
# Test_equal_weights
# #############################################################################


class Test_equal_weights(hunitest.TestCase):
    """
    Test `nevergrad_utils.equal_weights()`.
    """

    def test1(self) -> None:
        """
        Test that each of 4 assets gets a quarter.
        """
        # Prepare outputs.
        expected = "0.250000 0.250000 0.250000 0.250000"
        # Run test.
        actual = nvutils.equal_weights(4)
        # Check outputs.
        self.assert_equal(_format_weights(actual), expected)


# #############################################################################
# Test_min_variance_weights
# #############################################################################


class Test_min_variance_weights(hunitest.TestCase):
    """
    Test `nevergrad_utils.min_variance_weights()`.

    The returns are built from the zero-mean patterns `u1 = [1, -1, 1, -1]`,
    `u2 = [1, 1, -1, -1]`, and `u3 = [1, -1, -1, 1]`, which are uncorrelated
    with each other, so the covariances can be computed by hand.
    """

    def helper(
        self, returns: pd.DataFrame, max_weight: float, expected: str
    ) -> None:
        """
        Solve for the minimum-variance weights and compare with `expected`.

        :param returns: daily returns of the assets, one column per asset
        :param max_weight: largest weight allowed for one asset
        :param expected: expected output of `_format_weights()`
        """
        # Run test.
        actual = nvutils.min_variance_weights(returns, max_weight=max_weight)
        # Check outputs.
        self.assert_equal(_format_weights(actual), expected)

    def test1(self) -> None:
        """
        Test that uncorrelated assets get weights proportional to 1 / variance.
        """
        # Prepare inputs.
        # B's variance is 4 times A's, so the weights are 1 : 1/4 = 0.8 : 0.2.
        returns = pd.DataFrame(
            {"A": [0.1, -0.1, 0.1, -0.1], "B": [0.2, 0.2, -0.2, -0.2]}
        )
        # Run test.
        self.helper(returns, 1.0, "0.800000 0.200000")

    def test2(self) -> None:
        """
        Test that `max_weight` caps the weight of the calmest asset.
        """
        # Prepare inputs.
        returns = pd.DataFrame(
            {"A": [0.1, -0.1, 0.1, -0.1], "B": [0.2, 0.2, -0.2, -0.2]}
        )
        # Run test.
        self.helper(returns, 0.6, "0.600000 0.400000")

    def test3(self) -> None:
        """
        Test the long-only optimum when the closed form goes short.
        """
        # Prepare inputs.
        # B = 0.2 * u1 + 0.1 * u2 moves with A = 0.1 * u1 but is more volatile,
        # so the closed form `w ∝ Σ⁻¹ 1` hedges it: [1.333, -0.444, 0.111].
        # Clipping B to 0 and renormalizing gives [0.923, 0, 0.077], with
        # variance 0.00876 (in units of 4/3); the long-only optimum holds no B
        # and splits A and C = 0.2 * u3 by 1 / variance: [0.8, 0, 0.2], with
        # variance 0.008.
        u1 = np.array([1, -1, 1, -1])
        u2 = np.array([1, 1, -1, -1])
        u3 = np.array([1, -1, -1, 1])
        returns = pd.DataFrame(
            {"A": 0.1 * u1, "B": 0.2 * u1 + 0.1 * u2, "C": 0.2 * u3}
        )
        # Run test.
        self.helper(returns, 1.0, "0.800000 0.000000 0.200000")

    def test4(self) -> None:
        """
        Test that a cap too small to reach a total of 1 raises an error.
        """
        # Prepare inputs.
        returns = pd.DataFrame(
            {"A": [0.1, -0.1, 0.1, -0.1], "B": [0.2, 0.2, -0.2, -0.2]}
        )
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.min_variance_weights(returns, max_weight=0.4)

    def test5(self) -> None:
        """
        Test that a `min_return` below the optimum's return changes nothing.
        """
        # The minimum-variance portfolio already returns 4%.
        actual = nvutils.min_variance_weights(
            _get_frontier_returns(), min_return=0.03
        )
        self.assert_equal(_format_weights(actual), "0.500000 0.500000")

    def test6(self) -> None:
        """
        Test that a higher `min_return` is reached exactly.
        """
        # 2% + 4% * d = 5% needs d = 0.75, and more would add variance.
        actual = nvutils.min_variance_weights(
            _get_frontier_returns(), min_return=0.05
        )
        self.assert_equal(_format_weights(actual), "0.250000 0.750000")

    def test7(self) -> None:
        """
        Test that a `min_return` above every asset's return raises an error.
        """
        with self.assertRaises(AssertionError):
            nvutils.min_variance_weights(
                _get_frontier_returns(), min_return=0.07
            )


# #############################################################################
# Test_closed_form_min_variance_weights
# #############################################################################


class Test_closed_form_min_variance_weights(hunitest.TestCase):
    """
    Test `nevergrad_utils.closed_form_min_variance_weights()`.
    """

    def test1(self) -> None:
        """
        Test that uncorrelated assets get weights proportional to 1 / variance.
        """
        # Prepare inputs.
        # B's variance is 4 times A's, so the weights are 1 : 1/4 = 0.8 : 0.2,
        # the same as the long-only solver: nothing needs shorting.
        returns = pd.DataFrame(
            {"A": [0.1, -0.1, 0.1, -0.1], "B": [0.2, 0.2, -0.2, -0.2]}
        )
        # Run test.
        actual = nvutils.closed_form_min_variance_weights(returns)
        # Check outputs.
        self.assert_equal(_format_weights(actual), "0.800000 0.200000")

    def test2(self) -> None:
        """
        Test that the closed form shorts an asset that moves with a calmer one.
        """
        # Prepare inputs.
        # Inverting the covariance of `_get_hedge_returns()` gives
        # Sigma^-1 1 proportional to [12, -4, 1], so the weights are
        # [12, -4, 1] / 9 = [4/3, -4/9, 1/9]: B is shorted to hedge A.
        returns = _get_hedge_returns()
        # Run test.
        actual = nvutils.closed_form_min_variance_weights(returns)
        # Check outputs.
        self.assert_equal(_format_weights(actual), "1.333333 -0.444444 0.111111")


# #############################################################################
# Test_clip_and_renormalize
# #############################################################################


class Test_clip_and_renormalize(hunitest.TestCase):
    """
    Test `nevergrad_utils.clip_and_renormalize()`.
    """

    def test1(self) -> None:
        """
        Test that the short is dropped and the rest rescaled to sum to 1.
        """
        # Prepare inputs.
        weights = np.array([4 / 3, -4 / 9, 1 / 9])
        # Prepare outputs.
        # Dropping -4/9 leaves [4/3, 0, 1/9], which sums to 13/9, so the weights
        # become [12/13, 0, 1/13].
        expected = "0.923077 0.000000 0.076923"
        # Run test.
        actual = nvutils.clip_and_renormalize(weights)
        # Check outputs.
        self.assert_equal(_format_weights(actual), expected)

    def test2(self) -> None:
        """
        Test that weights with nothing positive left raise an error.
        """
        # Prepare inputs.
        weights = np.array([-0.5, 0.0])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.clip_and_renormalize(weights)


# #############################################################################
# Test_annualized_risk_free_rate
# #############################################################################


class Test_annualized_risk_free_rate(hunitest.TestCase):
    """
    Test `nevergrad_utils.annualized_risk_free_rate()`.
    """

    def test1(self) -> None:
        """
        Test that the average monthly rate is scaled by 12 months.
        """
        # Prepare inputs.
        dates = pd.date_range("2023-01-01", periods=3, freq="MS", name="Date")
        rf_monthly = pd.Series([0.001, 0.002, 0.003], index=dates, name="RF")
        # Prepare outputs.
        # The average month pays 0.002, and 0.002 * 12 = 0.024.
        expected = "0.0240000"
        # Run test.
        actual = nvutils.annualized_risk_free_rate(rf_monthly)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)

    def test2(self) -> None:
        """
        Test that a fold's training and test years get their own rates.
        """
        # Prepare inputs.
        # T-bills pay 0.1% a month until 2010 and 0.4% a month in 2011, like a
        # jump in short rates between the training window and the test year.
        dates = pd.date_range("2006-01-01", "2011-12-01", freq="MS", name="Date")
        rf = pd.Series(np.where(dates.year < 2011, 0.001, 0.004), index=dates)
        rf_train, rf_test = nvutils.split_fold(rf, 2011)
        # Prepare outputs.
        expected = "train 0.0120000, test 0.0480000"
        # Run test.
        train_rate = nvutils.annualized_risk_free_rate(rf_train)
        test_rate = nvutils.annualized_risk_free_rate(rf_test)
        # Check outputs.
        actual = f"train {train_rate:.7f}, test {test_rate:.7f}"
        self.assert_equal(actual, expected)

    def test3(self) -> None:
        """
        Test that an empty slice of rates raises an error instead of a NaN.
        """
        # Prepare inputs.
        rf_monthly = pd.Series([], dtype=float)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.annualized_risk_free_rate(rf_monthly)


# #############################################################################
# Test_sharpe_ratio
# #############################################################################


class Test_sharpe_ratio(hunitest.TestCase):
    """
    Test `nevergrad_utils.sharpe_ratio()`.
    """

    def test1(self) -> None:
        """
        Test the excess return over the volatility on a hand-computed case.
        """
        # Prepare inputs.
        # Two large daily returns keep the arithmetic exact: the mean is 0.01 a
        # day, or 2.52 a year, and the sample variance is
        # (0.02^2 + 0.02^2) / (2 - 1) = 0.0008 a day, or a volatility of
        # sqrt(0.0008 * 252) = 0.4489989 a year.
        returns = pd.Series([0.03, -0.01])
        rf_annual = 0.02
        # Prepare outputs.
        # (2.52 - 0.02) / 0.4489989 = 5.5679425.
        expected = "5.5679425"
        # Run test.
        actual = nvutils.sharpe_ratio(returns, rf_annual)
        # Check outputs.
        self.assert_equal(f"{actual:.7f}", expected)

    def test2(self) -> None:
        """
        Test that mixing a portfolio half and half with T-bills keeps its Sharpe.
        """
        # Prepare inputs.
        # The mix halves both the excess return and the volatility, so their
        # ratio does not change.
        returns = pd.Series([0.012, -0.004, 0.007, -0.009, 0.003])
        rf_annual = 0.0483
        rf_daily = rf_annual / nvutils.TRADING_DAYS_PER_YEAR
        mix = 0.5 * returns + 0.5 * rf_daily
        # Run test.
        sharpe = nvutils.sharpe_ratio(returns, rf_annual)
        sharpe_mix = nvutils.sharpe_ratio(mix, rf_annual)
        # Check outputs.
        self.assert_equal(f"{sharpe_mix:.7f}", f"{sharpe:.7f}")

    def test3(self) -> None:
        """
        Test that zero volatility, like a T-bill's, raises an error.
        """
        # Prepare inputs.
        returns = pd.Series([0.0004] * 10)
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.sharpe_ratio(returns, 0.01)


# #############################################################################
# Test_cvar
# #############################################################################


class Test_cvar(hunitest.TestCase):
    """
    Test `nevergrad_utils.cvar()`.
    """

    def test1(self) -> None:
        """
        Test that the worst day alone is the tail of 20 days.
        """
        # Prepare inputs.
        # The 5% quantile of 20 sorted days sits 0.05 * 19 = 0.95 of the way
        # from the worst day, -0.02, to the next, -0.005: at -0.00575. Only the
        # worst day is at or below it.
        returns = pd.Series([0.01] * 10 + [-0.005] * 9 + [-0.02])
        # Run test.
        actual = nvutils.cvar(returns)
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", "0.020000")

    def test2(self) -> None:
        """
        Test that a day exactly at the cutoff is part of the tail.
        """
        # Prepare inputs.
        # With `alpha = 0.75`, the 25% quantile of 5 sorted days sits exactly
        # on the second worst, 0.25 * 4 = 1, so the tail is -0.013 and -0.006.
        returns = pd.Series([0.004, -0.013, 0.009, -0.006, 0.001])
        # Prepare outputs.
        # (0.013 + 0.006) / 2 = 0.0095.
        expected = "0.009500"
        # Run test.
        actual = nvutils.cvar(returns, alpha=0.75)
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", expected)

    def test3(self) -> None:
        """
        Test that no returns or an `alpha` outside (0, 1) raise an error.
        """
        # Prepare inputs.
        returns = pd.Series([0.004, -0.013, 0.009])
        # Run test and check outputs.
        for alpha in [0.0, 1.0]:
            with self.assertRaises(AssertionError):
                nvutils.cvar(returns, alpha=alpha)
        with self.assertRaises(AssertionError):
            nvutils.cvar(pd.Series([], dtype=float))


# #############################################################################
# Test_cvar_ratio
# #############################################################################


class Test_cvar_ratio(hunitest.TestCase):
    """
    Test `nevergrad_utils.cvar_ratio()`.
    """

    def test1(self) -> None:
        """
        Test the excess return over the CVaR on a hand-computed case.
        """
        # Prepare inputs.
        # The days of `Test_cvar.test1`: the mean is 0.035 / 20 = 0.00175 a
        # day, or 0.441 a year, and the CVaR is 0.02.
        returns = pd.Series([0.01] * 10 + [-0.005] * 9 + [-0.02])
        # Prepare outputs.
        # (0.441 - 0.041) / 0.02 = 20.
        expected = "20.000000"
        # Run test.
        actual = nvutils.cvar_ratio(returns, 0.041)
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", expected)

    def test2(self) -> None:
        """
        Test that a CVaR <= 0, when even the worst days gain, raises an error.
        """
        # Prepare inputs.
        returns = pd.Series([0.004, 0.002, 0.009, 0.001])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.cvar_ratio(returns, 0.0)


# #############################################################################
# Test_calmar_ratio
# #############################################################################


class Test_calmar_ratio(hunitest.TestCase):
    """
    Test `nevergrad_utils.calmar_ratio()`.
    """

    def test1(self) -> None:
        """
        Test the excess return over the drawdown depth on a hand case.
        """
        # Prepare inputs.
        # Wealth 1.10, 1.045, 1.07635, 1.0978770: the deepest fall is from the
        # 1.10 peak to 1.045, a depth of 0.05. The mean is 0.025 a day, or 6.3
        # a year.
        returns = pd.Series([0.10, -0.05, 0.03, 0.02])
        # Prepare outputs.
        # (6.3 - 0.3) / 0.05 = 120.
        expected = "120.000000"
        # Run test.
        actual = nvutils.calmar_ratio(returns, 0.3)
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", expected)

    def test2(self) -> None:
        """
        Test that returns that never fall below a peak raise an error.
        """
        # Prepare inputs.
        returns = pd.Series([0.004, 0.002, 0.009, 0.001])
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.calmar_ratio(returns, 0.0)


# #############################################################################
# Test_get_baseline_table
# #############################################################################


class Test_get_baseline_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_baseline_table()`.

    Two assets trade on 4 days a year in 2010-2012, with 1 training year, so
    the test years are 2011 and 2012. With annual rebalancing every trade
    happens on a year's first day, and the expected values follow by hand:
    - 2010 trains 2011: B's variance is 4 times A's and they are uncorrelated,
      so min-variance holds [0.8, 0.2]; equal weight holds [0.5, 0.5]
    - 2011 starts at its targets, so nothing trades. A gains 10% on day 1, so
      the net returns are [0.05, 0, 0, 0] (EW) and [0.08, 0, 0, 0] (MV), and
      the holdings drift to [0.5238095, 0.4761905] and [0.8148148, 0.1851852]
    - 2011 trains 2012: B never moves, so min-variance holds only B: [0, 1]
    - 2012 starts with each baseline's own year-start trade: EW turnover
      2 * 0.0238095 = 0.0476190; MV sells all of A, 2 * 0.8148148 = 1.6296296.
      Both assets gain 2% on day 1, so day 1 nets 0.02 - 10 bps * turnover
    - A series [x, 0, 0, 0] has mean x / 4 and sample standard deviation x / 2,
      so its Sharpe ratio is (63 * x - rf) / (7.9372539 * x)
    - T-bills pay 0.1% a month in 2010, 0.4% in 2011, and 0.2% in 2012; the
      rf column must be each test year's rate (4.8%, 2.4%), never the training
      year's 1.2%
    """

    def helper(self, cost_bps: float, expected: str) -> None:
        """
        Build the baseline table of the 2010-2012 data and compare it.

        :param cost_bps: cost in basis points per unit of turnover
        :param expected: expected table, printed with 7 decimals
        """
        # Prepare inputs.
        dates = pd.DatetimeIndex(
            list(pd.bdate_range("2010-01-04", periods=4))
            + list(pd.bdate_range("2011-01-03", periods=4))
            + list(pd.bdate_range("2012-01-02", periods=4)),
            name="Date",
        )
        returns = pd.DataFrame(
            {
                "A": [0.01, -0.01, 0.01, -0.01]
                + [0.10, 0.0, 0.0, 0.0]
                + [0.02, 0.0, 0.0, 0.0],
                "B": [0.02, 0.02, -0.02, -0.02]
                + [0.0, 0.0, 0.0, 0.0]
                + [0.02, 0.0, 0.0, 0.0],
            },
            index=dates,
        )
        months = pd.date_range(
            "2010-01-01", "2012-12-01", freq="MS", name="Date"
        )
        rf_monthly = pd.Series(
            months.year.map({2010: 0.001, 2011: 0.004, 2012: 0.002}),
            index=months,
            name="RF",
        )
        # Run test.
        actual = nvutils.get_baseline_table(
            returns,
            rf_monthly,
            rebal_freq="annual",
            cost_bps=cost_bps,
            num_train_years=1,
        )
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.7f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )

    def test1(self) -> None:
        """
        Test the table on hand-computed data: rates, Sharpe, and chaining.
        """
        # 2011 has no trade, so its turnover is 0; 2012 charges each
        # baseline's own year-start trade, from its own 2011 holdings.
        expected = """
                         rf  ew_sharpe  ew_turnover  mv_sharpe  mv_turnover
        test_year
        2011      0.0480000  7.8163053    0.0000000  7.8616610    0.0000000
        2012      0.0240000  7.7857073    0.0476190  7.7726565    1.6296296
        """
        self.helper(10.0, expected)

    def test2(self) -> None:
        """
        Test that a zero cost leaves the turnover but removes its charge.
        """
        # Without costs both baselines net the same 2% on 2012's first day, so
        # their 2012 Sharpe ratios match; 2011 had no trade, so it is unchanged.
        expected = """
                         rf  ew_sharpe  ew_turnover  mv_sharpe  mv_turnover
        test_year
        2011      0.0480000  7.8163053    0.0000000  7.8616610    0.0000000
        2012      0.0240000  7.7860681    0.0476190  7.7860681    1.6296296
        """
        self.helper(0.0, expected)


# #############################################################################
# Test_to_weights
# #############################################################################


class Test_to_weights(hunitest.TestCase):
    """
    Test `nevergrad_utils.to_weights()`.
    """

    def helper(self, x: np.ndarray, expected: str) -> None:
        # Run test.
        actual = nvutils.to_weights(x)
        # Check outputs.
        self.assert_equal(_format_weights(actual), expected)

    def test1(self) -> None:
        """
        Test softmax on a vector with a closed-form answer.
        """
        # Prepare inputs.
        x = np.log([2.0, 3.0, 5.0])
        # Prepare outputs.
        # Exponentiating gives back [2, 3, 5], which sums to 10.
        expected = "0.200000 0.300000 0.500000"
        # Run test.
        self.helper(x, expected)

    def test2(self) -> None:
        """
        Test that large values don't overflow, since only differences matter.
        """
        # Prepare inputs.
        # `exp(1000)` is `inf`, so the naive formula gives all `nan`.
        x = np.log([2.0, 3.0, 5.0]) + 1000
        # Prepare outputs.
        expected = "0.200000 0.300000 0.500000"
        # Run test.
        self.helper(x, expected)

    def test3(self) -> None:
        """
        Test that an all-negative vector still gives valid weights.
        """
        # Prepare inputs.
        x = np.array([-3.0, -3.0, -3.0, -3.0])
        # Prepare outputs.
        expected = "0.250000 0.250000 0.250000 0.250000"
        # Run test.
        self.helper(x, expected)

    def test4(self) -> None:
        """
        Test that random vectors give non-negative weights that sum to 1.
        """
        # Prepare inputs.
        rng = np.random.default_rng(0)
        vectors = rng.normal(scale=50, size=(100, len(nvutils.TICKERS)))
        for x in vectors:
            # Run test.
            actual = nvutils.to_weights(x)
            # Check outputs.
            nvutils.check_weights(actual, len(x))
            self.assertGreaterEqual(actual.min(), 0.0)

    def test5(self) -> None:
        """
        Test that the caller's vector is left unchanged.
        """
        # Prepare inputs.
        # The optimizer passes its own candidate's array.
        x = np.array([2.0, -1.0, 0.5])
        # Run test.
        nvutils.to_weights(x)
        # Check outputs.
        np.testing.assert_array_equal(x, [2.0, -1.0, 0.5])

    def test6(self) -> None:
        """
        Test that a non-finite value raises an error naming its position.
        """
        for value in [np.nan, np.inf, -np.inf]:
            # Prepare inputs.
            x = np.array([0.0, value, 0.0])
            # Run test.
            with self.assertRaises(AssertionError) as cm:
                nvutils.to_weights(x)
            # Check outputs.
            self.assertIn("elements '[1]' are non-finite", str(cm.exception))


# #############################################################################
# Test_portfolio_losses
# #############################################################################


class Test_portfolio_losses(hunitest.TestCase):
    """
    Test `nevergrad_utils.portfolio_losses()`.
    """

    def helper(
        self,
        weights: np.ndarray,
        rebal_freq: str,
        cost_bps: float,
        expected: list,
        *,
        returns: Optional[pd.DataFrame] = None,
        objective: str = "volatility",
    ) -> None:
        # Prepare inputs.
        # Two assets on two days that straddle a month boundary, so only
        # monthly rebalancing trades on the second day.
        if returns is None:
            returns = pd.DataFrame(
                {"A": [0.10, 0.03], "B": [-0.10, 0.01]},
                index=pd.DatetimeIndex(["2020-01-31", "2020-02-03"]),
            )
        # Run test.
        actual = nvutils.portfolio_losses(
            weights, rebal_freq, returns, cost_bps, objective=objective
        )
        # Check outputs.
        np.testing.assert_allclose(actual, expected)

    def test1(self) -> None:
        """
        Test the two losses with a rebalance that costs money.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.5])
        # Prepare outputs.
        # At fixed weights the daily returns are [0, 0.02], whose variance is
        # 0.0002, i.e., 0.0504 a year. The weights drift to [0.55, 0.45], so
        # the rebalance trades 0.1 at 1%: the net returns are [0, 0.019].
        expected = [np.sqrt(0.0504), -0.0095 * 252]
        # Run test.
        self.helper(weights, "monthly", 100, expected)

    def test2(self) -> None:
        """
        Test that the rebalancing frequency changes only the return loss.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.5])
        # Prepare outputs.
        # No rebalance, so day 2 earns 0.55 * 0.03 + 0.45 * 0.01 = 0.021.
        expected = [np.sqrt(0.0504), -0.0105 * 252]
        # Run test.
        self.helper(weights, "annual", 100, expected)

    def test3(self) -> None:
        """
        Test that the cost changes only the return loss.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.5])
        # Prepare outputs.
        # Without cost the net returns are [0, 0.02].
        expected = [np.sqrt(0.0504), -0.01 * 252]
        # Run test.
        self.helper(weights, "monthly", 0, expected)

    def test4(self) -> None:
        """
        Test a portfolio that holds a single asset.
        """
        # Prepare inputs.
        weights = np.array([1.0, 0.0])
        # Prepare outputs.
        # Asset A returns [0.10, 0.03]: the variance is 0.00245 a day, and a
        # single asset never needs to trade.
        expected = [np.sqrt(0.00245 * 252), -0.065 * 252]
        # Run test.
        self.helper(weights, "monthly", 100, expected)

    def test5(self) -> None:
        """
        Test that weights which don't sum to 1 raise an error.
        """
        # Prepare inputs.
        weights = np.array([0.6, 0.6])
        returns = pd.DataFrame(
            {"A": [0.10, 0.03], "B": [-0.10, 0.01]},
            index=pd.DatetimeIndex(["2020-01-31", "2020-02-03"]),
        )
        # Run test and check outputs.
        # Called directly: a failed comparison in `helper()` would also raise
        # an `AssertionError`.
        with self.assertRaises(AssertionError):
            nvutils.portfolio_losses(weights, "monthly", returns, 100)

    def test6(self) -> None:
        """
        Test that the CVaR objective puts the worst day first.
        """
        # Prepare inputs.
        weights = np.array([0.0, 1.0])
        # Prepare outputs.
        # Asset B returns [-0.10, 0.01] and never trades. Of two days, the
        # tail is the worse one, so the CVaR is 0.10; the mean is -0.045.
        expected = [0.10, 0.045 * 252]
        # Run test.
        self.helper(weights, "monthly", 100, expected, objective="cvar")

    def test7(self) -> None:
        """
        Test that the CVaR comes from the net returns, with drift and costs.
        """
        # Prepare inputs.
        # A gains 50% on day 1, so a 50/50 portfolio returns 0.25 and drifts to
        # 60/40. Day 2, the first of a month, loses on both assets.
        returns = pd.DataFrame(
            {"A": [0.50, -0.02], "B": [0.0, -0.01]},
            index=pd.DatetimeIndex(["2020-01-31", "2020-02-03"]),
        )
        weights = np.array([0.5, 0.5])
        # Prepare outputs.
        # - Monthly trades 0.1 + 0.1 back to 50/50 on day 2, at 1%, so day 2
        #   nets 0.5 * -0.02 + 0.5 * -0.01 - 0.002 = -0.017
        # - Annual keeps 60/40: 0.6 * -0.02 + 0.4 * -0.01 = -0.016
        # Fixed weights without costs would give -0.015 in both cases.
        expected_monthly = [0.017, -(0.25 - 0.017) / 2 * 252]
        expected_annual = [0.016, -(0.25 - 0.016) / 2 * 252]
        # Run test.
        self.helper(
            weights,
            "monthly",
            100,
            expected_monthly,
            returns=returns,
            objective="cvar",
        )
        self.helper(
            weights,
            "annual",
            100,
            expected_annual,
            returns=returns,
            objective="cvar",
        )

    def test8(self) -> None:
        """
        Test that an unknown objective raises an error.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.5])
        returns = pd.DataFrame(
            {"A": [0.10, 0.03], "B": [-0.10, 0.01]},
            index=pd.DatetimeIndex(["2020-01-31", "2020-02-03"]),
        )
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.portfolio_losses(
                weights, "monthly", returns, 100, objective="var"
            )

    def test9(self) -> None:
        """
        Test that the drawdown objective adds the drawdown depth third.
        """
        # Prepare inputs.
        weights = np.array([0.0, 1.0])
        # Prepare outputs.
        # Asset B returns [-0.10, 0.01]: a volatility of 0.11 * sqrt(126), a
        # mean of -0.045, and wealth 0.90 then 0.909 below the starting 1, a
        # depth of 0.10.
        expected = [0.11 * np.sqrt(126), 0.045 * 252, 0.10]
        # Run test.
        self.helper(weights, "monthly", 100, expected, objective="drawdown")

    def test10(self) -> None:
        """
        Test that the drawdown comes from the net returns, with drift and costs.
        """
        # Prepare inputs.
        # The two days of `test7`: wealth 1.25, then a fall of 0.017 (monthly)
        # or 0.016 (annual) on day 2. At fixed weights the daily returns are
        # [0.25, -0.015], a volatility of 0.265 * sqrt(126) either way.
        returns = pd.DataFrame(
            {"A": [0.50, -0.02], "B": [0.0, -0.01]},
            index=pd.DatetimeIndex(["2020-01-31", "2020-02-03"]),
        )
        weights = np.array([0.5, 0.5])
        volatility = 0.265 * np.sqrt(126)
        # Run test.
        for rebal_freq, fall in [("monthly", 0.017), ("annual", 0.016)]:
            expected = [volatility, -(0.25 - fall) / 2 * 252, fall]
            self.helper(
                weights,
                rebal_freq,
                100,
                expected,
                returns=returns,
                objective="drawdown",
            )


# #############################################################################
# Test_cap_constraint
# #############################################################################


class Test_cap_constraint(hunitest.TestCase):
    """
    Test `nevergrad_utils.cap_constraint()`.
    """

    def helper(self, x: np.ndarray, expected: float) -> None:
        # Prepare inputs.
        value = {"weights": x, "rebal": "monthly"}
        # Run test.
        actual = nvutils.cap_constraint(value)
        # Check outputs.
        self.assertAlmostEqual(actual, expected)

    def test1(self) -> None:
        """
        Test that equal weights leave room under the cap.
        """
        self.helper(np.zeros(9), 0.40 - 1 / 9)

    def test2(self) -> None:
        """
        Test that the raw vector is mapped to weights before the check.
        """
        # All 5s are also equal weights, although each raw value is above 0.40.
        self.helper(np.full(9, 5.0), 0.40 - 1 / 9)

    def test3(self) -> None:
        """
        Test that a portfolio over the cap gives a negative value.
        """
        # The weights are [0.2, 0.3, 0.5].
        self.helper(np.log([2.0, 3.0, 5.0]), -0.10)

    def test4(self) -> None:
        """
        Test that Nevergrad accepts and rejects the intended portfolios.

        This pins the sign: Nevergrad reads a float >= 0 as satisfied.
        """
        # Prepare inputs.
        param = ng.p.Dict(
            weights=ng.p.Array(shape=(3,)),
            rebal=ng.p.Choice(["monthly", "quarterly", "annual"]),
        )
        param.register_cheap_constraint(nvutils.cap_constraint)
        # Equal weights are 1/3 each; the second vector puts 0.5 in one asset.
        cases = [(np.zeros(3), True), (np.log([2.0, 3.0, 5.0]), False)]
        for x, expected in cases:
            # Run test.
            child = param.spawn_child(
                new_value={"weights": x, "rebal": "monthly"}
            )
            # Check outputs.
            self.assertEqual(child.satisfies_constraints(), expected)


# #############################################################################
# Test_make_parametrization
# #############################################################################


class Test_make_parametrization(hunitest.TestCase):
    """
    Test `nevergrad_utils.make_parametrization()`.
    """

    def helper(self, seed: int, *, extra_draws: int = 0) -> list:
        # Prepare inputs.
        param = nvutils.make_parametrization(len(nvutils.TICKERS), seed)
        # Draw from NumPy's global generator between building and first use.
        np.random.random(extra_draws)
        # Run test.
        samples = [param.sample().value for _ in range(5)]
        return [(s["weights"].tolist(), s["rebal"]) for s in samples]

    def test1(self) -> None:
        """
        Test that a seed repeats even after other random draws.
        """
        self.assertEqual(self.helper(0), self.helper(0, extra_draws=1))

    def test2(self) -> None:
        """
        Test that another seed gives other candidates.
        """
        self.assertNotEqual(self.helper(0), self.helper(1))

    def test3(self) -> None:
        """
        Test the parts of the search space.
        """
        # Run test.
        param = nvutils.make_parametrization(9, 0)
        # Check outputs.
        np.testing.assert_array_equal(param.value["weights"], np.zeros(9))
        self.assertEqual(
            param["rebal"].choices.value, ("monthly", "quarterly", "annual")
        )

    def test4(self) -> None:
        """
        Test that the weight cap is registered.
        """
        # Prepare inputs.
        param = nvutils.make_parametrization(9, 0)
        # Equal weights pass; e^3 against eight 1s puts 0.72 in one asset.
        cases = [(np.zeros(9), True), (np.r_[3.0, np.zeros(8)], False)]
        for x, expected in cases:
            # Run test.
            child = param.spawn_child(
                new_value={"weights": x, "rebal": "monthly"}
            )
            # Check outputs.
            self.assertEqual(child.satisfies_constraints(), expected)


# #############################################################################
# Test_run_optimizer
# #############################################################################


def _get_random_returns() -> pd.DataFrame:
    """
    Build 60 business days of random returns for `nvutils.TICKERS`.
    """
    rng = np.random.default_rng(0)
    values = rng.normal(0.0004, 0.01, size=(60, len(nvutils.TICKERS)))
    index = pd.bdate_range("2020-01-01", periods=60)
    return pd.DataFrame(values, index=index, columns=nvutils.TICKERS)


def _is_dominated(
    row: pd.Series, table: pd.DataFrame, *, risk: str = "volatility"
) -> bool:
    """
    Check whether some portfolio of `table` dominates `row`.
    """
    no_worse = (table[risk] <= row[risk]) & (
        table["net_return"] >= row["net_return"]
    )
    better = (table[risk] < row[risk]) | (
        table["net_return"] > row["net_return"]
    )
    return bool((no_worse & better).any())


class Test_run_optimizer(hunitest.TestCase):
    """
    Test `nevergrad_utils.run_optimizer()`.
    """

    def helper(
        self, name: str, *, seed: int = 0, objective: str = "volatility"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        # Prepare inputs.
        returns = _get_random_returns()
        # Run test.
        return nvutils.run_optimizer(
            name, returns, 100, 50, seed, objective=objective
        )

    def test1(self) -> None:
        """
        Test that each row's losses belong to its weights and frequency.
        """
        returns = _get_random_returns()
        for name in ["NGOpt", "RandomSearch"]:
            history, front = self.helper(name)
            self.assertEqual(len(history), 100)
            for _, row in pd.concat([history, front]).iterrows():
                weights = row[nvutils.TICKERS].to_numpy(dtype=float)
                # Check outputs.
                nvutils.check_weights(weights, len(nvutils.TICKERS))
                self.assertLessEqual(weights.max(), 0.40)
                actual = nvutils.portfolio_losses(
                    weights, row["rebal"], returns, 50
                )
                np.testing.assert_allclose(
                    actual, [row["volatility"], -row["net_return"]]
                )

    def test2(self) -> None:
        """
        Test that the front holds exactly the non-dominated candidates.
        """
        for name in ["NGOpt", "RandomSearch"]:
            history, front = self.helper(name)
            # Prepare outputs.
            is_best = ~history.apply(_is_dominated, axis=1, table=history)
            expected = history[is_best].drop_duplicates(
                ["volatility", "net_return"]
            )
            expected = expected.sort_values("volatility", ignore_index=True)
            # Check outputs.
            np.testing.assert_allclose(
                front[["volatility", "net_return"]],
                expected[["volatility", "net_return"]],
            )

    def test3(self) -> None:
        """
        Test that the seed alone decides the run.
        """
        history1, front1 = self.helper("NGOpt")
        np.random.random()
        history2, front2 = self.helper("NGOpt")
        history3, _ = self.helper("NGOpt", seed=1)
        # Check outputs.
        pd.testing.assert_frame_equal(history1, history2)
        pd.testing.assert_frame_equal(front1, front2)
        self.assertFalse(history1.equals(history3))

    def test4(self) -> None:
        """
        Test the CVaR objective: its columns, losses, and non-dominated front.
        """
        returns = _get_random_returns()
        for name in ["NGOpt", "RandomSearch"]:
            history, front = self.helper(name, objective="cvar")
            # Check outputs.
            expected_columns = ["cvar", "net_return", "rebal", *nvutils.TICKERS]
            self.assertEqual(list(history.columns), expected_columns)
            self.assertEqual(list(front.columns), expected_columns)
            for _, row in history.iloc[::10].iterrows():
                weights = row[nvutils.TICKERS].to_numpy(dtype=float)
                actual = nvutils.portfolio_losses(
                    weights, row["rebal"], returns, 50, objective="cvar"
                )
                np.testing.assert_allclose(
                    actual, [row["cvar"], -row["net_return"]]
                )
            is_best = ~history.apply(
                _is_dominated, axis=1, table=history, risk="cvar"
            )
            expected = history[is_best].drop_duplicates(["cvar", "net_return"])
            expected = expected.sort_values("cvar", ignore_index=True)
            np.testing.assert_allclose(
                front[["cvar", "net_return"]],
                expected[["cvar", "net_return"]],
            )

    def test5(self) -> None:
        """
        Test that `RandomSearch` tries the same candidates under either loss.
        """
        # Prepare inputs.
        columns = ["net_return", "rebal", *nvutils.TICKERS]
        # Run test.
        history_vol, _ = self.helper("RandomSearch")
        history_cvar, _ = self.helper("RandomSearch", objective="cvar")
        ngopt_vol, _ = self.helper("NGOpt")
        ngopt_cvar, _ = self.helper("NGOpt", objective="cvar")
        # Check outputs.
        # Its samples ignore the losses; `NGOpt`'s search follows them.
        pd.testing.assert_frame_equal(
            history_vol[columns], history_cvar[columns]
        )
        self.assertFalse(ngopt_vol[columns].equals(ngopt_cvar[columns]))

    def test6(self) -> None:
        """
        Test that the CVaR search runs from the CVaR reference point.
        """
        # Prepare inputs.
        # The volatility corner in place of the CVaR one.
        references = {
            **nvutils.OBJECTIVE_REFERENCES,
            "cvar": nvutils.REFERENCE_LOSSES,
        }
        # Run test.
        history, _ = self.helper("NGOpt", objective="cvar")
        with umock.patch.object(nvutils, "OBJECTIVE_REFERENCES", references):
            history_other, _ = self.helper("NGOpt", objective="cvar")
        # Check outputs.
        # The reference shapes the scores that guide `NGOpt`, so another
        # corner sends its search down another path.
        self.assertFalse(history.equals(history_other))

    def test7(self) -> None:
        """
        Test that losses that don't match the objective's columns raise.
        """
        # Prepare inputs.
        value = {"weights": np.zeros(2), "rebal": "monthly"}
        # Run test and check outputs.
        # Three losses for the two columns of "cvar".
        with self.assertRaises(AssertionError):
            nvutils._to_row(
                value, [0.01, -0.05, 0.2], ["A", "B"], objective="cvar"
            )

    def test8(self) -> None:
        """
        Test the drawdown objective: signs, losses, and a 3-D front.
        """
        returns = _get_random_returns()
        columns = ["volatility", "net_return", "max_drawdown"]
        for name in ["NGOpt", "RandomSearch"]:
            history, front = self.helper(name, objective="drawdown")
            # Check outputs.
            self.assertEqual(list(front.columns[:4]), [*columns, "rebal"])
            # The return and the drawdown are stored with their own signs.
            self.assertTrue((history["max_drawdown"] <= 0).all())
            for _, row in history.iloc[::10].iterrows():
                weights = row[nvutils.TICKERS].to_numpy(dtype=float)
                actual = nvutils.portfolio_losses(
                    weights, row["rebal"], returns, 50, objective="drawdown"
                )
                np.testing.assert_allclose(
                    actual,
                    [
                        row["volatility"],
                        -row["net_return"],
                        -row["max_drawdown"],
                    ],
                )
            # The front holds exactly the candidates that no other beats on
            # all three losses.
            losses = history[columns].to_numpy() * [1, -1, -1]
            is_best = [
                not (
                    (losses <= loss).all(axis=1) & (losses < loss).any(axis=1)
                ).any()
                for loss in losses
            ]
            expected = history[is_best].drop_duplicates(columns)
            np.testing.assert_allclose(
                front[columns].sort_values(columns).to_numpy(),
                expected[columns].sort_values(columns).to_numpy(),
            )


# #############################################################################
# Test_hypervolume_2d
# #############################################################################


# Points as (volatility, net return). C dominates A; B, C, and E are used to
# build small fronts whose areas are easy to compute strip by strip.
_A = (0.1536, 0.0906)
_B = (0.0970, 0.0725)
_C = (0.1311, 0.1189)
_E = (0.1000, 0.1200)


class Test_hypervolume_2d(hunitest.TestCase):
    """
    Test `nevergrad_utils.hypervolume_2d()`.
    """

    def helper(
        self, points: list, expected: float, *, reference: Optional[list] = None
    ) -> None:
        # Prepare inputs.
        front = pd.DataFrame(points, columns=["volatility", "net_return"])
        before = front.copy()
        reference = reference or nvutils.REFERENCE_LOSSES
        # Run test.
        actual = nvutils.hypervolume_2d(front, reference)
        # Check outputs.
        self.assertAlmostEqual(actual, expected)
        pd.testing.assert_frame_equal(front, before)

    def test1(self) -> None:
        """
        Test two strips: B up to C, then C up to the worst volatility.
        """
        # 0.0341 * 0.1725 + 0.2689 * 0.2189.
        self.helper([_B, _C], 0.06474446)

    def test2(self) -> None:
        """
        Test a narrow first strip.
        """
        # 0.0030 * 0.1725 + 0.3000 * 0.2200.
        self.helper([_B, _E], 0.0665175)

    def test3(self) -> None:
        """
        Test that row order doesn't matter and a dominated point adds nothing.
        """
        self.helper([_C, _A, _B], 0.06474446)

    def test4(self) -> None:
        """
        Test that both values of the reference are used.
        """
        # 0.0341 * 0.2725 + 0.3689 * 0.3189.
        self.helper([_B, _C], 0.12693446, reference=[0.50, 0.20])

    def test5(self) -> None:
        """
        Test that `risk` picks the risk column, ignoring a `volatility` decoy.
        """
        # Prepare inputs.
        # Daily CVaRs of 0.012 and 0.020; the decoy volatilities would reverse
        # their order.
        front = pd.DataFrame(
            {
                "volatility": [0.30, 0.10],
                "cvar": [0.012, 0.020],
                "net_return": [0.08, 0.11],
            }
        )
        # Prepare outputs.
        # Up to [0.06, 0.10]: 0.008 * 0.18 + 0.040 * 0.21 = 0.00984.
        expected = 0.00984
        # Run test.
        actual = nvutils.hypervolume_2d(front, [0.06, 0.10], risk="cvar")
        # Check outputs.
        self.assertAlmostEqual(actual, expected)


# #############################################################################
# Test_hypervolume
# #############################################################################


def _get_drawdown_front(points: list) -> pd.DataFrame:
    """
    Build a three-loss front from (volatility, net return, max drawdown) points.
    """
    front = pd.DataFrame(
        points, columns=["volatility", "net_return", "max_drawdown"]
    )
    return front


class Test_hypervolume(hunitest.TestCase):
    """
    Test `nevergrad_utils.hypervolume()`.
    """

    def test1(self) -> None:
        """
        Test that two losses give the area of `hypervolume_2d()`.
        """
        # Prepare inputs.
        front = pd.DataFrame([_B, _C], columns=["volatility", "net_return"])
        # Run test.
        actual = nvutils.hypervolume(front, "volatility")
        # Check outputs.
        # 0.0341 * 0.1725 + 0.2689 * 0.2189, as in `Test_hypervolume_2d`.
        self.assertAlmostEqual(actual, 0.06474446)

    def test2(self) -> None:
        """
        Test two boxes and their overlap with three losses.
        """
        # Prepare inputs.
        # In loss form, up to [0.40, 0.10, 0.80]: P1 = (0.10, -0.05, 0.20)
        # and P2 = (0.20, -0.08, 0.40).
        front = _get_drawdown_front([(0.10, 0.05, -0.20), (0.20, 0.08, -0.40)])
        # Prepare outputs.
        # P1 dominates 0.30 * 0.15 * 0.60 = 0.027 and P2 0.20 * 0.18 * 0.40 =
        # 0.0144. Both dominate the box from (0.20, -0.05, 0.40), of
        # 0.20 * 0.15 * 0.40 = 0.012, so the union is 0.0294.
        expected = 0.0294
        # Run test.
        actual = nvutils.hypervolume(front, "drawdown")
        # Check outputs.
        self.assertAlmostEqual(actual, expected)

    def test3(self) -> None:
        """
        Test that points beyond the reference point add nothing.
        """
        # Prepare inputs.
        # A drawdown of 90% is beyond the reference's 80%.
        beyond = (0.05, 0.20, -0.90)
        front = _get_drawdown_front(
            [(0.10, 0.05, -0.20), (0.20, 0.08, -0.40), beyond]
        )
        # Run test.
        actual = nvutils.hypervolume(front, "drawdown")
        actual_beyond = nvutils.hypervolume(
            _get_drawdown_front([beyond]), "drawdown"
        )
        # Check outputs.
        self.assertAlmostEqual(actual, 0.0294)
        self.assertEqual(actual_beyond, 0.0)


# #############################################################################
# Test_load_or_run_fronts
# #############################################################################


class Test_load_or_run_fronts(hunitest.TestCase):
    """
    Test `nevergrad_utils.load_or_run_fronts()`.
    """

    def helper(
        self,
        returns: pd.DataFrame,
        *,
        budget: int = 20,
        seed: int = 0,
        objective: str = "volatility",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        # Run test.
        return nvutils.load_or_run_fronts(
            "NGOpt",
            returns,
            budget,
            10,
            seed,
            objective=objective,
            cache_dir=self.get_scratch_space(),
        )

    def test1(self) -> None:
        """
        Test that a second call loads the same tables without running again.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        expected = nvutils.run_optimizer("NGOpt", returns, 20, 10, 0)
        first = self.helper(returns)
        # Run test.
        with umock.patch.object(
            nvutils, "run_optimizer", side_effect=RuntimeError("ran again")
        ):
            second = self.helper(returns)
        # Check outputs.
        for table1, table2, table in zip(first, second, expected):
            pd.testing.assert_frame_equal(table1, table2)
            pd.testing.assert_frame_equal(table1, table, check_dtype=False)

    def test2(self) -> None:
        """
        Test that other returns, budgets, or seeds are not served from cache.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        self.helper(returns)
        # Run test.
        self.helper(returns * 1.01)
        self.helper(returns, budget=21)
        self.helper(returns, seed=1)
        # Check outputs.
        # Each of the four runs writes a history and a front.
        self.assertEqual(len(os.listdir(self.get_scratch_space())), 8)

    def test3(self) -> None:
        """
        Test that a CVaR run is cached apart, and the volatility names stay.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        vol_tables = self.helper(returns)
        vol_names = sorted(os.listdir(self.get_scratch_space()))
        expected = nvutils.run_optimizer(
            "NGOpt", returns, 20, 10, 0, objective="cvar"
        )
        # Run test.
        cvar_tables = self.helper(returns, objective="cvar")
        # Check outputs.
        names = sorted(os.listdir(self.get_scratch_space()))
        cvar_names = [name for name in names if name not in vol_names]
        self.assertEqual(len(cvar_names), 2)
        for name in cvar_names:
            self.assertTrue(name.startswith("NGOpt_cvar_budget20_cost10_seed0_"))
        # The volatility run's names carry no objective.
        for name in vol_names:
            self.assertTrue(name.startswith("NGOpt_budget20_cost10_seed0_"))
        for table, table_expected in zip(cvar_tables, expected):
            pd.testing.assert_frame_equal(
                table, table_expected, check_dtype=False
            )
        self.assertEqual(
            list(vol_tables[1].columns[:2]), ["volatility", "net_return"]
        )

    def test4(self) -> None:
        """
        Test that a CVaR run with another reference point is not served.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        self.helper(returns, objective="cvar")
        references = {**nvutils.OBJECTIVE_REFERENCES, "cvar": [0.05, 0.10]}
        # Run test.
        with umock.patch.object(nvutils, "OBJECTIVE_REFERENCES", references):
            self.helper(returns, objective="cvar")
        # Check outputs.
        self.assertEqual(len(os.listdir(self.get_scratch_space())), 4)

    def test5(self) -> None:
        """
        Test that a three-loss run is cached under its own name.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        expected = nvutils.run_optimizer(
            "NGOpt", returns, 20, 10, 0, objective="drawdown"
        )
        # Run test.
        actual = self.helper(returns, objective="drawdown")
        # Check outputs.
        for name in os.listdir(self.get_scratch_space()):
            self.assertTrue(
                name.startswith("NGOpt_drawdown_budget20_cost10_seed0_")
            )
        for table, table_expected in zip(actual, expected):
            pd.testing.assert_frame_equal(
                table, table_expected, check_dtype=False
            )


# #############################################################################
# Test_run_all_folds
# #############################################################################


class Test_run_all_folds(hunitest.TestCase):
    """
    Test `nevergrad_utils.run_all_folds()`.
    """

    def test1(self) -> None:
        """
        Test one row per test year and (optimizer, budget) pair.
        """
        # Prepare inputs.
        # Seven calendar years give the test years 2015 and 2016.
        index = pd.bdate_range("2010-01-01", "2016-12-31")
        rng = np.random.default_rng(0)
        values = rng.normal(0.0004, 0.01, size=(len(index), 9))
        returns = pd.DataFrame(values, index=index, columns=nvutils.TICKERS)
        cache_dir = self.get_scratch_space()
        run_plan = [("NGOpt", 10), ("RandomSearch", 10)]
        # Run test.
        actual = nvutils.run_all_folds(
            returns, run_plan=run_plan, cache_dir=cache_dir
        )
        # Check outputs.
        self.assertEqual(actual["test_year"].tolist(), [2015, 2015, 2016, 2016])
        self.assertEqual(
            actual["optimizer"].tolist(), ["NGOpt", "RandomSearch"] * 2
        )
        self.assertLessEqual(actual["max_weight"].max(), 0.40)
        train, _ = nvutils.split_fold(returns, 2016)
        _, front = nvutils.load_or_run_fronts(
            "RandomSearch", train, 10, 10, 0, cache_dir=cache_dir
        )
        self.assertEqual(actual["front_size"].iloc[-1], len(front))
        self.assertAlmostEqual(
            actual["hypervolume"].iloc[-1],
            nvutils.hypervolume_2d(front, nvutils.REFERENCE_LOSSES),
        )


# #############################################################################
# Test_fill_fronts_cache
# #############################################################################


def _get_sweep_returns() -> pd.DataFrame:
    """
    Build random returns for `nvutils.TICKERS` over 2010-2012.

    With 1 training year, the test years are 2011 and 2012.
    """
    index = pd.bdate_range("2010-01-01", "2012-12-31")
    rng = np.random.default_rng(1)
    values = rng.normal(0.0004, 0.01, size=(len(index), len(nvutils.TICKERS)))
    return pd.DataFrame(values, index=index, columns=nvutils.TICKERS)


class Test_fill_fronts_cache(hunitest.TestCase):
    """
    Test `nevergrad_utils.fill_fronts_cache()`.
    """

    def helper(
        self,
        seeds: List[int],
        costs: List[float],
        *,
        num_workers: int = 2,
        objective: str = "volatility",
    ) -> int:
        # Run test.
        return nvutils.fill_fronts_cache(
            _get_sweep_returns(),
            ["NGOpt", "RandomSearch"],
            seeds,
            costs,
            budget=10,
            num_train_years=1,
            num_workers=num_workers,
            objective=objective,
            cache_dir=self.get_scratch_space(),
        )

    def check_cache(
        self,
        seeds: List[int],
        costs: List[float],
        *,
        objective: str = "volatility",
    ) -> None:
        """
        Check that each cached run equals a serial run of the same settings.
        """
        returns = _get_sweep_returns()
        for name in ["NGOpt", "RandomSearch"]:
            for seed in seeds:
                for cost_bps in costs:
                    for test_year in [2011, 2012]:
                        train, _ = nvutils.split_fold(
                            returns, test_year, num_train_years=1
                        )
                        expected = nvutils.run_optimizer(
                            name, train, 10, cost_bps, seed, objective=objective
                        )
                        # Loading must not run the optimizer again.
                        with umock.patch.object(
                            nvutils,
                            "run_optimizer",
                            side_effect=RuntimeError("not cached"),
                        ):
                            actual = nvutils.load_or_run_fronts(
                                name,
                                train,
                                10,
                                cost_bps,
                                seed,
                                objective=objective,
                                cache_dir=self.get_scratch_space(),
                            )
                        for table1, table2 in zip(actual, expected):
                            pd.testing.assert_frame_equal(
                                table1, table2, check_dtype=False
                            )

    def test1(self) -> None:
        """
        Test that runs in worker processes equal serial runs.
        """
        # Run test.
        actual = self.helper([0, 1], [0.0, 25.0])
        # Check outputs.
        # 2 optimizers x 2 seeds x 2 costs x 2 training windows.
        self.assertEqual(actual, 16)
        self.assertEqual(len(os.listdir(self.get_scratch_space())), 32)
        self.check_cache([0, 1], [0.0, 25.0])

    def test2(self) -> None:
        """
        Test that only the missing runs are run.
        """
        # Run test.
        counts = [self.helper([0], [10.0]), self.helper([0, 1], [10.0])]
        # A run missing one of its two tables is run again.
        cache_dir = self.get_scratch_space()
        history_files = sorted(
            file_name
            for file_name in os.listdir(cache_dir)
            if file_name.endswith("_history.csv")
        )
        os.remove(os.path.join(cache_dir, history_files[0]))
        counts.append(self.helper([0, 1], [10.0]))
        # With nothing missing, no worker is started.
        with umock.patch.object(
            nvutils.concurrent.futures,
            "ProcessPoolExecutor",
            side_effect=RuntimeError("started workers"),
        ):
            counts.append(self.helper([0, 1], [10.0]))
        # Check outputs.
        # 2 optimizers x 2 training windows for seed 0, then the same for seed
        # 1, then the run with the deleted table.
        self.assertEqual(counts, [4, 4, 1, 0])
        self.check_cache([0, 1], [10.0])

    def test3(self) -> None:
        """
        Test that one worker runs in this process.
        """
        # Run test.
        with umock.patch.object(
            nvutils.concurrent.futures,
            "ProcessPoolExecutor",
            side_effect=RuntimeError("started workers"),
        ):
            actual = self.helper([2], [5.0], num_workers=1)
        # Check outputs.
        self.assertEqual(actual, 4)
        self.check_cache([2], [5.0])

    def test4(self) -> None:
        """
        Test that fewer than 1 worker raises an error.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self.helper([0], [10.0], num_workers=0)

    def test5(self) -> None:
        """
        Test that a run failing in a worker process raises an error here.
        """
        # Run test and check outputs.
        # Nevergrad's registry has no optimizer of this name.
        with self.assertRaises(KeyError):
            nvutils.fill_fronts_cache(
                _get_sweep_returns(),
                ["NoSuchOptimizer"],
                [0],
                [10.0],
                budget=10,
                num_train_years=1,
                num_workers=2,
                cache_dir=self.get_scratch_space(),
            )

    def test6(self) -> None:
        """
        Test that worker processes run the CVaR objective when asked.
        """
        # Run test.
        actual = self.helper([0], [10.0], objective="cvar")
        # A second call finds every CVaR run cached.
        actual_again = self.helper([0], [10.0], objective="cvar")
        # Check outputs.
        # 2 optimizers x 2 training windows, each cached under the objective.
        self.assertEqual([actual, actual_again], [4, 0])
        file_names = os.listdir(self.get_scratch_space())
        self.assertEqual(len(file_names), 8)
        for file_name in file_names:
            self.assertIn("_cvar_budget10_", file_name)
        self.check_cache([0], [10.0], objective="cvar")


# #############################################################################
# Test_max_return_weights
# #############################################################################


class Test_max_return_weights(hunitest.TestCase):
    """
    Test `nevergrad_utils.max_return_weights()`.
    """

    def helper(self, max_weight: float, expected: str) -> None:
        # Prepare inputs.
        mean_returns = pd.Series(
            [0.05, -0.01, 0.03, 0.04], index=["A", "B", "C", "D"]
        )
        # Run test.
        actual = nvutils.max_return_weights(mean_returns, max_weight)
        # Check outputs.
        self.assertIsInstance(actual, np.ndarray)
        self.assert_equal(_format_weights(actual), expected)

    def test1(self) -> None:
        """
        Test that the weights keep the order of the assets, not of the returns.
        """
        # A, D, and C get 30% each, and B the 10% left.
        self.helper(0.3, "0.300000 0.100000 0.300000 0.300000")

    def test2(self) -> None:
        """
        Test that nothing is left for the last assets with a loose cap.
        """
        self.helper(0.6, "0.600000 0.000000 0.000000 0.400000")

    def test3(self) -> None:
        """
        Test that without a cap everything goes to the best asset.
        """
        self.helper(1.0, "1.000000 0.000000 0.000000 0.000000")

    def test4(self) -> None:
        """
        Test that a cap too small to reach a total of 1 raises an error.
        """
        with self.assertRaises(AssertionError):
            self.helper(0.2, "")


# #############################################################################
# Test_get_efficient_frontier
# #############################################################################


class Test_get_efficient_frontier(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_efficient_frontier()`.
    """

    def helper(self, max_weight: float, expected: list) -> None:
        # Run test.
        actual = nvutils.get_efficient_frontier(
            _get_frontier_returns(), num_points=3, max_weight=max_weight
        )
        # Check outputs.
        self.assertEqual(
            list(actual.columns), ["volatility", "gross_return", "C", "D"]
        )
        np.testing.assert_allclose(actual.to_numpy(), expected, atol=1e-6)

    def test1(self) -> None:
        """
        Test the whole curve: returns of 4%, 5%, and 6%.
        """
        expected = [
            [0.1 * np.sqrt(0.5), 0.04, 0.5, 0.5],
            [0.1 * np.sqrt(0.625), 0.05, 0.25, 0.75],
            [0.1, 0.06, 0.0, 1.0],
        ]
        self.helper(1.0, expected)

    def test2(self) -> None:
        """
        Test that a 60% cap ends the curve at 60% of D.
        """
        expected = [
            [0.1 * np.sqrt(0.5), 0.04, 0.5, 0.5],
            [0.1 * np.sqrt(0.505), 0.042, 0.45, 0.55],
            [0.1 * np.sqrt(0.52), 0.044, 0.4, 0.6],
        ]
        self.helper(0.6, expected)

    def test3(self) -> None:
        """
        Test that the cap holds at every point, and that risk only rises.
        """
        # Prepare inputs.
        # With a 40% cap, the calmest mix is [0.4, 0.2, 0.4], at 0.2% a day, and
        # the highest return is [0.2, 0.4, 0.4], at 0.22% a day. Without it,
        # they would be [0.8, 0, 0.2] and [0, 0, 1].
        returns = _get_hedge_returns() + np.array([0.001, 0.002, 0.003])
        # Run test.
        actual = nvutils.get_efficient_frontier(returns)
        # Check outputs.
        weights = actual[["A", "B", "C"]].to_numpy()
        np.testing.assert_allclose(
            weights[[0, -1]], [[0.4, 0.2, 0.4], [0.2, 0.4, 0.4]], atol=1e-6
        )
        self.assertLessEqual(weights.max(), 0.4 + 1e-6)
        np.testing.assert_allclose(
            actual["gross_return"], np.linspace(0.002 * 252, 0.0022 * 252, 101)
        )
        self.assertTrue(actual["volatility"].is_monotonic_increasing)


# #############################################################################
# Test_get_frontier_gap
# #############################################################################


class Test_get_frontier_gap(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_frontier_gap()`.
    """

    def helper(self, max_weight: float, expected: list) -> None:
        """
        Measure 100% C, 50/50, and 100% D against the frontier.
        """
        # Prepare inputs.
        returns = _get_frontier_returns()
        frontier = nvutils.get_efficient_frontier(returns, max_weight=max_weight)
        # The columns are out of order, and `net_return` must not be used.
        front = pd.DataFrame(
            {
                "volatility": [0.1, 0.1 * np.sqrt(0.5), 0.1],
                "net_return": [-1.0, -1.0, -1.0],
                "rebal": ["annual", "monthly", "annual"],
                "D": [0.0, 0.5, 1.0],
                "C": [1.0, 0.5, 0.0],
            },
            index=[7, 8, 9],
        )
        # Run test.
        actual = nvutils.get_frontier_gap(front, frontier, returns)
        # Check outputs.
        self.assertEqual(list(actual.index), [7, 8, 9])
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test1(self) -> None:
        """
        Test a portfolio 4 points below the curve, and two on it.
        """
        # 100% C has the volatility of 100% D, which returns 6% instead of 2%.
        self.helper(1.0, [0.04, 0.0, 0.0])

    def test2(self) -> None:
        """
        Test volatilities past the end of the curve.
        """
        # The capped curve ends at a return of 4.4%, the best at any higher
        # volatility. Uncapped 100% D beats it, so its gap is negative.
        self.helper(0.6, [0.024, 0.0, -0.016])


# #############################################################################
# Test_get_train_sharpes
# #############################################################################


def _get_sharpe_returns() -> pd.DataFrame:
    """
    Build three assets whose one-asset portfolios have hand-computable Sharpes.

    Over two days, an asset with returns `[m + d, m - d]` has a daily mean of
    `m` and a daily sample volatility of `d * sqrt(2)`. With a daily T-bill rate
    `rf_d`, its Sharpe is `(m - rf_d) * 252 / (d * sqrt(2) * sqrt(252))`, i.e.,
    `(m - rf_d) / d * sqrt(126)`:
    - A: m = 0.005, d = 0.004
    - B: m = 0.009, d = 0.008
    - C: m = 0.012, d = 0.012
    A portfolio fully in one asset never drifts or trades, so its net returns
    are that asset's returns.
    """
    returns = pd.DataFrame(
        {"A": [0.009, 0.001], "B": [0.017, 0.001], "C": [0.024, 0.0]},
        index=pd.DatetimeIndex(["2011-01-03", "2011-01-04"], name="Date"),
    )
    return returns


def _get_one_asset_front() -> pd.DataFrame:
    """
    Build a front of the portfolios fully in A, B, or C.

    The weight columns are out of order and the index does not start at 0. The
    `volatility` and `net_return` columns are decoys that favor C, so a Sharpe
    computed from them picks the wrong point.
    """
    front = pd.DataFrame(
        {
            "volatility": [0.5, 0.4, 0.01],
            "net_return": [-1.0, -0.5, 1.0],
            "rebal": ["monthly", "quarterly", "annual"],
            "C": [0.0, 0.0, 1.0],
            "B": [0.0, 1.0, 0.0],
            "A": [1.0, 0.0, 0.0],
        },
        index=[5, 6, 7],
    )
    return front


def _format_sharpes(sharpes: pd.Series) -> str:
    """
    Print one `<index> <Sharpe>` line per point, with 6 decimals.
    """
    txt = "\n".join(f"{label} {value:.6f}" for label, value in sharpes.items())
    return txt


def _get_skew_inputs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build two assets on which the Sharpe and the CVaR ratio disagree.

    Over 4 days, with the 5% quantile below the second worst day, the CVaR is
    the worst day's loss:
    - X swings evenly, [0.015, -0.011, 0.015, -0.011]: a mean of 0.002, a
      sample volatility of 0.015011, and a CVaR of 0.011
    - Y gains steadily, then crashes, [0.005, 0.005, 0.005, -0.009]: a mean of
      0.0015, a volatility of 0.007, and a CVaR of 0.009
    The front holds the portfolios fully in X or Y, which never trade.
    """
    returns = pd.DataFrame(
        {
            "X": [0.015, -0.011, 0.015, -0.011],
            "Y": [0.005, 0.005, 0.005, -0.009],
        },
        index=pd.bdate_range("2011-01-03", periods=4, name="Date"),
    )
    front = pd.DataFrame(
        {"rebal": ["monthly", "monthly"], "X": [1.0, 0.0], "Y": [0.0, 1.0]}
    )
    return returns, front


class Test_get_train_sharpes(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_train_sharpes()`.
    """

    def test1(self) -> None:
        """
        Test one-asset portfolios scored with a T-bill rate.
        """
        # Prepare inputs.
        returns = _get_sharpe_returns()
        front = _get_one_asset_front()
        # A daily T-bill rate of 0.002 is 0.002 * 252 = 0.504 a year.
        rf_train = 0.504
        # Prepare outputs.
        # With sqrt(126) = 11.224972:
        # - A: (0.005 - 0.002) / 0.004 * 11.224972 = 8.418729
        # - B: (0.009 - 0.002) / 0.008 * 11.224972 = 9.821851
        # - C: (0.012 - 0.002) / 0.012 * 11.224972 = 9.354143
        expected = """
        5 8.418729
        6 9.821851
        7 9.354143
        """
        # Run test.
        actual = nvutils.get_train_sharpes(front, returns, rf_train)
        # Check outputs.
        self.assertEqual(actual.name, "train_sharpe")
        self.assert_equal(_format_sharpes(actual), expected, dedent=True)

    def test2(self) -> None:
        """
        Test that each point runs at its own rebalancing frequency and cost.
        """
        # Prepare inputs.
        # A doubles on 2011-01-03, so a 50/50 portfolio returns 0.5 and drifts
        # to 2/3 A and 1/3 B. Nothing moves on 2011-02-01, the first day of a
        # new month.
        returns = pd.DataFrame(
            {"A": [1.0, 0.0], "B": [0.0, 0.0]},
            index=pd.DatetimeIndex(["2011-01-03", "2011-02-01"], name="Date"),
        )
        front = pd.DataFrame(
            {"rebal": ["monthly", "annual"], "A": [0.5, 0.5], "B": [0.5, 0.5]}
        )
        # Prepare outputs.
        # - Monthly trades 1/6 + 1/6 = 1/3 back to 50/50 on 2011-02-01, paying
        #   300 bps * 1/3 = 0.01. The net returns [0.5, -0.01] have a mean of
        #   0.245 and a volatility of 0.51 / sqrt(2), so the Sharpe is
        #   0.245 / (0.51 / sqrt(2)) * sqrt(252) = 10.784777
        # - Annual does not trade. The net returns [0.5, 0.0] give
        #   0.25 / (0.5 / sqrt(2)) * sqrt(252) = sqrt(126) = 11.224972
        expected = """
        0 10.784777
        1 11.224972
        """
        # Run test.
        actual = nvutils.get_train_sharpes(front, returns, 0.0, cost_bps=300.0)
        # Check outputs.
        self.assert_equal(_format_sharpes(actual), expected, dedent=True)

    def test3(self) -> None:
        """
        Test scoring with `cvar_ratio()`, named after it.
        """
        # Prepare inputs.
        returns, front = _get_skew_inputs()
        # Prepare outputs.
        # With no T-bill rate, the yearly mean over the CVaR:
        # - X: 0.002 * 252 / 0.011 = 45.818182
        # - Y: 0.0015 * 252 / 0.009 = 42.000000
        expected = """
        0 45.818182
        1 42.000000
        """
        # Run test.
        actual = nvutils.get_train_sharpes(
            front, returns, 0.0, ratio=nvutils.cvar_ratio
        )
        # Check outputs.
        self.assertEqual(actual.name, "train_cvar_ratio")
        self.assert_equal(_format_sharpes(actual), expected, dedent=True)


# #############################################################################
# Test_select_max_sharpe
# #############################################################################


class Test_select_max_sharpe(hunitest.TestCase):
    """
    Test `nevergrad_utils.select_max_sharpe()`.
    """

    def helper(self, rf_train: float, expected: str) -> None:
        """
        Select from `_get_one_asset_front()` and print the label and Sharpe.
        """
        # Prepare inputs.
        returns = _get_sharpe_returns()
        front = _get_one_asset_front()
        # Run test.
        best = nvutils.select_max_sharpe(front, returns, rf_train)
        # Check outputs.
        actual = f"{best.name} {best['rebal']} {best['train_sharpe']:.6f}"
        self.assert_equal(actual, expected)
        # The row keeps every column of the front, then adds the Sharpe.
        self.assertEqual(
            list(best.index), list(front.columns) + ["train_sharpe"]
        )

    def test1(self) -> None:
        """
        Test the pick with the T-bill rate of `Test_get_train_sharpes.test1`.
        """
        # B has the highest Sharpe: 7 / 8 * sqrt(126) = 9.821851.
        self.helper(0.504, "6 quarterly 9.821851")

    def test2(self) -> None:
        """
        Test that a zero T-bill rate moves the pick to the safer A.
        """
        # A: 5 / 4 * sqrt(126) = 14.031215 beats B: 9 / 8 * sqrt(126) and
        # C: 12 / 12 * sqrt(126).
        self.helper(0.0, "5 monthly 14.031215")

    def test3(self) -> None:
        """
        Test that the front passed in is left unchanged.
        """
        # Prepare inputs.
        returns = _get_sharpe_returns()
        front = _get_one_asset_front()
        # Run test.
        nvutils.select_max_sharpe(front, returns, 0.0)
        # Check outputs.
        self.assert_equal(str(front), str(_get_one_asset_front()))

    def test4(self) -> None:
        """
        Test that a tie goes to the first point.
        """
        # Prepare inputs.
        returns = _get_sharpe_returns()
        front = _get_one_asset_front().loc[[6, 6]].set_axis([3, 4])
        # Run test.
        best = nvutils.select_max_sharpe(front, returns, 0.504)
        # Check outputs.
        self.assertEqual(best.name, 3)

    def test5(self) -> None:
        """
        Test that the CVaR ratio picks X, where the Sharpe picks the steady Y.
        """
        # Prepare inputs.
        returns, front = _get_skew_inputs()
        # Run test.
        by_sharpe = nvutils.select_max_sharpe(front, returns, 0.0)
        by_cvar = nvutils.select_max_sharpe(
            front, returns, 0.0, ratio=nvutils.cvar_ratio
        )
        # Check outputs.
        # Sharpe: X 0.002 / 0.015011 * sqrt(252) = 2.115035, Y 0.0015 / 0.007 *
        # sqrt(252) = 3.401680. CVaR ratio: X 45.818182, Y 42.
        actual = (
            f"{by_sharpe.name} {by_sharpe['train_sharpe']:.6f}\n"
            f"{by_cvar.name} {by_cvar['train_cvar_ratio']:.6f}"
        )
        expected = """
        1 3.401680
        0 45.818182
        """
        self.assert_equal(actual, expected, dedent=True)
        self.assertEqual(
            list(by_cvar.index), list(front.columns) + ["train_cvar_ratio"]
        )


# #############################################################################
# Test_make_front_selector
# #############################################################################


class Test_make_front_selector(hunitest.TestCase):
    """
    Test `nevergrad_utils.make_front_selector()`.
    """

    def test1(self) -> None:
        """
        Test that the selector picks from the cached front at its own cost.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        cache_dir = self.get_scratch_space()
        # Run test.
        select = nvutils.make_front_selector(
            "NGOpt", 20, 25.0, 3, cache_dir=cache_dir
        )
        actual = select(returns, 0.01)
        # Check outputs.
        # The run was cached under its own name, budget, cost, and seed.
        file_names = sorted(os.listdir(cache_dir))
        self.assertEqual(len(file_names), 2)
        for file_name in file_names:
            self.assertTrue(file_name.startswith("NGOpt_budget20_cost25_seed3_"))
        # The pick is the selection rule applied to that front, at 25 bps.
        _, front = nvutils.load_or_run_fronts(
            "NGOpt", returns, 20, 25.0, 3, cache_dir=cache_dir
        )
        expected = nvutils.select_max_sharpe(front, returns, 0.01, cost_bps=25.0)
        self.assert_equal(actual.to_string(), expected.to_string())

    def test2(self) -> None:
        """
        Test that the selector passes the objective and the ratio on.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        cache_dir = self.get_scratch_space()
        # Run test.
        select = nvutils.make_front_selector(
            "NGOpt",
            20,
            25.0,
            3,
            objective="cvar",
            ratio=nvutils.cvar_ratio,
            cache_dir=cache_dir,
        )
        actual = select(returns, 0.01)
        # Check outputs.
        file_names = sorted(os.listdir(cache_dir))
        self.assertEqual(len(file_names), 2)
        for file_name in file_names:
            self.assertTrue(
                file_name.startswith("NGOpt_cvar_budget20_cost25_seed3_")
            )
        _, front = nvutils.load_or_run_fronts(
            "NGOpt", returns, 20, 25.0, 3, objective="cvar", cache_dir=cache_dir
        )
        expected = nvutils.select_max_sharpe(
            front, returns, 0.01, cost_bps=25.0, ratio=nvutils.cvar_ratio
        )
        self.assert_equal(actual.to_string(), expected.to_string())
        self.assertIn("train_cvar_ratio", actual.index)


# #############################################################################
# Test_get_walk_forward_returns
# #############################################################################


def _get_walk_forward_inputs() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build two assets over 2010-2012 and a monthly T-bill rate.

    With 1 training year, the test years are 2011 and 2012:
    - 2011: A doubles on 2011-01-03; nothing moves on 2011-02-01
    - 2012: B gains 2% on 2012-01-03 and loses 1% on 2012-01-04
    The T-bill rate is 0.1% a month in 2010 and 0.2% a month in 2011.
    """
    dates = pd.DatetimeIndex(
        [
            "2010-01-04",
            "2010-01-05",
            "2011-01-03",
            "2011-02-01",
            "2012-01-03",
            "2012-01-04",
        ],
        name="Date",
    )
    returns = pd.DataFrame(
        {
            "A": [0.01, -0.01, 1.0, 0.0, 0.0, 0.0],
            "B": [0.0, 0.0, 0.0, 0.0, 0.02, -0.01],
        },
        index=dates,
    )
    months = pd.date_range("2010-01-01", "2012-12-01", freq="MS", name="Date")
    rf_monthly = pd.Series(
        [0.001] * 12 + [0.002] * 12 + [0.003] * 12, index=months, name="RF"
    )
    return returns, rf_monthly


class Test_get_walk_forward_returns(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_walk_forward_returns()`.
    """

    def test1(self) -> None:
        """
        Test the chained test-year returns and what `select` receives.
        """
        # Prepare inputs.
        returns, rf_monthly = _get_walk_forward_inputs()
        calls = []

        def select(train: pd.DataFrame, rf_train: float) -> pd.Series:
            # Record the training years and rate this fold selects on.
            calls.append((sorted(set(train.index.year)), round(rf_train, 6)))
            if train.index.year.max() == 2010:
                pick = pd.Series({"rebal": "annual", "B": 0.5, "A": 0.5})
            else:
                pick = pd.Series({"rebal": "monthly", "B": 1.0, "A": 0.0})
            return pick

        # Prepare outputs.
        # - 2011 starts at its 50/50 target: no trade. A doubles, so the
        #   portfolio returns 0.5 and drifts to 2/3 A and 1/3 B. Annual
        #   rebalancing does not trade on 2011-02-01
        # - 2012 starts from the drifted 2/3 A and 1/3 B and trades
        #   |0 - 2/3| + |1 - 1/3| = 4/3 into 100% B, paying
        #   30 bps * 4/3 = 0.004: a net return of 0.02 - 0.004 = 0.016
        # - 2012-01-04 is in the same month: no trade
        expected = """
                       net  turnover
        Date
        2011-01-03  0.5000000 0.0000000
        2011-02-01  0.0000000 0.0000000
        2012-01-03  0.0160000 1.3333333
        2012-01-04 -0.0100000 0.0000000
        """
        # Run test.
        daily, _ = nvutils.get_walk_forward_returns(
            returns, rf_monthly, select, cost_bps=30.0, num_train_years=1
        )
        # Check outputs.
        actual = daily.to_string(float_format="{:.7f}".format)
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)
        # Each fold selects on its training year only, at that year's rate:
        # 0.001 * 12 = 0.012 for 2010 and 0.002 * 12 = 0.024 for 2011.
        self.assertEqual(calls, [([2010], 0.012), ([2011], 0.024)])

    def test2(self) -> None:
        """
        Test that the folds table holds each pick, indexed by test year.
        """
        # Prepare inputs.
        returns, rf_monthly = _get_walk_forward_inputs()

        def select(train: pd.DataFrame, rf_train: float) -> pd.Series:
            _ = rf_train
            last_year = train.index.year.max()
            pick = pd.Series(
                {"A": 0.5, "B": 0.5, "rebal": "annual", "tag": last_year}
            )
            return pick

        expected = """
                     A    B   rebal  tag
        test_year
        2011       0.5  0.5  annual  2010
        2012       0.5  0.5  annual  2011
        """
        # Run test.
        _, folds = nvutils.get_walk_forward_returns(
            returns, rf_monthly, select, num_train_years=1
        )
        # Check outputs.
        self.assert_equal(
            folds.to_string(), expected, dedent=True, fuzzy_match=True
        )


# #############################################################################
# Test_cumulative_return
# #############################################################################


class Test_cumulative_return(hunitest.TestCase):
    """
    Test `nevergrad_utils.cumulative_return()`.
    """

    def test1(self) -> None:
        """
        Test that daily returns compound instead of adding up.
        """
        # Prepare inputs.
        net = pd.Series([0.10, -0.20, 0.25])
        # Prepare outputs.
        # 1.10 * 0.80 * 1.25 - 1 = 0.10, while the sum is 0.15.
        expected = "0.100000"
        # Run test.
        actual = nvutils.cumulative_return(net)
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", expected)

    def test2(self) -> None:
        """
        Test that one day's cumulative return is that day's return.
        """
        # Run test.
        actual = nvutils.cumulative_return(pd.Series([-0.03]))
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", "-0.030000")

    def test3(self) -> None:
        """
        Test that no returns raise an error.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.cumulative_return(pd.Series([], dtype=float))


# #############################################################################
# Test_drawdown
# #############################################################################


class Test_drawdown(hunitest.TestCase):
    """
    Test `nevergrad_utils.drawdown()`.
    """

    def test1(self) -> None:
        """
        Test the fall below the running peak on each day, from a start of 1.
        """
        # Prepare inputs.
        dates = pd.DatetimeIndex(
            ["2011-01-03", "2011-01-04", "2011-01-05", "2011-01-06"],
            name="Date",
        )
        net = pd.Series([-0.10, 0.20, -0.25, 0.50], index=dates)
        # Prepare outputs.
        # Wealth 0.90, 1.08, 0.81, 1.215 against the peaks 1 (the start),
        # 1.08, 1.08, 1.215: 0.81 / 1.08 - 1 = -25%, not 0.81 - 1.08.
        expected = """
        Date
        2011-01-03   -0.100000
        2011-01-04    0.000000
        2011-01-05   -0.250000
        2011-01-06    0.000000
        """
        # Run test.
        actual = nvutils.drawdown(net)
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )

    def test2(self) -> None:
        """
        Test that no returns raise an error.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.drawdown(pd.Series([], dtype=float))


# #############################################################################
# Test_max_drawdown
# #############################################################################


class Test_max_drawdown(hunitest.TestCase):
    """
    Test `nevergrad_utils.max_drawdown()`.
    """

    def helper(self, returns: list, expected: str) -> None:
        """
        Compute the drawdown of daily returns and print it with 6 decimals.
        """
        # Run test.
        actual = nvutils.max_drawdown(pd.Series(returns))
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", expected)

    def test1(self) -> None:
        """
        Test a fall from a peak above the start.
        """
        # Wealth 1.10, 0.88, 1.10: the fall from 1.10 to 0.88 is -20%.
        self.helper([0.10, -0.20, 0.25], "-0.200000")

    def test2(self) -> None:
        """
        Test that the starting wealth of 1 counts as a peak.
        """
        # Wealth 0.90, 0.945: below the starting 1 by 10%, then 5.5%.
        self.helper([-0.10, 0.05], "-0.100000")

    def test3(self) -> None:
        """
        Test that losses on consecutive days compound.
        """
        # Wealth 1.25, 1.00, 0.50, 1.00: the fall from 1.25 to 0.50 is
        # 0.50 / 1.25 - 1 = -60%, not -20% - 50% = -70%.
        self.helper([0.25, -0.20, -0.50, 1.0], "-0.600000")

    def test4(self) -> None:
        """
        Test that a series without a losing day has no drawdown.
        """
        self.helper([0.01, 0.02], "0.000000")

    def test5(self) -> None:
        """
        Test that no returns raise an error.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.max_drawdown(pd.Series([], dtype=float))


# #############################################################################
# Test_compound_annual_growth_rate
# #############################################################################


class Test_compound_annual_growth_rate(hunitest.TestCase):
    """
    Test `nevergrad_utils.compound_annual_growth_rate()`.
    """

    def helper(self, returns: list, num_days: int, expected: str) -> None:
        """
        Pad the returns with flat days up to `num_days`, then check the rate.
        """
        # Prepare inputs.
        net = pd.Series(returns + [0.0] * (num_days - len(returns)))
        # Run test.
        actual = nvutils.compound_annual_growth_rate(net)
        # Check outputs.
        self.assert_equal(f"{actual:.6f}", expected)

    def test1(self) -> None:
        """
        Test 2 years that grow 21%: 10% a year, not 21% / 2 = 10.5%.
        """
        # 504 days are 2 years: 1.21 ** (1 / 2) - 1 = 0.10.
        self.helper([0.21], 504, "0.100000")

    def test2(self) -> None:
        """
        Test that half a year compounds up to a whole year.
        """
        # 126 days are half a year: 1.10 ** 2 - 1 = 0.21.
        self.helper([0.10], 126, "0.210000")

    def test3(self) -> None:
        """
        Test a loss over 3 years, with daily returns that compound.
        """
        # Wealth 1.25 * 0.80 * 0.512 = 0.512 over 756 days, or 3 years:
        # 0.512 ** (1 / 3) - 1 = 0.8 - 1 = -0.20.
        self.helper([0.25, -0.20, -0.488], 756, "-0.200000")

    def test4(self) -> None:
        """
        Test that no returns raise an error.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.compound_annual_growth_rate(pd.Series([], dtype=float))


# #############################################################################
# Test_get_baseline_selectors
# #############################################################################


class Test_get_baseline_selectors(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_baseline_selectors()`.
    """

    def test1(self) -> None:
        """
        Test the picks on the hedge returns, whose solution is known.
        """
        # Prepare inputs.
        returns = _get_hedge_returns()
        # Prepare outputs.
        # The long-only minimum variance of `_get_hedge_returns()` is
        # [0.8, 0, 0.2] (see `Test_cell2_2_get_min_variance_table`).
        expected = """
        equal_weight A 0.333333 B 0.333333 C 0.333333 quarterly
        min_variance A 0.800000 B 0.000000 C 0.200000 quarterly
        """
        # Run test.
        selectors = nvutils.get_baseline_selectors(rebal_freq="quarterly")
        # The T-bill rate does not change the picks.
        lines = []
        for name, select in selectors.items():
            pick = select(returns, 0.05)
            self.assert_equal(pick.to_string(), select(returns, 0.0).to_string())
            weights = " ".join(
                f"{ticker} {round(float(pick[ticker]), 6) + 0.0:.6f}"
                for ticker in returns.columns
            )
            lines.append(f"{name} {weights} {pick['rebal']}")
        # Check outputs.
        self.assert_equal("\n".join(lines), expected, dedent=True)


# #############################################################################
# Test_get_passive_selectors
# #############################################################################


def _get_passive_inputs() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build IEF, SPY, and GLD over 2010-2012 and a monthly T-bill rate.

    The columns are not in the order the benchmarks name them. With 1 training
    year, the test years are 2011 and 2012:
    - 2011: SPY gains 100% on 2011-01-03; IEF gains 50% on 2011-02-01
    - 2012: SPY loses 50% on 2012-01-03; GLD gains 10% on 2012-01-04
    """
    dates = pd.DatetimeIndex(
        [
            "2010-01-04",
            "2010-01-05",
            "2011-01-03",
            "2011-02-01",
            "2012-01-03",
            "2012-01-04",
        ],
        name="Date",
    )
    returns = pd.DataFrame(
        {
            "IEF": [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
            "SPY": [0.01, -0.01, 1.0, 0.0, -0.5, 0.0],
            "GLD": [0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
        },
        index=dates,
    )
    months = pd.date_range("2010-01-01", "2012-12-01", freq="MS", name="Date")
    rf_monthly = pd.Series(0.001, index=months, name="RF")
    return returns, rf_monthly


class Test_get_passive_selectors(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_passive_selectors()`.
    """

    def helper(self, name: str, expected: str) -> None:
        """
        Chain one benchmark through both test years and compare its returns.
        """
        # Prepare inputs.
        returns, rf_monthly = _get_passive_inputs()
        select = nvutils.get_passive_selectors()[name]
        # Run test.
        daily, _ = nvutils.get_walk_forward_returns(
            returns, rf_monthly, select, num_train_years=1
        )
        # Check outputs.
        actual = daily.to_string(float_format="{:.7f}".format)
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test1(self) -> None:
        """
        Test that 60/40 is bought once and only drifts, even across a year.
        """
        # $0.60 SPY + $0.40 IEF: SPY doubles to $1.20 ($1.60, +60%); IEF grows
        # to $0.60 ($1.80, +12.5%); on 2012-01-03 nothing trades back to 60/40
        # from 2/3 SPY, and SPY halves to $0.60 ($1.20, -1/3). The total, 1.2,
        # is 0.6 * 2 * 0.5 + 0.4 * 1.5, the sum of the two separate holdings.
        expected = """
                         net  turnover
        Date
        2011-01-03  0.6000000 0.0000000
        2011-02-01  0.1250000 0.0000000
        2012-01-03 -0.3333333 0.0000000
        2012-01-04  0.0000000 0.0000000
        """
        self.helper("60_40_buy_hold", expected)

    def test2(self) -> None:
        """
        Test that 100% SPY earns SPY's returns, with no trade.
        """
        expected = """
                         net  turnover
        Date
        2011-01-03  1.0000000 0.0000000
        2011-02-01  0.0000000 0.0000000
        2012-01-03 -0.5000000 0.0000000
        2012-01-04  0.0000000 0.0000000
        """
        self.helper("spy_buy_hold", expected)

    def test3(self) -> None:
        """
        Test that the picks set weights by ticker and ignore the T-bill rate.
        """
        # Prepare inputs.
        returns, _ = _get_passive_inputs()
        expected = """
        spy_buy_hold IEF 0.0 SPY 1.0 GLD 0.0 never
        60_40_buy_hold IEF 0.4 SPY 0.6 GLD 0.0 never
        """
        # Run test.
        lines = []
        for name, select in nvutils.get_passive_selectors().items():
            pick = select(returns, 0.05)
            self.assert_equal(pick.to_string(), select(returns, 0.0).to_string())
            weights = " ".join(
                f"{ticker} {pick[ticker]}" for ticker in returns.columns
            )
            lines.append(f"{name} {weights} {pick['rebal']}")
        # Check outputs.
        self.assert_equal("\n".join(lines), expected, dedent=True)

    def test4(self) -> None:
        """
        Test that returns without SPY or IEF raise an error.
        """
        # Prepare inputs.
        returns, _ = _get_passive_inputs()
        # Run test and check outputs.
        for select in nvutils.get_passive_selectors().values():
            with self.assertRaises(AssertionError):
                select(returns.drop(columns="SPY"), 0.0)
        with self.assertRaises(AssertionError):
            nvutils.get_passive_selectors()["60_40_buy_hold"](
                returns.drop(columns="IEF"), 0.0
            )


# #############################################################################
# Test_evaluate_out_of_sample
# #############################################################################


def _get_evaluation_returns() -> pd.DataFrame:
    """
    Build two assets with two trading days a year, 2010-2012.

    Each year's second day starts a new month, so a monthly portfolio trades
    back to its target on it.
    """
    dates = pd.DatetimeIndex(
        [
            "2010-01-04",
            "2010-02-01",
            "2011-01-03",
            "2011-02-01",
            "2012-01-03",
            "2012-02-01",
        ],
        name="Date",
    )
    returns = pd.DataFrame(
        {
            "A": [0.03, -0.01, 0.02, -0.01, -0.02, 0.01],
            "B": [0.0, 0.02, 0.01, 0.03, 0.02, -0.02],
        },
        index=dates,
    )
    return returns


def _select_all_a(train: pd.DataFrame, rf_train: float) -> pd.Series:
    """
    Pick 100% A every year, rebalanced once a year.
    """
    _ = train, rf_train
    return pd.Series({"A": 1.0, "B": 0.0, "rebal": "annual"})


def _select_half(train: pd.DataFrame, rf_train: float) -> pd.Series:
    """
    Pick 50% A and 50% B every year, rebalanced monthly.
    """
    _ = train, rf_train
    return pd.Series({"A": 0.5, "B": 0.5, "rebal": "monthly"})


class Test_evaluate_out_of_sample(hunitest.TestCase):
    """
    Test `nevergrad_utils.evaluate_out_of_sample()`.
    """

    def helper(self, strategy: str, expected: str) -> None:
        """
        Evaluate both strategies and print the metrics of one.
        """
        # Prepare inputs.
        returns = _get_evaluation_returns()
        # T-bills pay 0.012 a year in 2010, 0.024 in 2011, and 0.036 in 2012.
        _, rf_monthly = _get_walk_forward_inputs()
        selectors = {"all_a": _select_all_a, "half": _select_half}
        # Run test.
        metrics, daily = nvutils.evaluate_out_of_sample(
            returns, rf_monthly, selectors, cost_bps=30.0, num_train_years=1
        )
        # Check outputs.
        self.assertEqual(list(daily), ["all_a", "half"])
        self.assertEqual(list(metrics.columns.names), ["metric", "strategy"])
        self.assertEqual(
            list(metrics.columns.get_level_values("metric").unique()),
            nvutils.OOS_METRICS,
        )
        actual = metrics.xs(strategy, axis=1, level="strategy").T.to_string(
            float_format="{:.7f}".format
        )
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)

    def test1(self) -> None:
        """
        Test a portfolio that never drifts or trades: 100% A.
        """
        # Its net returns are A's returns: two days [a, b] have a mean of
        # (a + b) / 2 and a volatility of |a - b| / sqrt(2) a day.
        # - 2011, [0.02, -0.01]: cumulative 1.02 * 0.99 - 1 = 0.0098; drawdown
        #   -1%; Sharpe (0.005 * 252 - 0.024) / (0.03 / sqrt(2) * sqrt(252))
        #   = 3.6703877
        # - 2012, [-0.02, 0.01]: cumulative 0.98 * 1.01 - 1 = -0.0102;
        #   drawdown -2% on the first day; Sharpe
        #   (-0.005 * 252 - 0.036) / (0.03 / sqrt(2) * sqrt(252)) = -3.8485619
        # - Training Sharpe: 2010, [0.03, -0.01], at 0.012 gives
        #   (0.01 * 252 - 0.012) / (0.04 / sqrt(2) * sqrt(252)) = 5.5857600;
        #   for 2012 it is 2011's 3.6703877, at 2011's rate
        expected = """
        test_year            2011       2012
        metric
        cum_return      0.0098000 -0.0102000
        sharpe          3.6703877 -3.8485619
        max_drawdown   -0.0100000 -0.0200000
        turnover        0.0000000  0.0000000
        train_sharpe    5.5857600  3.6703877
        train_turnover  0.0000000  0.0000000
        """
        self.helper("all_a", expected)

    def test2(self) -> None:
        """
        Test a monthly 50/50 portfolio that drifts, trades, and is chained.
        """
        # On each year's first day the portfolio earns (a + b) / 2 and drifts
        # to wA = 0.5 * (1 + a) / (1 + (a + b) / 2); the next day, a new month,
        # it trades 2 * |0.5 - wA| back, at 30 bps:
        # - 2011: [0.015, 0.0099852]; trades 0 (it starts at target), then
        #   2 * (0.5 - 0.5 * 1.02 / 1.015) = 0.0049261
        # - 2012 starts from 2011's last drift, 0.5 * 0.99 / 1.01 = 0.4900990
        #   in A, so it trades 0.0198020 on its first day, then 0.02:
        #   [-0.0000594, -0.0050600]
        # - Training turnover per year: 2010 drifts to 0.5 * 1.03 / 1.015 =
        #   0.5073892 in A and trades 2 * 0.0073892 = 0.0147783 over 2 days, or
        #   2 / 252 years: 1.8620690 a year; 2011's 0.0049261 gives 0.6206897
        expected = """
        test_year             2011        2012
        metric
        cum_return       0.0251350  -0.0051191
        sharpe          55.5000261 -12.1330233
        max_drawdown     0.0000000  -0.0051191
        turnover         0.0049261   0.0398020
        train_sharpe    22.1948730  55.5000261
        train_turnover   1.8620690   0.6206897
        """
        self.helper("half", expected)


# #############################################################################
# Test_run_robustness_sweep
# #############################################################################


class Test_run_robustness_sweep(hunitest.TestCase):
    """
    Test `nevergrad_utils.run_robustness_sweep()`.
    """

    def helper(self) -> Tuple[pd.DataFrame, list]:
        """
        Sweep 2 seeds and 2 costs with stand-in selectors, and record their
        settings. The optimizers are not in alphabetical order.
        """
        # Prepare inputs.
        returns = _get_evaluation_returns()
        _, rf_monthly = _get_walk_forward_inputs()
        calls = []

        def make_selector(
            name: str, budget: int, cost_bps: float, seed: int, *, cache_dir: str
        ) -> Any:
            # Record the run each optimizer asks for. Seed 0 picks 100% A and
            # seed 1 a monthly 50/50, so the seed changes the pick.
            calls.append((name, budget, cost_bps, seed, cache_dir))
            return _select_all_a if seed == 0 else _select_half

        # Run test.
        with (
            umock.patch.object(
                nvutils, "make_front_selector", side_effect=make_selector
            ),
            umock.patch.object(
                nvutils,
                "get_baseline_selectors",
                return_value={"equal_weight": _select_half},
            ),
        ):
            sweep = nvutils.run_robustness_sweep(
                returns,
                rf_monthly,
                [0, 1],
                [0.0, 30.0],
                names=("RandomSearch", "NGOpt"),
                budget=7,
                num_train_years=1,
                cache_dir="cache",
            )
        return sweep, calls

    def test1(self) -> None:
        """
        Test one row per cost, seed, strategy, and test year, at its cost.
        """
        # Prepare outputs.
        # From `Test_evaluate_out_of_sample`:
        # - 100% A never trades and earns 0.0098 in 2011 and -0.0102 in 2012 at
        #   any cost
        # - The monthly 50/50, here also the equal-weight baseline, trades
        #   0.0049261 and 0.0398020 at any cost; at 30 bps it earns 0.0251350
        #   and -0.0051191. At 0 bps it keeps its gross returns: 1.015 * 1.01
        #   - 1 = 0.02515 in 2011 and 1.0 * 0.995 - 1 = -0.005 in 2012
        expected = """
           cost_bps  seed      strategy  test_year  cum_return  turnover
        0       0.0  <NA>  equal_weight       2011   0.0251500 0.0049261
        1       0.0  <NA>  equal_weight       2012  -0.0050000 0.0398020
        2       0.0     0  RandomSearch       2011   0.0098000 0.0000000
        3       0.0     0  RandomSearch       2012  -0.0102000 0.0000000
        4       0.0     0         NGOpt       2011   0.0098000 0.0000000
        5       0.0     0         NGOpt       2012  -0.0102000 0.0000000
        6       0.0     1  RandomSearch       2011   0.0251500 0.0049261
        7       0.0     1  RandomSearch       2012  -0.0050000 0.0398020
        8       0.0     1         NGOpt       2011   0.0251500 0.0049261
        9       0.0     1         NGOpt       2012  -0.0050000 0.0398020
        10     30.0  <NA>  equal_weight       2011   0.0251350 0.0049261
        11     30.0  <NA>  equal_weight       2012  -0.0051191 0.0398020
        12     30.0     0  RandomSearch       2011   0.0098000 0.0000000
        13     30.0     0  RandomSearch       2012  -0.0102000 0.0000000
        14     30.0     0         NGOpt       2011   0.0098000 0.0000000
        15     30.0     0         NGOpt       2012  -0.0102000 0.0000000
        16     30.0     1  RandomSearch       2011   0.0251350 0.0049261
        17     30.0     1  RandomSearch       2012  -0.0051191 0.0398020
        18     30.0     1         NGOpt       2011   0.0251350 0.0049261
        19     30.0     1         NGOpt       2012  -0.0051191 0.0398020
        """
        # Run test.
        sweep, calls = self.helper()
        # Check outputs.
        columns = ["cost_bps", "seed", "strategy", "test_year"]
        actual = sweep[columns + ["cum_return", "turnover"]].to_string(
            float_format="{:.7f}".format,
            formatters={"cost_bps": "{:.1f}".format},
        )
        self.assert_equal(actual, expected, dedent=True, fuzzy_match=True)
        self.assertEqual(list(sweep.columns), columns + nvutils.OOS_METRICS)
        self.assertEqual(str(sweep["seed"].dtype), "Int64")
        # Each optimizer searches and selects at the cost its test years pay.
        expected_calls = [
            (name, 7, cost_bps, seed, "cache")
            for cost_bps in [0.0, 30.0]
            for seed in [0, 1]
            for name in ["RandomSearch", "NGOpt"]
        ]
        self.assertEqual(calls, expected_calls)

    def test2(self) -> None:
        """
        Test that every metric is the evaluation of its seed's picks at its
        cost.
        """
        # Prepare inputs.
        returns = _get_evaluation_returns()
        _, rf_monthly = _get_walk_forward_inputs()
        # Run test.
        sweep, _ = self.helper()
        # Check outputs.
        for (cost_bps, seed), part in sweep.groupby(
            ["cost_bps", "seed"], dropna=False, sort=False
        ):
            if pd.isna(seed):
                selectors = {"equal_weight": _select_half}
            else:
                select = _select_all_a if seed == 0 else _select_half
                selectors = {"RandomSearch": select, "NGOpt": select}
            metrics, _ = nvutils.evaluate_out_of_sample(
                returns,
                rf_monthly,
                selectors,
                cost_bps=cost_bps,
                num_train_years=1,
            )
            self.assertEqual(len(part), metrics.shape[0] * len(selectors))
            for _, row in part.iterrows():
                for metric in nvutils.OOS_METRICS:
                    self.assertEqual(
                        row[metric],
                        metrics.loc[row["test_year"], (metric, row["strategy"])],
                    )


# #############################################################################
# Test_perturb_weight
# #############################################################################


class Test_perturb_weight(hunitest.TestCase):
    """
    Test `nevergrad_utils.perturb_weight()`.
    """

    def test1(self) -> None:
        """
        Test a nudge up, with the other weights rescaled.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.3, 0.2])
        # Prepare outputs.
        # [0.5, 0.4, 0.2] / 1.1.
        expected = "0.454545 0.363636 0.181818"
        # Run test.
        actual = nvutils.perturb_weight(weights, 1, 0.1)
        # Check outputs.
        self.assert_equal(_format_weights(actual), expected)
        # The caller's weights are unchanged.
        self.assert_equal(_format_weights(weights), "0.500000 0.300000 0.200000")

    def test2(self) -> None:
        """
        Test a nudge down past 0, floored at 0 before rescaling.
        """
        # Prepare inputs.
        weights = np.array([0.5, 0.3, 0.2])
        # Prepare outputs.
        # [0.5, 0.3, 0] / 0.8, not [0.5, 0.3, -0.1] / 0.7.
        expected = "0.625000 0.375000 0.000000"
        # Run test.
        actual = nvutils.perturb_weight(weights, 2, -0.3)
        # Check outputs.
        self.assert_equal(_format_weights(actual), expected)


# #############################################################################
# Test_get_weight_sensitivity
# #############################################################################


def _get_sensitivity_inputs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split `_get_evaluation_returns()` into the 2010 and 2011 slices.

    On 2010-01-04 and 2010-02-01, A = [0.03, -0.01] and B = [0.0, 0.02], so
    the daily variances are 0.0008 and 0.0002 and the covariance is -0.0004.
    """
    returns = _get_evaluation_returns()
    train, test = nvutils.split_fold(returns, 2011, num_train_years=1)
    return train, test


class Test_get_weight_sensitivity(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_weight_sensitivity()`.
    """

    def test1(self) -> None:
        """
        Test the nudged weights and the changes in both losses.
        """
        # Prepare inputs.
        train, _ = _get_sensitivity_inputs()
        weights = np.array([0.5, 0.5])
        # Prepare outputs.
        # The volatility of [a, 1 - a] is sqrt((0.0008 a^2 + 0.0002 (1 - a)^2
        # - 0.0008 a (1 - a)) * 252): 0.1122497 at a = 0.5, 0.1428632 at
        # 6/11 (A up by 0.1, rescaled by 1.1), 0.0748331 at 4/9 (A down),
        # 0.0816361 at 5/11 (B up), and 0.1496663 at 5/9 (B down).
        expected = """
           weight  weight_up  d_vol_up  weight_down  d_vol_down
        A  0.5000000  0.5454545  0.0306136  0.4444444  -0.0374166
        B  0.5000000  0.5454545 -0.0306136  0.4444444   0.0374166
        """
        # Run test.
        actual = nvutils.get_weight_sensitivity(
            train, weights, "monthly", delta=0.1, cost_bps=30.0
        )
        # Check outputs.
        columns = [
            "weight",
            "weight_up",
            "d_vol_up",
            "weight_down",
            "d_vol_down",
        ]
        self.assert_equal(
            actual[columns].to_string(float_format="{:.7f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )
        # The return changes are the simulated net returns, new minus base.
        base_net, _, _ = nvutils.simulate_portfolio(
            train, weights, rebal_freq="monthly", cost_bps=30.0
        )
        for asset, (up, down) in zip(
            ["A", "B"],
            [
                ([6 / 11, 5 / 11], [4 / 9, 5 / 9]),
                ([5 / 11, 6 / 11], [5 / 9, 4 / 9]),
            ],
        ):
            for column, nudged in [("d_return_up", up), ("d_return_down", down)]:
                net, _, _ = nvutils.simulate_portfolio(
                    train, np.array(nudged), rebal_freq="monthly", cost_bps=30.0
                )
                expected_change = nvutils.annualized_return(
                    net
                ) - nvutils.annualized_return(base_net)
                self.assertAlmostEqual(
                    actual.loc[asset, column], expected_change, places=12
                )

    def test2(self) -> None:
        """
        Test a nudge down past 0: the weight stops at 0.
        """
        # Prepare inputs.
        train, _ = _get_sensitivity_inputs()
        weights = np.array([0.5, 0.5])
        # Prepare outputs.
        # A down by 0.6 leaves [0, 1]: the volatility of B alone,
        # sqrt(0.0002 * 252) = 0.2244994, is 0.1122497 above 0.1122497.
        # B down leaves A alone: sqrt(0.0008 * 252) = 0.4489989.
        expected = """
           weight_down  d_vol_down
        A  0.0000000   0.1122497
        B  0.0000000   0.3367492
        """
        # Run test.
        actual = nvutils.get_weight_sensitivity(
            train, weights, "monthly", delta=0.6, cost_bps=30.0
        )
        # Check outputs.
        self.assert_equal(
            actual[["weight_down", "d_vol_down"]].to_string(
                float_format="{:.7f}".format
            ),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_get_weight_gradients
# #############################################################################


def _nudge(weights: np.ndarray, asset: int, delta: float) -> np.ndarray:
    """
    Nudge one weight and rescale, without a floor: (w + delta * e_i) / (1 + delta).
    """
    nudged = weights.copy()
    nudged[asset] += delta
    return nudged / nudged.sum()


class Test_get_weight_gradients(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_weight_gradients()`.
    """

    def test1(self) -> None:
        """
        Test the volatility slopes against the exact slopes, MCR - vol.
        """
        # Prepare inputs.
        returns = _get_hedge_returns()
        weights = np.array([0.5, 0.3, 0.2])
        # Prepare outputs.
        # With the yearly covariance S = 252 * (4 / 3) * [[0.01, 0.02, 0],
        # [0.02, 0.05, 0], [0, 0, 0.04]], S w = 336 * [0.011, 0.025, 0.008],
        # vol = sqrt(w' S w) = sqrt(336 * 0.0146) = 2.2148589, and the slope of
        # the volatility along a nudge of asset i is (S w)_i / vol - vol.
        expected = """
           method      d_vol
        A  central -0.5461296
        B  central  1.5777077
        C  central -1.0012376
        """
        # Run test.
        actual = nvutils.get_weight_gradients(
            returns, weights, "annual", 0.0, cost_bps=0.0
        )
        # Check outputs.
        self.assert_equal(
            actual[["method", "d_vol"]].to_string(float_format="{:.7f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )

    def test2(self) -> None:
        """
        Test the return and Sharpe slopes against central differences.
        """
        # Prepare inputs.
        returns = _get_hedge_returns()
        weights = np.array([0.5, 0.3, 0.2])
        h = 1e-5
        # Run test.
        actual = nvutils.get_weight_gradients(
            returns, weights, "monthly", 0.02, h=h, cost_bps=25.0
        )
        # Check outputs.
        for asset, ticker in enumerate(returns.columns):
            values = []
            for delta in [h, -h]:
                net, _, _ = nvutils.simulate_portfolio(
                    returns,
                    _nudge(weights, asset, delta),
                    rebal_freq="monthly",
                    cost_bps=25.0,
                )
                values.append(
                    [
                        nvutils.annualized_return(net),
                        nvutils.sharpe_ratio(net, 0.02),
                    ]
                )
            expected = (np.array(values[0]) - np.array(values[1])) / (2 * h)
            np.testing.assert_allclose(
                actual.loc[ticker, ["d_return", "d_sharpe"]].to_numpy(
                    dtype=float
                ),
                expected,
                rtol=1e-9,
            )

    def test3(self) -> None:
        """
        Test a forward difference for a weight below the step.
        """
        # Prepare inputs.
        returns = _get_hedge_returns()
        weights = np.array([0.6, 0.4, 0.0])
        # Prepare outputs.
        # C is uncorrelated with A and B, so (S w)_C = 0 and its slope is -vol:
        # vol = sqrt(336 * (0.6 * 0.014 + 0.4 * 0.032)) = 2.6689324. The
        # forward difference is off by about h times the curvature: 5e-5 here.
        expected_slope = -2.6689324
        # Run test.
        actual = nvutils.get_weight_gradients(
            returns, weights, "annual", 0.0, cost_bps=0.0
        )
        # Check outputs.
        self.assertEqual(
            actual["method"].tolist(), ["central", "central", "forward"]
        )
        self.assertAlmostEqual(
            actual.loc["C", "d_vol"], expected_slope, delta=1e-4
        )

    def test4(self) -> None:
        """
        Test that a step of 0 raises an error.
        """
        # Prepare inputs.
        returns = _get_hedge_returns()
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.get_weight_gradients(
                returns, np.array([0.5, 0.3, 0.2]), "annual", 0.0, h=0.0
            )


# #############################################################################
# Test_score_train_test
# #############################################################################


class Test_score_train_test(hunitest.TestCase):
    """
    Test `nevergrad_utils.score_train_test()`.
    """

    def test1(self) -> None:
        """
        Test the monthly 50/50 portfolio of `Test_evaluate_out_of_sample`.
        """
        # Prepare inputs.
        train, test = _get_sensitivity_inputs()
        # Prepare outputs.
        # - train_vol: sqrt((0.0008 + 0.0002 - 0.0008) / 4 * 252) = 0.1122497
        # - train_return: 2010 earns 0.015, drifts to 0.5 * 1.03 / 1.015 in A,
        #   and trades 2 * 0.0073892 = 0.0147783 back to 50/50 at 30 bps
        #   before earning 0.005: (0.015 + 0.005 - 0.003 * 0.0147783) / 2 *
        #   252 = 2.5144138
        # - train_sharpe and test_sharpe: 22.1948730 and 55.5000261, from
        #   `Test_evaluate_out_of_sample.test2`
        expected = """
        train_vol 0.1122497
        train_return 2.5144138
        train_sharpe 22.1948730
        test_sharpe 55.5000261
        """
        # Run test.
        actual = nvutils.score_train_test(
            train,
            test,
            np.array([0.5, 0.5]),
            "monthly",
            0.012,
            0.024,
            cost_bps=30.0,
        )
        # Check outputs.
        actual = "\n".join(
            f"{name} {value:.7f}" for name, value in actual.items()
        )
        self.assert_equal(actual, expected, dedent=True)


# #############################################################################
# Test_get_weight_monte_carlo
# #############################################################################


class Test_get_weight_monte_carlo(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_weight_monte_carlo()`.
    """

    def helper(self, weights: np.ndarray, **kwargs: Any) -> pd.DataFrame:
        # Prepare inputs.
        train, test = _get_sensitivity_inputs()
        # Run test.
        return nvutils.get_weight_monte_carlo(
            train,
            test,
            weights,
            "monthly",
            0.012,
            0.024,
            cost_bps=30.0,
            **kwargs,
        )

    def test1(self) -> None:
        """
        Test each variant against the same noise, applied by hand.
        """
        # Prepare inputs.
        train, test = _get_sensitivity_inputs()
        weights = np.array([0.6, 0.4])
        # Prepare outputs.
        # Each variant multiplies each weight by exp(noise) and rescales.
        rng = np.random.default_rng(5)
        rows = []
        for _ in range(3):
            variant = weights * np.exp(rng.normal(0.0, 0.3, size=2))
            variant = variant / variant.sum()
            row = {
                "distance": np.abs(variant - weights).sum(),
                "max_weight": variant.max(),
            }
            row.update(
                nvutils.score_train_test(
                    train, test, variant, "monthly", 0.012, 0.024, cost_bps=30.0
                )
            )
            rows.append(row)
        expected = pd.DataFrame(rows)
        # Run test.
        actual = self.helper(weights, noise=0.3, num_samples=3, seed=5)
        # Check outputs.
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-12)

    def test2(self) -> None:
        """
        Test that no noise reproduces the portfolio.
        """
        # Prepare inputs.
        train, test = _get_sensitivity_inputs()
        weights = np.array([0.6, 0.4])
        # Run test.
        actual = self.helper(weights, noise=0.0, num_samples=2)
        # Check outputs.
        expected = nvutils.score_train_test(
            train, test, weights, "monthly", 0.012, 0.024, cost_bps=30.0
        )
        self.assertLess(actual["distance"].max(), 1e-12)
        for name, value in expected.items():
            np.testing.assert_allclose(actual[name], value, rtol=1e-12)

    def test3(self) -> None:
        """
        Test that the seed alone decides the variants.
        """
        # Prepare inputs.
        weights = np.array([0.6, 0.4])
        # Run test.
        first = self.helper(weights, num_samples=4, seed=1)
        second = self.helper(weights, num_samples=4, seed=1)
        other = self.helper(weights, num_samples=4, seed=2)
        # Check outputs.
        pd.testing.assert_frame_equal(first, second)
        self.assertFalse(first.equals(other))
        self.assertEqual(len(first), 4)

    def test4(self) -> None:
        """
        Test that a zero weight raises an error: its log is -inf.
        """
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            self.helper(np.array([1.0, 0.0]), num_samples=1)


# #############################################################################
# Test_cell2_2_get_min_variance_table
# #############################################################################


class Test_cell2_2_get_min_variance_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell2_2_get_min_variance_table()`.
    """

    def test1(self) -> None:
        """
        Test the closed form, clipping, and the solver on hand-computed folds.
        """
        # Prepare inputs.
        # 3 years of `_get_hedge_returns()` with 1 training year give the test
        # years 2011 and 2012, whose training slices have the same covariance.
        returns = _get_hedge_returns(num_years=3)
        # Prepare outputs.
        # With Sigma = (4 / 3) * [[0.01, 0.02, 0], [0.02, 0.05, 0], [0, 0, 0.04]]:
        # - The closed form [4/3, -4/9, 1/9] has 1 short, of -0.444444
        # - Clipping gives [12/13, 0, 1/13], with annual volatility
        #   sqrt((4 / 3) * (144 * 0.01 + 0.04) / 169 * 252) = 1.715367
        # - The solver holds no B and splits A and C by 1 / variance, [0.8, 0,
        #   0.2], with annual volatility
        #   sqrt((4 / 3) * (0.64 * 0.01 + 0.04 * 0.04) * 252) = 1.639512
        expected = """
                   num_shorts  min_closed_weight  clip_vol  solver_vol top_asset  top_weight
        test_year
        2011                1          -0.444444  1.715367    1.639512         A    0.800000
        2012                1          -0.444444  1.715367    1.639512         A    0.800000
        """
        # Run test.
        actual = nvutils.cell2_2_get_min_variance_table(
            returns, num_train_years=1
        )
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell3_1_plot_softmax
# #############################################################################


class Test_cell3_1_plot_softmax(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell3_1_plot_softmax()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test the raw bars, the weight bars at each scale, and the cap line.
        """
        # Prepare inputs.
        # At scale 1, the exponentials are 1, 2, and 3, so the weights are 1/6,
        # 1/3, and 1/2; at scale 0, all are 1/3.
        x = np.log([1.0, 2.0, 3.0])
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell3_1_plot_softmax(x, [0.0, 1.0], ["A", "B", "C"])
        # Check outputs.
        ax_raw, ax_weights = plt.gcf().axes
        np.testing.assert_allclose(
            [bar.get_height() for bar in ax_raw.patches], x
        )
        np.testing.assert_allclose(
            [bar.get_height() for bar in ax_weights.patches],
            [1 / 3, 1 / 3, 1 / 3, 1 / 6, 1 / 3, 1 / 2],
        )
        self.assertEqual(
            [text.get_text() for text in ax_weights.get_legend().get_texts()],
            [
                "40% cap",
                "scale 0: largest 33.3%, smallest 33.33%",
                "scale 1: largest 50.0%, smallest 16.67%",
            ],
        )
        np.testing.assert_allclose(ax_weights.lines[0].get_ydata(), [0.4, 0.4])


# #############################################################################
# Test_cell3_2_get_loss_table
# #############################################################################


class Test_cell3_2_get_loss_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell3_2_get_loss_table()`.
    """

    def test1(self) -> None:
        """
        Test the losses, gross return, and turnover at two costs.
        """
        # Prepare inputs.
        # The two days of `Test_portfolio_losses`: a 50/50 portfolio drifts
        # to 55/45 on day 1 and trades 0.1 back on day 2, the first of a
        # month. Its gross returns are [0, 0.02].
        returns = pd.DataFrame(
            {"A": [0.10, 0.03], "B": [-0.10, 0.01]},
            index=pd.DatetimeIndex(["2020-01-31", "2020-02-03"]),
        )
        portfolios = {"half": np.array([0.5, 0.5])}
        # Prepare outputs.
        # - Volatility: sqrt(0.0002 * 252) = 0.224499 at both costs
        # - Return loss: -0.01 * 252 at 0 bps; -0.0095 * 252 at 100 bps
        # - Gross return 0.01 * 252 = 2.52; turnover 0.1 in 2 / 252 years
        expected = """
                            volatility_loss  return_loss  gross_return  turnover_per_year
        portfolio cost_bps
        half      0.0              0.224499    -2.520000      2.520000          12.600000
                  100.0            0.224499    -2.394000      2.520000          12.600000
        """
        # Run test.
        actual = nvutils.cell3_2_get_loss_table(
            returns, portfolios, [0.0, 100.0]
        )
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell3_3_get_cap_table
# #############################################################################


class Test_cell3_3_get_cap_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell3_3_get_cap_table()`.
    """

    def test1(self) -> None:
        """
        Test the room under the cap of vectors, portfolios, and folds.
        """
        # Prepare inputs.
        raw_vectors = {
            "flat": np.zeros(3),
            "sharp": np.log([1.0, 2.0, 3.0]),
        }
        portfolios = {"60/40": np.array([0.6, 0.4])}
        min_variance_table = pd.DataFrame(
            {"top_asset": ["IEF", "TLT"], "top_weight": [0.7, 0.35]},
            index=pd.Index([2011, 2012], name="test_year"),
        )
        # Prepare outputs.
        # 0.40 minus the largest weight: 1/3, 1/2, 0.6, 0.7, and 0.35.
        expected = """
                                room_under_cap
        flat                          0.066667
        sharp                        -0.100000
        60/40                        -0.200000
        min variance 2011 (IEF)      -0.300000
        min variance 2012 (TLT)       0.050000
        """
        # Run test.
        actual = nvutils.cell3_3_get_cap_table(
            raw_vectors, portfolios, min_variance_table
        )
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell4_1_get_candidates
# #############################################################################


class Test_cell4_1_get_candidates(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell4_1_get_candidates()`.
    """

    def test1(self) -> None:
        """
        Test that the candidates are the seeded space's samples, decoded.
        """
        # Prepare inputs.
        tickers = ["A", "B", "C"]
        # Run test.
        actual = nvutils.cell4_1_get_candidates(tickers, 3, num_candidates=4)
        # Check outputs.
        self.assertEqual(
            list(actual.columns), ["rebal", "room_under_cap", *tickers]
        )
        self.assertEqual(len(actual), 4)
        # The same draws from a fresh space with the same seed.
        space = nvutils.make_parametrization(3, 3)
        for _, row in actual.iterrows():
            value = space.sample().value
            weights = nvutils.to_weights(value["weights"])
            self.assertEqual(row["rebal"], value["rebal"])
            np.testing.assert_allclose(
                row[tickers].to_numpy(dtype=float), weights
            )
            self.assertAlmostEqual(row["room_under_cap"], 0.40 - weights.max())
        pd.testing.assert_frame_equal(
            actual, nvutils.cell4_1_get_candidates(tickers, 3, num_candidates=4)
        )
        self.assertFalse(
            actual.equals(
                nvutils.cell4_1_get_candidates(tickers, 4, num_candidates=4)
            )
        )


# #############################################################################
# Test_cell4_2_get_budget_table
# #############################################################################


class Test_cell4_2_get_budget_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell4_2_get_budget_table()`.
    """

    def test1(self) -> None:
        """
        Test one row per budget, from the run of that budget.
        """
        # Prepare inputs.
        returns = _get_random_returns()
        # Budget -> front points, as in `Test_hypervolume_2d`.
        points = {10: [_B, _C], 20: [_B, _E, _C]}
        calls = []

        def load_fronts(
            name: str,
            train: pd.DataFrame,
            budget: int,
            cost_bps: float,
            seed: int,
            *,
            cache_dir: str,
        ) -> Tuple[str, pd.DataFrame]:
            calls.append((name, budget, cost_bps, seed, cache_dir))
            _ = train
            front = pd.DataFrame(
                points[budget], columns=["volatility", "net_return"]
            )
            return f"history {budget}", front

        # Prepare outputs.
        # - [B, C]: 0.0341 * 0.1725 + 0.2689 * 0.2189 = 0.06474446
        # - [B, E, C]: 0.0030 * 0.1725 + 0.0311 * 0.2200 + 0.2689 * 0.2200 =
        #   0.0665175, since C's return is below E's
        expected = """
                front_size  hypervolume  min_volatility  max_volatility  max_net_return
        budget
        10               2     0.064744          0.0970          0.1311          0.1189
        20               3     0.066518          0.0970          0.1311          0.1200
        """
        # Run test.
        with umock.patch.object(
            nvutils, "load_or_run_fronts", side_effect=load_fronts
        ):
            table, runs = nvutils.cell4_2_get_budget_table(
                returns,
                [10, 20],
                name="RandomSearch",
                cost_bps=25.0,
                seed=3,
                cache_dir="cache",
            )
        # Check outputs.
        self.assert_equal(
            table.to_string(
                formatters={
                    "hypervolume": "{:.6f}".format,
                    "min_volatility": "{:.4f}".format,
                    "max_volatility": "{:.4f}".format,
                    "max_net_return": "{:.4f}".format,
                }
            ),
            expected,
            dedent=True,
            fuzzy_match=True,
        )
        self.assertEqual(
            calls,
            [
                ("RandomSearch", 10, 25.0, 3, "cache"),
                ("RandomSearch", 20, 25.0, 3, "cache"),
            ],
        )
        self.assertEqual(runs[20][0], "history 20")


# #############################################################################
# Test_cell4_2_plot_candidates
# #############################################################################


class Test_cell4_2_plot_candidates(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell4_2_plot_candidates()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test the gray candidates, the front by frequency, and the labels.
        """
        # Prepare inputs.
        history = pd.DataFrame(
            {"volatility": [0.10, 0.20, 0.15], "net_return": [0.05, 0.09, 0.04]}
        )
        front = pd.DataFrame(
            {
                "volatility": [0.10, 0.20],
                "net_return": [0.05, 0.09],
                "rebal": ["annual", "monthly"],
            }
        )
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell4_2_plot_candidates(history, front, 2023)
        # Check outputs.
        ax = plt.gca()
        gray, monthly, quarterly, annual = ax.collections
        np.testing.assert_allclose(gray.get_offsets(), history.to_numpy())
        np.testing.assert_allclose(monthly.get_offsets(), [[0.20, 0.09]])
        self.assertEqual(len(quarterly.get_offsets()), 0)
        np.testing.assert_allclose(annual.get_offsets(), [[0.10, 0.05]])
        self.assertEqual(
            [text.get_text() for text in ax.get_legend().get_texts()],
            [
                "3 evaluated candidates",
                "front, monthly (1 point)",
                "front, quarterly (0 points)",
                "front, annual (1 point)",
            ],
        )
        self.assertEqual(
            ax.get_title(),
            "Training window 2018-2022: 2 of 3 candidates are on the front",
        )


# #############################################################################
# Test_cell4_3_get_hypervolume_table
# #############################################################################


class Test_cell4_3_get_hypervolume_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell4_3_get_hypervolume_table()`.
    """

    def test1(self) -> None:
        """
        Test one hypervolume per fold and optimizer, from the cached fronts.
        """
        # Prepare inputs.
        # With 1 training year, the test years are 2011 and 2012.
        returns, _ = _get_walk_forward_inputs()
        # (optimizer, last training year) -> front points.
        points = {
            ("NGOpt", 2010): [_B, _E],
            ("RandomSearch", 2010): [_C],
            ("NGOpt", 2011): [_B],
            ("RandomSearch", 2011): [_B, _C],
        }
        calls = []

        def load_fronts(
            name: str,
            train: pd.DataFrame,
            budget: int,
            cost_bps: float,
            seed: int,
            *,
            objective: str,
            cache_dir: str,
        ) -> Tuple[None, pd.DataFrame]:
            # Record the run each fold asks for.
            years = sorted(set(train.index.year))
            calls.append(
                (name, years, budget, cost_bps, seed, objective, cache_dir)
            )
            front = pd.DataFrame(
                points[(name, years[-1])], columns=["volatility", "net_return"]
            )
            return None, front

        # Prepare outputs.
        # Strip by strip, up to `REFERENCE_LOSSES` = [0.40, 0.10]:
        # - [B, E]: 0.0030 * 0.1725 + 0.3000 * 0.2200 = 0.0665175
        # - [C]: 0.2689 * 0.2189 = 0.05886221
        # - [B]: 0.3030 * 0.1725 = 0.0522675
        # - [B, C]: 0.0341 * 0.1725 + 0.2689 * 0.2189 = 0.06474446
        expected = """
                        NGOpt  RandomSearch
        test_year
        2011       0.06651750    0.05886221
        2012       0.05226750    0.06474446
        """
        # Run test.
        with umock.patch.object(
            nvutils, "load_or_run_fronts", side_effect=load_fronts
        ):
            actual = nvutils.cell4_3_get_hypervolume_table(
                returns,
                ["NGOpt", "RandomSearch"],
                budget=7,
                cost_bps=25.0,
                seed=3,
                num_train_years=1,
                cache_dir="cache",
            )
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.8f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )
        # Each fold loads its own training year, with every run setting.
        self.assertEqual(
            calls,
            [
                ("NGOpt", [2010], 7, 25.0, 3, "volatility", "cache"),
                ("RandomSearch", [2010], 7, 25.0, 3, "volatility", "cache"),
                ("NGOpt", [2011], 7, 25.0, 3, "volatility", "cache"),
                ("RandomSearch", [2011], 7, 25.0, 3, "volatility", "cache"),
            ],
        )

    def test2(self) -> None:
        """
        Test CVaR fronts, measured in their own units from their own corner.
        """
        # Prepare inputs.
        returns, _ = _get_walk_forward_inputs()
        # Optimizer name -> front points as (daily CVaR, net return), the same
        # in both folds.
        points = {
            "NGOpt": [(0.012, 0.08), (0.020, 0.11)],
            "RandomSearch": [(0.015, 0.09)],
        }
        objectives = []

        def load_fronts(
            name: str,
            train: pd.DataFrame,
            budget: int,
            cost_bps: float,
            seed: int,
            *,
            objective: str,
            cache_dir: str,
        ) -> Tuple[None, pd.DataFrame]:
            _ = train, budget, cost_bps, seed, cache_dir
            objectives.append(objective)
            front = pd.DataFrame(points[name], columns=["cvar", "net_return"])
            return None, front

        # Prepare outputs.
        # Strip by strip, up to [0.06, 0.10]:
        # - NGOpt: 0.008 * 0.18 + 0.040 * 0.21 = 0.00984
        # - RandomSearch: 0.045 * 0.19 = 0.00855
        expected = """
                        NGOpt  RandomSearch
        test_year
        2011       0.00984000    0.00855000
        2012       0.00984000    0.00855000
        """
        # Run test.
        with umock.patch.object(
            nvutils, "load_or_run_fronts", side_effect=load_fronts
        ):
            actual = nvutils.cell4_3_get_hypervolume_table(
                returns,
                ["NGOpt", "RandomSearch"],
                num_train_years=1,
                objective="cvar",
            )
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.8f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )
        self.assertEqual(objectives, ["cvar"] * 4)


# #############################################################################
# Test_cell4_3_plot_fronts
# #############################################################################


def _get_polygon_area(area: Any) -> float:
    """
    Compute the area that `fill_between()` shaded, by the shoelace formula.
    """
    x, y = area.get_paths()[0].vertices.T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class Test_cell4_3_plot_fronts(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell4_3_plot_fronts()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test the points, the shaded areas, the zoom, and the gap bars.
        """
        # Prepare inputs.
        # NGOpt's rows are out of volatility order, and C dominates A.
        columns = ["volatility", "net_return"]
        fronts = {
            "NGOpt": pd.DataFrame([_C, _B, _A], columns=columns),
            "RandomSearch": pd.DataFrame([_E, _B], columns=columns),
        }
        # Gaps of +25%, -20%, and +10%: a mean of 5%, unlike the median.
        hypervolumes = pd.DataFrame(
            {
                "NGOpt": [0.080, 0.060, 0.066],
                "RandomSearch": [0.064, 0.075, 0.060],
            },
            index=pd.Index([2011, 2012, 2013], name="test_year"),
        )
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell4_3_plot_fronts(
                fronts, hypervolumes, 2012, num_train_years=2
            )
        # Check outputs.
        ax_front, ax_gap = plt.gcf().axes
        ng_points, ng_area, rs_points, rs_area = ax_front.collections
        np.testing.assert_allclose(ng_points.get_offsets(), [_C, _B, _A])
        np.testing.assert_allclose(rs_points.get_offsets(), [_E, _B])
        # Each shaded area is the front's hypervolume, as in
        # `Test_hypervolume_2d`: [B, C] and [B, E].
        self.assertAlmostEqual(_get_polygon_area(ng_area), 0.06474446)
        self.assertAlmostEqual(_get_polygon_area(rs_area), 0.0665175)
        labels = [text.get_text() for text in ax_front.get_legend().get_texts()]
        self.assertEqual(
            labels,
            [
                "NGOpt: 3 points, hypervolume 0.0647",
                "RandomSearch: 2 points, hypervolume 0.0665",
            ],
        )
        # The axes zoom on the points, from volatility 0.0970 to 0.1536 and
        # net return 0.0725 to 0.1200, with a margin of 0.005.
        np.testing.assert_allclose(ax_front.get_xlim(), [0.092, 0.1586])
        np.testing.assert_allclose(ax_front.get_ylim(), [0.0675, 0.125])
        self.assertTrue(
            ax_front.get_title().startswith(
                "Training window 2010-2011: NGOpt vs RandomSearch"
            )
        )
        # One bar per fold, with `test_year` highlighted.
        heights = [bar.get_height() for bar in ax_gap.patches]
        np.testing.assert_allclose(heights, [0.25, -0.20, 0.10])
        colors = [mcolors.to_hex(bar.get_facecolor()) for bar in ax_gap.patches]
        self.assertEqual(
            colors,
            [
                mcolors.to_hex("lightsteelblue"),
                mcolors.to_hex("tab:blue"),
                mcolors.to_hex("lightsteelblue"),
            ],
        )
        mean_line = ax_gap.lines[1]
        np.testing.assert_allclose(mean_line.get_ydata(), [0.05, 0.05])
        self.assertEqual(mean_line.get_label(), "mean 5.0%")
        self.assertTrue(
            ax_gap.get_title().endswith("(NGOpt larger in 2 of 3 folds)")
        )


# #############################################################################
# Test_cell4_4_plot_frontier_gap
# #############################################################################


class Test_cell4_4_plot_frontier_gap(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell4_4_plot_frontier_gap()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test that the plot shows returns before costs, and the largest gap.
        """
        # Prepare inputs.
        returns = _get_frontier_returns()
        frontier = nvutils.get_efficient_frontier(returns, max_weight=1.0)
        # 100% C is 4 points below the curve, and 50/50 is on it.
        front = pd.DataFrame(
            {
                "volatility": [0.1 * np.sqrt(0.5), 0.1],
                "net_return": [-1.0, -1.0],
                "C": [0.5, 1.0],
                "D": [0.5, 0.0],
            }
        )
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell4_4_plot_frontier_gap(
                {"NGOpt": front}, frontier, returns
            )
        # Check outputs.
        ax = plt.gcf().axes[0]
        points, gap_line = ax.collections
        np.testing.assert_allclose(
            points.get_offsets(), [[0.1 * np.sqrt(0.5), 0.04], [0.1, 0.02]]
        )
        np.testing.assert_allclose(
            gap_line.get_segments(), [[[0.1, 0.02], [0.1, 0.06]]], atol=1e-6
        )
        self.assertEqual(
            points.get_label(), "NGOpt (gap: mean 2.00, max 4.00 points)"
        )


# #############################################################################
# Test_cell5_1_plot_selection
# #############################################################################


class Test_cell5_1_plot_selection(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell5_1_plot_selection()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test the Sharpe colors, the T-bill, the pick's star, and the bars.
        """
        # Prepare inputs.
        returns = _get_sharpe_returns()
        front = _get_one_asset_front()
        rf_train = 0.504
        pick = nvutils.select_max_sharpe(front, returns, rf_train)
        # Reversed, so the colors must be matched to the points by label.
        sharpes = nvutils.get_train_sharpes(front, returns, rf_train).iloc[::-1]
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell5_1_plot_selection(
                front, sharpes, pick, rf_train, ["B", "C", "A"]
            )
        # Check outputs.
        ax_front, ax_weights = plt.gcf().axes[:2]
        points, tbill, star = ax_front.collections
        # The Sharpes of `Test_get_train_sharpes.test1`, in the front's order.
        np.testing.assert_allclose(
            points.get_array(), [8.418729, 9.821851, 9.354143], atol=1e-6
        )
        np.testing.assert_allclose(tbill.get_offsets(), [[0.0, 0.504]])
        # B is picked; its star sits at its (decoy) volatility and net return.
        np.testing.assert_allclose(star.get_offsets(), [[0.4, -0.5]])
        # The bars follow the order of `tickers`: B, C, A.
        heights = [bar.get_height() for bar in ax_weights.patches]
        self.assertEqual(heights, [1.0, 0.0, 0.0])
        self.assertEqual(
            ax_weights.get_title(), "Weights of the pick (quarterly rebalancing)"
        )
        cap_line = ax_weights.lines[0]
        self.assertEqual(list(cap_line.get_ydata()), [0.4, 0.4])


# #############################################################################
# Test_cell5_2_plot_sharpe_by_year
# #############################################################################


class Test_cell5_2_plot_sharpe_by_year(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell5_2_plot_sharpe_by_year()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test one bar per strategy and year, and the means in the legend.
        """
        # Prepare inputs.
        columns = pd.MultiIndex.from_product(
            [["sharpe", "turnover"], ["NGOpt", "equal_weight"]],
            names=["metric", "strategy"],
        )
        # NGOpt's mean, 1.0, differs from its median, 0.0.
        metrics = pd.DataFrame(
            [[3.0, -0.5, 9.0, 9.0], [0.0, 1.5, 9.0, 9.0], [0.0, 0.5, 9.0, 9.0]],
            index=pd.Index([2011, 2012, 2013], name="test_year"),
            columns=columns,
        )
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell5_2_plot_sharpe_by_year(metrics)
        # Check outputs.
        ax = plt.gcf().axes[0]
        # Bars come strategy by strategy: NGOpt in 2011-2013, then equal
        # weight; the turnover column is not drawn.
        heights = [bar.get_height() for bar in ax.patches]
        self.assertEqual(heights, [3.0, 0.0, 0.0, -0.5, 1.5, 0.5])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        self.assertEqual(
            labels, ["NGOpt (mean 1.00)", "equal_weight (mean 0.50)"]
        )


# #############################################################################
# Test_cell5_3_get_path_table
# #############################################################################


def _get_path_daily() -> Dict[str, pd.DataFrame]:
    """
    Build the chained daily returns of two strategies over 504 business days.

    The days run from 2011-07-01 into 2013, flat except for these moves:
    - A: +10% on 2011-07-01, -20% on 2011-07-04, +30% on 2011-07-05, +20% on
      2012-01-02, -30% on 2013-01-02, and +50% on 2013-03-01
    - B: -10% on 2011-07-01, +5% on 2011-07-04, -20% on 2012-01-02, and +26%
      on 2013-01-02
    """
    dates = pd.bdate_range("2011-07-01", periods=504, name="Date")
    moves = {
        "A": {
            "2011-07-01": 0.10,
            "2011-07-04": -0.20,
            "2011-07-05": 0.30,
            "2012-01-02": 0.20,
            "2013-01-02": -0.30,
            "2013-03-01": 0.50,
        },
        "B": {
            "2011-07-01": -0.10,
            "2011-07-04": 0.05,
            "2012-01-02": -0.20,
            "2013-01-02": 0.26,
        },
    }
    oos_daily = {}
    for name, returns in moves.items():
        net = pd.Series(0.0, index=dates)
        for date, value in returns.items():
            net.loc[date] = value
        oos_daily[name] = pd.DataFrame({"net": net, "turnover": 0.0})
    return oos_daily


class Test_cell5_3_get_path_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell5_3_get_path_table()`.
    """

    def test1(self) -> None:
        """
        Test the growth and the worst drawdown of each whole path.
        """
        # Prepare inputs.
        oos_daily = _get_path_daily()
        # Prepare outputs.
        # 504 days are 2 years. A's wealth is 1.10, 0.88, 1.144 in 2011,
        # 1.3728 from 2012-01-02, 0.96096 on 2013-01-02, then 1.44144:
        # - CAGR sqrt(1.44144) - 1 = 0.200600; yearly returns 0.144, 0.20,
        #   0.7 * 1.5 - 1 = 0.05, with a mean of 0.131333
        # - The worst fall is from 1.3728 to 0.96096, -30%, not the 2011 fall
        #   of -20% to the lowest wealth, 0.88; 1.44144 is back above 1.3728
        # B's wealth is 0.90, 0.945, then 0.756 from 2012-01-02, and 0.95256
        # from 2013-01-02:
        # - CAGR sqrt(0.95256) - 1 = -0.024008; yearly returns -0.055, -0.20,
        #   0.26, with a mean of 0.001667
        # - The worst fall is from the starting 1 to 0.756, -24.4%, so there
        #   is no peak date; 0.95256 is above 0.945, but never back at 1
        expected = """
                  total_return      cagr  mean_yearly_return  max_drawdown  peak_date trough_date recovery_date
        strategy
        A             0.441440  0.200600            0.131333     -0.300000 2012-01-02  2013-01-02    2013-03-01
        B            -0.047440 -0.024008            0.001667     -0.244000        NaT  2012-01-02           NaT
        """
        # Run test.
        actual = nvutils.cell5_3_get_path_table(oos_daily)
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell5_3_plot_cumulative_returns
# #############################################################################


class Test_cell5_3_plot_cumulative_returns(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell5_3_plot_cumulative_returns()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test the wealth on a log scale, the drawdowns, and the worst troughs.
        """
        # Prepare inputs.
        oos_daily = _get_path_daily()
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell5_3_plot_cumulative_returns(oos_daily)
        # Check outputs.
        ax_wealth, ax_drawdown = plt.gcf().axes
        self.assertEqual(ax_wealth.get_yscale(), "log")
        # The wealth of `Test_cell5_3_get_path_table`: on 2011-07-04 (the
        # second day) and at the end.
        wealth_a, wealth_b = ax_wealth.get_lines()[:2]
        np.testing.assert_allclose(
            wealth_a.get_ydata()[[1, -1]], [0.88, 1.44144]
        )
        np.testing.assert_allclose(
            wealth_b.get_ydata()[[1, -1]], [0.945, 0.95256]
        )
        labels = [text.get_text() for text in ax_wealth.get_legend().get_texts()]
        self.assertEqual(
            labels, ["A: $1.44, 20.1% a year", "B: $0.95, -2.4% a year"]
        )
        self.assertEqual(ax_wealth.yaxis.get_major_formatter()(1.5, 0), "$1.5")
        self.assertTrue(
            ax_wealth.get_title().startswith(
                "Growth of $1 over the test years 2011-2013"
            )
        )
        # Each drawdown line has its strategy's color, and a dot at its worst.
        drawdown_a, drawdown_b = ax_drawdown.get_lines()
        self.assertAlmostEqual(min(drawdown_a.get_ydata()), -0.30)
        self.assertAlmostEqual(min(drawdown_b.get_ydata()), -0.244)
        for wealth_line, drawdown_line in [
            (wealth_a, drawdown_a),
            (wealth_b, drawdown_b),
        ]:
            self.assertEqual(wealth_line.get_color(), drawdown_line.get_color())
        trough_a, trough_b = ax_drawdown.collections
        np.testing.assert_allclose(
            trough_a.get_offsets(),
            [[mdates.date2num(pd.Timestamp("2013-01-02")), -0.30]],
        )
        np.testing.assert_allclose(
            trough_b.get_offsets(),
            [[mdates.date2num(pd.Timestamp("2012-01-02")), -0.244]],
        )


# #############################################################################
# Test_cell5_4_get_annual_reset
# #############################################################################


class Test_cell5_4_get_annual_reset(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell5_4_get_annual_reset()`.
    """

    def test1(self) -> None:
        """
        Test that 60/40 trades back to its weights on the first day of 2012.
        """
        # Prepare inputs.
        returns, rf_monthly = _get_passive_inputs()
        # IEF loses 50% instead of gaining it, so the path's worst fall spans
        # both test years.
        returns.loc["2011-02-01", "IEF"] = -0.5
        # Prepare outputs.
        # 2011 starts at 60/40: +60% (SPY doubles), then -12.5% (IEF loses 50%
        # on 1/4 of the money), 1.4 in all, with 6/7 in SPY. On 2012-01-03,
        # trading back to 60/40 is a turnover of 2 * (6/7 - 0.6) = 18/35, which
        # costs 25 bps * 18/35 = 0.001286, and SPY halves: -30.1286%.
        # - Final wealth 1.4 * 0.698714 = 0.9782; mean yearly return
        #   (0.4 - 0.301286) / 2
        # - Sharpe at the T-bill rate 0.012: 7.352818 in 2011 and -11.228520
        #   in 2012, from the mean and sample std of the two days
        # - Yearly drawdowns -0.125 and -0.301286; the whole path falls from
        #   1.6 to 0.9782, -0.388625, deeper than either year
        # - Turnover 0 and 18/35
        expected = """
        final_wealth         0.978200
        mean_return          0.049357
        mean_sharpe         -1.937851
        mean_max_drawdown   -0.213143
        worst_drawdown      -0.388625
        turnover             0.257143
        """
        # Run test.
        actual = nvutils.cell5_4_get_annual_reset(
            returns, rf_monthly, cost_bps=25.0, num_train_years=1
        )
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell6_1_get_robustness_table
# #############################################################################


def _get_robustness_sweep() -> pd.DataFrame:
    """
    Build a sweep of 2 costs and 2 test years, as `run_robustness_sweep()`.

    The baseline `equal_weight` has no seed and comes first, though it sorts
    after the optimizers; `NGOpt` and `RandomSearch` have seeds 0 and 1.
    """
    # (cost, seed, strategy, Sharpe in 2011 and 2012, turnover in 2011 and
    # 2012).
    runs = [
        (0.0, None, "equal_weight", [0.3, 0.7], [0.2, 0.4]),
        (0.0, 0, "NGOpt", [1.0, 2.0], [0.5, 0.7]),
        (0.0, 0, "RandomSearch", [0.4, 0.8], [0.1, 0.1]),
        (0.0, 1, "NGOpt", [0.5, 1.5], [0.1, 0.3]),
        (0.0, 1, "RandomSearch", [0.7, 0.2], [0.1, 0.1]),
        (20.0, None, "equal_weight", [0.2, 0.6], [0.2, 0.4]),
        (20.0, 0, "NGOpt", [0.9, 1.9], [0.4, 0.6]),
        (20.0, 0, "RandomSearch", [0.3, 0.7], [0.1, 0.1]),
        (20.0, 1, "NGOpt", [0.6, 1.0], [0.0, 0.4]),
        (20.0, 1, "RandomSearch", [0.2, 0.1], [0.1, 0.1]),
    ]
    rows = []
    for cost_bps, seed, strategy, sharpes, turnovers in runs:
        for test_year, sharpe, turnover in zip([2011, 2012], sharpes, turnovers):
            rows.append(
                {
                    "cost_bps": cost_bps,
                    "seed": seed,
                    "strategy": strategy,
                    "test_year": test_year,
                    "sharpe": sharpe,
                    "turnover": turnover,
                }
            )
    sweep = pd.DataFrame(rows)
    sweep["seed"] = sweep["seed"].astype("Int64")
    return sweep


class Test_cell6_1_get_robustness_table(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell6_1_get_robustness_table()`.
    """

    def helper(self, metric: str, expected: str) -> None:
        # Prepare inputs.
        sweep = _get_robustness_sweep()
        # Run test.
        actual = nvutils.cell6_1_get_robustness_table(sweep, metric=metric)
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )

    def test1(self) -> None:
        """
        Test the mean over the years of each seed, then across the seeds.
        """
        # NGOpt at 0 bps: seed 0 averages (1.0 + 2.0) / 2 = 1.5 and seed 1
        # (0.5 + 1.5) / 2 = 1.0, so the mean is 1.25 and the std (n - 1)
        # |1.5 - 1.0| / sqrt(2) = 0.353553, not the 0.645497 of the 4 yearly
        # values. At 20 bps: 1.4 and 0.8 give 1.1 and 0.6 / sqrt(2) =
        # 0.424264. RandomSearch: 0.6 and 0.45, then 0.5 and 0.15. The
        # baseline has 1 run, so no std.
        expected = """
                                   mean      std  num_seeds
        cost_bps strategy
        0.0      equal_weight  0.500000      NaN          1
                 NGOpt         1.250000 0.353553          2
                 RandomSearch  0.525000 0.106066          2
        20.0     equal_weight  0.400000      NaN          1
                 NGOpt         1.100000 0.424264          2
                 RandomSearch  0.325000 0.247487          2
        """
        self.helper("sharpe", expected)

    def test2(self) -> None:
        """
        Test another metric: turnover.
        """
        # NGOpt at 20 bps: 0.5 and 0.2 give 0.35 and 0.3 / sqrt(2) = 0.212132.
        expected = """
                                   mean      std  num_seeds
        cost_bps strategy
        0.0      equal_weight  0.300000      NaN          1
                 NGOpt         0.400000 0.282843          2
                 RandomSearch  0.100000 0.000000          2
        20.0     equal_weight  0.300000      NaN          1
                 NGOpt         0.350000 0.212132          2
                 RandomSearch  0.100000 0.000000          2
        """
        self.helper("turnover", expected)

    def test3(self) -> None:
        """
        Test that a metric outside `OOS_METRICS` raises an error.
        """
        # Prepare inputs.
        sweep = _get_robustness_sweep()
        sweep["volatility"] = 0.1
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.cell6_1_get_robustness_table(sweep, metric="volatility")


# #############################################################################
# Test_cell6_1_plot_sharpe_vs_cost
# #############################################################################


class Test_cell6_1_plot_sharpe_vs_cost(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell6_1_plot_sharpe_vs_cost()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test the error bars, seed dots, and baseline line of each strategy.
        """
        # Prepare inputs.
        sweep = _get_robustness_sweep()
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell6_1_plot_sharpe_vs_cost(sweep)
        # Check outputs.
        ax = plt.gcf().axes[0]
        # The seeded strategies come first, 0.8 bps apart around each cost,
        # at the means of `Test_cell6_1_get_robustness_table`.
        ngopt, random_search = ax.containers
        np.testing.assert_allclose(
            ngopt.lines[0].get_xydata(), [[-0.4, 1.25], [19.6, 1.1]]
        )
        np.testing.assert_allclose(
            random_search.lines[0].get_xydata(), [[0.4, 0.525], [20.4, 0.325]]
        )
        # Each bar spans the mean +- 1 std across seeds.
        np.testing.assert_allclose(
            ngopt.lines[2][0].get_segments(),
            [
                [[-0.4, 1.25 - 0.353553], [-0.4, 1.25 + 0.353553]],
                [[19.6, 1.1 - 0.424264], [19.6, 1.1 + 0.424264]],
            ],
            atol=1e-6,
        )
        # One dot per seed and cost, in its strategy's color.
        dots = [
            collection
            for collection in ax.collections
            if isinstance(collection, mcollections.PathCollection)
        ]
        np.testing.assert_allclose(
            dots[0].get_offsets(),
            [[-0.4, 1.5], [-0.4, 1.0], [19.6, 1.4], [19.6, 0.8]],
        )
        np.testing.assert_allclose(
            dots[0].get_facecolor()[0][:3],
            mcolors.to_rgb(ngopt.lines[0].get_color()),
        )
        # The baseline is a line through its means.
        (baseline,) = [
            line
            for line in ax.get_lines()
            if line.get_label() == "equal_weight (no seed)"
        ]
        np.testing.assert_allclose(
            baseline.get_xydata(), [[0.0, 0.5], [20.0, 0.4]]
        )
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        self.assertEqual(
            labels,
            [
                "NGOpt: mean ± std over 2 seeds",
                "RandomSearch: mean ± std over 2 seeds",
                "equal_weight (no seed)",
            ],
        )
        self.assertEqual(list(ax.get_xticks()), [0.0, 20.0])
        self.assertIn("over the 2 test years", ax.get_title())


# #############################################################################
# Test_cell6_1_get_paired_lead
# #############################################################################


class Test_cell6_1_get_paired_lead(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell6_1_get_paired_lead()`.
    """

    def helper(self, strategy: str, expected: str) -> None:
        # Prepare inputs.
        sweep = _get_robustness_sweep()
        # Run test.
        actual = nvutils.cell6_1_get_paired_lead(sweep, strategy, "equal_weight")
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.6f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )

    def test1(self) -> None:
        """
        Test a strategy ahead in both years, averaged over its seeds.
        """
        # NGOpt at 0 bps averages its seeds to (1.0 + 0.5) / 2 = 0.75 in 2011
        # and (2.0 + 1.5) / 2 = 1.75 in 2012; minus equal weight's [0.3, 0.7],
        # the lead is [0.45, 1.05]: mean 0.75, std 0.6 / sqrt(2) = 0.424264,
        # and standard error 0.424264 / sqrt(2) = 0.3. At 20 bps: [0.75, 1.45]
        # minus [0.2, 0.6] is [0.55, 0.85].
        expected = """
                      lead      std       se  years_ahead  num_years
        cost_bps
        0.0       0.750000 0.424264 0.300000            2          2
        20.0      0.700000 0.212132 0.150000            2          2
        """
        self.helper("NGOpt", expected)

    def test2(self) -> None:
        """
        Test a strategy ahead in one year and behind in the other.
        """
        # RandomSearch at 0 bps: [0.55, 0.5] minus [0.3, 0.7] is [0.25, -0.2];
        # at 20 bps: [0.25, 0.4] minus [0.2, 0.6] is [0.05, -0.2].
        expected = """
                       lead      std       se  years_ahead  num_years
        cost_bps
        0.0        0.025000 0.318198 0.225000            1          2
        20.0      -0.075000 0.176777 0.125000            1          2
        """
        self.helper("RandomSearch", expected)


# #############################################################################
# Test_cell6_1_get_hypervolume_wins
# #############################################################################


class Test_cell6_1_get_hypervolume_wins(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell6_1_get_hypervolume_wins()`.
    """

    def test1(self) -> None:
        """
        Test the wins and gaps of the first optimizer, per cost and seed.
        """
        # Prepare inputs.
        returns, _ = _get_walk_forward_inputs()
        # (cost, seed) -> hypervolumes in 2011 and 2012.
        hypervolumes = {
            (0.0, 0): {"NGOpt": [0.06, 0.05], "RandomSearch": [0.05, 0.05]},
            (0.0, 3): {"NGOpt": [0.045, 0.05], "RandomSearch": [0.05, 0.04]},
            (25.0, 0): {"NGOpt": [0.06, 0.066], "RandomSearch": [0.04, 0.06]},
            (25.0, 3): {"NGOpt": [0.04, 0.03], "RandomSearch": [0.05, 0.06]},
        }
        calls = []

        def get_table(
            data: pd.DataFrame,
            names: List[str],
            *,
            budget: int,
            cost_bps: float,
            seed: int,
            num_train_years: int,
            cache_dir: str,
        ) -> pd.DataFrame:
            # Record the runs each (cost, seed) asks for.
            _ = data
            calls.append(
                (names, budget, cost_bps, seed, num_train_years, cache_dir)
            )
            table = pd.DataFrame(
                hypervolumes[(cost_bps, seed)],
                index=pd.Index([2011, 2012], name="test_year"),
            )
            return table[names]

        # Prepare outputs.
        # NGOpt over RandomSearch, minus 1:
        # - 0 bps, seed 0: [0.2, 0.0]; a tie is not a win
        # - 0 bps, seed 3: [-0.1, 0.25]
        # - 25 bps, seed 0: [0.5, 0.1]
        # - 25 bps, seed 3: [-0.2, -0.5]
        expected = """
           cost_bps  seed  num_folds  num_wins  min_gap  min_gap_year  mean_gap
        0       0.0     0          2         1   0.0000          2012    0.1000
        1       0.0     3          2         1  -0.1000          2011    0.0750
        2      25.0     0          2         2   0.1000          2012    0.3000
        3      25.0     3          2         0  -0.5000          2012   -0.3500
        """
        # Run test.
        with umock.patch.object(
            nvutils, "cell4_3_get_hypervolume_table", side_effect=get_table
        ):
            actual = nvutils.cell6_1_get_hypervolume_wins(
                returns,
                [0, 3],
                [0.0, 25.0],
                budget=7,
                num_train_years=1,
                cache_dir="cache",
            )
        # Check outputs.
        self.assert_equal(
            actual.to_string(
                float_format="{:.4f}".format,
                formatters={"cost_bps": "{:.1f}".format},
            ),
            expected,
            dedent=True,
            fuzzy_match=True,
        )
        self.assertEqual(
            calls,
            [
                (["NGOpt", "RandomSearch"], 7, cost_bps, seed, 1, "cache")
                for cost_bps in [0.0, 25.0]
                for seed in [0, 3]
            ],
        )

    def test2(self) -> None:
        """
        Test that other than two optimizers raises an error.
        """
        # Prepare inputs.
        returns, _ = _get_walk_forward_inputs()
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            nvutils.cell6_1_get_hypervolume_wins(
                returns, [0], [10.0], names=("NGOpt",)
            )


# #############################################################################
# Test_cell6_2_plot_weight_sensitivity
# #############################################################################


def _get_toy_sensitivity(
    weight_up_a: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the tables of `get_weight_sensitivity()` and `get_weight_gradients()`.

    :param weight_up_a: A's weight after its nudge up
    """
    index = pd.Index(["A", "B", "C"])
    sensitivity = pd.DataFrame(
        {
            "weight": [0.38, 0.30, 0.32],
            "weight_up": [weight_up_a, 0.33, 0.35],
            "d_vol_up": [0.001, -0.002, 0.003],
            "d_return_up": [-0.0005, 0.0015, 0.0025],
            "weight_down": [0.35, 0.27, 0.29],
            "d_vol_down": [-0.0012, 0.0021, -0.0031],
            "d_return_down": [0.0004, -0.0016, -0.0024],
        },
        index=index,
    )
    gradients = pd.DataFrame({"d_sharpe": [0.2, -0.1, -0.5]}, index=index)
    return sensitivity, gradients


class Test_cell6_2_plot_weight_sensitivity(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell6_2_plot_weight_sensitivity()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test the bars in points, the hatch above the cap, and the labels.
        """
        # Prepare inputs.
        # A's nudge up reaches 41%, above the 40% cap.
        sensitivity, gradients = _get_toy_sensitivity(0.41)
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell6_2_plot_weight_sensitivity(sensitivity, gradients)
        # Check outputs.
        fig = plt.gcf()
        ax_vol, ax_return, ax_sharpe = fig.axes
        # The up bars come first, then the down bars, in points.
        np.testing.assert_allclose(
            [bar.get_width() for bar in ax_vol.patches],
            [0.1, -0.2, 0.3, -0.12, 0.21, -0.31],
        )
        np.testing.assert_allclose(
            [bar.get_width() for bar in ax_return.patches],
            [-0.05, 0.15, 0.25, 0.04, -0.16, -0.24],
        )
        self.assertEqual(
            [bar.get_hatch() for bar in ax_vol.patches[:3]], ["//", None, None]
        )
        np.testing.assert_allclose(
            [bar.get_width() for bar in ax_sharpe.patches], [0.2, -0.1, -0.5]
        )
        self.assertEqual(
            [label.get_text() for label in ax_vol.get_yticklabels()],
            ["A (38.00%)", "B (30.00%)", "C (32.00%)"],
        )
        self.assertEqual(
            [text.get_text() for text in fig.legends[0].get_texts()],
            [
                "weight up by 5%",
                "weight down by 5% (floored at 0)",
                "weight up, above the 40% cap",
            ],
        )

    def test2(self) -> None:
        """
        Test no hatch and no cap entry when no nudge goes above the cap.
        """
        # Prepare inputs.
        sensitivity, gradients = _get_toy_sensitivity(0.40)
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell6_2_plot_weight_sensitivity(
                sensitivity, gradients, delta=0.1
            )
        # Check outputs.
        fig = plt.gcf()
        self.assertEqual(
            [bar.get_hatch() for bar in fig.axes[0].patches[:3]], [None] * 3
        )
        self.assertEqual(
            [text.get_text() for text in fig.legends[0].get_texts()],
            ["weight up by 10%", "weight down by 10% (floored at 0)"],
        )


# #############################################################################
# Test_cell6_2_plot_monte_carlo
# #############################################################################


class Test_cell6_2_plot_monte_carlo(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell6_2_plot_monte_carlo()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test both panels: the variants by cap, the picks, and the spans.
        """
        # Prepare inputs.
        # Variants 0 and 2 are within the 40% cap; 1 and 3 are over it.
        samples = pd.DataFrame(
            {
                "max_weight": [0.30, 0.45, 0.39, 0.41],
                "train_sharpe": [0.60, 0.61, 0.62, 0.59],
                "test_sharpe": [0.5, 0.2, 0.8, 0.4],
            }
        )
        seed_scores = pd.DataFrame(
            {
                "train_sharpe": [0.605, 0.615, 0.60],
                "test_sharpe": [0.55, 0.7, 0.3],
            },
            index=pd.Index([3, 1, 2], name="seed"),
        )
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell6_2_plot_monte_carlo(samples, seed_scores, 2023)
        # Check outputs.
        fig = plt.gcf()
        ax_equal, ax_zoom = fig.axes
        for ax in (ax_equal, ax_zoom):
            within, over, others, pick = ax.collections
            np.testing.assert_allclose(
                within.get_offsets(), [[0.60, 0.5], [0.62, 0.8]]
            )
            np.testing.assert_allclose(
                over.get_offsets(), [[0.61, 0.2], [0.59, 0.4]]
            )
            np.testing.assert_allclose(
                others.get_offsets(), [[0.615, 0.7], [0.60, 0.3]]
            )
            np.testing.assert_allclose(pick.get_offsets(), [[0.605, 0.55]])
            # The picks are drawn above the variants.
            self.assertGreater(others.get_zorder(), within.get_zorder())
            self.assertGreater(pick.get_zorder(), over.get_zorder())
            self.assertEqual(
                [text.get_text() for text in ax.texts],
                ["seed 3", "seed 1", "seed 2"],
            )
            self.assertEqual(ax.get_xlabel(), "training Sharpe, 2018-2022")
        self.assertEqual(
            [text.get_text() for text in ax_equal.get_legend().get_texts()],
            [
                "2 variants within the 40% cap",
                "2 variants over the 40% cap",
                "picks of the other seeds",
                "the pick varied (seed 3)",
            ],
        )
        self.assertIsNone(ax_zoom.get_legend())
        self.assertTrue(ax_equal.get_shared_y_axes().joined(ax_equal, ax_zoom))
        # Left, both axes span 1.1 times the wider range, the test Sharpe's
        # 0.6, centered on the points: 0.605 and 0.5. Right, the training axis
        # spans [0.59, 0.62] with 5% of 0.03 on each side, and the shared test
        # axis is unchanged.
        np.testing.assert_allclose(ax_equal.get_xlim(), [0.275, 0.935])
        np.testing.assert_allclose(ax_equal.get_ylim(), [0.17, 0.83])
        np.testing.assert_allclose(ax_zoom.get_xlim(), [0.5885, 0.6215])
        np.testing.assert_allclose(ax_zoom.get_ylim(), [0.17, 0.83])
        # The zoom is 0.66 / 0.033 = 20; the correlation of the variants is
        # 0.0045 / sqrt(0.0005 * 0.1875) = 0.46.
        self.assertEqual(
            ax_zoom.get_title(), "Training axis zoomed 20x (correlation +0.46)"
        )
        # The stds (n - 1) of [0.60, 0.61, 0.62, 0.59], sqrt(0.0005 / 3), and
        # of [0.5, 0.2, 0.8, 0.4], sqrt(0.1875 / 3) = 0.25.
        self.assertTrue(
            fig.get_suptitle().endswith("training 0.013, test 0.250"),
            fig.get_suptitle(),
        )


# #############################################################################
# Test_cell7_1_add_other_risk
# #############################################################################


def _get_drift_returns() -> pd.DataFrame:
    """
    Build the two days of `Test_portfolio_losses.test7`.

    A gains 50% on day 1, so a 50/50 portfolio drifts to 60/40. Day 2, the
    first of a month, loses on both assets.
    """
    returns = pd.DataFrame(
        {"A": [0.50, -0.02], "B": [0.0, -0.01]},
        index=pd.DatetimeIndex(["2020-01-31", "2020-02-03"]),
    )
    return returns


class Test_cell7_1_add_other_risk(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_add_other_risk()`.
    """

    def helper(self, risk: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        # Prepare inputs.
        # The risk column of the search holds decoys.
        front = pd.DataFrame(
            {
                risk: [9.0, 8.0],
                "net_return": [0.1, 0.2],
                "rebal": ["monthly", "monthly"],
                "A": [1.0, 0.5],
                "B": [0.0, 0.5],
            }
        )
        before = front.copy()
        # Run test.
        actual = nvutils.cell7_1_add_other_risk(
            front, _get_drift_returns(), cost_bps=100.0
        )
        # Check outputs.
        pd.testing.assert_frame_equal(front, before)
        return before, actual

    def test1(self) -> None:
        """
        Test that a volatility front gains the CVaR of its net returns.
        """
        before, actual = self.helper("volatility")
        # Prepare outputs.
        # 100% A has the worse day -0.02; 50/50 nets -0.017 on day 2, after
        # trading 0.2 back to its target at 1%.
        expected = [0.02, 0.017]
        # Check outputs.
        self.assertEqual(list(actual.columns), [*before.columns, "cvar"])
        np.testing.assert_allclose(actual["cvar"], expected)
        np.testing.assert_allclose(actual["volatility"], [9.0, 8.0])

    def test2(self) -> None:
        """
        Test that a CVaR front gains the volatility of the loss formula.
        """
        before, actual = self.helper("cvar")
        # Prepare outputs.
        # At fixed weights, two days `[a, b]` have a sample volatility of
        # `|a - b| / sqrt(2)`, i.e., `|a - b| * sqrt(126)` a year:
        # - 100% A: 0.52 * 11.224972 = 5.836986
        # - 50/50: [0.25, -0.015], so 0.265 * 11.224972 = 2.974618
        expected = [5.836986, 2.974618]
        # Check outputs.
        self.assertEqual(list(actual.columns), [*before.columns, "volatility"])
        np.testing.assert_allclose(actual["volatility"], expected, rtol=1e-6)


# #############################################################################
# Test_cell7_1_get_selectors
# #############################################################################


class Test_cell7_1_get_selectors(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_get_selectors()`.
    """

    def test1(self) -> None:
        """
        Test one selector per rule, with its objective, ratio, and settings.
        """
        # Prepare inputs.
        calls = []

        def make_selector(*args: Any, **kwargs: Any) -> str:
            calls.append((args, kwargs["objective"], kwargs["ratio"]))
            self.assertEqual(kwargs["cache_dir"], "cache")
            return f"select {len(calls)}"

        # Run test.
        with umock.patch.object(
            nvutils, "make_front_selector", side_effect=make_selector
        ):
            actual = nvutils.cell7_1_get_selectors(
                name="RandomSearch",
                budget=7,
                cost_bps=25.0,
                seed=3,
                cache_dir="cache",
            )
        # Check outputs.
        self.assertEqual(
            actual,
            {
                "volatility front, Sharpe": "select 1",
                "CVaR front, Sharpe": "select 2",
                "CVaR front, CVaR ratio": "select 3",
            },
        )
        settings = ("RandomSearch", 7, 25.0, 3)
        self.assertEqual(
            calls,
            [
                (settings, "volatility", nvutils.sharpe_ratio),
                (settings, "cvar", nvutils.sharpe_ratio),
                (settings, "cvar", nvutils.cvar_ratio),
            ],
        )

    def test2(self) -> None:
        """
        Test that `rules` replaces the rules of Cell 7.1.
        """
        # Prepare inputs.
        calls = []

        def make_selector(*args: Any, **kwargs: Any) -> str:
            _ = args
            calls.append((kwargs["objective"], kwargs["ratio"]))
            return "select"

        # Run test.
        with umock.patch.object(
            nvutils, "make_front_selector", side_effect=make_selector
        ):
            actual = nvutils.cell7_1_get_selectors(rules=nvutils.CELL7_2_RULES)
        # Check outputs.
        self.assertEqual(list(actual), list(nvutils.CELL7_2_RULES))
        self.assertEqual(
            calls,
            [
                ("volatility", nvutils.sharpe_ratio),
                ("drawdown", nvutils.sharpe_ratio),
                ("drawdown", nvutils.calmar_ratio),
            ],
        )


# #############################################################################
# Test_cell7_1_get_fold_picks
# #############################################################################


class Test_cell7_1_get_fold_picks(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_get_fold_picks()`.
    """

    def test1(self) -> None:
        """
        Test both fronts in both risks, and each rule's pick, on X and Y.
        """
        # Prepare inputs.
        returns, front = _get_skew_inputs()
        objectives = []

        def load_fronts(
            name: str,
            train: pd.DataFrame,
            budget: int,
            cost_bps: float,
            seed: int,
            *,
            objective: str,
            cache_dir: str,
        ) -> Tuple[None, pd.DataFrame]:
            self.assertEqual(
                (name, budget, cost_bps, seed, cache_dir),
                ("NGOpt", 7, 0.0, 3, "cache"),
            )
            objectives.append(objective)
            # The search's own risk and return columns are decoys.
            risk = nvutils.OBJECTIVE_COLUMNS[objective][0]
            loaded = front.assign(**{risk: [0.5, 0.6], "net_return": [0.0, 0.0]})
            return None, loaded

        # Run test.
        with umock.patch.object(
            nvutils, "load_or_run_fronts", side_effect=load_fronts
        ):
            fronts, picks = nvutils.cell7_1_get_fold_picks(
                returns,
                0.0,
                budget=7,
                cost_bps=0.0,
                seed=3,
                cache_dir="cache",
            )
        # Check outputs.
        self.assertEqual(objectives, ["volatility", "cvar"])
        # X and Y have CVaRs of 0.011 and 0.009, and yearly volatilities of
        # 0.013 * sqrt(4 / 3) * sqrt(252) = 0.013 * sqrt(336) = 0.238294 and
        # 0.007 * sqrt(252) = 0.111122.
        np.testing.assert_allclose(fronts["volatility"]["cvar"], [0.011, 0.009])
        np.testing.assert_allclose(
            fronts["cvar"]["volatility"], [0.238294, 0.111122], rtol=1e-5
        )
        # The Sharpe picks Y from either front; the CVaR ratio picks X.
        actual = "\n".join(
            f"{label}: {pick.name} {pick.index[-1]} {pick.iloc[-1]:.6f}"
            for label, pick in picks.items()
        )
        expected = """
        volatility front, Sharpe: 1 train_sharpe 3.401680
        CVaR front, Sharpe: 1 train_sharpe 3.401680
        CVaR front, CVaR ratio: 0 train_cvar_ratio 45.818182
        """
        self.assert_equal(actual, expected, dedent=True)


# #############################################################################
# Test_cell7_1_compare_folds
# #############################################################################


class Test_cell7_1_compare_folds(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_compare_folds()`.
    """

    def test1(self) -> None:
        """
        Test the hypervolumes of both fronts by both risks, and the picks.
        """
        # Prepare inputs.
        # With 1 training year, the test years are 2011 and 2012.
        returns, rf_monthly = _get_walk_forward_inputs()
        # Points as (volatility, CVaR, net return).
        fronts = {
            "volatility": pd.DataFrame(
                [(0.10, 0.015, 0.08), (0.20, 0.030, 0.12)],
                columns=["volatility", "cvar", "net_return"],
            ),
            "cvar": pd.DataFrame(
                [(0.12, 0.014, 0.09)],
                columns=["volatility", "cvar", "net_return"],
            ),
        }
        calls = []

        def get_fold_picks(
            train: pd.DataFrame, rf_train: float, **kwargs: Any
        ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.Series]]:
            calls.append((sorted(set(train.index.year)), rf_train, kwargs))
            weight = 0.7 if len(calls) == 1 else 0.4
            picks = {
                label: pd.Series(
                    {"rebal": "annual", "A": weight, "B": 1 - weight}
                )
                for label in nvutils.CELL7_1_RULES
            }
            return fronts, picks

        # Prepare outputs.
        # Up to [0.40, 0.10] by volatility, and [0.06, 0.10] by CVaR:
        # - Volatility front: 0.10 * 0.18 + 0.20 * 0.22 = 0.062, and
        #   0.015 * 0.18 + 0.030 * 0.22 = 0.0093
        # - CVaR front: 0.28 * 0.19 = 0.0532, and 0.046 * 0.19 = 0.00874
        expected = """
                   volatility_front_by_volatility  volatility_front_by_cvar  cvar_front_by_volatility  cvar_front_by_cvar
        test_year
        2011                              0.06200                   0.00930                   0.05320             0.00874
        2012                              0.06200                   0.00930                   0.05320             0.00874
        """
        # Run test.
        with umock.patch.object(
            nvutils, "cell7_1_get_fold_picks", side_effect=get_fold_picks
        ):
            hypervolumes, picks = nvutils.cell7_1_compare_folds(
                returns, rf_monthly, num_train_years=1, cost_bps=25.0
            )
        # Check outputs.
        self.assert_equal(
            hypervolumes.to_string(float_format="{:.5f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )
        # Each fold sees its training year, the yearly T-bill rate of that
        # year, 12 * 0.001 or 12 * 0.002, and the run settings.
        self.assertEqual(
            [(years, kwargs) for years, _, kwargs in calls],
            [([2010], {"cost_bps": 25.0}), ([2011], {"cost_bps": 25.0})],
        )
        np.testing.assert_allclose([rf for _, rf, _ in calls], [0.012, 0.024])
        self.assertEqual(picks.index.names, ["test_year", "rule"])
        self.assertEqual(len(picks), 6)
        self.assertEqual(
            picks.loc[(2012, "CVaR front, CVaR ratio")].tolist(),
            ["annual", 0.4, 0.6],
        )


# #############################################################################
# Test_cell7_1_get_test_cvar
# #############################################################################


class Test_cell7_1_get_test_cvar(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_get_test_cvar()`.
    """

    def test1(self) -> None:
        """
        Test one CVaR per strategy and test year.
        """
        # Prepare inputs.
        index = pd.DatetimeIndex(
            [
                "2011-03-01",
                "2011-03-02",
                "2011-03-03",
                "2012-05-01",
                "2012-05-02",
            ]
        )
        daily = {
            "s1": pd.DataFrame(
                {"net": [0.01, -0.02, 0.005, 0.003, -0.004]}, index=index
            ),
            "s2": pd.DataFrame(
                {"net": [-0.001, 0.002, 0.004, -0.03, 0.01]}, index=index
            ),
        }
        # Prepare outputs.
        # In 3 or 2 days, the 5% quantile falls below the second worst day,
        # so each CVaR is the worst day's loss.
        expected = """
                       s1     s2
        test_year
        2011       0.0200 0.0010
        2012       0.0040 0.0300
        """
        # Run test.
        actual = nvutils.cell7_1_get_test_cvar(daily)
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.4f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell7_1_get_summary
# #############################################################################


class Test_cell7_1_get_summary(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_get_summary()`.
    """

    def test1(self) -> None:
        """
        Test the means over the test years and the final wealth.
        """
        # Prepare inputs.
        # Two test years of two days each; the Sharpe and drawdown columns
        # are given, as `evaluate_out_of_sample()` would compute them.
        index = pd.DatetimeIndex(
            ["2011-03-01", "2011-03-02", "2012-05-01", "2012-05-02"]
        )
        daily = {
            "s1": pd.DataFrame({"net": [0.10, -0.05, 0.02, -0.01]}, index=index),
            "s2": pd.DataFrame({"net": [0.0, 0.0, -0.02, 0.01]}, index=index),
        }
        metrics = pd.DataFrame(
            [[0.5, 1.5, -0.05, -0.01], [1.0, -0.5, -0.01, -0.02]],
            index=pd.Index([2011, 2012], name="test_year"),
            columns=pd.MultiIndex.from_product(
                [["sharpe", "max_drawdown"], ["s1", "s2"]],
                names=["metric", "strategy"],
            ),
        )
        # Prepare outputs.
        # - s1: Sharpe (0.5 + 1.0) / 2; CVaR (0.05 + 0.01) / 2; drawdown
        #   (-0.05 - 0.01) / 2; wealth 1.10 * 0.95 * 1.02 * 0.99 = 1.055241
        # - s2: Sharpe (1.5 - 0.5) / 2; CVaR (0.0 + 0.02) / 2; drawdown
        #   (-0.01 - 0.02) / 2; wealth 0.98 * 1.01 = 0.9898
        expected = """
                  sharpe   cvar  max_drawdown  final_wealth
        strategy
        s1        0.7500 0.0300       -0.0300        1.0552
        s2        0.5000 0.0100       -0.0150        0.9898
        """
        # Run test.
        actual = nvutils.cell7_1_get_summary(metrics, daily)
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.4f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell7_1_get_crash_days
# #############################################################################


class Test_cell7_1_get_crash_days(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_get_crash_days()`.
    """

    def test1(self) -> None:
        """
        Test what each asset does on the two worst days of S.
        """
        # Prepare inputs.
        # With `alpha = 0.75`, the 25% quantile of 5 days sits exactly on S's
        # second worst day, so the tail is days 1 and 3.
        returns = pd.DataFrame(
            {
                "S": [0.004, -0.013, 0.009, -0.006, 0.001],
                "A": [-0.01, 0.02, -0.01, -0.004, -0.01],
                "B": [0.03, -0.01, 0.02, 0.006, -0.02],
            }
        )
        # Prepare outputs.
        # - S: (-0.013 - 0.006) / 2, down on both days
        # - A: (0.02 - 0.004) / 2, down on one of the two
        # - B: (-0.01 + 0.006) / 2, down on one of the two
        expected = """
           mean_return  share_down
        S      -0.0095      1.0000
        A       0.0080      0.5000
        B      -0.0020      0.5000
        """
        # Run test.
        actual = nvutils.cell7_1_get_crash_days(returns, ticker="S", alpha=0.75)
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.4f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell7_1_plot_fronts
# #############################################################################


class Test_cell7_1_plot_fronts(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_1_plot_fronts()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test both fronts by each risk, the picks, and the weight bars.
        """
        # Prepare inputs.
        columns = ["volatility", "cvar", "net_return"]
        fronts = {
            "vol front": pd.DataFrame(
                [(0.10, 0.015, 0.08), (0.20, 0.030, 0.12)], columns=columns
            ),
            "CVaR front": pd.DataFrame([(0.12, 0.014, 0.09)], columns=columns),
        }
        picks = {
            "pick 1": pd.Series(
                {
                    "volatility": 0.20,
                    "cvar": 0.030,
                    "net_return": 0.12,
                    "rebal": "annual",
                    "A": 0.4,
                    "B": 0.6,
                }
            ),
            "pick 2": pd.Series(
                {
                    "volatility": 0.12,
                    "cvar": 0.014,
                    "net_return": 0.09,
                    "rebal": "monthly",
                    "A": 0.35,
                    "B": 0.65,
                }
            ),
        }
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell7_1_plot_fronts(fronts, picks, ["A", "B"], 2023)
        # Check outputs.
        ax_vol, ax_cvar, ax_weights = plt.gcf().axes
        for ax, risk in [(ax_vol, "volatility"), (ax_cvar, "cvar")]:
            front1, front2, pick1, pick2 = ax.collections
            np.testing.assert_allclose(
                front1.get_offsets(), fronts["vol front"][[risk, "net_return"]]
            )
            np.testing.assert_allclose(
                front2.get_offsets(), fronts["CVaR front"][[risk, "net_return"]]
            )
            np.testing.assert_allclose(
                pick1.get_offsets(), [[picks["pick 1"][risk], 0.12]]
            )
            np.testing.assert_allclose(
                pick2.get_offsets(), [[picks["pick 2"][risk], 0.09]]
            )
            self.assertTrue(
                ax.get_title().endswith("(training window 2018-2022)")
            )
        self.assertEqual(
            [text.get_text() for text in ax_vol.get_legend().get_texts()],
            [
                "vol front (2 points)",
                "CVaR front (1 points)",
                "pick 1",
                "pick 2",
            ],
        )
        # One bar per pick and asset, side by side, and the cap line.
        heights = [bar.get_height() for bar in ax_weights.patches]
        np.testing.assert_allclose(heights, [0.4, 0.6, 0.35, 0.65])
        self.assertEqual(
            [text.get_text() for text in ax_weights.get_legend().get_texts()],
            ["40% cap", "pick 1 (annual)", "pick 2 (monthly)"],
        )
        np.testing.assert_allclose(ax_weights.lines[0].get_ydata(), [0.4, 0.4])
        np.testing.assert_allclose(ax_weights.get_ylim(), [0.0, 0.55])


# #############################################################################
# Test_cell7_2_get_fold_picks
# #############################################################################


class Test_cell7_2_get_fold_picks(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_2_get_fold_picks()`.
    """

    def test1(self) -> None:
        """
        Test the drawdown of the two-loss front, and each rule's pick.
        """
        # Prepare inputs.
        returns, front = _get_skew_inputs()
        objectives = []

        def load_fronts(
            name: str,
            train: pd.DataFrame,
            budget: int,
            cost_bps: float,
            seed: int,
            *,
            objective: str,
            cache_dir: str,
        ) -> Tuple[None, pd.DataFrame]:
            _ = name, train, budget, cost_bps, seed, cache_dir
            objectives.append(objective)
            # The loss columns are decoys; the three-loss front lists Y first.
            decoys = {
                column: [0.5, 0.6]
                for column in nvutils.OBJECTIVE_COLUMNS[objective]
            }
            loaded = front.assign(**decoys)
            if objective == "drawdown":
                loaded = loaded.iloc[::-1].reset_index(drop=True)
            return None, loaded

        # Run test.
        with umock.patch.object(
            nvutils, "load_or_run_fronts", side_effect=load_fronts
        ):
            fronts, picks = nvutils.cell7_2_get_fold_picks(
                returns, 0.0, cost_bps=0.0
            )
        # Check outputs.
        self.assertEqual(objectives, ["volatility", "drawdown"])
        # Over 4 days, each asset's deepest fall is its worst day: 0.011 for
        # X and 0.009 for Y.
        np.testing.assert_allclose(
            fronts["volatility"]["max_drawdown"], [-0.011, -0.009]
        )
        # The Sharpe picks Y, row 1 of the two-loss front and row 0 of the
        # three-loss one; the Calmar ratio, 0.504 / 0.011 against
        # 0.378 / 0.009, picks X, row 1 of the three-loss front.
        actual = "\n".join(
            f"{label}: {pick.name} {pick.index[-1]} {pick.iloc[-1]:.6f}"
            for label, pick in picks.items()
        )
        expected = """
        2 losses, Sharpe: 1 train_sharpe 3.401680
        3 losses, Sharpe: 0 train_sharpe 3.401680
        3 losses, Calmar: 1 train_calmar_ratio 45.818182
        """
        self.assert_equal(actual, expected, dedent=True)


# #############################################################################
# Test_cell7_2_compare_folds
# #############################################################################


class Test_cell7_2_compare_folds(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_2_compare_folds()`.
    """

    def test1(self) -> None:
        """
        Test front sizes, three-loss volumes, and the first optimizer's picks.
        """
        # Prepare inputs.
        # With 1 training year, the test years are 2011 and 2012.
        returns, rf_monthly = _get_walk_forward_inputs()
        # The points of `Test_hypervolume.test2`.
        p1, p2 = (0.10, 0.05, -0.20), (0.20, 0.08, -0.40)
        fronts = {
            ("NGOpt", "volatility"): pd.DataFrame(
                {"volatility": [0.1, 0.2, 0.3]}
            ),
            ("NGOpt", "drawdown"): _get_drawdown_front([p1, p2]),
            ("RandomSearch", "volatility"): pd.DataFrame({"volatility": [0.1]}),
            ("RandomSearch", "drawdown"): _get_drawdown_front([p2]),
        }

        def load_fronts(
            name: str,
            train: pd.DataFrame,
            budget: int,
            cost_bps: float,
            seed: int,
            *,
            objective: str,
            cache_dir: str,
        ) -> Tuple[None, pd.DataFrame]:
            self.assertEqual((budget, cost_bps, seed), (7, 25.0, 3))
            _ = train, cache_dir
            return None, fronts[(name, objective)]

        pick_calls = []

        def get_fold_picks(
            train: pd.DataFrame, rf_train: float, **kwargs: Any
        ) -> Tuple[None, Dict[str, pd.Series]]:
            pick_calls.append((sorted(set(train.index.year)), kwargs["name"]))
            pick = pd.Series(
                {"rebal": "annual", "max_drawdown": -0.1, "A": 0.3, "B": 0.7}
            )
            return None, {label: pick for label in nvutils.CELL7_2_RULES}

        # Prepare outputs.
        # NGOpt's volume is P1 and P2's union, 0.0294; RandomSearch's is P2's
        # box, 0.0144.
        expected = """
                   NGOpt_size_2  NGOpt_size_3  NGOpt_volume_3  RandomSearch_size_2  RandomSearch_size_3  RandomSearch_volume_3
        test_year
        2011                  3             2          0.0294                    1                    1                 0.0144
        2012                  3             2          0.0294                    1                    1                 0.0144
        """
        # Run test.
        with (
            umock.patch.object(
                nvutils, "load_or_run_fronts", side_effect=load_fronts
            ),
            umock.patch.object(
                nvutils, "cell7_2_get_fold_picks", side_effect=get_fold_picks
            ),
        ):
            table, picks = nvutils.cell7_2_compare_folds(
                returns,
                rf_monthly,
                budget=7,
                cost_bps=25.0,
                seed=3,
                num_train_years=1,
            )
        # Check outputs.
        self.assert_equal(
            table.to_string(float_format="{:.4f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )
        # Only the first optimizer is picked from, once per fold.
        self.assertEqual(pick_calls, [([2010], "NGOpt"), ([2011], "NGOpt")])
        self.assertEqual(len(picks), 6)
        self.assertEqual(
            picks.loc[(2011, "3 losses, Calmar")].tolist(),
            ["annual", -0.1, 0.3, 0.7],
        )


# #############################################################################
# Test_cell7_2_get_summary
# #############################################################################


class Test_cell7_2_get_summary(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_2_get_summary()`.
    """

    def test1(self) -> None:
        """
        Test the means, the worst drawdown of the whole path, and the wealth.
        """
        # Prepare inputs.
        index = pd.DatetimeIndex(
            ["2011-03-01", "2011-03-02", "2012-05-01", "2012-05-02"]
        )
        daily = {
            "s1": pd.DataFrame({"net": [0.10, -0.05, 0.02, -0.01]}, index=index),
            "s2": pd.DataFrame({"net": [0.0, -0.02, -0.02, 0.01]}, index=index),
        }
        metrics = pd.DataFrame(
            [[0.5, 1.5, -0.05, -0.01], [1.0, -0.5, -0.01, -0.02]],
            index=pd.Index([2011, 2012], name="test_year"),
            columns=pd.MultiIndex.from_product(
                [["sharpe", "max_drawdown"], ["s1", "s2"]],
                names=["metric", "strategy"],
            ),
        )
        # Prepare outputs.
        # - s1: wealth 1.10, 1.045, 1.0659, 1.055241: the deepest fall is
        #   1.045 / 1.10 - 1 = -0.05
        # - s2: wealth 1, 0.98, 0.9604, 0.970004: a fall of -0.0396 that spans
        #   both test years, deeper than either year's
        expected = """
                  sharpe  max_drawdown  worst_drawdown  final_wealth
        strategy
        s1        0.7500       -0.0300         -0.0500        1.0552
        s2        0.5000       -0.0150         -0.0396        0.9700
        """
        # Run test.
        actual = nvutils.cell7_2_get_summary(metrics, daily)
        # Check outputs.
        self.assert_equal(
            actual.to_string(float_format="{:.4f}".format),
            expected,
            dedent=True,
            fuzzy_match=True,
        )


# #############################################################################
# Test_cell7_2_plot_projections
# #############################################################################


class Test_cell7_2_plot_projections(hunitest.TestCase):
    """
    Test `nevergrad_utils.cell7_2_plot_projections()`.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test three projections, each colored by the third loss, and the picks.
        """
        # Prepare inputs.
        front = _get_drawdown_front([(0.10, 0.05, -0.20), (0.20, 0.08, -0.40)])
        picks = {
            "pick 1": pd.Series(
                {"volatility": 0.10, "net_return": 0.05, "max_drawdown": -0.20}
            ),
            "pick 2": pd.Series(
                {"volatility": 0.15, "net_return": 0.06, "max_drawdown": -0.10}
            ),
        }
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.cell7_2_plot_projections(front, picks, 2023)
        # Check outputs.
        fig = plt.gcf()
        # Three panels, each with a colorbar.
        self.assertEqual(len(fig.axes), 6)
        vol, ret, depth = [0.10, 0.20], [0.05, 0.08], [0.20, 0.40]
        # Panel -> (x, y, color) of the front, and (x, y) of pick 2.
        expected = [
            (vol, ret, depth, (0.15, 0.06)),
            (depth, ret, vol, (0.10, 0.06)),
            (vol, depth, ret, (0.15, 0.10)),
        ]
        # The panels come first, then their colorbars.
        for ax, (x, y, color, pick) in zip(fig.axes[:3], expected):
            points, _, pick2 = ax.collections
            np.testing.assert_allclose(
                points.get_offsets(), np.column_stack([x, y])
            )
            np.testing.assert_allclose(points.get_array(), color)
            np.testing.assert_allclose(pick2.get_offsets(), [pick])
        self.assertEqual(
            [text.get_text() for text in fig.axes[0].get_legend().get_texts()],
            ["pick 1", "pick 2"],
        )
        self.assertEqual(
            fig.get_suptitle(),
            "The three-loss front of 2018-2022 (2 points), seen from three sides",
        )


# #############################################################################
# Test_get_nevergrad_link
# #############################################################################


class Test_get_nevergrad_link(hunitest.TestCase):
    """
    Test `nevergrad_utils.get_nevergrad_link()`.
    """

    def test1(self) -> None:
        """
        Test that a class, an instance, and a method link to the right file.
        """
        # Prepare inputs.
        prefix = (
            "https://github.com/facebookresearch/nevergrad/blob/"
            f"{ng.__version__}/nevergrad/"
        )
        cases = [
            (ng.p.Array, "parametrization/data.py#L"),
            (ng.p.Array(shape=(2,)), "parametrization/data.py#L"),
            (
                ng.p.Parameter.register_cheap_constraint,
                "parametrization/core.py#L",
            ),
            (ng.optimizers.NGOpt, "optimization/optimizerlib.py#L"),
        ]
        for obj, expected in cases:
            # Run test.
            actual = nvutils.get_nevergrad_link(obj)
            # Check outputs.
            self.assertTrue(actual.startswith(prefix + expected), actual)
            self.assertTrue(actual.split("#L")[1].isdigit(), actual)


# #############################################################################
# Test_print_nevergrad_info
# #############################################################################


class Test_print_nevergrad_info(hunitest.TestCase):
    """
    Test `nevergrad_utils.print_nevergrad_info()`.
    """

    def helper(self, obj: Any) -> str:
        # Run test.
        with umock.patch("builtins.print") as mock_print:
            nvutils.print_nevergrad_info(obj)
        return "\n".join(str(c.args[0]) for c in mock_print.call_args_list)

    def test1(self) -> None:
        """
        Test a parameter that has no loss yet, whose `loss` property raises.
        """
        actual = self.helper(ng.p.Array(shape=(2,)))
        # Check outputs.
        self.assertTrue(actual.startswith("Array: "), actual)
        self.assertIn("spawn_child", actual)
        self.assertIn("value", actual)

    def test2(self) -> None:
        """
        Test a method: its signature and the first line of its docstring.
        """
        actual = self.helper(ng.p.Parameter.register_cheap_constraint)
        # Check outputs.
        self.assertTrue(
            actual.startswith("Parameter.register_cheap_constraint(self, func"),
            actual,
        )
        self.assertIn("/parametrization/core.py#L", actual)


# #############################################################################
# Test_api_plots
# #############################################################################


class Test_api_plots(hunitest.TestCase):
    """
    Test that the plots of `nevergrad.API.ipynb` draw what they claim.
    """

    def tearDown(self) -> None:
        plt.close("all")
        super().tearDown()

    def test1(self) -> None:
        """
        Test one line per optimizer on log axes.
        """
        # Prepare inputs.
        best_losses = {"NGOpt": [1.0, 0.5, 0.0], "RandomSearch": [2.0, 2.0, 1.0]}
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.api_cell3_8_plot_best_loss(best_losses)
        # Check outputs.
        ax = plt.gcf().axes[0]
        self.assertEqual(len(ax.get_lines()), 2)
        self.assertEqual(ax.get_yscale(), "log")
        # The exact 0 is drawn at the floor.
        self.assertEqual(ax.get_lines()[0].get_ydata()[-1], 1e-12)

    def test2(self) -> None:
        """
        Test that the true front goes from (0, |AB|^2) to (|AB|^2, 0).
        """
        # Prepare inputs.
        front = pd.DataFrame(
            {"x0": [0.5], "x1": [0.5], "f1": [0.5], "f2": [0.5]}
        )
        point_a, point_b = np.array([0.0, 0.0]), np.array([1.0, 1.0])
        # Run test.
        with umock.patch.object(plt, "show"):
            nvutils.api_cell5_6_plot_fronts({"NGOpt": front}, point_a, point_b)
        # Check outputs.
        ax_x, ax_f = plt.gcf().axes
        true_front = ax_f.get_lines()[0].get_xydata()
        np.testing.assert_allclose(true_front[[0, -1]], [[0.0, 2.0], [2.0, 0.0]])
        np.testing.assert_allclose(
            ax_x.get_lines()[0].get_xydata()[[0, -1]], [[0.0, 0.0], [1.0, 1.0]]
        )
