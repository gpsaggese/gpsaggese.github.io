"""
Unit tests for `polars_utils.py`, on small synthetic trades.

The tests need the packages of the Docker image (Polars, pandas, psutil), so
they are skipped where Polars is not installed. Run them in the container:

> ./docker_cmd.sh "cd /git_root && pytest <project_dir>/test/test_polars_utils.py"

Import as:

import test.test_polars_utils as ttpout
"""

import logging
import os
import sys

import pytest

# Skip the whole file when the project packages are not installed.
pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

import helpers.hunit_test as hunitest

# Import the utils of this project, which is not a Python package.
_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)
import polars_utils as utils  # noqa: E402

_LOG = logging.getLogger(__name__)


def _get_raw_trades(num_trades: int = 3000, seed: int = 1) -> pl.DataFrame:
    """
    Build random trades with the Binance schema, over about 3 hours.

    :param num_trades: number of trades
    :param seed: random seed
    :return: trades in time order, with the raw integer `timestamp`
    """
    rng = np.random.default_rng(seed)
    # Random gaps between trades, in microseconds.
    gaps = rng.integers(1, 7_000_000, size=num_trades)
    timestamp = 1_790_812_800_000_000 + np.cumsum(gaps)
    price = 2600 + np.cumsum(rng.normal(0, 0.5, size=num_trades)).round(2)
    quantity = rng.exponential(1.0, size=num_trades).round(4) + 0.0001
    # Make a few trades big, so `big_trades` keeps some rows.
    quantity[::200] = 25.0
    first_trade_id = np.arange(num_trades) * 3
    return pl.DataFrame(
        {
            "agg_trade_id": np.arange(num_trades),
            "price": price,
            "quantity": quantity,
            "first_trade_id": first_trade_id,
            "last_trade_id": first_trade_id + 2,
            "timestamp": timestamp,
            "is_buyer_maker": rng.random(num_trades) < 0.5,
            "is_best_match": np.ones(num_trades, dtype=bool),
        },
        schema=utils.AGG_TRADES_SCHEMA,
    )


# #############################################################################
# Test_get_dates
# #############################################################################


class Test_get_dates(hunitest.TestCase):
    """
    Test the list of consecutive dates.
    """

    def test1(self) -> None:
        """
        Test that the dates cross the end of the month.
        """
        # Run test.
        actual = utils.get_dates("2026-10-30", 3)
        # Check outputs.
        expected = ["2026-10-30", "2026-10-31", "2026-11-01"]
        self.assertEqual(actual, expected)


# #############################################################################
# Test_workloads
# #############################################################################


class Test_workloads(hunitest.TestCase):
    """
    Test that pandas, Polars eager, and Polars lazy agree on every workload.
    """

    def helper(self, name: str) -> None:
        """
        Run a workload with every engine and compare the results.

        :param name: workload name, a key of `utils.WORKLOADS`
        """
        # Prepare inputs.
        raw = _get_raw_trades()
        df_pd = utils.add_time_pandas(raw.to_pandas())
        df_pl = utils.add_time_polars(raw)
        # Run test.
        out_pd = utils.run_workload(name, "pandas", df_pd)
        out_eager = utils.run_workload(name, "polars_eager", df_pl)
        out_lazy = utils.run_workload(name, "polars_lazy", df_pl)
        # Check outputs.
        self.assertGreater(len(out_eager), 0)
        self.assertTrue(utils.compare_results(out_pd, out_eager))
        self.assertTrue(utils.compare_results(out_eager.to_pandas(), out_lazy))

    def test_parse_time(self) -> None:
        """
        Test workload 1.
        """
        self.helper("parse_time")

    def test_sort_by_size(self) -> None:
        """
        Test workload 2.
        """
        self.helper("sort_by_size")

    def test_big_trades(self) -> None:
        """
        Test workload 3.
        """
        self.helper("big_trades")

    def test_hourly_volume(self) -> None:
        """
        Test workload 4.
        """
        self.helper("hourly_volume")

    def test_hourly_vwap(self) -> None:
        """
        Test workload 5.
        """
        self.helper("hourly_vwap")

    def test_bars_1m(self) -> None:
        """
        Test workload 6.
        """
        self.helper("bars_1m")

    def test_rolling_vol(self) -> None:
        """
        Test workload 7.
        """
        self.helper("rolling_vol")

    def test_asof_join(self) -> None:
        """
        Test workload 8.
        """
        self.helper("asof_join")

    def test_sql(self) -> None:
        """
        Test that the SQL version of workload 4 matches the expressions.
        """
        # Prepare inputs.
        df_pl = utils.add_time_polars(_get_raw_trades())
        # Run test.
        expected = utils.polars_hourly_volume(df_pl)
        actual = utils.polars_sql_hourly_volume(df_pl).collect()
        # Check outputs.
        self.assertTrue(utils.compare_results(expected.to_pandas(), actual))


# #############################################################################
# Test_bars_from_csv
# #############################################################################


class Test_bars_from_csv(hunitest.TestCase):
    """
    Test the task of Parts 2 and 4: 1-minute bars from a raw CSV.
    """

    def _write_csv(self) -> str:
        """
        Write the synthetic trades as a headerless CSV in the scratch dir.

        :return: path of the CSV
        """
        path = os.path.join(self.get_scratch_space(), "trades.csv")
        _get_raw_trades().write_csv(path, include_header=False)
        return path

    def test1(self) -> None:
        """
        Test that pandas and every Polars engine build the same bars.
        """
        # Prepare inputs.
        path = self._write_csv()
        # Run test.
        out_pd = utils.bars_from_csv_pandas(path)
        out_eager = utils.bars_query(utils.load_csv_polars(path))
        lf = utils.bars_query(utils.scan_csv_polars(path))
        out_lazy = lf.collect(engine="in-memory")
        out_streaming = lf.collect(engine="streaming")
        # Check outputs.
        self.assertTrue(utils.compare_results(out_pd, out_eager))
        self.assertTrue(utils.compare_results(out_pd, out_lazy))
        self.assertTrue(utils.compare_results(out_pd, out_streaming))

    def test2(self) -> None:
        """
        Test that a task runs in a child process without a budget.
        """
        # Prepare inputs.
        path = self._write_csv()
        spec = {"kind": "bars_csv", "engine": "polars_streaming", "path": path}
        # Run test.
        result = utils.run_with_memory_budget(spec)
        # Check outputs.
        self.assertEqual(result["status"], "ok")
        expected_rows = len(utils.bars_query(utils.load_csv_polars(path)))
        self.assertEqual(result["rows"], expected_rows)
        self.assertGreater(result["peak_mb"], 0)

    def test3(self) -> None:
        """
        Test that a task over the memory budget is stopped.
        """
        # Prepare inputs.
        path = self._write_csv()
        spec = {"kind": "bars_csv", "engine": "pandas", "path": path}
        # Run test: no Python process with pandas fits in 1 MB.
        result = utils.run_with_memory_budget(spec, budget_mb=1)
        # Check outputs.
        self.assertEqual(result["status"], "over budget")
        self.assertIsNone(result["rows"])
