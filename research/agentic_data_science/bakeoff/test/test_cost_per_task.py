import io
import json
import os
import unittest.mock as umock

import helpers.hunit_test as hunitest

import research.agentic_data_science.bakeoff.run_benchmarks as radsbrube


# #############################################################################
# Test_cost_per_task
# #############################################################################


class Test_cost_per_task(hunitest.TestCase):
    def _write(self, rows) -> str:
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        with open(runs, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return runs

    @staticmethod
    def _row(task_id, score, model, tokens_in, tokens_out, cost=None, error=None):
        return {"agent": "a", "benchmark": "qrdata", "task_id": task_id, "score": score,
                "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out,
                "cost_usd": cost, "error": error, "runtime_s": 1.0}

    def test_paid_model(self) -> None:
        """
        Paid runs use their own cost: per task, per correct answer, tokens.
        """
        runs = self._write([
            self._row("1", 1.0, "anthropic/claude", 100, 50, cost=0.03),
            self._row("2", 0.0, "anthropic/claude", 300, 50, cost=0.05),
        ])
        r = radsbrube.summarize(runs, prices_file="missing.json")[0]
        self.assertEqual(r["tokens_per_task"], 250)
        self.assertAlmostEqual(r["cost_per_task"], 0.04)
        self.assertAlmostEqual(r["cost_per_correct"], 0.08)
        self.assertFalse(r["priced"])

    def test_free_model_priced_at_paid_rate(self) -> None:
        """
        Free runs are priced at the paid rate of the same model, once known.
        """
        free = "openrouter/nvidia/nemo:free"
        runs = self._write([
            self._row("1", 1.0, free, 1000, 100),
            self._row("2", 1.0, free, 3000, 100),
        ])
        prices_file = os.path.join(self.get_scratch_space(), "prices.json")
        self.assertIsNone(radsbrube.summarize(runs, prices_file)[0]["cost_per_task"])
        with open(prices_file, "w", encoding="utf-8") as f:
            json.dump({"nvidia/nemo": [1e-6, 4e-6]}, f)
        r = radsbrube.summarize(runs, prices_file)[0]
        # (1000 + 3000) * 1e-6 + 200 * 4e-6 = 0.0048 for 2 tasks, both correct.
        self.assertAlmostEqual(r["cost_per_task"], 0.0024)
        self.assertAlmostEqual(r["cost_per_correct"], 0.0024)
        self.assertTrue(r["priced"])

    def test_update_prices(self) -> None:
        """
        `update_prices` keeps only the paid variants of the free models used.
        """
        runs = self._write([self._row("1", 1.0, "openrouter/nvidia/nemo:free", 10, 1)])
        prices_file = os.path.join(self.get_scratch_space(), "prices.json")
        payload = {"data": [
            {"id": "nvidia/nemo", "pricing": {"prompt": "0.000001", "completion": "0.000004"}},
            {"id": "other/model", "pricing": {"prompt": "1", "completion": "1"}},
        ]}
        resp = io.BytesIO(json.dumps(payload).encode())
        with umock.patch.object(radsbrube.urllib.request, "urlopen", return_value=resp):
            prices = radsbrube.update_prices(runs, prices_file)
        self.assertEqual(prices, {"nvidia/nemo": (1e-6, 4e-6)})
        self.assertEqual(radsbrube.load_prices(prices_file), {"nvidia/nemo": (1e-6, 4e-6)})


    def test_paid_openrouter_without_cost(self) -> None:
        """
        A paid OpenRouter run with no recorded cost is priced from its tokens.
        """
        prices_file = os.path.join(self.get_scratch_space(), "prices.json")
        with open(prices_file, "w", encoding="utf-8") as f:
            json.dump({"nvidia/nemo": [1e-6, 2e-6]}, f)
        runs = self._write([self._row("1", 1.0, "openrouter/nvidia/nemo", 1000, 500)])
        r = radsbrube.summarize(runs, prices_file)[0]
        self.assertAlmostEqual(r["cost_per_task"], 0.002)
        self.assertFalse(r["priced"])


# #############################################################################
# Test_drop_excluded
# #############################################################################


class Test_drop_excluded(hunitest.TestCase):
    def test_summary_skips_excluded_tasks(self) -> None:
        """
        A DA-Code task shipped without data does not count; others still do.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        rows = [
            {"agent": "a", "benchmark": "dacode", "task_id": "di-text-026", "score": 0.0,
             "runtime_s": 1.0},
            {"agent": "a", "benchmark": "dacode", "task_id": "di-text-001", "score": 1.0,
             "runtime_s": 1.0},
        ]
        with open(runs, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        r = radsbrube.summarize(runs, prices_file="missing.json")[0]
        self.assertEqual(r["n"], 1)
        self.assertEqual(r["accuracy"], 1.0)

    def test_sample_has_no_excluded_task(self) -> None:
        """
        The committed sample does not list an excluded task.
        """
        import research.agentic_data_science.bakeoff.benchmarks as radsbben

        with open(radsbben.SAMPLE_FILE, encoding="utf-8") as f:
            sample = json.load(f)
        for bench, ids in radsbben.EXCLUDED_TASKS.items():
            self.assertFalse(ids & set(sample[bench]), bench)
