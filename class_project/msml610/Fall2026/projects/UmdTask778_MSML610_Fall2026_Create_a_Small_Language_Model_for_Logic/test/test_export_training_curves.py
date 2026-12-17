"""
Unit tests for `export_training_curves.py`.

Only the helpers that do not need `tensorboard` are tested here.
"""

import json
import os

import export_training_curves as etc
import pytest


class Test_thin:
    def test_short_series_is_kept_whole(self) -> None:
        points = [(10, 1.0), (20, 0.9), (30, 0.8)]
        assert etc._thin(points, 5) == points

    def test_long_series_keeps_the_last_point_and_the_order(self) -> None:
        points = [(10 * i, float(i)) for i in range(1, 101)]
        kept = etc._thin(points, 20)
        assert kept[-1] == points[-1]
        assert kept[0] == points[0]
        assert [s for s, _ in kept] == sorted(s for s, _ in kept)
        # About `max_points`: the last point may be one extra.
        assert 20 <= len(kept) <= 21


class Test_columns:
    def test_tokens_are_the_step_times_the_batch(self) -> None:
        cols = etc._columns([(200, 3.5), (400, 2.25)], 262144, "loss")
        assert cols == {
            "step": [200, 400],
            "tokens": [200 * 262144, 400 * 262144],
            "loss": [3.5, 2.25],
        }

    def test_values_are_rounded(self) -> None:
        cols = etc._columns([(1, 1.23456789)], 10, "loss")
        assert cols["loss"] == [1.23457]


class Test_grpo_curves:
    def test_skips_the_summary_entry_and_takes_the_peak_lr(
        self, tmp_path
    ) -> None:
        def row(step: int, lr: float) -> dict:
            return {
                "step": step,
                "rewards/correctness_reward/mean": 0.5,
                "rewards/format_reward/mean": 0.9,
                "completions/mean_length": 80.0,
                "entropy": 0.4,
                "learning_rate": lr,
            }

        history = [row(5, 1e-6), row(10, 2e-5), row(15, 2e-5)]
        # The last entry of a TRL history is a training summary.
        history.append({"train_runtime": 3600.0, "train_loss": 0.01})
        run_dir = tmp_path / "grpo2_q1m"
        os.makedirs(run_dir)
        with open(run_dir / "reward_history.json", "w") as f:
            json.dump(history, f)
        out = etc._grpo_curves(str(tmp_path), "grpo2_q1m")
        assert out["step"] == [5, 10, 15]
        assert out["correctness"] == [0.5, 0.5, 0.5]
        assert out["learning_rate"] == pytest.approx(2e-5)
