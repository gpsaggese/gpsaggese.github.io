"""
Unit tests for the notebook helpers
(`UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic_utils.py`).

Import as:

import test.test_notebook_utils as ttnout
"""

import json

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

import logic_slm_format as lsform
import UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic_utils as ut


def _write_eval(root, run, part, per_set) -> None:
    d = root / run / part
    d.mkdir(parents=True)
    (d / "eval_metrics.json").write_text(json.dumps({"summary": {}, "per_set": per_set}))


@pytest.fixture()
def fake_results(tmp_path):
    """
    A results tree with two sizes x two stages, an ablation and an open model.
    """
    root = tmp_path / "eval"
    gsm = "real_gsm8k-test"
    _write_eval(root, "pt2_q10m", "real", {gsm: {"n": 10.0, "exact_match": 0.1}})
    _write_eval(root, "grpo2_q10m", "real", {gsm: {"n": 10.0, "exact_match": 0.2}})
    _write_eval(root, "pt2_q50m", "real", {gsm: {"n": 10.0, "exact_match": 0.3}})
    _write_eval(root, "grpo2_q50m", "real", {gsm: {"n": 10.0, "exact_match": 0.4}})
    _write_eval(root, "pt2_q10m_cur", "real", {gsm: {"n": 10.0, "exact_match": 0.05}})
    _write_eval(root, "base_qwen2.5-0.5b", "real", {gsm: {"n": 10.0, "exact_match": 0.35}})
    _write_eval(root, "grpo2_q10m", "synthetic", {
        "m1_test_id": {"exact_match": 0.7, "exact_match@ops=1": 0.9, "exact_match@ops=2": 0.5},
        "m1_test_extrap": {"exact_match": 0.1, "exact_match@ops=5": 0.1},
    })
    return ut.load_eval_results(str(root))


class Test_parse_run_name:
    @pytest.mark.parametrize("run, stage, size, variant", [
        ("grpo2_q0.5b", "grpo", "358M", ""),
        ("pt2_q10m_cur", "pretrained", "10M", "cur"),
        ("pt2_q50m_nologic", "pretrained", "50M", "nologic"),
        ("grpo2_q1m_lr2e-5", "grpo", "1M", "lr2e-5"),
        ("sftfix_q1.5b", "sft_fixes", "1.31B", ""),
        ("e11_q125m", "e11_control", "119M", ""),
        ("v1_125m", "v1_synthetic_only", "125m", ""),
        ("base_smollm2-360m", "open_model", "smollm2-360m", ""),
        ("unknown_run", "other", "", ""),
    ])
    def test_names(self, run, stage, size, variant) -> None:
        got = ut.parse_run_name(run)
        assert (got["stage"], got["size"], got["variant"]) == (stage, size, variant)


class Test_results_tables:
    def test_math500_parts_get_separate_sets(self, tmp_path) -> None:
        """
        The 512- and 1,024-token MATH-500 results do not depend on file order.
        """
        root = tmp_path / "eval"
        _write_eval(root, "grpo2_q10m", "real", {"real_math500": {"exact_match": 0.01}})
        _write_eval(root, "grpo2_q10m", "math1024", {"real_math500": {"exact_match": 0.03}})
        df = ut.load_eval_results(str(root))
        assert ut.accuracy_table(df, "real_math500@1024").loc["10M", "grpo"] == 3.0
        assert ut.accuracy_table(df, "real_math500").loc["10M", "grpo"] == 1.0

    def test_load_is_long_format(self, fake_results) -> None:
        assert set(fake_results.columns) >= {"run", "stage", "size", "variant", "set",
                                             "exact_match"}
        assert len(fake_results) == 8

    def test_accuracy_table_excludes_ablations(self, fake_results) -> None:
        tab = ut.accuracy_table(fake_results, "real_gsm8k-test")
        assert list(tab.index) == ["10M", "50M"]
        assert list(tab.columns) == ["pretrained", "grpo"]
        # The curriculum run (5%) must not replace the main 10M run (10%).
        assert tab.loc["10M", "pretrained"] == 10.0
        assert tab.loc["50M", "grpo"] == 40.0

    def test_accuracy_by_steps_joins_id_and_extrap(self, fake_results) -> None:
        tab = ut.accuracy_by_steps(fake_results, "m1", stage="grpo")
        assert list(tab.columns) == [1, 2, 5]
        assert tab.loc["10M"].tolist() == [90.0, 50.0, 10.0]

    def test_compare_runs_keeps_label_order(self, fake_results) -> None:
        tab = ut.compare_runs(fake_results, {"fixed": "pt2_q10m", "curriculum": "pt2_q10m_cur"},
                              ["real_gsm8k-test"])
        assert list(tab.columns) == ["fixed", "curriculum"]
        assert tab.loc["GSM8K"].tolist() == [10.0, 5.0]

    def test_open_model_table(self, fake_results) -> None:
        tab = ut.open_model_table(fake_results, sets=("real_gsm8k-test",))
        assert tab["GSM8K"].to_dict() == {"ours 10M": 20.0, "qwen2.5-0.5b": 35.0,
                                          "ours 50M": 40.0}

    def test_plot_saves_figure(self, fake_results, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(ut, "FIGURES_DIR", str(tmp_path / "figs"))
        ut.plot_accuracy_by_size(fake_results, ["real_gsm8k-test"], save_as="acc")
        assert (tmp_path / "figs" / "acc.png").exists()


class Test_committed_results:
    """
    The committed results load and match the numbers quoted in the report.
    """

    def test_gsm8k_grpo(self) -> None:
        tab = ut.accuracy_table(ut.load_eval_results(), "real_gsm8k-test")
        assert tab["grpo"].tolist() == [2.9, 17.3, 27.4, 38.4, 42.3, 46.3]

    def test_training_cost(self) -> None:
        cost = ut.load_training_cost()
        assert cost.loc["1.31B", ("total", "su")] == pytest.approx(12759.3)
        assert list(cost.index) == ["1M", "10M", "50M", "119M", "358M", "1.31B"]

    def test_confidence_tables(self) -> None:
        tables = ut.read_markdown_tables()
        gsm = tables["GSM8K: greedy accuracy, % [95% interval]"]
        assert gsm.loc["358M", "grpo"] == "42.3 [39.6, 45.0]"


class Test_markdown_tables:
    def test_parse(self, tmp_path) -> None:
        path = tmp_path / "t.md"
        path.write_text("# Title\n\n## A\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\n## B\ntext only\n")
        tables = ut.read_markdown_tables(str(path))
        assert list(tables) == ["A"]
        assert tables["A"].loc["1", "y"] == "2"


class Test_components:
    def test_generators_are_deterministic(self) -> None:
        for name in ut.GENERATORS:
            a = ut.generate_examples(name, n=2, seed=3)
            assert a == ut.generate_examples(name, n=2, seed=3)
            assert len(a) == 2

    def test_check_steps(self) -> None:
        tab = ut.check_steps("17 + 4 = 22\n22 * 3 = 66\n#### 66", "math")
        assert tab["valid"].tolist() == [False, True]
        tab = ut.check_steps("p, p -> q => q\n#### yes", "logic")
        assert tab["valid"].tolist() == [True]

    def test_generated_solutions_check_out(self) -> None:
        for name, task in [("M1", "math"), ("M1-state", "math"), ("L1", "logic")]:
            for ex in ut.generate_examples(name, n=5, seed=0):
                tab = ut.check_steps(lsform.render_solution(ex), task)
                assert tab["valid"].all(), (name, ex)

    def test_tokenizer_splits_digits(self) -> None:
        tok = ut.train_demo_tokenizer(["Problem: 1234 + 5 = ?\nSolution:\n#### 1239"] * 50, 300)
        tokens = ut.tokenize(tok, "1234")["token"].tolist()
        assert tokens == ["1", "2", "3", "4"]

    def test_model_sizes_match_the_plan(self) -> None:
        tab = ut.model_sizes_table()
        non_emb = tab["non-embedding params (M)"]
        assert non_emb["358M"] == pytest.approx(358, abs=1)
        assert non_emb["1.31B"] == pytest.approx(1310, abs=2)
        assert tab.loc["358M", "layers"] == 24

    def test_pass_at_k_table(self) -> None:
        tab = ut.pass_at_k_table(8, [0, 8], [1, 8, 16])
        assert list(tab.columns) == ["pass@1", "pass@8"]
        assert tab.loc[8, "pass@1"] == 1.0 and tab.loc[0, "pass@8"] == 0.0

    def test_math_prompt(self) -> None:
        assert ut.math_prompt(" 2 + 2 = ? ") == "Problem: 2 + 2 = ?\nSolution:\n"

    def test_find_checkpoint(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("LOGIC_SLM_MODEL", str(tmp_path))
        monkeypatch.setattr(ut, "PROJECT_DIR", str(tmp_path / "nowhere"))
        assert ut.find_checkpoint() is None
        (tmp_path / "config.json").write_text("{}")
        assert ut.find_checkpoint() == str(tmp_path)


class Test_tiny_training:
    def test_train_and_solve(self, tmp_path) -> None:
        run = ut.train_tiny_model(str(tmp_path), pretrain_tokens=16_384, sft_examples=64)
        model, tok = ut.load_model(run["sft"])
        out = ut.solve(model, tok, "Problem: 1 + 1 = ?\nSolution:\n", max_new_tokens=8)
        assert isinstance(out, str)
        assert isinstance(pd.Series(run["pretrain_metrics"]), pd.Series)
