import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy"))

import model_card  # noqa: E402


def _cost_file(tmp_path) -> str:
    path = tmp_path / "training_cost.json"
    stage = lambda su: {"su": su, "gpu_hours": su / 144, "jobs": 1}  # noqa: E731
    with open(path, "w") as f:
        json.dump({"models": {"1M": {"pretrain": stage(57.6), "sft_fixes": stage(129.6), "rft": stage(72.0),
                                     "grpo": stage(72.0)}}}, f)
    return str(path)


class Test_lineage_cost_table:
    def test_grpo_lists_all_four_stages_and_the_total(self, tmp_path) -> None:
        act = model_card.lineage_cost_table("q1m", "grpo", _cost_file(tmp_path))
        rows = act.split("\n")
        assert [r.split("|")[1].strip() for r in rows[2:]] == ["Pretraining", "SFT + fixes", "RFT", "GRPO", "**Total**"]
        assert "| **Total** | **2.3** | **331** |" in act

    def test_earlier_stage_stops_early(self, tmp_path) -> None:
        act = model_card.lineage_cost_table("q1m", "sft-fixes", _cost_file(tmp_path))
        assert "RFT" not in act and "SFT + fixes" in act

    def test_unknown_size_or_stage_or_file(self, tmp_path) -> None:
        path = _cost_file(tmp_path)
        assert model_card.lineage_cost_table("q10m", "grpo", path) == ""
        assert model_card.lineage_cost_table("q1m", "sft", path) == ""
        assert model_card.lineage_cost_table("q1m", "grpo", str(tmp_path / "missing.json")) == ""


class Test_build_card:
    def test_every_size_builds_a_card(self) -> None:
        for size in model_card.SIZES:
            card = model_card.build_card(size=size, stage="grpo", eval_run="", license_id="cc-by-4.0",
                                         repo_id=f"user/slm-math-{size}")
            assert card.startswith("---\nlicense: cc-by-4.0\n")
            assert f'from_pretrained("user/slm-math-{size}")' in card
            assert "GRPO reinforcement learning" in card
            assert "see dataset card" not in card


class Test_family:
    def test_family_card_has_nickname_title_and_all_six_models(self) -> None:
        card = model_card.build_card(size="q125m", stage="grpo", eval_run="", license_id="cc-by-4.0",
                                     repo_id="user/logi-robin-119M", family=True)
        assert "\n# Logi-Robin (~119M parameters)\n" in card
        assert 'from_pretrained("user/logi-robin-119M")' in card
        assert "| Logi-Robin (this model) | ~119M | `user/logi-robin-119M` |" in card
        for repo, _ in model_card.FAMILY.values():
            assert f"`user/{repo}`" in card

    def test_family_covers_every_size(self) -> None:
        assert set(model_card.FAMILY) == set(model_card.SIZES)


class Test_comparison_and_seeds:
    def _eval(self, root, run, sub, per_set) -> None:
        d = root / run / sub
        os.makedirs(d, exist_ok=True)
        with open(d / "eval_metrics.json", "w") as f:
            json.dump({"per_set": per_set}, f)

    def test_comparison_table_lists_baselines_then_family(self, tmp_path) -> None:
        self._eval(tmp_path, "base_qwen2.5-0.5b", "real", {"real_gsm8k-test": {"exact_match": 0.346}})
        self._eval(tmp_path, "grpo2_q125m", "real", {"real_gsm8k-test": {"exact_match": 0.384}})
        act = model_card.comparison_table("q125m", str(tmp_path))
        rows = act.split("\n")
        assert rows[2] == "| Qwen2.5-0.5B | 0.5B | 34.6 | – | – |"
        assert rows[3] == "| **Logi-Robin** (this model) | ~119M | 38.4 | – | – |"

    def test_no_baselines_no_table(self, tmp_path) -> None:
        self._eval(tmp_path, "grpo2_q125m", "real", {"real_gsm8k-test": {"exact_match": 0.384}})
        assert model_card.comparison_table("q125m", str(tmp_path)) == ""

    def test_seed_spread_sentence(self, tmp_path) -> None:
        d = tmp_path / "grpo2_q125m"
        os.makedirs(d)
        stat = lambda m, s: {"mean": m, "std": s}  # noqa: E731
        with open(d / "seed_metrics.json", "w") as f:
            json.dump({"n_samples": 8, "seeds": [0, 1, 2], "sets": {"real_gsm8k-test": {"over_seeds": {
                "pass@1": stat(0.365, 0.002), "majority@8": stat(0.429, 0.001), "pass@8": stat(0.613, 0.0)}}}}, f)
        act = model_card.seed_spread("q125m", str(tmp_path))
        assert "over 3 seeds, pass@1 36.5 ± 0.2, majority@8 42.9 ± 0.1, pass@8 61.3 ± 0.0" in act
        assert model_card.seed_spread("q10m", str(tmp_path)) == ""


class Test_analysis:
    def _ci(self, tmp_path) -> str:
        cell = lambda acc: {"n": 100, "acc": acc, "lo": acc - 2, "hi": acc + 2}  # noqa: E731
        diff = lambda d, sig: {"diff": d, "lo": d - 1, "hi": d + 1, "significant": sig}  # noqa: E731
        data = {
            "accuracy": {"GSM8K": {"119M": {"pretrained": cell(36.5), "sft_fixes": cell(36.2), "rft": cell(35.4),
                                            "grpo": cell(38.4), "e11": cell(27.2)}}},
            "paired_difference": {"GSM8K": {"119M": {"sft_fixes-pretrained": diff(-0.2, False),
                                                     "rft-sft_fixes": diff(-0.8, False),
                                                     "grpo-rft": diff(3.0, True), "grpo-e11": diff(11.1, True)}}},
        }
        path = tmp_path / "confidence.json"
        with open(path, "w") as f:
            json.dump(data, f)
        return str(path)

    def test_stage_table_has_one_column_per_stage(self, tmp_path) -> None:
        act = model_card.stage_table("q125m", self._ci(tmp_path))
        assert act.split("\n")[2] == ("| GSM8K | 36.5 [34.5, 38.5] | 36.2 [34.2, 38.2] | 35.4 [33.4, 37.4] | "
                                      "38.4 [36.4, 40.4] |")

    def test_stage_changes_lists_only_changes_outside_noise(self, tmp_path) -> None:
        act = model_card.stage_changes("q125m", self._ci(tmp_path))
        assert "GSM8K, GRPO vs RFT: +3.0 [+2.0, +4.0]" in act
        assert "SFT + fixes vs pretrained" not in act

    def test_matched_compute_table_only_sizes_with_a_control(self, tmp_path) -> None:
        rows = model_card.matched_compute_table(self._ci(tmp_path)).split("\n")
        assert rows[2:] == ["| Logi-Robin | GSM8K | 35.4 | 27.2 | 38.4 | +11.1 [+10.1, +12.1] |"]

    def test_missing_files_give_empty_strings(self, tmp_path) -> None:
        missing = str(tmp_path / "missing.json")
        assert model_card.stage_table("q125m", missing) == ""
        assert model_card.stage_changes("q125m", missing) == ""
        assert model_card.matched_compute_table(missing) == ""
        assert model_card.depth_table("q125m", str(tmp_path), str(tmp_path)) == ""

    def test_depth_table_joins_predictions_to_depths_by_prompt(self, tmp_path) -> None:
        with open(tmp_path / "real_pw-depth5.jsonl", "w") as f:
            for i in range(4):
                f.write(json.dumps({"prompt": f"p{i}", "qdep": i % 2}) + "\n")
        d = tmp_path / "grpo2_q125m" / "pw-depth5"
        os.makedirs(d)
        with open(d / "pred_real_pw-depth5.jsonl", "w") as f:
            for i, ok in enumerate([True, True, True, False]):
                f.write(json.dumps({"prompt": f"p{i}", "correct": ok}) + "\n")
        rows = model_card.depth_table("q125m", str(tmp_path), str(tmp_path)).split("\n")
        assert rows[0] == "| Model | Depth 0 | Depth 1 |"
        assert rows[2:] == ["| **Logi-Robin** (this model) | 100 | 50 |"]

    def test_card_has_the_analysis_section_before_the_cost(self) -> None:
        card = model_card.build_card(size="q125m", stage="grpo", eval_run="", license_id="cc-by-4.0",
                                     repo_id="user/logi-robin-119M", family=True)
        assert card.index("## Analysis") < card.index("## Training cost")
        assert "### Findings across the six sizes" in card
