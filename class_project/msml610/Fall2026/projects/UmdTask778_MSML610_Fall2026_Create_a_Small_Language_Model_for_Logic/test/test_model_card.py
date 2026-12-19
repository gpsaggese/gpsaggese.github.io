import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy"))

import model_card  # noqa: E402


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
    def test_card_describes_only_its_own_model(self) -> None:
        card = model_card.build_card(size="q125m", stage="grpo", eval_run="", license_id="cc-by-4.0",
                                     repo_id="user/logi-robin-119M", family=True)
        assert "\n# Logi-Robin (~119M parameters)\n" in card
        assert 'from_pretrained("user/logi-robin-119M")' in card
        assert "One Piece" in card
        for size, (repo, name) in model_card.FAMILY.items():
            if size != "q125m":
                assert repo not in card and name not in card, name
        assert "## Model family" not in card and "Findings across the six sizes" not in card

    def test_family_covers_every_size(self) -> None:
        assert set(model_card.FAMILY) == set(model_card.SIZES)


class Test_comparison_and_seeds:
    def _eval(self, root, run, sub, per_set) -> None:
        d = root / run / sub
        os.makedirs(d, exist_ok=True)
        with open(d / "eval_metrics.json", "w") as f:
            json.dump({"per_set": per_set}, f)

    def test_comparison_table_lists_baselines_then_this_model_only(self, tmp_path) -> None:
        self._eval(tmp_path, "base_qwen2.5-0.5b", "real", {"real_gsm8k-test": {"exact_match": 0.346}})
        self._eval(tmp_path, "grpo2_q125m", "real", {"real_gsm8k-test": {"exact_match": 0.384}})
        self._eval(tmp_path, "grpo2_q0.5b", "real", {"real_gsm8k-test": {"exact_match": 0.423}})
        act = model_card.comparison_table("q125m", str(tmp_path))
        rows = act.split("\n")
        assert rows[2] == "| Qwen2.5-0.5B | 0.5B | 34.6 | – | – |"
        assert rows[3] == "| **Logi-Robin** (this model) | ~119M | 38.4 | – | – |"
        assert len(rows) == 4 and "Logi-Zoro" not in act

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


class Test_depth_table:
    def test_missing_files_give_an_empty_string(self, tmp_path) -> None:
        assert model_card.depth_table("q125m", str(tmp_path), str(tmp_path)) == ""

    def test_joins_predictions_to_depths_by_prompt(self, tmp_path) -> None:
        with open(tmp_path / "real_pw-depth5.jsonl", "w") as f:
            for i in range(4):
                f.write(json.dumps({"prompt": f"p{i}", "qdep": i % 2}) + "\n")
        d = tmp_path / "grpo2_q125m" / "pw-depth5"
        os.makedirs(d)
        with open(d / "pred_real_pw-depth5.jsonl", "w") as f:
            for i, ok in enumerate([True, True, True, False]):
                f.write(json.dumps({"prompt": f"p{i}", "correct": ok}) + "\n")
        rows = model_card.depth_table("q125m", str(tmp_path), str(tmp_path)).split("\n")
        assert rows[0] == "| Depth 0 | Depth 1 |"
        assert rows[2:] == ["| 100 | 50 |"]


# The architectures of the released sizes (fields of their `config.json`).
_CONFIGS = {
    "q1m": (128, 5, 4, 2, 384), "q10m": (320, 8, 5, 1, 1040), "q50m": (576, 13, 9, 3, 1728),
    "q125m": (768, 18, 12, 4, 2176), "q0.5b": (896, 24, 14, 2, 4864), "q1.5b": (1536, 28, 12, 2, 8960),
}


def _config(size: str) -> dict:
    h, layers, heads, kv, ffn = _CONFIGS[size]
    return {"hidden_size": h, "num_hidden_layers": layers, "num_attention_heads": heads,
            "num_key_value_heads": kv, "intermediate_size": ffn, "vocab_size": 32763,
            "max_position_embeddings": 2048, "tie_word_embeddings": True, "dtype": "bfloat16"}


class Test_overview:
    def test_counts_match_the_trained_models(self) -> None:
        # Non-embedding counts measured on the trained models (pretraining metrics).
        for size, (_, non_emb, _) in model_card.SIZES.items():
            n = model_card.count_params(_config(size))
            assert n["non_embedding"] == non_emb, size
            assert n["total"] == non_emb + 32763 * _CONFIGS[size][0], size

    def test_overview_reads_the_config(self, tmp_path) -> None:
        with open(tmp_path / "config.json", "w") as f:
            json.dump(_config("q125m"), f)
        act = model_card.overview_section("q125m", "grpo", str(tmp_path))
        assert "- **Number of parameters:** 143.8M in total, 118.6M non-embedding" in act
        assert "- **Attention heads (GQA):** 12 for Q and 4 for KV, head dimension 64" in act
        assert "- **Context length:** 2,048 tokens" in act
        assert "GRPO" in act

    def test_card_has_overview_and_no_cost_or_analysis(self, tmp_path) -> None:
        with open(tmp_path / "config.json", "w") as f:
            json.dump(_config("q0.5b"), f)
        card = model_card.build_card(size="q0.5b", stage="grpo", eval_run="", license_id="cc-by-4.0",
                                     repo_id="user/logi-zoro-358M", model_dir=str(tmp_path), family=True)
        assert card.index("## Model Overview") < card.index("## How to Use") < card.index("## Evaluation")
        assert "same layer stack as Qwen2.5-0.5B" in card
        for gone in ("Training cost", "## Analysis", "SU", "GPU-hours", "Findings"):
            assert gone not in card, gone
