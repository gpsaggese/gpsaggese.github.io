"""
Tests for the CPU smoke run (`smoke_cpu.py`, `configs/smoke_cpu.json`).

Import as:

import test.test_smoke_cpu as ttsmcp
"""

import json
import os

import pytest

import smoke_cpu


class Test_to_argv:
    def test_value_kinds(self) -> None:
        """
        Scalars, lists and booleans become the matching command-line arguments.
        """
        argv = smoke_cpu.to_argv({"--size": "qtiny", "--tokens": 16384, "--ks": [1, 2],
                                  "--cpu": True, "--compile": False, "--synth-override": ""})
        assert argv == ["--size", "qtiny", "--tokens", "16384", "--ks", "1", "2", "--cpu",
                        "--synth-override", ""]

    def test_rejects_non_flags(self) -> None:
        with pytest.raises(ValueError):
            smoke_cpu.to_argv({"size": "qtiny"})


class Test_config:
    def test_default_config_is_complete(self) -> None:
        cfg = smoke_cpu.load_config(smoke_cpu.DEFAULT_CONFIG)
        assert set(smoke_cpu.STAGES) <= set(cfg["stages"])
        # Smoke runs never read real data or use a GPU.
        assert cfg["stages"]["sft"]["--real-scale"] == 0
        assert cfg["stages"]["rft"]["--real-scale"] == 0
        assert cfg["stages"]["sample"]["--backend"] == "hf"
        assert cfg["stages"]["grpo"]["--cpu"] is True
        assert cfg["stages"]["pretrain"]["--size"] == "qtiny"

    def test_missing_stage_is_an_error(self, tmp_path) -> None:
        cfg = json.load(open(smoke_cpu.DEFAULT_CONFIG))
        del cfg["stages"]["grpo"]
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="grpo"):
            smoke_cpu.load_config(str(path))

    def test_every_stage_points_to_its_inputs(self, tmp_path) -> None:
        """
        Each stage reads the output of the previous one and real data is off.
        """
        cfg = smoke_cpu.load_config(smoke_cpu.DEFAULT_CONFIG)
        p = smoke_cpu.paths(str(tmp_path))
        argv = {s: smoke_cpu.stage_argv(s, cfg, p) for s in smoke_cpu.STAGES}
        assert os.path.join(p["pretrain"], "final") in argv["sft"]
        assert os.path.join(p["sft"], "best") in argv["sample"]
        assert os.path.join(p["sample"], "rft_pairs.jsonl") in argv["rft"]
        assert os.path.join(p["rft"], "best") in argv["grpo"]
        assert os.path.join(p["grpo"], "final") in argv["evaluate"]
        for s in ("sft", "sample", "rft", "grpo"):
            assert argv[s][argv[s].index("--real-eval-dir") + 1] == p["no_real"]

    def test_unknown_stage(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="unknown stages"):
            smoke_cpu.run(str(tmp_path), stages=["pretrain", "dpo"])


class Test_run:
    # Every stage end to end: seconds on a laptop, minutes on a slow CPU node.
    # Skipped by `pytest -m "not slow"`; `test_docker_template.py::test3`
    # runs it inside the CPU image.
    @pytest.mark.slow
    def test_full_pipeline_on_cpu(self, tmp_path) -> None:
        """
        All seven stages run and leave their checkpoints and metrics behind.
        """
        out = tmp_path / "smoke"
        summary = smoke_cpu.run(str(out))
        assert list(summary["seconds"]) == smoke_cpu.STAGES
        for path in smoke_cpu.expected_outputs(smoke_cpu.paths(str(out))).values():
            assert os.path.exists(path), path
        assert summary["eval_sets"] == ["l1_test_id", "m1_test_id"]
        saved = json.loads((out / "smoke_summary.json").read_text())
        assert saved["eval_sets"] == summary["eval_sets"]
        kinds = [json.loads(line)["kind"] for line in open(out / "runs.jsonl")]
        assert {"pretrain", "sft", "grpo", "eval"} <= set(kinds)
