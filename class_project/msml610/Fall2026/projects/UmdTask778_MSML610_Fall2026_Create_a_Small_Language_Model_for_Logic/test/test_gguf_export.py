"""
Tests for the GGUF export (`deploy/gguf_export.py`).

The conversion tests need a llama.cpp checkout built with `llama-quantize` and
`llama-server`; they run when `LLAMA_CPP_DIR` points to one and are skipped
otherwise.

Import as:

import test.test_gguf_export as ttggex
"""

import json
import os
import sys

import jinja2
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy"))

import gguf_export  # noqa: E402

import logic_slm_format as lsform  # noqa: E402
import logic_slm_math_m1 as lsmam1  # noqa: E402
import logic_slm_math_m3 as lsmam3  # noqa: E402
import logic_slm_model as lsmod  # noqa: E402
import logic_slm_tokenizer as lstok  # noqa: E402


def _render(user_texts) -> str:
    messages = []
    for t in user_texts:
        messages += [{"role": "user", "content": t}, {"role": "assistant", "content": "x"}]
    messages = messages[:-1]
    return jinja2.Environment().from_string(gguf_export.CHAT_TEMPLATE).render(messages=messages)


class Test_chat_template:
    def test_wraps_a_question(self) -> None:
        assert _render(["  What is 2 + 2?  "]) == "Problem: What is 2 + 2?\nSolution:\n"

    def test_keeps_typed_headers(self) -> None:
        logic = "Premises: Anne is kind. Kind people are furry.\nQuestion: Anne is furry?"
        assert _render([logic]) == logic + "\nSolution:\n"
        assert _render(["Problem: 3 * 4 = ?"]) == "Problem: 3 * 4 = ?\nSolution:\n"

    def test_only_the_last_question(self) -> None:
        """
        Earlier turns of a chat are dropped: the model solves one problem.
        """
        assert _render(["first", "second"]) == "Problem: second\nSolution:\n"

    def test_matches_the_training_prompt(self) -> None:
        for ex in lsmam1.generate_dataset(5, 0):
            assert _render([ex.problem]) == lsform.render_prompt(ex)

    def test_check_cases_are_right(self) -> None:
        """
        The cases `check` runs in llama.cpp give the expected prompts in jinja2
        too, and cover both branches of the template.
        """
        for typed, expected in gguf_export.TEMPLATE_CASES:
            assert _render([typed]) == expected
        typed = [t for t, _ in gguf_export.TEMPLATE_CASES]
        assert any(t.startswith("Premises:") for t in typed)
        assert any(not t.startswith(("Problem:", "Premises:")) for t in typed)


def _make_tiny_model(path, vocab_size: int):
    """
    Save a random 2-layer Qwen2 model with a tokenizer built like ours.
    """
    texts = [lsform.render_example(e) for e in lsmam3.generate_dataset(300, 1)]
    texts += [lsform.render_example(e) for e in lsmam1.generate_dataset(300, 1)]
    tok = lstok.build_tokenizer(texts, vocab_size)
    cfg = lsmod.make_config("qtiny", len(tok), eos_token_id=tok.eos_token_id,
                            pad_token_id=tok.pad_token_id, max_position_embeddings=512)
    torch.manual_seed(0)
    model = lsmod.make_model(cfg)
    model.save_pretrained(str(path))
    tok.save_pretrained(str(path))
    return path


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    return _make_tiny_model(tmp_path_factory.mktemp("tiny") / "model", 600)


def _released_form(tj: dict) -> dict:
    """
    Rewrite a `tokenizer.json` the way `transformers` saves a `Qwen2Tokenizer`.
    """
    tj["normalizer"] = {"type": "NFC"}
    tj["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": gguf_export.QWEN2_SPLIT_REGEX},
         "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
         "use_regex": False}]}
    return tj


class Test_pretokenizer_name:
    def test_ours_is_smollm(self, tiny_model) -> None:
        tj = json.loads((tiny_model / "tokenizer.json").read_text())
        assert gguf_export.pretokenizer_name(tj) == "smollm"

    def test_released_form_is_qwen2(self, tiny_model) -> None:
        tj = _released_form(json.loads((tiny_model / "tokenizer.json").read_text()))
        assert gguf_export.pretokenizer_name(tj) == "qwen2"

    @pytest.mark.parametrize("change", ["other_regex", "byte_level_regex", "lowercase"])
    def test_other_released_forms_are_refused(self, tiny_model, change) -> None:
        tj = _released_form(json.loads((tiny_model / "tokenizer.json").read_text()))
        steps = tj["pre_tokenizer"]["pretokenizers"]
        if change == "other_regex":
            steps[0]["pattern"]["Regex"] = gguf_export.QWEN2_SPLIT_REGEX.replace(r"\p{N}|", r"\p{N}+|")
        elif change == "byte_level_regex":
            steps[1]["use_regex"] = True
        else:
            tj["normalizer"] = {"type": "Lowercase"}
        with pytest.raises(ValueError):
            gguf_export.pretokenizer_name(tj)

    @pytest.mark.parametrize("change", ["no_digits", "prefix_space", "normalizer", "grouped_digits"])
    def test_other_tokenizers_are_refused(self, tiny_model, change) -> None:
        tj = json.loads((tiny_model / "tokenizer.json").read_text())
        steps = tj["pre_tokenizer"]["pretokenizers"]
        if change == "no_digits":
            tj["pre_tokenizer"] = steps[1]
        elif change == "prefix_space":
            steps[1]["add_prefix_space"] = True
        elif change == "normalizer":
            tj["normalizer"] = {"type": "NFC"}
        else:
            steps[0]["individual_digits"] = False
        with pytest.raises(ValueError):
            gguf_export.pretokenizer_name(tj)


class Test_stage_model_dir:
    def test_adds_template_and_no_bos(self, tiny_model, tmp_path) -> None:
        out = gguf_export.stage_model_dir(str(tiny_model), str(tmp_path / "staged"))
        cfg = json.load(open(os.path.join(out, "tokenizer_config.json")))
        assert cfg["chat_template"] == gguf_export.CHAT_TEMPLATE
        assert cfg["add_bos_token"] is False and cfg["add_eos_token"] is False
        # Weights are linked, configs copied: the original is untouched.
        assert os.path.islink(os.path.join(out, "model.safetensors"))
        orig = json.loads((tiny_model / "tokenizer_config.json").read_text())
        assert "chat_template" not in orig


class Test_helpers:
    def test_tokenizer_texts(self) -> None:
        recs = [{"prompt": "Problem: 1 + 1 = ?\nSolution:\n", "solution": "1 + 1 = 2\n#### 2"}]
        texts = gguf_export.tokenizer_texts(recs)
        assert texts[:len(gguf_export.TOKENIZER_PROBES)] == gguf_export.TOKENIZER_PROBES
        assert texts[-2:] == [recs[0]["prompt"], recs[0]["prompt"] + recs[0]["solution"]]

    def test_tokenizer_texts_without_solution(self) -> None:
        """
        ProofWriter eval records have no gold solution: only the prompt is checked.
        """
        recs = [{"prompt": "Premises: p.\nQuestion: p?\nSolution:\n", "solution": ""}]
        texts = gguf_export.tokenizer_texts(recs)
        assert texts == gguf_export.TOKENIZER_PROBES + [recs[0]["prompt"]]

    def test_compare_token_ids(self) -> None:
        out = gguf_export.compare_token_ids([[1, 2], [3]], [[1, 2], [4]], ["a", "b"])
        assert out["n"] == 2 and out["identical"] == 1
        assert out["mismatches"] == [{"text": "b", "hf": [3], "gguf": [4]}]

    def test_missing_llama_cpp(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
        with pytest.raises(FileNotFoundError, match="LLAMA_CPP_DIR"):
            gguf_export.llama_cpp_dir("")
        with pytest.raises(FileNotFoundError):
            gguf_export.llama_cpp_dir(str(tmp_path))

    def test_missing_checkpoint(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="not a saved checkpoint"):
            gguf_export.convert(str(tmp_path), str(tmp_path / "out"), "x", str(tmp_path))


class Test_generation_prompts:
    def test_every_set_is_compared(self) -> None:
        """
        The generation check takes problems from each set, spread over it, not
        the first problems of the first set.
        """
        sets = {"gsm": [{"prompt": f"g{i}"} for i in range(300)],
                "pw": [{"prompt": f"p{i}"} for i in range(300)]}
        out = gguf_export.generation_prompts(sets, 3)
        assert out == {"gsm": ["g0", "g100", "g200"], "pw": ["p0", "p100", "p200"]}

    def test_small_set(self) -> None:
        out = gguf_export.generation_prompts({"x": [{"prompt": "a"}, {"prompt": "b"}]}, 20)
        assert out == {"x": ["a", "b"]}


def _check_report(identical: int = 907, template_ok=(True, True)) -> dict:
    cases = [{"typed": t, "ok": ok} for (t, _), ok in zip(gguf_export.TEMPLATE_CASES, template_ok)]
    return {"tokenizer": {"n": 907, "identical": identical},
            "template": {"cases": cases, "ok": all(template_ok)},
            "generation": {"n": 40, "identical": 31}}


class Test_check_failures:
    def test_passes(self) -> None:
        """
        Generation differences alone do not rule a file out.
        """
        assert gguf_export.check_failures(_check_report()) == []

    def test_token_mismatch(self) -> None:
        out = gguf_export.check_failures(_check_report(identical=905))
        assert out == ["token ids differ on 2 of 907 texts"]

    def test_wrong_template(self) -> None:
        out = gguf_export.check_failures(_check_report(template_ok=(True, False)))
        assert len(out) == 1 and "Premises" in out[0]


def _result(name: str, size: int, gsm: float, pw: float) -> dict:
    return {"file": name, "bytes": size,
            "sets": {"gsm": {"exact_match": gsm}, "pw": {"exact_match": pw}}}


class Test_pick_file:
    def test_smallest_within_two_points(self) -> None:
        res = [_result("f16", 700, 0.42, 0.67), _result("q8", 400, 0.42, 0.66),
               _result("q4", 250, 0.41, 0.655)]
        assert gguf_export.pick_file(res, 0.02)["file"] == "q4"

    def test_every_set_must_be_within(self) -> None:
        """
        A drop larger than 2 points on any one set rules a file out.
        """
        res = [_result("f16", 700, 0.42, 0.67), _result("q8", 400, 0.42, 0.665),
               _result("q4", 250, 0.42, 0.64)]
        assert gguf_export.pick_file(res, 0.02)["file"] == "q8"

    def test_falls_back_to_reference(self) -> None:
        res = [_result("f16", 700, 0.42, 0.67), _result("q4", 250, 0.30, 0.50)]
        assert gguf_export.pick_file(res, 0.02)["file"] == "f16"
        assert gguf_export.pick_file([], 0.02) is None


_LLAMA = os.environ.get("LLAMA_CPP_DIR", "")
_HAVE_LLAMA = bool(_LLAMA) and all(
    os.path.exists(os.path.join(_LLAMA, "build", "bin", b)) for b in ("llama-quantize", "llama-server"))


@pytest.mark.skipif(not _HAVE_LLAMA, reason="needs LLAMA_CPP_DIR with llama-quantize and llama-server built")
class Test_with_llama_cpp:
    def test_convert_check_and_eval(self, tiny_model, tmp_path) -> None:
        """
        Convert, quantize, then check tokenizer / template / generation and evaluate.
        """
        files = gguf_export.convert(str(tiny_model), str(tmp_path / "gguf"), "tiny", _LLAMA)
        assert set(files) == {"F16", "Q8_0", "Q4_K_M"}
        assert all(os.path.getsize(p) > 0 for p in files.values())
        recs = [{"prompt": lsform.render_prompt(e), "solution": lsform.render_solution(e),
                 "answer": e.answer, "task": "math"}
                for e in lsmam3.generate_dataset(30, 7, template_split="heldout")]
        sets = {"m3": recs[:20], "m3b": recs[20:]}
        report = gguf_export.check(str(tiny_model), files["F16"], _LLAMA, sets,
                                   n_generate=3, max_new_tokens=16)
        tk = report["tokenizer"]
        assert tk["identical"] == tk["n"], tk["mismatches"]
        assert report["template"]["ok"], report["template"]
        assert len(report["template"]["cases"]) == len(gguf_export.TEMPLATE_CASES)
        gen = report["generation"]
        assert {k: v["n"] for k, v in gen["sets"].items()} == {"m3": 3, "m3b": 3}
        assert gen["identical"] >= 5
        assert gguf_export.check_failures(report) == []
        res = gguf_export.evaluate(files["Q4_K_M"], _LLAMA, {"m3": recs[:6]}, max_new_tokens=8)
        assert res["sets"]["m3"]["n"] == 6 and res["bytes"] < os.path.getsize(files["F16"])

    def test_mismatch_stops_before_eval(self, tiny_model, tmp_path) -> None:
        """
        `check` (and `all`, which runs it before the evaluation) exits non-zero
        when the GGUF tokenizer is not the checkpoint's (here: a file made from
        another tokenizer).
        """
        other = _make_tiny_model(tmp_path / "other", 400)
        files = gguf_export.convert(str(other), str(tmp_path / "gguf"), "other", _LLAMA, [])
        evals = tmp_path / "m3.jsonl"
        evals.write_text("".join(
            json.dumps({"prompt": lsform.render_prompt(e), "solution": lsform.render_solution(e),
                        "answer": e.answer, "task": "math"}) + "\n"
            for e in lsmam3.generate_dataset(5, 7)))
        with pytest.raises(SystemExit, match="check failed.*token ids differ"):
            gguf_export._main(["check", "--model", str(tiny_model), "--gguf", files["F16"],
                               "--eval", str(evals), "--n-generate", "1", "--llama-cpp", _LLAMA])

    def test_startup_error_shows_the_log(self, tmp_path) -> None:
        """
        A `llama-server` that cannot start reports why, not only an exit code.
        """
        bad = tmp_path / "not_a_model.gguf"
        bad.write_text("not a GGUF file")
        with pytest.raises(RuntimeError, match="last lines of .*llama-server-.*log"):
            gguf_export.LlamaServer(_LLAMA, str(bad), timeout_s=60)


class Test_read_jsonl:
    def test_limit_spreads_over_the_file(self, tmp_path) -> None:
        """
        A limit keeps records from the whole file, not only its (easy) start.
        """
        path = tmp_path / "sorted_by_depth.jsonl"
        path.write_text("".join(json.dumps({"depth": i // 10}) + "\n" for i in range(60)))
        recs = gguf_export.read_jsonl(str(path), limit=6)
        assert [r["depth"] for r in recs] == [0, 1, 2, 3, 4, 5]
        assert len(gguf_export.read_jsonl(str(path))) == 60
        assert len(gguf_export.read_jsonl(str(path), limit=100)) == 60
