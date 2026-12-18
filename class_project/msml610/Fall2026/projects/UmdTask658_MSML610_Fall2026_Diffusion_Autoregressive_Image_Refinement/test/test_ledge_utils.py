"""
Unit tests for `ledge_utils.py`. They use small synthetic files and run in
about a second, without a GPU.

Run from the project directory:

> pytest test/test_ledge_utils.py
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ledge_utils as utils  # noqa: E402


# #############################################################################
# Helpers
# #############################################################################


def _write_results(path: Path, correct: list, tags: list) -> Path:
    """
    Write a GenEval results file with one image per entry of `correct`.
    """
    lines = []
    for i, (ok, tag) in enumerate(zip(correct, tags)):
        meta = {"tag": tag, "include": [{"class": "cup", "count": 1}]}
        lines.append(
            json.dumps(
                {
                    "filename": f"/run/{i // 4:05d}/samples/{i % 4:04d}.png",
                    "tag": tag,
                    "prompt": f"prompt {i // 4}",
                    "correct": ok,
                    "metadata": json.dumps(meta),
                }
            )
        )
    path.write_text("\n".join(lines) + "\n")
    return path


# #############################################################################
# Scores
# #############################################################################


def test_image_key() -> None:
    assert utils.image_key("/x/sd15/00041/samples/0003.png") == (41, 3)


def test_geneval_scores_macro_is_mean_of_tasks(tmp_path: Path) -> None:
    # Task A: 2 of 2 correct; task B: 1 of 4 correct.
    path = _write_results(
        tmp_path / "r.jsonl",
        [True, True, True, False, False, False],
        ["single_object", "single_object", "counting", "counting", "counting", "counting"],
    )
    scores = utils.geneval_scores(utils.load_geneval_results(path))
    assert scores["single_object"] == pytest.approx(100)
    assert scores["counting"] == pytest.approx(25)
    assert scores["macro"] == pytest.approx(62.5)
    assert scores["micro"] == pytest.approx(50)


def test_mcnemar_exact() -> None:
    assert utils.mcnemar_exact(0, 0) == 1.0
    assert utils.mcnemar_exact(5, 5) == 1.0
    # Two-sided binomial tail: 2 * P(X <= 0 | n=10, p=1/2) = 2 / 1024.
    assert utils.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert utils.mcnemar_exact(3, 7) == utils.mcnemar_exact(7, 3)


def test_paired_comparison(tmp_path: Path) -> None:
    tags = ["counting"] * 4
    before = utils.load_geneval_results(
        _write_results(tmp_path / "a.jsonl", [False, False, True, True], tags)
    )
    after = utils.load_geneval_results(
        _write_results(tmp_path / "b.jsonl", [True, False, True, False], tags)
    )
    out = utils.paired_comparison(before, after)
    assert out["repairs"] == 1
    assert out["regressions"] == 1


def test_paired_comparison_needs_same_images(tmp_path: Path) -> None:
    before = utils.load_geneval_results(
        _write_results(tmp_path / "a.jsonl", [True] * 4, ["counting"] * 4)
    )
    after = utils.load_geneval_results(
        _write_results(tmp_path / "b.jsonl", [True] * 8, ["counting"] * 8)
    )
    with pytest.raises(ValueError):
        utils.paired_comparison(before, after)


def test_build_table1_skips_missing_rows(tmp_path: Path) -> None:
    tags = ["position"] * 8
    _write_results(tmp_path / utils.ORIGINAL_SD15, [False] * 8, tags)
    _write_results(tmp_path / utils.TABLE1_ROWS["oracle"], [True] * 6 + [False] * 2, tags)
    table = utils.build_table1(tmp_path)
    assert list(table.index) == ["original", "oracle"]
    assert table.loc["oracle", "macro"] == 75.0
    assert table.loc["oracle", "repairs"] == 6


# #############################################################################
# Critic output
# #############################################################################


def test_structured_edit_is_rendered() -> None:
    raw = json.dumps(
        {"decision": "edit",
         "edits": [{"type": "recolor", "object": "car", "color": "red", "total": 1}]}
    )
    out = utils.critic_to_instruction("structured", raw)
    assert out["decision"] == "edit"
    assert out["status"] == "ok"
    assert out["instruction"].startswith("Change the color of the car to red.")
    assert out["instruction"].endswith("and the background.")


def test_keep_has_no_instruction() -> None:
    out = utils.critic_to_instruction("structured", '{"decision": "keep", "edits": []}')
    assert out["decision"] == "keep"
    assert out["instruction"] is None


@pytest.mark.parametrize(
    "raw",
    [
        "no json here",
        '{"decision": "edit", "edits": []}',
        '{"decision": "edit", "edits": [{"type": "move", "object": "cat"}]}',
        '{"decision": "edit", "edits": [{"type": "add", "object": "cup", "count_to_add": 0, "total": 1}]}',
    ],
)
def test_invalid_output_becomes_review(raw: str) -> None:
    out = utils.critic_to_instruction("structured", raw)
    assert out["decision"] == "review"
    assert out["status"] == "invalid_output"
    assert out["instruction"] is None


def test_baseline_count_edit() -> None:
    raw = json.dumps(
        {"decision": "edit", "edit_type": "excess_count", "target": "apple",
         "count": 2, "extras": ["the apple on the right"]}
    )
    out = utils.critic_to_instruction("baseline", raw)
    assert out["instruction"].startswith(
        "Remove the apple on the right, leaving exactly two apples."
    )


def test_render_instruction_plural_and_order() -> None:
    text = utils.render_instruction(
        [{"type": "add", "object": "teddy bear", "color": None, "count_to_add": 2,
          "total": 3, "relation": None, "reference": None}]
    )
    assert text.startswith("Add two more teddy bears in a clear, visible area of the scene, "
                           "leaving exactly three teddy bears.")


def test_unknown_style() -> None:
    with pytest.raises(ValueError):
        utils.critic_to_instruction("free_text", "{}")
