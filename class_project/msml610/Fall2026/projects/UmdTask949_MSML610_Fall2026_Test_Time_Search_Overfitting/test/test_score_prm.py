"""Checks of the process reward model stage that need no model: the steps, the chat, the scores
of a candidate, and the pass in chunks. A fake tokenizer and a fake scorer stand for the model."""

import importlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HARNESS = Path(__file__).resolve().parents[1] / "harness"
SEP = 7


@pytest.fixture
def prm(monkeypatch):
    monkeypatch.syspath_prepend(str(HARNESS))
    return importlib.import_module("score_prm")


class FakeTok:
    """One id per word; the step token has the id SEP. The template adds one id per turn."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and not add_generation_prompt
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        return " | ".join(m["content"] for m in messages)

    def encode(self, text):
        words = [w for w in re.split(r"(<extra_0>)|\s+", text) if w]
        return [SEP if w == "<extra_0>" else 100 + len(w) for w in words]


def fake_scorer(calls):
    """Reward of a step: 1 / (1 + number of ids since the previous step token)."""

    def score_batch(seqs):
        calls.append(len(seqs))
        out = []
        for ids in seqs:
            gaps, last = [], -1
            for i, t in enumerate(ids):
                if t == SEP:
                    gaps.append(i - last - 1)
                    last = i
            out.append(1.0 / (1.0 + np.array(gaps)))
        return out

    return score_batch


def toy_items():
    rng = np.random.default_rng(0)
    rows = []
    for p in ("b", "a", "c"):
        for i in range(5):
            lines = [
                " ".join(["w"] * int(rng.integers(1, 6)))
                for _ in range(int(rng.integers(0, 5)))
            ]
            rows.append((p, i, f"question {p}", "\n\n".join(lines)))
    cols = ["problem_id", "sample_idx", "question", "response"]
    return (
        pd.DataFrame(rows, columns=cols)
        .sort_values(cols[:2])
        .reset_index(drop=True)
    )


def encoder(prm, max_tokens=4096):
    def encode_one(question, response):
        steps = prm.split_steps(response, "\n")
        ids, kept = prm.encode(
            FakeTok(), "sys", question, steps, SEP, max_tokens
        )
        return ids, len(steps), kept

    return encode_one


def test_steps_are_the_non_empty_pieces(prm):
    text = " a b \n\n  \nc\n\nd e\n"
    assert prm.split_steps(text, "\n") == ["a b", "c", "d e"]
    assert prm.split_steps("x\ny\n\nz", "\n\n") == ["x\ny", "z"]
    assert prm.split_steps("", "\n") == prm.split_steps(None, "\n") == []


def test_chat_has_one_step_token_after_every_step(prm):
    ids, kept = prm.encode(FakeTok(), "sys", "q", ["a b", "c"], SEP)
    assert kept == 2 and ids.count(SEP) == 2 and ids[-1] == SEP
    text = prm.chat_text(FakeTok(), "sys", "q", ["a b", "c"])
    assert text == "sys | q | a b<extra_0>c<extra_0>"


def test_long_chat_drops_its_last_steps(prm):
    steps = ["w w w"] * 10
    full, kept = prm.encode(FakeTok(), "sys", "q", steps, SEP)
    assert kept == 10
    # 4 ids before the steps (sys, |, q, |) and 4 per step.
    ids, kept = prm.encode(
        FakeTok(), "sys", "q", steps, SEP, max_tokens=4 + 4 * 6 + 3
    )
    assert kept == 6 and ids == full[: 4 + 4 * 6]
    assert prm.encode(FakeTok(), "sys", "q", steps, SEP, max_tokens=5) == ([], 0)
    assert prm.encode(FakeTok(), "sys", "q", [], SEP) == ([], 0)


def test_step_token_inside_the_text_gives_no_score(prm):
    assert prm.encode(FakeTok(), "sys", "q", ["a <extra_0> b"], SEP) == ([], 0)


def test_scores_of_a_candidate(prm):
    s = prm.summarize([0.5, 0.1, 0.9])
    assert s == pytest.approx(
        {"score": 0.5, "score_min": 0.1, "score_max": 0.9, "score_last": 0.9}
    )
    assert all(np.isnan(v) for v in prm.summarize([]).values())


def test_rows_keep_their_order_and_their_rewards(prm):
    items, calls = toy_items(), []
    table = prm.score_rows(items, encoder(prm), fake_scorer(calls), 4)
    assert table[prm.KEY].equals(items[prm.KEY])
    assert max(calls) <= 4
    for row, text in zip(table.itertuples(), items.response):
        steps = prm.split_steps(text, "\n")
        want = [1.0 / (1.0 + len(s.split())) for s in steps]
        # The first step also has the 5 ids of the system and user turns before it.
        if want:
            want[0] = 1.0 / (1.0 + len(steps[0].split()) + 5)
        assert row.steps == pytest.approx(want, rel=1e-6)
        assert row.n_steps == row.n_scored == len(steps)
        if steps:
            assert row.score == pytest.approx(np.mean(want), rel=1e-6)
            assert row.score_last == pytest.approx(want[-1], rel=1e-6)
        else:
            assert np.isnan(row.score) and row.n_input == 0


def test_wrong_number_of_rewards_is_an_error(prm):
    def short(seqs):
        return [np.zeros(0) for _ in seqs]

    with pytest.raises(ValueError, match="one reward per step"):
        prm.score_rows(toy_items(), encoder(prm), short, 4)


def test_pass_in_chunks_resumes_and_matches_one_pass(prm, tmp_path):
    items, tag = toy_items(), {"split": "line"}
    whole = prm.score_rows(items, encoder(prm), fake_scorer([]), 4)
    calls = []
    args = (
        items,
        encoder(prm),
        fake_scorer(calls),
        4,
        4,
        tmp_path / "parts",
        tag,
    )
    table = prm.score_parts(*args)
    pd.testing.assert_frame_equal(table, whole)
    assert len(list((tmp_path / "parts").glob("part_*.parquet"))) == 4
    # A second pass finds every part and scores nothing.
    first = len(calls)
    pd.testing.assert_frame_equal(prm.score_parts(*args), whole)
    assert len(calls) == first
    # A missing part is the only one that is scored again.
    (tmp_path / "parts" / "part_00001.parquet").unlink()
    pd.testing.assert_frame_equal(prm.score_parts(*args), whole)
    assert 0 < len(calls) - first <= 1
    with pytest.raises(ValueError, match="other settings"):
        prm.score_parts(*args[:-1], {"split": "paragraph"})


def test_items_need_every_problem_and_unique_keys(prm, tmp_path):
    items = toy_items()
    (tmp_path / "candidates").mkdir()
    items[prm.KEY + ["response"]].to_parquet(
        tmp_path / "candidates" / "s0.parquet"
    )
    probs = items[["problem_id", "question"]].drop_duplicates()
    probs.assign(gold="secret").to_parquet(tmp_path / "problems.parquet")
    loaded = prm.load_items(tmp_path)
    assert list(loaded.columns) == prm.KEY + ["response", "question"]
    assert loaded[prm.KEY].equals(items[prm.KEY])
    probs.iloc[1:].to_parquet(tmp_path / "problems.parquet")
    with pytest.raises(ValueError, match="cover exactly"):
        prm.load_items(tmp_path)


def test_spread_takes_both_ends(prm):
    order = np.arange(100)[::-1]
    picked = prm.spread(order, 5)
    assert picked[0] == 99 and picked[-1] == 0 and len(picked) == 5
    assert prm.spread(order, 500) is order


def test_card_and_batch_checks(prm):
    scorer = fake_scorer([])
    got, ok = prm.card_check(FakeTok(), scorer, SEP)
    assert len(got) == 4 and not ok

    def exact(seqs):
        return [np.array(prm.CARD_REWARDS) for _ in seqs]

    assert prm.card_check(FakeTok(), exact, SEP)[1]
    ids = [prm.encode(FakeTok(), "s", "q", ["a", "b c"], SEP)[0]] * 3
    assert prm.batch_check(ids, scorer) == 0.0
