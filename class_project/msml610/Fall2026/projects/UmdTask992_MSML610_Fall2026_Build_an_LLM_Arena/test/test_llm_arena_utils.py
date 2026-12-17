"""
Unit tests for `llm_arena_utils.py`.

Import as:

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.test.test_llm_arena_utils as tlaruti
"""

import contextlib
import http.server
import json
import logging
import os
import tempfile
import threading

import pandas as pd
import pytest

import helpers.hunit_test as hunitest

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)


def _conversation(prompt: str, answer: str) -> list:
    return [
        {"role": "user", "content": prompt + " (turn 1)"},
        {"role": "assistant", "content": answer + " one"},
        {"role": "user", "content": prompt + " (turn 2)"},
        {"role": "assistant", "content": answer + " two"},
    ]


def _raw_frames() -> dict:
    human = pd.DataFrame(
        [
            {
                "question_id": 81,
                "model_a": "zeta",
                "model_b": "alpha",
                "winner": "model_a",
                "judge": "expert_1",
                "conversation_a": _conversation("Q81", "zeta says"),
                "conversation_b": _conversation("Q81", "alpha says"),
                "turn": 1,
            },
            {
                "question_id": 112,
                "model_a": "alpha",
                "model_b": "zeta",
                "winner": "tie (bothbad)",
                "judge": "author_0",
                "conversation_a": _conversation("Q112", "alpha says"),
                "conversation_b": _conversation("Q112", "zeta says"),
                "turn": 2,
            },
        ]
    )
    llm = human.iloc[:1].assign(judge="gpt4_pair", winner="model_b")
    return {"human": human, "gpt4_pair": llm}


# #############################################################################
# Test_make_vote
# #############################################################################


class Test_make_vote(hunitest.TestCase):
    def test_sorts_contestants_and_flips_winner(self) -> None:
        """
        Check that a vote listed as zeta-vs-alpha is stored as alpha-vs-zeta.
        """
        vote = lautils.make_vote(
            vote_id="v1",
            source="test",
            question_id=81,
            category="writing",
            turn=1,
            contestants=("zeta", "alpha"),
            answers=("zeta text", "alpha text here"),
            winner="a",
            judge_type="human",
            judge_id="me",
            shown_first=0,
        )
        self.assertEqual(vote["contestant_a"], "alpha")
        self.assertEqual(vote["contestant_b"], "zeta")
        self.assertEqual(vote["winner"], "b")
        self.assertEqual(vote["answer_a"], "alpha text here")
        self.assertEqual(vote["words_a"], 3)
        self.assertEqual(vote["shown_first"], "b")

    def test_rejects_bad_input(self) -> None:
        """
        Check that unknown winners and self-pairs raise errors.
        """
        common = dict(
            vote_id="v1",
            source="test",
            question_id=81,
            category="writing",
            turn=1,
            answers=("x", "y"),
            judge_type="human",
            judge_id="me",
        )
        with self.assertRaises(ValueError):
            lautils.make_vote(contestants=("a", "b"), winner="left", **common)
        with self.assertRaises(ValueError):
            lautils.make_vote(contestants=("a", "a"), winner="a", **common)


# #############################################################################
# Test_build_vote_log
# #############################################################################


class Test_build_vote_log(hunitest.TestCase):
    def test_converts_mt_bench_rows(self) -> None:
        """
        Check winners, turns, judge types and answer text of converted votes.
        """
        votes = lautils.build_vote_log(_raw_frames())
        self.assertEqual(len(votes), 3)
        first = votes.iloc[0]
        self.assertEqual((first["contestant_a"], first["winner"]), ("alpha", "b"))
        self.assertEqual(first["answer_b"], "zeta says one")
        second = votes.iloc[1]
        self.assertEqual((second["winner"], second["turn"]), ("tie", 2))
        self.assertEqual(second["answer_a"], "alpha says two")
        self.assertEqual(list(votes["judge_type"]), ["human", "human", "llm"])
        self.assertEqual(list(votes["category"]), ["writing", "math", "writing"])

    def test_real_mt_bench_record(self) -> None:
        """
        Check turn extraction on a real record (human split, rows 1700-1701, question 121).
        """
        conversation_a = [
            {"role": "user", "content": "Develop a Python program that reads all the text files under a directory and returns top-5 words with the most number of occurrences."},
            {"role": "assistant", "content": "```\nimport collections\n...\n```"},
            {"role": "user", "content": "Can you parallelize it?"},
            {"role": "assistant", "content": "Yes, the program can be parallelized by using multiple threads to read the files and compute the word counts in parallel."},
        ]
        conversation_b = [
            conversation_a[0],
            {"role": "assistant", "content": "Here is a Python program that reads all the text files under a directory and returns top-5 words with the most number of occurrences:"},
            conversation_a[2],
            {"role": "assistant", "content": "Yes, I can parallelize it."},
        ]
        row = {
            "question_id": 121,
            "model_a": "alpaca-13b",
            "model_b": "llama-13b",
            "winner": "model_a",
            "judge": "author_5",
            "conversation_a": conversation_a,
            "conversation_b": conversation_b,
        }
        human = pd.DataFrame([dict(row, turn=1), dict(row, turn=2)])
        votes = lautils.build_vote_log({"human": human})
        second = votes.iloc[1]
        self.assertEqual((second["category"], second["turn"], second["winner"]), ("coding", 2, "a"))
        self.assertEqual(second["answer_b"], "Yes, I can parallelize it.")
        self.assertEqual(second["words_b"], 5)
        self.assertTrue(votes.iloc[0]["answer_b"].startswith("Here is a Python program"))

    def test_answer_bank_has_one_row_per_answer(self) -> None:
        """
        Check that repeated answers collapse to one row per question, turn and contestant.
        """
        bank = lautils.build_answer_bank(_raw_frames())
        self.assertEqual(len(bank), 4)
        self.assertEqual(set(bank["contestant"]), {"alpha", "zeta"})


# #############################################################################
# Test_fit_bradley_terry
# #############################################################################


class Test_fit_bradley_terry(hunitest.TestCase):
    def test_ties_count_half(self) -> None:
        """
        Check that one win and one tie give 1.5 wins and 0.5 wins.
        """
        votes = pd.DataFrame(
            {
                "contestant_a": ["p", "p"],
                "contestant_b": ["q", "q"],
                "winner": ["a", "tie"],
            }
        )
        wins = lautils.get_win_matrix(votes)
        self.assertEqual(wins.loc["p", "q"], 1.5)
        self.assertEqual(wins.loc["q", "p"], 0.5)

    def test_recovers_simulated_ratings(self) -> None:
        """
        Check that ratings fitted on 20,000 simulated votes are within 15 points of the truth.
        """
        true = pd.Series({"a": 1150.0, "b": 1050.0, "c": 1000.0, "d": 800.0})
        votes = lautils.simulate_votes(true, 20000, seed=3)
        fitted = lautils.fit_bradley_terry(votes, prior=0.0)
        gap = (fitted - fitted.mean()) - (true - true.mean())
        self.assertLess(gap.abs().max(), 15)
        self.assertEqual(list(fitted.index), ["a", "b", "c", "d"])

    def test_needs_prior_when_a_contestant_never_wins(self) -> None:
        """
        Check that a contestant with no wins raises without a prior and is finite with one.
        """
        votes = pd.DataFrame(
            {"contestant_a": ["p", "p"], "contestant_b": ["q", "r"], "winner": ["a", "a"]}
        )
        with self.assertRaises(ValueError):
            lautils.fit_bradley_terry(votes, prior=0.0)
        ratings = lautils.fit_bradley_terry(votes, prior=1.0)
        self.assertTrue(ratings.notna().all())

    def test_bootstrap_intervals_contain_rating(self) -> None:
        """
        Check that each bootstrap interval contains the point estimate.
        """
        true = pd.Series({"a": 1100.0, "b": 1000.0, "c": 900.0})
        votes = lautils.simulate_votes(true, 3000, seed=5, tie_prob=0.2)
        table = lautils.bootstrap_ratings(votes, n_boot=200, seed=0)
        self.assertTrue(((table["ci_low"] <= table["rating"]) & (table["rating"] <= table["ci_high"])).all())
        self.assertAlmostEqual(table["top1_share"].sum(), 1.0)


# #############################################################################
# Test_arena_session
# #############################################################################


def _small_bank() -> pd.DataFrame:
    rows = []
    for question_id in (81, 112):
        for contestant in ("alpha", "beta", "gamma"):
            rows.append(
                {
                    "source": "test",
                    "question_id": question_id,
                    "category": lautils.get_category(question_id),
                    "turn": 1,
                    "contestant": contestant,
                    "prompt": f"Q{question_id}",
                    "answer": f"{contestant} answers Q{question_id}",
                }
            )
    return pd.DataFrame(rows, columns=lautils.ANSWER_BANK_COLUMNS)


class Test_arena_session(hunitest.TestCase):
    def test_serves_every_pair_once(self) -> None:
        """
        Check that a session serves each of the 6 (question, pair) combinations once.
        """
        with tempfile.TemporaryDirectory() as tmp:
            session = lautils.ArenaSession(
                _small_bank(), os.path.join(tmp, "votes.csv"), voter="tester", seed=0
            )
            served = []
            while (pair := session.next_pair()) is not None:
                self.assertNotEqual(pair["left"], pair["right"])
                self.assertEqual(pair["answer_left"], f"{pair['left']} answers Q{pair['question_id']}")
                served.append((pair["question_id"], *sorted((pair["left"], pair["right"]))))
            self.assertEqual(len(served), 6)
            self.assertEqual(len(set(served)), 6)

    def test_records_votes_and_resumes(self) -> None:
        """
        Check the stored row of a vote and that a new session skips voted pairs.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "votes", "arena.csv")
            session = lautils.ArenaSession(_small_bank(), path, voter="tester", seed=1)
            pair = session.next_pair()
            vote = session.record("left")
            self.assertEqual(vote["winner"], "a" if pair["left"] < pair["right"] else "b")
            self.assertEqual(vote["shown_first"], "a" if pair["left"] < pair["right"] else "b")
            self.assertEqual((vote["judge_type"], vote["judge_id"]), ("human", "tester"))
            session.next_pair()
            session.record("tie")
            stored = lautils.load_arena_votes(path)
            self.assertEqual(len(stored), 2)
            self.assertEqual(stored.iloc[1]["winner"], "tie")
            resumed = lautils.ArenaSession(_small_bank(), path, voter="tester", seed=2)
            self.assertEqual(resumed.n_left, 4)
            other = lautils.ArenaSession(_small_bank(), path, voter="someone_else")
            self.assertEqual(other.n_left, 6)

    def test_missing_file_gives_empty_log(self) -> None:
        """
        Check that loading votes before any vote exists returns an empty vote log.
        """
        votes = lautils.load_arena_votes("/nonexistent/arena.csv")
        self.assertEqual(len(votes), 0)
        self.assertEqual(list(votes.columns), lautils.VOTE_LOG_COLUMNS)


class Test_get_reference_verdicts(hunitest.TestCase):
    def test_summarizes_expert_and_judge_votes(self) -> None:
        """
        Check the one-line summary of the MT-Bench votes on a pair.
        """
        votes = lautils.build_vote_log(_raw_frames())
        text = lautils.get_reference_verdicts(votes, 81, 1, ("zeta", "alpha"))
        self.assertEqual(text, "Experts: zeta 1. GPT-4 judge: alpha 1.")
        text = lautils.get_reference_verdicts(votes, 112, 1, ("alpha", "zeta"))
        self.assertEqual(text, "Experts: no vote. GPT-4 judge: no vote.")
        text = lautils.get_reference_verdicts(votes, 112, 2, ("alpha", "zeta"))
        self.assertEqual(text, "Experts: no vote. Paper authors: tie 1. GPT-4 judge: no vote.")


# #############################################################################
# Test_judge_audit
# #############################################################################


def _vote(vote_id: str, judge: str, winner: str, question_id: int = 81, pair=("p", "q"), words=(10, 20)) -> dict:
    return lautils.make_vote(
        vote_id=vote_id,
        source="mt_bench",
        question_id=question_id,
        category=lautils.get_category(question_id),
        turn=1,
        contestants=pair,
        answers=(" ".join(["w"] * words[0]), " ".join(["w"] * words[1])),
        winner=winner,
        judge_type="llm" if judge == "gpt4_pair" else "human",
        judge_id=judge,
    )


def _audit_votes() -> pd.DataFrame:
    rows = [
        _vote("e1", "expert_1", "a"),
        _vote("e2", "expert_2", "b"),
        _vote("e3", "expert_3", "tie"),
        _vote("a1", "author_1", "a"),
        _vote("g1", "gpt4_pair", "b"),
        _vote("e4", "expert_1", "b", question_id=82),
        _vote("g2", "gpt4_pair", "b", question_id=82),
    ]
    return pd.DataFrame(rows, columns=lautils.VOTE_LOG_COLUMNS)


class Test_judge_audit(hunitest.TestCase):
    def test_groups_and_matching(self) -> None:
        """
        Check judge groups and how many pairs of votes are formed.
        """
        votes = _audit_votes()
        self.assertEqual(
            list(lautils.get_judge_group(votes)),
            ["expert", "expert", "expert", "author", "gpt4_pair", "expert", "gpt4_pair"],
        )
        experts = lautils.select_group(votes, "expert")
        gpt4 = lautils.select_group(votes, "gpt4_pair")
        self.assertEqual(len(lautils.match_votes(experts, gpt4)), 4)
        self.assertEqual(len(lautils.match_votes(experts)), 3)

    def test_agreement_with_and_without_ties(self) -> None:
        """
        Check agreement counts in the two MT-Bench setups.
        """
        votes = _audit_votes()
        pairs = lautils.match_votes(lautils.select_group(votes, "expert"), lautils.select_group(votes, "gpt4_pair"))
        self.assertEqual(lautils.get_agreement(pairs, ties=True), (2, 4))
        self.assertEqual(lautils.get_agreement(pairs, ties=False), (2, 3))
        rate, low, high = lautils.agreement_interval(pairs, ties=True, n_boot=200)
        self.assertAlmostEqual(rate, 0.5)
        self.assertTrue(low <= rate <= high)

    def test_kappa(self) -> None:
        """
        Check that identical votes give kappa 1 and a known split gives 0.
        """
        same = pd.DataFrame({"winner_x": ["a", "b", "tie"], "winner_y": ["a", "b", "tie"]})
        self.assertAlmostEqual(lautils.cohen_kappa(same), 1.0)
        chance = pd.DataFrame({"winner_x": ["a", "a", "b", "b"], "winner_y": ["a", "b", "a", "b"]})
        self.assertAlmostEqual(lautils.cohen_kappa(chance), 0.0)

    def test_paper_check_flags_matches(self) -> None:
        """
        Check that the paper's own numbers are recognized as a match.
        """
        table = lautils.MT_BENCH_PAPER_AGREEMENT.copy()
        check = lautils.compare_with_paper(table)
        self.assertTrue(check["same_count"].all())
        self.assertTrue(check["same_rate"].all())

    def test_length_and_win_rate_shift(self) -> None:
        """
        Check the longer-answer share, the disagreement share and the win-rate shift.
        """
        votes = _audit_votes()
        pairs = lautils.match_votes(lautils.select_group(votes, "expert"), lautils.select_group(votes, "gpt4_pair"))
        share, n = lautils.longer_answer_share(pairs, winner_column="winner_y")
        self.assertEqual((share, n), (1.0, 4))
        share, n = lautils.longer_answer_share(pairs, winner_column="winner_x")
        self.assertEqual((share, n), (2 / 3, 3))
        share, n = lautils.disagreement_length_share(pairs)
        self.assertEqual((share, n), (1.0, 1))
        shift = lautils.win_rate_shift(pairs)
        self.assertAlmostEqual(shift.loc["q", "win_rate_y"], 1.0)
        self.assertAlmostEqual(shift.loc["q", "win_rate_x"], 0.625)
        self.assertAlmostEqual(shift.loc["q", "shift"], 0.375)


# #############################################################################
# Test_vote_budget
# #############################################################################


class Test_vote_budget(hunitest.TestCase):
    def test_kendall_tau(self) -> None:
        """
        Check Kendall's tau on identical and reversed orders.
        """
        x = pd.Series([3.0, 2.0, 1.0]).to_numpy()
        self.assertEqual(lautils._kendall_tau(x, x), 1.0)
        self.assertEqual(lautils._kendall_tau(x, x[::-1]), -1.0)

    def test_settled_pairs(self) -> None:
        """
        Check that well separated pairs are settled and a near-tie is not.
        """
        true = pd.Series({"a": 1200.0, "b": 1000.0, "c": 998.0})
        votes = lautils.simulate_votes(true, 3000, seed=4)
        settled = lautils.get_settled_pairs(votes, n_boot=300).set_index(["stronger", "weaker"])
        self.assertTrue(settled.loc[("a", "b"), "settled"])
        self.assertTrue(settled.loc[("a", "c"), "settled"])
        self.assertEqual(settled["settled"].sum(), 2)

    def test_stability_and_replay(self) -> None:
        """
        Check that stability metrics stay in [0, 1] and improve with more votes.
        """
        true = pd.Series({"a": 1150.0, "b": 1050.0, "c": 950.0, "d": 850.0})
        votes = lautils.simulate_votes(true, 1500, seed=6, tie_prob=0.2)
        settled = lautils.get_settled_pairs(votes, n_boot=200)
        stability = lautils.subsample_stability(votes, [30, 300, 1200], n_rep=50, settled=settled)
        self.assertTrue(stability[["top1", "settled_accuracy", "all_settled"]].stack().between(0, 1).all())
        self.assertGreaterEqual(stability["settled_accuracy"].iloc[-1], stability["settled_accuracy"].iloc[0])
        replay = lautils.replay_pairing(votes, max_votes=200, n_runs=5, settled=settled)
        self.assertEqual(set(replay["strategy"]), {"random", "uncertain", "mixed"})
        self.assertEqual(replay["votes"].min(), 12)
        self.assertEqual(replay["votes"].max(), 200)

    def test_gap_simulation(self) -> None:
        """
        Check that wider gaps are easier to order and the per-pair formula.
        """
        sim = lautils.simulate_vote_budget((25, 100), (500,), n_rep=100, seed=1)
        by_gap = sim.set_index("gap")["all_adjacent"]
        self.assertGreater(by_gap[100], by_gap[25])
        self.assertAlmostEqual(lautils.votes_per_pair_needed(100), 45.1, delta=0.5)
        self.assertAlmostEqual(lautils.votes_per_pair_needed(25), 741, delta=5)
        reached = lautils.first_budget_reaching(sim, "all_adjacent", 0.0, by="gap")
        self.assertEqual(reached[100], 500)


# #############################################################################
# Test_groups
# #############################################################################


class Test_groups(hunitest.TestCase):
    def test_ratings_by_group_and_correlation(self) -> None:
        """
        Check per-group ratings, leaders and the rank correlation.
        """
        true = pd.Series({"a": 1200.0, "b": 1000.0, "c": 800.0})
        votes = pd.concat(
            [lautils.simulate_votes(true, 600, seed=s).assign(category=c) for s, c in ((1, "math"), (2, "writing"))],
            ignore_index=True,
        )
        ratings = lautils.ratings_by_group(votes, "category", n_boot=50)
        self.assertEqual(set(ratings["category"]), {"math", "writing"})
        leaders = lautils.top_by_group(ratings)
        self.assertEqual(list(leaders["leader"]), ["a", "a"])
        a = pd.Series({"a": 3.0, "b": 2.0, "c": 1.0})
        self.assertAlmostEqual(lautils.rank_correlation(a, a), 1.0)
        self.assertAlmostEqual(lautils.rank_correlation(a, -a), -1.0)


# #############################################################################
# Test_generation
# #############################################################################


_SETTINGS = {
    "greedy": dict(lautils.GREEDY),
    "hot": {"temperature": 1.5, "top_p": 1.0, "top_k": 0, "min_p": 0.1, "repeat_penalty": 1.0, "seed": 7},
}


def _questions() -> pd.DataFrame:
    rows = []
    for question_id, category in ((81, "writing"), (111, "math")):
        for turn in (1, 2):
            rows.append({"question_id": question_id, "category": category, "turn": turn, "prompt": f"Q{question_id} turn {turn}"})
    return pd.DataFrame(rows)


class _FakeClient:
    model = "fake-model"

    def __init__(self, reply=None, fail_once: str = "") -> None:
        self.calls = []
        self.reply = reply or (lambda messages, sampling, seed: f"T{sampling['temperature']} s{seed} " + messages[-1]["content"])
        self.fail_once = fail_once

    def check_sampling(self, sampling: dict) -> None:
        pass

    def describe(self) -> dict:
        return {"kind": "fake"}

    def chat(self, messages, sampling, *, max_tokens, seed):
        self.calls.append({"messages": list(messages), "sampling": dict(sampling), "seed": seed, "max_tokens": max_tokens})
        if self.fail_once and self.fail_once in messages[-1]["content"]:
            self.fail_once = ""
            raise RuntimeError("server went away")
        return {"text": self.reply(messages, sampling, seed), "finish_reason": "stop", "prompt_tokens": 12, "completion_tokens": 5, "seconds": 0.01}


class Test_generation(hunitest.TestCase):
    def test_settings_and_ids(self) -> None:
        """
        Check that settings must list every sampler parameter and ids reject the separator.
        """
        lautils.check_setting("greedy", lautils.GREEDY)
        with self.assertRaises(ValueError):
            lautils.check_setting("partial", {"temperature": 1.0})
        with self.assertRaises(ValueError):
            lautils.check_setting("typo", {**lautils.GREEDY, "top_pp": 0.9})
        self.assertEqual(lautils.make_contestant_id("m", "greedy"), "m|greedy")
        with self.assertRaises(ValueError):
            lautils.make_contestant_id("m|x", "greedy")

    def test_generates_both_turns_and_resumes(self) -> None:
        """
        Check rows, seeds and turn-2 history, then that a rerun only fills the answer that failed.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "runs", "answers.csv")
            client = _FakeClient(fail_once="Q111 turn 2")
            answers = lautils.generate_answers(
                _questions(), client, path, model="m", settings=_SETTINGS, turns=(1, 2), seed=3, progress=False
            )
            self.assertEqual(len(client.calls), 8)
            self.assertEqual(len(answers), 7)
            row = answers[(answers["contestant"] == "m|hot") & (answers["question_id"] == 81) & (answers["turn"] == 1)].iloc[0]
            self.assertEqual((row["seed"], row["min_p"], row["setting"], row["backend_model"]), (7, 0.1, "hot", "fake-model"))
            self.assertEqual(row["answer"], "T1.5 s7 Q81 turn 1")
            greedy_seed = answers.loc[answers["contestant"] == "m|greedy", "seed"].unique()
            self.assertEqual(list(greedy_seed), [3])
            turn2 = next(c for c in client.calls if c["messages"][-1]["content"] == "Q81 turn 2" and c["seed"] == 7)
            self.assertEqual([m["role"] for m in turn2["messages"]], ["user", "assistant", "user"])
            self.assertEqual(turn2["messages"][1]["content"], "T1.5 s7 Q81 turn 1")
            rerun = _FakeClient()
            answers = lautils.generate_answers(_questions(), rerun, path, model="m", settings=_SETTINGS, turns=(1, 2), progress=False)
            self.assertEqual(len(rerun.calls), 1)
            self.assertEqual(len(answers), 8)
            self.assertEqual(set(answers.columns), set(lautils.GENERATION_COLUMNS))
            summary = lautils.summarize_answers(answers)
            self.assertEqual(summary.loc[(1, "m|greedy"), "answers"], 2)

    def test_parallel_matches_sequential(self) -> None:
        """
        Check that parallel requests write the same answers as one request at a time.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tables = []
            for workers in (1, 3):
                path = os.path.join(tmp, f"answers_{workers}.csv")
                lautils.generate_answers(_questions(), _FakeClient(), path, model="m", settings=_SETTINGS, turns=(1, 2), workers=workers, progress=False)
                table = lautils.load_answers(path).drop(columns="seconds")
                tables.append(table.sort_values(["question_id", "turn", "contestant"]).reset_index(drop=True))
        self.assertEqual(len(tables[1]), 8)
        self.assertTrue(tables[0].equals(tables[1]))

    def test_coverage_and_store(self) -> None:
        """
        Check the coverage count of a partial run and the response store round trip.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "answers.csv")
            client = _FakeClient(fail_once="Q111 turn 1")
            answers = lautils.generate_answers(_questions(), client, path, model="m", settings=_SETTINGS, progress=False)
            coverage = lautils.check_coverage(answers, ["m|greedy", "m|hot"], [81, 111], [1, 2]).set_index(["contestant", "turn"])
            self.assertEqual(int(coverage["expected"].sum()), 8)
            self.assertEqual(int(coverage["present"].sum()), 3)
            self.assertEqual(int(coverage.loc[("m|greedy", 1), "missing"]) + int(coverage.loc[("m|hot", 1), "missing"]), 1)
            self.assertEqual(int(coverage.loc[("m|hot", 2), "missing"]), 2)
            pytest.importorskip("pyarrow")
            store = lautils.save_responses(answers, os.path.join(tmp, "responses", "responses.parquet"))
            loaded = lautils.load_responses(store)
        self.assertEqual(list(loaded.columns), lautils.GENERATION_COLUMNS)
        self.assertEqual(sorted(loaded["answer"]), sorted(answers["answer"]))
        self.assertEqual(list(loaded["setting"]), sorted(loaded["setting"]))

    def test_empty_answer_survives_round_trip(self) -> None:
        """
        Check that an empty answer and an answer reading "NA" are kept as text.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "answers.csv")
            texts = iter(["", "NA"])
            client = _FakeClient(reply=lambda messages, sampling, seed: next(texts))
            questions = _questions()
            answers = lautils.generate_answers(
                questions[questions["question_id"] == 81], client, path, model="m", settings=_SETTINGS, progress=False
            )
            self.assertEqual(sorted(answers["answer"]), ["", "NA"])


# #############################################################################
# Test_clients
# #############################################################################


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if self.path == "/api/chat":
            reply = {"message": {"role": "assistant", "content": "ollama says hi"}, "done_reason": "length", "prompt_eval_count": 7, "eval_count": 3}
        else:
            reply = {"choices": [{"message": {"content": "openai says hi"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}
        data = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        data = json.dumps({"version": "0.0-test"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


@contextlib.contextmanager
def _local_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


class Test_clients(hunitest.TestCase):
    def test_ollama_sends_every_sampler_parameter(self) -> None:
        """
        Check the request body of the Ollama client and how it reads the reply.
        """
        with _local_server() as (server, url):
            client = lautils.make_client({"kind": "ollama", "model": "tiny", "base_url": url, "num_ctx": 2048, "extra": {"think": False}})
            reply = client.chat([{"role": "user", "content": "hi"}], _SETTINGS["hot"], max_tokens=64, seed=5)
            self.assertEqual(client.describe()["server_version"], "0.0-test")
        body = server.requests[0]["body"]
        self.assertEqual(server.requests[0]["path"], "/api/chat")
        self.assertEqual(
            body["options"],
            {"temperature": 1.5, "top_p": 1.0, "top_k": 0, "min_p": 0.1, "repeat_penalty": 1.0, "seed": 5, "num_predict": 64, "num_ctx": 2048},
        )
        self.assertEqual((body["stream"], body["think"]), (False, False))
        self.assertEqual((reply["text"], reply["finish_reason"], reply["completion_tokens"]), ("ollama says hi", "length", 3))

    def test_openai_refuses_unsent_parameters(self) -> None:
        """
        Check that a plain OpenAI-compatible client refuses min-p but runs greedy and top-p settings.
        """
        client = lautils.OpenAIClient("tiny", base_url="http://127.0.0.1:9/v1")
        with self.assertRaises(ValueError):
            client.check_sampling(_SETTINGS["hot"])
        client.check_sampling(lautils.GREEDY)
        client.check_sampling({**lautils.GREEDY, "temperature": 0.7, "top_p": 0.9})

    def test_openai_extended_parameters_and_key(self) -> None:
        """
        Check renamed extended parameters, the API key header and how the reply is read.
        """
        os.environ["LLM_ARENA_TEST_KEY"] = "secret"
        try:
            with _local_server() as (server, url):
                client = lautils.make_client(
                    {
                        "kind": "openai",
                        "model": "tiny",
                        "base_url": url + "/v1",
                        "api_key_env": "LLM_ARENA_TEST_KEY",
                        "extended_sampling": True,
                        "param_names": {"repeat_penalty": "repetition_penalty"},
                    }
                )
                reply = client.chat([{"role": "user", "content": "hi"}], _SETTINGS["hot"], max_tokens=16, seed=1)
        finally:
            del os.environ["LLM_ARENA_TEST_KEY"]
        request = server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["auth"], "Bearer secret")
        self.assertEqual(request["body"]["min_p"], 0.1)
        self.assertEqual(request["body"]["repetition_penalty"], 1.0)
        self.assertNotIn("repeat_penalty", request["body"])
        self.assertEqual((reply["text"], reply["prompt_tokens"]), ("openai says hi", 4))

    def test_probe_flags_ignored_seed(self) -> None:
        """
        Check that the probe passes a seeded fake server and flags one that ignores seeds.
        """
        seeded = _FakeClient(reply=lambda messages, sampling, seed: "same" if sampling["temperature"] == 0 else f"draw {seed}")
        probe = lautils.probe_client(seeded, _SETTINGS, n_seeds=3)
        self.assertEqual(list(probe["ok"]), [True, True])
        counter = iter(range(100))
        unseeded = _FakeClient(reply=lambda messages, sampling, seed: f"draw {next(counter)}")
        probe = lautils.probe_client(unseeded, {"hot": _SETTINGS["hot"]}, n_seeds=3)
        self.assertEqual(list(probe["ok"]), [False])


    def test_parameter_probe_flags_ignored_parameter(self) -> None:
        """
        Check that a server ignoring top_k is flagged and parameters a client does not send are skipped.
        """
        def reply(messages, sampling, seed):
            return f"{seed} {sampling['top_p']} {sampling['min_p']} {sampling['repeat_penalty']}"

        probe = lautils.probe_parameters(_FakeClient(reply=reply)).set_index("parameter")
        self.assertEqual(probe["ok"].to_dict(), {"top_k": False, "top_p": True, "min_p": True, "repeat_penalty": True})
        with _local_server() as (server, url):
            plain = lautils.probe_parameters(lautils.OpenAIClient("tiny", base_url=url + "/v1")).set_index("parameter")
        self.assertEqual(len(server.requests), 6)
        self.assertFalse(plain.loc["top_p", "ok"])
        self.assertTrue(plain.loc[["top_k", "min_p", "repeat_penalty"], "ok"].isna().all())

# #############################################################################
# Test_llm_judge
# #############################################################################


def _judge_bank() -> pd.DataFrame:
    rows = []
    for question_id, category in ((81, "writing"), (111, "math")):
        for turn in (1, 2):
            for contestant, words in (("m|greedy", "short"), ("m|hot", "a much longer answer")):
                rows.append(
                    {
                        "source": "phase_b",
                        "question_id": question_id,
                        "category": category,
                        "turn": turn,
                        "contestant": contestant,
                        "prompt": f"Q{question_id} turn {turn}",
                        "answer": f"{words} {question_id}-{turn}",
                    }
                )
    return pd.DataFrame(rows, columns=lautils.ANSWER_BANK_COLUMNS)


_PROMPTS = {
    name: {"system_prompt": f"system {name}", "prompt_template": template}
    for name, template in (
        ("pair-v2", "{question}|{answer_a}|{answer_b}"),
        ("pair-v2-multi-turn", "{question_1}|{question_2}|{answer_a_1}|{answer_a_2}|{answer_b_1}|{answer_b_2}"),
        ("pair-math-v1", "{question}|{answer_a}|{answer_b}|ref {ref_answer_1}"),
        ("pair-math-v1-multi-turn", "{question_1}|{answer_a_2}|{answer_b_2}|ref {ref_answer_1}/{ref_answer_2}"),
    )
}
_REFERENCES = {(111, 1): "r1", (111, 2): "r2"}


class Test_llm_judge(hunitest.TestCase):
    def test_parse_verdict(self) -> None:
        """
        Check that the last verdict tag wins and a missing tag gives None.
        """
        self.assertEqual(lautils.parse_verdict('Format: "[[A]]", "[[B]]" or "[[C]]". ... Verdict: [[B]]'), "b")
        self.assertEqual(lautils.parse_verdict("Both are fine. [[C]]"), "tie")
        self.assertIsNone(lautils.parse_verdict("I cannot decide."))

    def test_matches(self) -> None:
        """
        Check match counts in both orders and matches drawn from a vote log.
        """
        pairs = lautils.all_pairs(["c", "a", "b", "a"])
        self.assertEqual(pairs, [("a", "b"), ("a", "c"), ("b", "c")])
        matches = lautils.get_matches([81, 82], pairs, turns=(1, 2))
        self.assertEqual(len(matches), 2 * 2 * 3 * 2)
        self.assertEqual(tuple(matches.iloc[1]), (81, 1, "b", "a"))
        votes = lautils.build_vote_log(_raw_frames())
        from_votes = lautils.matches_from_votes(votes)
        self.assertEqual(list(map(tuple, from_votes.to_numpy())), [(81, 1, "alpha", "zeta"), (81, 1, "zeta", "alpha")])

    def test_schedule_spreads_questions(self) -> None:
        """
        Check that each pair gets distinct questions from distinct categories, reproducibly.
        """
        categories = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]
        questions = pd.DataFrame(
            [{"question_id": 81 + 10 * i + j, "category": c, "turn": 1, "prompt": "q"} for i, c in enumerate(categories) for j in range(3)]
        )
        pairs = lautils.all_pairs(["a", "b", "c", "d"])
        matches = lautils.schedule_matches(questions, pairs, per_pair=4, seed=3)
        self.assertEqual(len(matches), 6 * 4 * 2)
        category = questions.set_index("question_id")["category"]
        per_pair = matches[matches["first"] < matches["second"]].groupby(["first", "second"])["question_id"]
        for _, ids in per_pair:
            self.assertEqual(ids.nunique(), 4)
            self.assertEqual(category[ids].nunique(), 4)
        self.assertGreater(per_pair.apply(tuple).nunique(), 1)
        again = lautils.schedule_matches(questions, pairs, per_pair=4, seed=3)
        self.assertTrue(matches.equals(again))
        everything = lautils.schedule_matches(questions, [("a", "b")], per_pair=100, both_orders=False)
        self.assertEqual(sorted(everything["question_id"]), sorted(questions["question_id"]))

    def test_messages_use_reference_and_history(self) -> None:
        """
        Check prompt choice, reference answers and turn-2 history in judge messages.
        """
        answers = lautils.index_answers(_judge_bank())
        common = {"first": "m|hot", "second": "m|greedy"}
        name, messages = lautils.build_judge_messages(answers, _PROMPTS, _REFERENCES, question_id=81, category="writing", turn=1, **common)
        self.assertEqual(name, "pair-v2")
        self.assertEqual(messages[0], {"role": "system", "content": "system pair-v2"})
        self.assertEqual(messages[1]["content"], "Q81 turn 1|a much longer answer 81-1|short 81-1")
        name, messages = lautils.build_judge_messages(answers, _PROMPTS, _REFERENCES, question_id=111, category="math", turn=2, **common)
        self.assertEqual(name, "pair-math-v1-multi-turn")
        self.assertEqual(messages[1]["content"], "Q111 turn 1|a much longer answer 111-2|short 111-2|ref r1/r2")

    def test_judge_votes_and_position_bias(self) -> None:
        """
        Check a judge that always picks assistant A: stored votes, diagnostics and merged orders.
        """
        bank = _judge_bank()
        matches = lautils.get_matches([81, 111], [("m|greedy", "m|hot")])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "judgments.csv")
            client = _FakeClient(reply=lambda messages, sampling, seed: "A is better. [[A]]")
            judgments = lautils.judge_matches(
                bank, matches, client, path, judge_id="j", prompts=_PROMPTS, references=_REFERENCES, progress=False
            )
            self.assertEqual(len(judgments), 4)
            self.assertEqual(client.calls[0]["sampling"], lautils.GREEDY)
            again = _FakeClient()
            lautils.judge_matches(bank, matches, again, path, judge_id="j", prompts=_PROMPTS, references=_REFERENCES, progress=False)
            self.assertEqual(again.calls, [])
        votes = lautils.judgments_to_votes(judgments, bank)
        self.assertEqual(list(votes["judge_type"].unique()), ["llm"])
        self.assertEqual(sorted(zip(votes["shown_first"], votes["winner"])), [("a", "a"), ("a", "a"), ("b", "b"), ("b", "b")])
        self.assertEqual(votes.iloc[0]["answer_b"], "a much longer answer 81-1")
        summary = lautils.summarize_judgments(judgments).iloc[0]
        self.assertEqual((summary["first_shown_wins"], summary["consistent_share"], summary["items_both_orders"]), (1.0, 0.0, 2))
        merged = lautils.combine_orders(votes)
        self.assertEqual(len(merged), 2)
        self.assertEqual(list(merged["winner"]), ["tie", "tie"])
        self.assertTrue(merged["shown_first"].isna().all())

    def test_parallel_judge(self) -> None:
        """
        Check that a judge run with parallel requests stores every match once.
        """
        bank = _judge_bank()
        matches = lautils.get_matches([81, 111], [("m|greedy", "m|hot")], turns=(1, 2))
        with tempfile.TemporaryDirectory() as tmp:
            judgments = lautils.judge_matches(
                bank,
                matches,
                _FakeClient(reply=lambda messages, sampling, seed: "[[B]]"),
                os.path.join(tmp, "judgments.csv"),
                judge_id="j",
                prompts=_PROMPTS,
                references=_REFERENCES,
                workers=3,
                progress=False,
            )
        self.assertEqual(len(judgments), 8)
        self.assertEqual(set(judgments["verdict"]), {"b"})
        self.assertEqual(len(judgments.drop_duplicates(["question_id", "turn", "first", "second"])), 8)

    def test_errors_are_kept_and_retried(self) -> None:
        """
        Check that a judgment without a verdict is stored as an error, dropped from votes, and retried on request.
        """
        bank = _judge_bank()
        matches = lautils.get_matches([81], [("m|greedy", "m|hot")], both_orders=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "judgments.csv")
            vague = _FakeClient(reply=lambda messages, sampling, seed: "Hard to say.")
            judgments = lautils.judge_matches(bank, matches, vague, path, judge_id="j", prompts=_PROMPTS, references=_REFERENCES, progress=False)
            self.assertEqual(list(judgments["verdict"]), ["error"])
            self.assertEqual(len(lautils.judgments_to_votes(judgments, bank)), 0)
            sure = _FakeClient(reply=lambda messages, sampling, seed: "[[B]]")
            judgments = lautils.judge_matches(
                bank, matches, sure, path, judge_id="j", prompts=_PROMPTS, references=_REFERENCES, retry_errors=True, progress=False
            )
            self.assertEqual(list(judgments["verdict"]), ["b"])
            self.assertEqual(len(sure.calls), 1)


# #############################################################################
# Test_phase_b_analysis
# #############################################################################


def _store() -> pd.DataFrame:
    settings = {
        "greedy": {"temperature": 0.0, "top_p": 1.0, "min_p": 0.0},
        "t1.0": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.0},
        "t1.0-topp0.9": {"temperature": 1.0, "top_p": 0.9, "min_p": 0.0},
        "t2.0-minp0.1": {"temperature": 2.0, "top_p": 1.0, "min_p": 0.1},
    }
    rows = []
    for setting, sampler in settings.items():
        for question_id in (81, 82):
            hot = setting == "t1.0"
            rows.append(
                {
                    "source": "phase_b",
                    "question_id": question_id,
                    "category": "writing",
                    "turn": 1,
                    "contestant": f"m|{setting}",
                    "prompt": "q",
                    "answer": "zx qv kl" if hot else "the cat sat on the mat",
                    "model": "m",
                    "setting": setting,
                    "backend_model": "m:1b",
                    "top_k": 0,
                    "repeat_penalty": 1.0,
                    **sampler,
                    "seed": 0,
                    "max_tokens": 64,
                    "finish_reason": "length" if hot else "stop",
                    "prompt_tokens": 5,
                    "completion_tokens": 64 if hot else 6,
                    "seconds": 90000.0 if (hot and question_id == 82) else 2.0,
                }
            )
    return pd.DataFrame(rows, columns=lautils.GENERATION_COLUMNS)


def _pair_votes(rows: list) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"question_id": q, "turn": 1, "contestant_a": a, "contestant_b": b, "winner": w}
            for q, a, b, w in rows
        ]
    )


class Test_phase_b_analysis(hunitest.TestCase):
    def test_settings_and_truncation(self) -> None:
        """
        Check truncation labels and the settings table read from a store.
        """
        settings = lautils.describe_settings(_store())
        self.assertEqual(
            dict(zip(settings["setting"], settings["truncation"])),
            {"greedy": "greedy", "t2.0-minp0.1": "min-p 0.1", "t1.0": "none", "t1.0-topp0.9": "top-p 0.9"},
        )
        self.assertEqual(list(settings["contestant"]), ["m|greedy", "m|t2.0-minp0.1", "m|t1.0", "m|t1.0-topp0.9"])
        broken = _store()
        broken.loc[0, "top_p"] = 0.5
        with self.assertRaises(ValueError):
            lautils.describe_settings(broken)

    def test_measure_text(self) -> None:
        """
        Check word counts, repeated bigrams, non-ASCII share and that repetition compresses better than varied text.
        """
        texts = pd.Series(["a b a b a b", "café au lait", "", " ".join(f"w{i}" for i in range(200)), "loop " * 200])
        measured = lautils.measure_text(texts)
        self.assertEqual(list(measured["words"]), [6, 3, 0, 200, 200])
        self.assertAlmostEqual(measured.loc[0, "distinct_2"], 2 / 5)
        self.assertAlmostEqual(measured.loc[1, "non_ascii"], 1 / 12)
        self.assertEqual(measured.loc[2, "compression"], len(lautils.zlib.compress(b"")))
        self.assertLess(measured.loc[4, "compression"], measured.loc[3, "compression"])

    def test_generation_table(self) -> None:
        """
        Check cut-off share, word counts and that a stalled request is left out of the timing only.
        """
        table = lautils.generation_table(_store()).set_index("setting")
        self.assertEqual(table.loc["t1.0", "cut_share"], 1.0)
        self.assertEqual(table.loc["greedy", "cut_share"], 0.0)
        self.assertEqual(table.loc["t1.0", "answers"], 2)
        self.assertEqual(table.loc["t1.0", "seconds"], 2.0)
        self.assertEqual(table.loc["greedy", "words"], 6)
        self.assertEqual(table.loc["t1.0-topp0.9", "truncation"], "top-p 0.9")

    def test_plot_by_temperature(self) -> None:
        """
        Check that the plot draws greedy as one reference line and one line per sampled rule.
        """
        table = lautils.generation_table(_store())
        ax = lautils.plot_by_temperature(table, "words", low="words", high="words")
        self.assertEqual(len(ax.get_legend().get_texts()), 4)
        self.assertEqual(ax.get_legend().get_texts()[0].get_text(), "greedy")
        lautils.plt.close("all")

    def test_cluster_bootstrap(self) -> None:
        """
        Check that resampling questions matches resampling votes with one vote per question, and is wider when votes repeat within a question.
        """
        votes = lautils.simulate_votes(pd.Series({"a": 1100.0, "b": 1000.0, "c": 950.0}), 300, seed=2, tie_prob=0.2)
        votes["question_id"] = range(len(votes))
        plain = lautils.bootstrap_ratings(votes, n_boot=100, seed=1)
        clustered = lautils.bootstrap_ratings(votes, n_boot=100, seed=1, cluster="question_id")
        self.assertTrue(plain.equals(clustered))
        doubled = pd.concat([votes, votes], ignore_index=True)
        width = lambda t: (t["ci_high"] - t["ci_low"]).mean()
        self.assertGreater(
            width(lautils.bootstrap_ratings(doubled, n_boot=200, seed=1, cluster="question_id")),
            width(lautils.bootstrap_ratings(doubled, n_boot=200, seed=1)),
        )

    def test_rate_settings(self) -> None:
        """
        Check that ratings carry each contestant's setting and truncation.
        """
        votes = _pair_votes([(81, "m|greedy", "m|t1.0", "a"), (82, "m|t1.0", "m|greedy", "b"), (81, "m|greedy", "m|t1.0-topp0.9", "tie")])
        table = lautils.rate_settings(votes, lautils.describe_settings(_store()), n_boot=50)
        self.assertEqual(table.index[0], "m|greedy")
        self.assertEqual(table.loc["m|t1.0", "truncation"], "none")
        self.assertEqual(table.loc["m|t1.0-topp0.9", "temperature"], 1.0)

    def test_compare_pair(self) -> None:
        """
        Check counts and gap sign in both orders, and a gap of 0 when every vote is a tie.
        """
        votes = _pair_votes([(81, "x", "y", "a"), (82, "y", "x", "b"), (83, "x", "y", "tie"), (84, "x", "z", "a")])
        result = lautils.compare_pair(votes, "x", "y", n_boot=200)
        self.assertEqual((result["votes"], result["first_wins"], result["second_wins"], result["ties"]), (3, 2, 0, 1))
        self.assertGreater(result["gap"], 0)
        self.assertLessEqual(result["gap_low"], result["gap"])
        flipped = lautils.compare_pair(votes, "y", "x", n_boot=200)
        self.assertAlmostEqual(flipped["gap"], -result["gap"])
        ties = lautils.compare_pair(_pair_votes([(81, "x", "y", "tie")] * 4), "x", "y", n_boot=50)
        self.assertEqual((ties["gap"], ties["gap_low"], ties["gap_high"]), (0.0, 0.0, 0.0))

    def test_calibration_agreement(self) -> None:
        """
        Check a judge that always prefers one model: it agrees with the expert and not with GPT-4 on the same item.
        """
        raw = _raw_frames()
        bank = lautils.build_answer_bank(raw)
        experts = lautils.select_group(lautils.build_vote_log(raw), "expert")
        matches = lautils.matches_from_votes(experts)
        picks_zeta = lambda messages, sampling, seed: "[[A]]" if messages[-1]["content"].split("|")[1].startswith("zeta") else "[[B]]"
        with tempfile.TemporaryDirectory() as tmp:
            judgments = lautils.judge_matches(
                bank,
                matches,
                _FakeClient(reply=picks_zeta),
                os.path.join(tmp, "calibration.csv"),
                judge_id="j",
                prompts=_PROMPTS,
                references=_REFERENCES,
                source="mt_bench",
                progress=False,
            )
        table = lautils.calibration_agreement(judgments, raw)
        with_ties = table[table["ties"] == "with ties"].set_index("comparison")
        self.assertEqual(with_ties.loc["j vs. experts", "agreement"], 1.0)
        self.assertEqual(with_ties.loc["GPT-4 judge vs. experts", "agreement"], 0.0)
        self.assertEqual(with_ties.loc["j vs. GPT-4 judge", "agreement"], 0.0)
        self.assertNotIn("Experts vs. experts", set(table["comparison"]))

    def test_gaps_to_reference(self) -> None:
        """
        Check paired gaps: signs follow the true ratings, the reference is left out, and a clear gap excludes 0.
        """
        true = pd.Series({"a": 1150.0, "b": 1000.0, "c": 990.0})
        votes = lautils.simulate_votes(true, 3000, seed=4, tie_prob=0.1)
        votes["question_id"] = [i % 80 for i in range(len(votes))]
        gaps = lautils.gaps_to_reference(votes, "b", n_boot=200)
        self.assertEqual(list(gaps.index), ["a", "c"])
        self.assertGreater(gaps.loc["a", "ci_low"], 0)
        self.assertLess(gaps.loc["c", "gap"], gaps.loc["a", "gap"])
        self.assertTrue(((gaps["ci_low"] <= gaps["gap"]) & (gaps["gap"] <= gaps["ci_high"])).all())
        with self.assertRaises(ValueError):
            lautils.gaps_to_reference(votes, "z")

    def test_pair_kind(self) -> None:
        """
        Check the labels for pairs with zero, one and two answers cut at the cap.
        """
        store = _store()
        store.loc[(store["setting"] == "greedy") & (store["question_id"] == 82), "finish_reason"] = "length"
        judgments = pd.DataFrame(
            {
                "question_id": [81, 81, 82],
                "turn": [1, 1, 1],
                "first": ["m|greedy", "m|t1.0", "m|greedy"],
                "second": ["m|t1.0-topp0.9", "m|greedy", "m|t1.0"],
            }
        )
        self.assertEqual(list(lautils.get_pair_kind(judgments, store)), ["both complete", "one cut", "both cut"])

    def test_split_half_agreement(self) -> None:
        """
        Check that clearly separated ratings give the same ranking in both halves.
        """
        true = pd.Series({"a": 1300.0, "b": 1000.0, "c": 700.0})
        votes = lautils.simulate_votes(true, 2000, seed=1)
        votes["question_id"] = [i % 40 for i in range(len(votes))]
        splits = lautils.split_half_agreement(votes, n_splits=5, seed=0)
        self.assertEqual(len(splits), 5)
        self.assertTrue((splits["spearman"] == 1.0).all())

    def test_cluster_mean_test(self) -> None:
        """
        Check the mean, the interval, a clear p-value against a wrong null and a zero-width interval for identical clusters.
        """
        values = pd.Series([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        clusters = pd.Series([1, 1, 2, 2, 3, 3])
        result = lautils.cluster_mean_test(values, clusters, null=0.5, n_boot=500)
        self.assertAlmostEqual(result["mean"], 4 / 6)
        self.assertTrue(result["ci_low"] <= result["mean"] <= result["ci_high"])
        same = lautils.cluster_mean_test(pd.Series([1.0, 0.0] * 3), clusters, null=0.5, n_boot=100)
        self.assertEqual((same["ci_low"], same["ci_high"], same["p_value"]), (0.5, 0.5, 1.0))
        far = lautils.cluster_mean_test(pd.Series([1.0] * 40), pd.Series(range(40)), null=0.5, n_boot=200)
        self.assertLess(far["p_value"], 0.01)

    def test_holm_adjust(self) -> None:
        """
        Check Holm's adjusted p-values on a textbook example, in the original order.
        """
        raw = pd.Series([0.01, 0.04, 0.03, 0.20], index=list("abcd"))
        adjusted = lautils.holm_adjust(raw)
        self.assertEqual(list(adjusted.index), list("abcd"))
        self.assertEqual(list(adjusted.round(4)), [0.04, 0.09, 0.09, 0.2])

    def test_decoding_contrasts(self) -> None:
        """
        Check the gap, slope and slope-difference weights built from a settings table.
        """
        settings = pd.DataFrame(
            {
                "contestant": ["m|greedy", "m|t1", "m|t2", "m|p1", "m|p2"],
                "setting": ["greedy", "t1", "t2", "p1", "p2"],
                "truncation": ["greedy", "none", "none", "min-p 0.1", "min-p 0.1"],
                "temperature": [0.0, 1.0, 2.0, 1.0, 2.0],
            }
        )
        contrasts = lautils.decoding_contrasts(settings, "m|greedy")
        self.assertEqual(contrasts.loc["t1 vs greedy", "weights"], {"m|t1": 1.0, "m|greedy": -1.0})
        self.assertEqual(contrasts.loc["slope: none", "weights"], {"m|t1": -1.0, "m|t2": 1.0})
        difference = contrasts.loc["slope: none minus min-p 0.1", "weights"]
        self.assertEqual(difference, {"m|t1": -1.0, "m|t2": 1.0, "m|p1": 1.0, "m|p2": -1.0})
        self.assertEqual(list(contrasts["kind"].value_counts().sort_index()), [4, 2, 1])

    def test_bootstrap_contrasts(self) -> None:
        """
        Check that a gap contrast matches the fitted ratings, a clear gap is significant and a falling slope is negative.
        """
        true = pd.Series({"a": 1200.0, "b": 1100.0, "c": 1000.0})
        votes = lautils.simulate_votes(true, 3000, seed=3, tie_prob=0.1)
        votes["question_id"] = [i % 60 for i in range(len(votes))]
        contrasts = {"a vs c": {"a": 1.0, "c": -1.0}, "slope": {"a": -0.5, "c": 0.5}}
        table = lautils.bootstrap_contrasts(votes, contrasts, n_boot=200)
        ratings = lautils.fit_bradley_terry(votes)
        self.assertAlmostEqual(table.loc["a vs c", "estimate"], ratings["a"] - ratings["c"])
        self.assertLess(table.loc["a vs c", "p_value"], 0.01)
        self.assertLess(table.loc["slope", "estimate"], 0)
        self.assertTrue((table["bound"] >= table["ci_low"]).all())
        with self.assertRaises(ValueError):
            lautils.bootstrap_contrasts(votes, {"x": {"z": 1.0}})

    def test_paired_agreement_difference(self) -> None:
        """
        Check that identical comparisons differ by exactly 0 and that a perfect and a failing voter differ by 1.
        """
        pairs = pd.DataFrame({"question_id": [1, 1, 2, 3], "winner_x": ["a", "b", "tie", "a"], "winner_y": ["a", "b", "tie", "a"]})
        same = lautils.paired_agreement_difference(pairs, pairs, n_boot=100)
        self.assertEqual((same["difference"], same["ci_low"], same["ci_high"]), (0.0, 0.0, 0.0))
        wrong = pairs.assign(winner_y=["b", "a", "a", "b"])
        result = lautils.paired_agreement_difference(pairs, wrong, ties=False, n_boot=100)
        self.assertEqual((result["agreement_x"], result["agreement_y"]), (1.0, 0.0))

    def test_rank_correlation_ci(self) -> None:
        """
        Check that a vote log compared with itself has a correlation of 1 in every replicate.
        """
        votes = lautils.simulate_votes(pd.Series({"a": 1300.0, "b": 1000.0, "c": 700.0}), 600, seed=1)
        votes["question_id"] = [i % 20 for i in range(len(votes))]
        result = lautils.rank_correlation_ci(votes, votes, n_boot=50)
        self.assertEqual((result["spearman"], result["ci_low"], result["ci_high"]), (1.0, 1.0, 1.0))

    def test_budget_precision(self) -> None:
        """
        Check that intervals get narrower with more questions per pair.
        """
        true = pd.Series({"a": 1100.0, "b": 1000.0, "c": 950.0})
        votes = lautils.simulate_votes(true, 1800, seed=2, tie_prob=0.2)
        votes["question_id"] = [i % 30 for i in range(len(votes))]
        table = lautils.budget_precision(votes, "b", [3, 30], n_rep=2, n_boot=100)
        widths = table.groupby("budget")["mean_half_width"].mean()
        self.assertGreater(widths[3], widths[30])
        self.assertEqual(set(table.columns), {"budget", "rep", "votes", "mean_half_width"})

    def test_plot_intervals_and_budget(self) -> None:
        """
        Check that the interval and budget plots draw one row per label and a legend per series.
        """
        table = pd.DataFrame(
            {
                "label": ["x", "x", "y"],
                "estimate": [0.1, 0.2, -0.3],
                "ci_low": [0.0, 0.1, -0.5],
                "ci_high": [0.2, 0.3, -0.1],
                "who": ["one", "two", "one"],
                "significant": [True, False, True],
            }
        )
        ax = lautils.plot_intervals(table, series="who", filled="significant")
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["y", "x"])
        self.assertEqual(len(ax.get_legend().get_texts()), 2)
        budget = pd.DataFrame({"budget": [2, 4, 8], "rep": 0, "votes": [1, 2, 3], "mean_half_width": [80.0, 57.0, 40.0]})
        ax = lautils.plot_budget(budget, targets=[25.0])
        self.assertEqual(len(ax.texts), 2)
        lautils.plt.close("all")
