"""
Unit tests for `llm_arena_utils.py`.

Import as:

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.test.test_llm_arena_utils as tlaruti
"""

import logging

import pandas as pd

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils
import helpers.hunit_test as hunitest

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
