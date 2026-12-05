"""
Unit tests for `llm_arena_utils.py`.

Import as:

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.test.test_llm_arena_utils as tlaruti
"""

import logging
import os
import tempfile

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
