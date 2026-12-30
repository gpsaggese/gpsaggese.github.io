import json
import os
import unittest.mock as umock

import helpers.hunit_test as hunitest

import research.agentic_data_science.bakeoff.benchmarks as radsbben
import research.agentic_data_science.bakeoff.run_benchmarks as radsbrube

# #############################################################################
# Test_rescore
# #############################################################################


class Test_rescore(hunitest.TestCase):
    def test_right_answer_is_recovered(self) -> None:
        """
        A stored DA-Agent answer with written-out line breaks scores 1 after
        rescoring; other runs and the old file stay as they were.
        """
        runs = os.path.join(self.get_scratch_space(), "runs.jsonl")
        base = {"benchmark": "dacode", "score": 0.0, "error": None}
        rows = [
            {**base, "agent": "da_agent", "task_id": "1", "answer": '{\\n"x": [1]\\n}'},
            {**base, "agent": "smolagents", "task_id": "1", "answer": '{"x": [2]}'},
        ]
        with open(runs, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        task = radsbben.Task("dacode", "1", "q", [], [{"x": [1]}], {"ignore_order": False})
        with umock.patch.object(radsbben, "load_tasks", return_value=[task]):
            changed = radsbrube.rescore(runs)
        self.assertEqual([(r["agent"], r["score"]) for r in changed], [("da_agent", 1.0)])
        self.assertEqual([r["score"] for r in radsbrube.latest_runs(runs)], [1.0, 0.0])
        self.assertEqual([r["score"] for r in radsbrube.latest_runs(runs + ".bak")], [0.0, 0.0])
