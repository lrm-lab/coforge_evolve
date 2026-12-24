"""Cross-check the five-role decision path against development feedback."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from coforge_evolve import workflow
from coforge_evolve.domains import temporal
from coforge_evolve.evolution import decide
from coforge_evolve.feedback import summarize_histogram
from coforge_evolve.pack import write


class RoutingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dev = self.root / "dev"
        workflow.initialize(self.dev, "dev", "查历史", domain="temporal")
        self.rows = [dict(r, version="fixture", source="polar")
                     for r in workflow.mock_rows(self.dev, "mixed")]

    def test_every_win_combination_counts_only_eight_sessions(self):
        for x in range(5):
            for y in range(x, 5):
                with self.subTest(x=x, y=y):
                    c = summarize_histogram([[x, y, 1]])
                    self.assertEqual((c["attempts"], c["passes"]), (8, x + y))
                    self.assertEqual((c["families"], c["pair_rate"]), (1, x * y / 16))
        full = summarize_histogram([[4, 4, 12500]])
        self.assertEqual((full["attempts"], full["both_pass"]), (100000, 200000))

    def test_counters_recipe_and_metric_are_recomputed(self):
        result = workflow.propose(self.dev, self.rows, self.root / "report", strategy="rebalance")
        self.assertEqual(decide(result, [], 1)["strategy"], "rebalance_ab")
        for keys, value in [
                (["pair_metric"], "old"), (["cells", "distance", "paired_attempts"], 8),
                (["cells", "distance", "pair_histogram"], [[1, 4, 1], [1, 4, 1]]),
                (["cells", "distance", "both_pass"], 7),
                (["recipe", "moved_pairs"], 0), (["pair_budget"], 3),
                (["tasks_per_pack"], 2)]:
            with self.subTest(keys=keys):
                bad = deepcopy(result)
                node = bad
                for key in keys[:-1]:
                    node = node[key]
                node[keys[-1]] = value
                self.assertEqual(decide(bad, [], 1)["action"], "repair")

    def test_no_budget_or_missing_pool_cannot_request_training(self):
        hold = workflow.propose(self.dev, self.rows, self.root / "hold",
                                strategy="rebalance", pairs=1)
        self.assertEqual(decide(hold, [], 1)["strategy"], "hold")
        cases = self.root / "cases.json"
        write(cases, [asdict(c) for c in temporal()])
        custom = self.root / "custom"
        workflow.initialize(custom, "custom", "查历史", cases_path=cases)
        missing = workflow.propose(custom, self.rows, self.root / "missing", strategy="rebalance")
        decision = decide(missing, [], 1)
        self.assertEqual((decision["action"], decision["strategy"]), ("repair", "need_training_pool"))
        self.assertNotIn("arm_digests", missing)

    def test_mixed_protocol_in_batch_and_changed_parent_are_rejected(self):
        rows = [dict(r, evaluation_protocol={"temperature": 1}) for r in self.rows]
        parent = self.root / "first"
        workflow.propose(self.dev, rows, parent)
        rows[0]["evaluation_protocol"] = {"temperature": 0}
        with self.assertRaisesRegex(ValueError, "mixed evaluation protocols"):
            workflow.propose(self.dev, rows, self.root / "mixed")
        other = [dict(r, evaluation_protocol={"temperature": 0},
                      session_id=r["session_id"] + "-next") for r in rows]
        with self.assertRaisesRegex(ValueError, "incompatible parent"):
            workflow.propose(self.dev, other, self.root / "next", parent=parent)
