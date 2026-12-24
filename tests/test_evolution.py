"""Synthetic test fixtures exercise routing, not a claim of actual model results."""
import json
import unittest

from coforge_evolve.domains import digest
from coforge_evolve.evolution import decide
from coforge_evolve.workflow import diagnose


def report(seed=1, *, families=6, fails=2, mixed=False, source="polar", policy="test-route"):
    spec = dict(run_id="test", goal="查历史", domain="temporal", plan_digest=digest([seed, families]))
    plan, rows = [], []
    for f in range(families):
        for i in range(2):
            task = f"test-{seed}-{f}-{i}"
            plan.append(dict(task=task, cell="distance", family=f"test-{seed}-{f}", repeats=4))
            for j in range(1, 5):
                success = f >= fails or i == 1 or (mixed and j == 1)
                rows.append(dict(task=task, session_id=f"{task}-{j}", repeat=j,
                                 reward=int(success), verified=True, source=source, harness="pi",
                                 policy=policy, version="v1"))
    return dict(diagnose(spec, plan, rows), source_domain="temporal")


class EvolutionTests(unittest.TestCase):
    def test_split_after_repeat_and_stop_at_plateau(self):
        first = decide(report(), [], 6)
        self.assertEqual(first["strategy"], "solvability")
        self.assertEqual(first["probe_families"], 2)
        second = decide(report(2), [first], 6)
        self.assertEqual(second["strategy"], "split")
        self.assertEqual(second["probe_families"], 4)
        self.assertIn("日期差", second["split_axis"])
        third = decide(report(3), [first, second], 6)
        self.assertEqual((third["strategy"], third["action"]), ("plateau", "stop"))
        self.assertNotIn("test-route", json.dumps(first))

    def test_no_split_if_unmatched_or_too_small(self):
        first = decide(report(), [], 3)
        for params in ({"policy": "other"}, {"source": "lrm_eval"}, {"families": 4}):
            self.assertEqual(decide(report(2, **params), [first], 3)["stalled"], 0)
        small = decide(report(families=2), [], 3)
        self.assertEqual(decide(report(2, families=2), [small], 3)["strategy"], "solvability")
        one = decide(report(families=1, fails=1, mixed=True), [], 3)
        self.assertEqual((one["strategy"], one["probe_families"]), ("replicate", 1))

    def test_recovery_resets_plateau(self):
        first = decide(report(fails=5), [], 4)
        second = decide(report(2, fails=6), [first], 4)
        third = decide(report(3, fails=3), [first, second], 4)
        self.assertEqual((third["stalled"], third["action"]), (0, "continue"))

    def test_mixed_live_only_allows_human_review(self):
        for source in ("lrm_eval", "polar"):
            review = decide(report(mixed=True, source=source), [], 1)
            self.assertEqual(review["action"], "review_training")
            self.assertIs(review["training_authorized"], False)
        for simulated in (report(mixed=True, source="simulation"),
                          dict(report(mixed=True), version="simulated")):
            self.assertEqual(decide(simulated, [], 2)["action"], "stop")

    def test_repair_untrusted_or_conflicting_results(self):
        real = report(mixed=True)
        for wrong in (None, {}, dict(decision="REPAIR_EVIDENCE"), dict(real, missing=1),
                      dict(real, valid=0), dict(real, training_authorized=True),
                      dict(real, harness="other"), dict(real, source="unknown"),
                      dict(real, target="other"), dict(real, passed=True),
                      dict(real, decision="REVIEW_SOLVABILITY"), dict(real, cells=[]),
                      dict(real, cells={"distance": dict(real["cells"]["distance"], mixed=0)})):
            with self.subTest(wrong=wrong):
                decision = decide(wrong, [], 2)
                self.assertEqual(decision["action"], "repair")
                self.assertIs(decision["training_authorized"], False)
        history = [decide(report(), [], 2)]
        self.assertEqual(decide(real, history, 2)["strategy"], "duplicate")

    def test_round_cap_and_history(self):
        stop = decide(report(), [], 1)
        self.assertEqual((stop["action"], stop["strategy"]), ("stop", "limit"))
        self.assertEqual(decide(report(fails=0), [], 3)["strategy"], "saturated")
        for history, limit in (([], True), ([], 0), ([{}], 2), ([stop], 3),
                               ([decide(report(), [], 2)], 1)):
            with self.assertRaises(ValueError):
                decide(report(), history, limit)
