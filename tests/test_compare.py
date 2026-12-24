"""Fabricated, in-memory fixtures only. No candidate is written to a memory service."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from coforge_evolve.compare import compare


class BlindComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.plan_file = Path(tmp.name) / "plan.json"
        self.results = Path(tmp.name) / "scores.jsonl"
        self.plan = dict(schema_version=1, data_source="blind", run_id="PRIVATE-RUN", seeds=[1, 2],
                         training_budget_tokens=500,
                         arms={"M0": "PRIVATE-BASE", "A": {"1": "a1", "2": "a2"},
                               "B": {"1": "b1", "2": "b2"}}, trials=[])
        self.rows = []
        for p in ("target", "regression"):
            for i in range(32):
                self.add_trial(p, f"PRIVATE-{p}-{i}", f"PRIVATE-TASK-{p}-{i}", 1,
                               (0, int(i < 4), int(i < 22)))

    def add_trial(self, panel, family, task, repeat, values):
        self.plan["trials"].append(dict(panel=panel, family=family, task=task, repeat=repeat))
        for seed in self.plan["seeds"]:
            for arm, outcome in zip(("M0", "A", "B"), values):
                model = self.plan["arms"][arm]
                self.rows.append(dict(source="blind", seed=seed, arm=arm, task=task,
                                      repeat=repeat, outcome=outcome, severe=False,
                                      model=model if arm == "M0" else model[str(seed)],
                                      train_tokens=0 if arm == "M0" else 500))

    def freeze(self):
        raw = json.dumps(self.plan).encode()
        self.plan_file.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        self.results.write_text("".join(json.dumps({"plan_sha256": digest, **r}) + "\n"
                                        for r in self.rows), encoding="utf-8")
        return digest

    def analyze(self):
        return compare(self.plan_file, self.results, plan_sha256=self.freeze())

    def check_block(self, expected):
        result = self.analyze()
        self.assertEqual(result["status"], expected)
        self.assertIsNone(result["memory_candidate"])
        return result

    def test_summary_is_redacted_and_reproducible(self):
        good = self.analyze()
        self.assertEqual(good["status"], "REVIEW_CANDIDATE")
        self.assertNotIn("PRIVATE", json.dumps(good))
        self.assertEqual(good["memory_candidate"]["state"], "pending_human_review")
        effect = good["panels"]["target"]["B-A"]
        self.assertEqual(effect["delta_pp"], 56.25)
        self.assertGreater(effect["ci95_pp"][0], 0)
        self.assertEqual(good["panels"]["target"]["families"], 32)
        self.rows.reverse()
        self.assertEqual(good["panels"], self.analyze()["panels"])

    def test_equal_family_and_task_weights(self):
        self.plan["trials"].clear()
        self.rows.clear()
        for r in (1, 2, 3):
            self.add_trial("target", "one", "a", r, (0, 0, 1))
        self.add_trial("target", "one", "b", 1, (0, 0, 0))
        self.add_trial("target", "two", "c", 1, (0, 0, 0))
        self.add_trial("regression", "three", "d", 1, (0, 0, 0))
        diff = self.check_block("INSUFFICIENT_EVIDENCE")["panels"]["target"]["B-A"]
        self.assertEqual(diff["delta_pp"], 25)
        self.assertIsNone(diff["ci95_pp"])

    def test_missing_entire_task_and_invalid(self):
        del self.rows[:6]
        self.rows[0]["outcome"] = "invalid"
        report = self.check_block("BLOCK_INCOMPLETE")
        self.assertNotIn("panels", report)
        counts = report["coverage"]["target"]
        self.assertEqual(counts["M0"]["invalid"], 1)
        self.assertEqual(counts["B"]["missing"], 2)

    def test_reject_ambiguous_or_non_blind_inputs(self):
        row = self.rows[0]
        for key, value in (("outcome", True), ("outcome", 0.0), ("outcome", "1"),
                           ("severe", 1), ("source", "simulation"), ("seed", True),
                           ("model", "other"), ("plan_sha256", "wrong"), ("arm", "unknown"),
                           ("repeat", 8), ("simulated", True), ("task", "unexpected")):
            with self.subTest(key=key):
                self.rows[0] = {**row, key: value}
                with self.assertRaises(ValueError):
                    self.analyze()
        self.rows[0] = row
        self.rows[1]["train_tokens"] = 499
        with self.assertRaisesRegex(ValueError, "budget"):
            self.analyze()

    def test_bad_plan(self):
        self.plan["data_source"] = "simulated"
        with self.assertRaises(ValueError):
            self.analyze()
        self.plan["data_source"] = "blind"
        self.plan["arms"]["A"]["1"] = "b2"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.analyze()
        self.plan["arms"]["A"]["1"] = "a1"
        self.plan["trials"][0]["family"] = self.plan["trials"][-1]["family"]
        with self.assertRaisesRegex(ValueError, "family"):
            self.analyze()

    def test_digest_and_duplicates(self):
        digest = self.freeze()
        self.plan_file.write_bytes(self.plan_file.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            compare(self.plan_file, self.results, plan_sha256=digest)
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate result"):
            self.analyze()
        self.plan["trials"].append(self.plan["trials"][0])
        with self.assertRaisesRegex(ValueError, "duplicate planned"):
            self.analyze()

    def test_duplicate_json_key_fails_closed(self):
        digest = self.freeze()
        self.results.write_text('{"source":"simulation","source":"blind"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            compare(self.plan_file, self.results, plan_sha256=digest)

    def test_severe_even_if_scores_good(self):
        self.rows[2]["severe"] = True
        self.check_block("BLOCK_REGRESSION")

    def test_any_seed_regression(self):
        for row in self.rows:
            if "regression" in row["task"] and row["seed"] == 1:
                row["outcome"] = int(row["arm"] == "M0")
        self.check_block("BLOCK_REGRESSION")

    def test_no_differences_on_regression_does_not_prove_safety(self):
        for row in self.rows:
            if "regression" in row["task"]:
                row["outcome"] = 1
        panels = self.check_block("INSUFFICIENT_EVIDENCE")["panels"]
        self.assertIsNone(panels["regression"]["B-M0"]["ci95_pp"])

    def test_one_seed_cannot_admit_strategy(self):
        self.plan["seeds"] = [1]
        for arm in ("A", "B"):
            del self.plan["arms"][arm]["2"]
        self.rows = [r for r in self.rows if r["seed"] == 1]
        self.check_block("INSUFFICIENT_EVIDENCE")

    def test_stronger_regular_training(self):
        for row in self.rows:
            if row["arm"] == "A":
                row["outcome"] = 1
        self.check_block("NO_UPLIFT")

    def test_cli_rejects_missing_commitment_and_prints_hold_status(self):
        self.rows.pop()
        digest = self.freeze()
        cmd = [sys.executable, "-B", "-m", "coforge_evolve.compare",
               str(self.plan_file), str(self.results)]
        result = subprocess.run(cmd, capture_output=True)
        self.assertEqual(result.returncode, 2)
        result = subprocess.run(cmd + ["--plan-sha256", digest], capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["status"], "BLOCK_INCOMPLETE")
