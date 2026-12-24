"""Regression tests for development and training input isolation."""
from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coforge_evolve.domains import digest, temporal, validate
from coforge_evolve.pack import read, write
from coforge_evolve.workflow import initialize, load_plan, mock_rows, propose, snapshot


class IsolationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work / "dev"
        self.pool = self.work / "train-pool.json"
        self.cases = temporal(42)
        initialize(self.root, "screen", "查历史", domain="temporal")
        self.spec, self.plan = load_plan(self.root)
        self.rows = list(mock_rows(self.root, "mixed"))

    def test_inputs_digest_committed_to_plan(self):
        for row, case in zip(self.plan, self.cases):
            self.assertEqual(row["inputs_digest"], digest(case.inputs))
        self.plan[0]["inputs_digest"] = "0" * 64
        write(self.root / "control/plan.json", self.plan)
        with self.assertRaisesRegex(ValueError, "changed plan"):
            load_plan(self.root)

    def test_rehashed_plan_cannot_lie_about_the_actual_input(self):
        self.plan[0]["inputs_digest"] = digest({"incorrect": "input"})
        write(self.root / "control/plan.json", self.plan)
        self.spec["plan_digest"] = snapshot(self.root, self.plan)
        write(self.root / "project.json", self.spec)
        with self.assertRaisesRegex(ValueError, "differs from public inputs"):
            load_plan(self.root)

    def test_relabelled_development_inputs_are_rejected_before_sampling(self):
        # Change every ID and instruction, retaining only the original input objects.
        for instruction in (self.cases[0].instruction + " ", "Use the filing date to identify the desk."):
            with self.subTest(instruction=instruction):
                copies = [replace(c, family="new-" + c.family, instruction=instruction,
                                  inputs=dict(reversed(list(c.inputs.items())))) for c in self.cases]
                self.assertTrue({c.task for c in copies}.isdisjoint(c.task for c in self.cases))
                write(self.pool, [asdict(c) for c in copies])
                dest = self.work / "should-not-exist"
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    propose(self.root, self.rows, dest, strategy="rebalance", pool=self.pool, pairs=4)
                self.assertFalse(dest.exists())

    def test_one_overlapping_item_in_an_unused_cell_blocks_the_pool(self):
        independent = temporal(99, pairs=12)
        pair = temporal(11, pairs=1)
        copies = [replace(c, cell="unused", instruction="Check the desk.") for c in pair]
        copies[0] = replace(copies[0], inputs=self.cases[0].inputs)
        write(self.pool, [asdict(c) for c in independent + copies])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            propose(self.root, self.rows, self.work / "bad", strategy="rebalance", pool=self.pool)

    def test_duplicate_inputs_cannot_count_as_independent_families(self):
        repeat = [replace(c, family="another", instruction="Different prompt") for c in self.cases[:2]]
        with self.assertRaisesRegex(ValueError, "duplicate public inputs"):
            validate(self.cases + repeat)

    def test_legacy_development_plan_cannot_silently_skip_isolation(self):
        # Even a consistent prior snapshot cannot support the independent-input check.
        for row in self.plan:
            row.pop("inputs_digest")
        write(self.root / "control/plan.json", self.plan)
        self.spec["plan_digest"] = snapshot(self.root, self.plan)
        write(self.root / "project.json", self.spec)
        write(self.pool, [asdict(c) for c in temporal(99, pairs=12)])
        with self.assertRaisesRegex(ValueError, "inputs_digest"):
            propose(self.root, self.rows, self.work / "bad", strategy="rebalance", pool=self.pool)

    def test_automatic_generator_cannot_smuggle_relabelled_development_inputs(self):
        copies = [replace(c, family="new-" + c.family, instruction="Rewritten") for c in self.cases]
        with patch("coforge_evolve.workflow.temporal", return_value=copies):
            with self.assertRaisesRegex(ValueError, "input"):
                propose(self.root, mock_rows(self.root, "previous"), self.work / "bad")
