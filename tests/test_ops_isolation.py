"""Memory and reviewer comments are also potential evaluation inputs."""
import json
from unittest import TestCase

from coforge_evolve import ops_memory, ops_sources
from coforge_evolve.pack import read, write
from tests import test_ops


class OpsIsolation(TestCase):
    def setUp(self):
        # Use the same fake LRM receipts as the rest of the ops suite.
        trial = test_ops.OpsRound()
        self.addCleanup(trial.doCleanups)
        trial.setUp()
        self.trial = trial
        self.case = read(trial.sources / "transfer.json")[0]

    def test_feedback_cannot_carry_a_held_out_observation_or_answer(self):
        path = self.trial.sources / "notes.json"
        notes = read(path)
        for data in (self.case, self.case["inputs"], self.case["expected"],
                     {"wrapped": [json.dumps(self.case["inputs"]["snapshot"])]}):
            notes[0]["text"] = "观察记录 " + json.dumps(data, sort_keys=True)
            write(path, notes)
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "evaluation"):
                ops_sources.load_sources(self.trial.sources, "ops-1")
        self.trial.calls.assert_not_called()

    def test_old_memory_rejected_before_building_tasks(self):
        trial = self.trial
        ops_memory.remember(trial.store, "ops-1", [dict(cell="storage", source_id="reviewed",
                            text=json.dumps(self.case["inputs"]["snapshot"]))])
        trial.root = trial.base / "later"
        with self.assertRaises(SystemExit):
            trial.cli("init", "--sources", trial.sources, "--memory", trial.store, "--run-id", "later")
        self.assertFalse(trial.root.exists())

    def test_new_teacher_note_rejected_before_replay(self):
        trial = self.trial
        trial.evaluate("baseline")
        response = trial.base / "teacher.json"
        write(response, dict(approve=True, reason="reviewed", note=json.dumps(self.case["expected"])))
        with self.assertRaises(SystemExit):
            trial.cli("reflect", "--teacher", "expert", "--student-reply", trial.base / "agent.json",
                      "--teacher-reply", response)
        self.assertFalse((trial.root / "fast").exists())
        self.assertEqual(ops_memory.recall(trial.store, "ops-1"), [])
