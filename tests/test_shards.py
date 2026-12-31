"""Drive the actual team CLI across an isolated, mutable CoForge command boundary."""
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from coforge_evolve import board, shards, team
from coforge_evolve.orchestrator import Master
from coforge_evolve.pack import read, write
from coforge_evolve.state import Journal
from tests.team_fixture import FakeCoForge


class ShardFlow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.api = FakeCoForge()
        self.api.ids.update({"@a": str(uuid4()), "@b": str(uuid4())})
        self.journal = Journal(self.path)
        self.calls = []
        self.interrupt = False
        mock = patch("subprocess.run", side_effect=self.transport)
        mock.start()
        self.addCleanup(mock.stop)
        with self.journal.locked():
            Master(self.journal).start("case", "检查分片", "#lab", "msg01", self.api.owners,
                                       "@james", "rehearsal", 1, 0)
        s = read(self.journal.path)
        self.row = dict(id=str(uuid4()), number=3, revision=1, status="todo", blocked=False,
                        description="Check one partition offline", parent={"number": s["current"]},
                        title=board.title(s["ticket"], "Diagnosis/part-1"), owner=None,
                        creator=self.api._person("@master"), conversationId=self.api.channel)
        self.api.tasks[3] = self.row
        self.api.history[3] = []
        self.unit = dict(shard="part-1", number=3, revision=1, taskId=self.row["id"], candidates=["b"])
        self.plan = dict(role="Diagnosis", ticket=s["ticket"], available=["a", "b"], units=[self.unit])

    def transport(self, cmd, **kwargs):
        if cmd[1:3] != ["task", "coordinate"]:
            return self.api(cmd, **kwargs)
        self.assertNotIn("--json", cmd)
        self.assertEqual(cmd[3:5], ["--target", "#lab"])
        facts = json.loads(cmd[cmd.index("--facts")+1])
        self.calls.append(facts)
        u = facts["units"][0]
        self.assertNotIn("shard", u)
        self.assertEqual(u["taskId"], self.row["id"])
        apply = "--apply" in cmd
        step = dict(number=u["number"], revision=u["revision"], action="assign", assignee="b")
        if u.get("retire"):
            step["action"] = "unassign" if u.get("handoffReady") else "drain"
        committed = []
        if apply and step["action"] != "drain":
            self.assertEqual(self.row["revision"], u["revision"])
            committed.append(u["number"])
            self.row["owner"] = self.api._person("@b") if step["action"] == "assign" else None
            self.row["revision"] += 1
            if self.interrupt:
                raise subprocess.TimeoutExpired(cmd, 45)
        result = dict(target="#lab", steps=[step], applied=apply, policy="baseline", limit=1,
                      committed=committed)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(result), "")

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            team.main(list(args))
        return json.loads(out.getvalue())

    def coordinate(self):
        with self.journal.locked():
            return shards.coordinate(Master(self.journal), self.plan, True)

    def take(self):
        self.api.actor = "@b"
        board._call("claim", "--target", "#lab", "--number", "3")
        self.row["claimedAt"] = "2026-12-01T10:00:00Z"

    def report(self):
        return self.cli("shard-report", "--target", "#lab", "--number", "3", "--task-id",
                        self.row["id"], "--revision", str(self.row["revision"]), "--ref", "ev-3", "--apply")

    def test_plan_apply_report_and_independent_acceptance(self):
        path = self.path / "plan.json"
        write(path, self.plan)
        args = ("coordinate", "--state", str(self.path), "--plan", str(path))
        self.assertFalse(self.cli(*args)["applied"])
        self.assertNotIn("shards", read(self.journal.path))
        self.assertEqual(self.cli(*args, "--apply")["committed"], [3])
        self.assertEqual(self.row["owner"]["handle"], "b")
        self.take()
        receipt = self.report()
        self.assertEqual(receipt["awaiting"], "@diagnosis")
        self.assertEqual(self.row["status"], "in_progress")
        self.api.actor = "@diagnosis"
        self.row["status"] = "done"
        self.row["revision"] += 1
        self.api._event(3, "status_changed", {"from": "in_progress", "to": "done"})
        self.api.actor = "@master"
        current = self.cli("roster", "--state", str(self.path))
        self.assertEqual(current["units"][0]["accepted"], "ev-3")
        self.api.actor = "@diagnosis"
        team.take("#lab", 2)
        team.deliver("#lab", 2, "hypothesis", "D1", "已核实")
        self.api.actor = "@master"
        self.cli("tick", "--state", str(self.path), "--apply")
        s = read(self.journal.path)
        self.assertEqual(s["role"], "Generator")
        self.assertTrue(any(e.get("shards") == {"part-1": "ev-3"} for e in s["log"]))
        self.assertEqual(s["owners"], self.api.owners)
        self.assertEqual(s["reserved"], 0)
        self.assertFalse(s["training_authorized"])
        with self.assertRaises(ValueError):
            self.coordinate()

    def test_lost_write_readback_drain_release_and_reroute(self):
        self.interrupt = True
        with self.assertRaises(RuntimeError):
            self.coordinate()
        self.interrupt = False
        result = self.cli("roster", "--state", str(self.path))
        self.assertEqual(result["units"][0]["owner"], "b")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.coordinate()
        self.assertEqual(len(self.calls), 2)
        self.unit.update(revision=2, retire=True)
        self.assertEqual(self.coordinate()["steps"][0]["action"], "drain")
        self.assertIsNotNone(self.row["owner"])
        self.unit.update(handoffReady=True)
        self.assertEqual(self.coordinate()["committed"], [3])
        self.assertIsNone(self.row["owner"])
        self.unit.update(revision=3, handoffReady=False, retire=False)
        self.assertEqual(self.coordinate()["committed"], [3])

    def test_refuse_core_agents_wrong_board_and_old_revision(self):
        for change in (dict(candidates=["runner"]), dict(taskId=str(uuid4())), dict(revision=0)):
            saved = self.unit.copy()
            self.unit.update(change)
            with self.assertRaises(ValueError):
                self.coordinate()
            self.unit.update(saved)
        self.row["parent"] = {"number": 1}
        with self.assertRaises(ValueError):
            self.coordinate()
        self.assertFalse(self.calls)

    def test_pause_and_stale_worker_cannot_deliver(self):
        self.coordinate()
        self.take()
        with self.assertRaises(ValueError):
            shards.report("#lab", 3, self.row["id"], 1, "stale")
        self.api.actor = "@master"
        self.cli("pause", "--state", str(self.path), "--apply")
        with self.assertRaises(ValueError):
            self.coordinate()
        self.api.actor = "@b"
        with self.assertRaises(ValueError):
            shards.report("#lab", 3, self.row["id"], self.row["revision"], "late")
        self.assertNotIn(shards.MARK, self.row["description"])

    def test_cancel_requires_master_or_lead_and_never_counts_as_acceptance(self):
        self.coordinate()
        self.api.actor = "@a"
        self.row.update(status="closed", revision=3)
        self.api._event(3, "status_changed", {"from": "todo", "to": "closed"})
        with self.assertRaisesRegex(ValueError, "unauthorized cancellation"):
            shards.require_settled(read(self.journal.path))
        self.api.history[3][-1]["actorName"] = "master"
        self.assertEqual(shards.require_settled(read(self.journal.path)), {})

    def test_registration_refuses_reparented_lead_terminal_and_duplicate_shards(self):
        self.row["status"] = "closed"
        with self.assertRaises(ValueError):
            self.coordinate()
        self.row["status"] = "todo"
        self.plan["units"].append(dict(self.unit, shard="part-2"))
        with self.assertRaises(ValueError):
            self.coordinate()
        self.plan["units"].pop()
        self.api.tasks[2]["parent"] = {"number": 7}
        with self.assertRaises(ValueError):
            self.coordinate()
        self.assertFalse(self.calls)
        self.assertNotIn("shards", read(self.journal.path))

    def test_status_is_not_a_claim(self):
        self.coordinate()
        self.api.actor = "@b"
        self.row.update(status="in_progress", revision=3)
        with self.assertRaisesRegex(ValueError, "unclaimed"):
            shards.report("#lab", 3, self.row["id"], 3, "bad")
        self.row.update(claimedAt="2026-12-01T11:11:11Z")
        self.row["owner"]["left"] = True
        with self.assertRaisesRegex(ValueError, "unclaimed"):
            shards.report("#lab", 3, self.row["id"], 3, "bad")

    def test_self_acceptance_and_reopened_reports_never_count(self):
        self.coordinate()
        self.take()
        self.report()
        self.row["status"] = "done"
        self.row["revision"] += 1
        self.api._event(3, "status_changed", {"from": "in_progress", "to": "done"})
        with self.assertRaisesRegex(ValueError, "lead acceptance"):
            shards.require_settled(read(self.journal.path))
        self.api.history[3][-1]["actorName"] = "diagnosis"
        self.row["revision"] += 2
        with self.assertRaisesRegex(ValueError, "stale"):
            shards.require_settled(read(self.journal.path))
