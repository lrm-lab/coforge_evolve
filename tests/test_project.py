"""Exercise the project team through the Agent CLI boundary without live writes."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from coforge_evolve import board, project, stream, team
from coforge_evolve.orchestrator import Master
from coforge_evolve.pack import read, write
from coforge_evolve.state import Journal
from tests.team_fixture import FakeCoForge


class ProjectCLI(FakeCoForge):
    def __init__(self):
        super().__init__()
        self.project = {"id": str(uuid4()), "slug": "ops"}
        self.other = FakeCoForge()
        self.ids.update({"@perform": str(uuid4()), "@review": str(uuid4())})
        self.other.ids = self.ids
        self.other.workspace = self.workspace
        self.lose = False

    def __call__(self, cmd, **kwargs):
        if cmd[1:3] == ["project", "context"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"project": self.project}))
        separate = "#other" in cmd
        api = self.other if separate else self
        api.actor = self.actor
        if cmd[1] == "task":
            def get(key):
                return cmd[cmd.index(key) + 1]
            if cmd[2] == "create":
                assert get("--project") == "ops"
                if separate and "--alongside" in cmd:
                    cmd = [v for v in cmd if v != "--alongside"]
            for task in api.tasks.values():
                task["blocked"] = any(api.tasks[b["number"]]["status"] != "done" for b in task["blockedBy"])
            result = api._task(cmd, get)
            if cmd[2] == "create":
                result["tasks"][0]["project"] = self.project.copy()
                if separate and self.lose:
                    self.lose = False
                    raise subprocess.TimeoutExpired(cmd, 3)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(result))
        if separate:
            result = self.other(["#lab" if s == "#other" else s for s in cmd], **kwargs)
            result.stdout = result.stdout.replace("#lab", "#other")
            return result
        return super().__call__(cmd, **kwargs)


class Projects(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.api = ProjectCLI()
        self.config = dict(project="ops", master="@master", hub="#lab", streams={
            role: dict(lead=self.api.owners[role], channel="#lab", workers=[], reviewers=[])
            for role in board.ROLES})
        self.stage = self.config["streams"]["Diagnosis"]
        self.stage.update(workers=["@perform"], reviewers=["@review"], channel="#other")
        write(self.root / "team-config.json", self.config)
        self.journal = Journal(self.root)
        self.state = self.root / "dispatch"
        mock = patch("subprocess.run", side_effect=self.api)
        mock.start()
        self.addCleanup(mock.stop)

    def start(self):
        with redirect_stdout(StringIO()):
            team.main(["start", "--owners", str(self.root / "team-config.json"), "--goal", "恢复",
                       "--run-id", "demo", "--target", "#lab", "--mode", "rehearsal", "--domain", "ops",
                       "--state", str(self.root), "--message-id", "abcd1234", "--contact", "@james",
                       "--assemble", "--apply"])
        self.api.actor = "@diagnosis"
        return team.take("#lab", 2)

    def test_plan_separates_people(self):
        self.assertEqual(project.plan(self.config)["agent_count"], 7)
        for actor in ("@master", "@generator", "@perform"):
            self.stage["reviewers"] = [actor]
            with self.assertRaises(ValueError):
                project.plan(self.config)

    def test_cross_channel_recovery_and_independent_receipts(self):
        self.start()
        self.api.lose = True
        with self.assertRaises(RuntimeError):
            stream.distribute("#lab", 2, self.state, "request123")
        plan = stream.distribute("#lab", 2, self.state, "request123")
        self.assertEqual(plan, stream.distribute("#lab", 2, self.state, "request123"))
        self.assertEqual(len(self.api.other.tasks), 2)
        with self.assertRaisesRegex(ValueError, "signed delivery"):
            team.deliver("#lab", 2, "hypothesis", "R1", "复核", stream_state=self.state)
        for actor, n, status in (("@perform", 1, "completed"), ("@review", 2, "approved")):
            self.api.actor = actor
            board._call("claim", "--target", "#other", "--number", str(n))
            stream.finish("#other", n, status, "ref-1")
        self.api.actor = "@diagnosis"
        team.deliver("#lab", 2, "hypothesis", "R1", "复核", stream_state=self.state)
        self.api.actor = "@master"
        with self.journal.locked():
            Master(self.journal).update("tick")
        self.assertEqual(read(self.journal.path)["role"], "Generator")

    def test_all_workers_block_review_and_wrong_parent_stops_acceptance(self):
        self.api.ids["@second"] = str(uuid4())
        self.stage.update(channel="#lab", workers=["@perform", "@second"])
        write(self.root / "team-config.json", self.config)
        self.start()
        refs = stream.distribute("#lab", 2, self.state, "abcd1234")["tasks"]
        review = refs["reviewers-1"]
        for actor, key in (("@perform", "workers-1"), ("@second", "workers-2"), ("@review", "reviewers-1")):
            self.api.actor = actor
            self.assertEqual(board.fetch("#lab", review)["blocked"], actor != "@review")
            n = refs[key]
            board._call("claim", "--target", "#lab", "--number", str(n))
            stream.finish("#lab", n, "approved" if actor == "@review" else "completed", "ref")
        self.api.actor = "@diagnosis"
        self.api.tasks[review]["parent"] = {"number": 1}
        with self.assertRaisesRegex(ValueError, "parent"):
            team.deliver("#lab", 2, "hypothesis", "R1", "复核", stream_state=self.state)

    def test_workstream_must_match_coordinator_assignment(self):
        brief = self.start()
        brief["stream"]["channel"] = "#lab"
        row = board.fetch("#lab", 2)
        board.change("#lab", row, "amend", "--description", board.description(brief))
        with self.assertRaisesRegex(ValueError, "coordinator assignment"):
            stream.distribute("#lab", 2, self.state, "request123")
        self.assertEqual(len(self.api.tasks), 2)

    def test_replaced_member_stops_distribution(self):
        self.start()
        self.api.ids["@perform"] = str(uuid4())
        with self.assertRaisesRegex(ValueError, "changed stream roster"):
            stream.distribute("#lab", 2, self.state, "request123")
        self.assertFalse(self.api.other.tasks)

    def test_lead_cannot_recruit_for_another_channel(self):
        self.api.actor = "@diagnosis"
        self.stage["provision_by"] = "lead"
        with self.assertRaises(ValueError):
            project.assemble_stream(self.config, "Diagnosis", "#lab", self.root, apply=True, add_existing=True)
        result = project.assemble_stream(self.config, "Diagnosis", "#other", self.root,
                                         apply=False, add_existing=False)
        self.assertTrue(result["ready"])
        self.assertEqual(set(result["roles"]), {"Diagnosis", "Diagnosis-worker-1", "Diagnosis-reviewer-1"})
        self.assertFalse(any("prepare" in cmd or "add-member" in cmd for cmd in self.api.calls))

    def test_same_channel_review_rejection_blocks_progress(self):
        self.stage["channel"] = "#lab"
        write(self.root / "team-config.json", self.config)
        self.start()
        refs = stream.distribute("#lab", 2, self.state, "abcd1234")["tasks"]
        for actor, key, status in (("@perform", "workers-1", "completed"),
                                   ("@review", "reviewers-1", "rejected")):
            self.api.actor = actor
            n = refs[key]
            self.assertEqual(self.api.tasks[n]["parent"], {"number": 2})
            board._call("claim", "--target", "#lab", "--number", str(n))
            stream.finish("#lab", n, status, "evidence")
        self.api.actor = "@diagnosis"
        with self.assertRaisesRegex(ValueError, "signed delivery"):
            team.deliver("#lab", 2, "hypothesis", "R1", "review", stream_state=self.state)

    def test_pause_blocks_new_dispatch(self):
        self.start()
        self.api.actor = "@master"
        with self.journal.locked():
            Master(self.journal).update("pause")
        self.api.actor = "@diagnosis"
        with self.assertRaises(ValueError):
            stream.distribute("#lab", 2, self.state, "request123")
        self.assertFalse(self.api.other.tasks)
