"""Replay CLI handoffs across independent logins. No network, LLM or workspace writes."""
import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from coforge_evolve import board, team, workflow
from coforge_evolve.orchestrator import Master
from coforge_evolve.pack import read, write
from coforge_evolve.state import Journal
from tests.team_fixture import FakeCoForge


class Project(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.j = Journal(self.path)
        self.api = FakeCoForge()
        self.mock = patch("subprocess.run", side_effect=self.api).start()
        self.addCleanup(patch.stopall)
        write(self.path / "owners.json", self.api.owners)

    def start(self, mode="rehearsal", budget=0, assemble=False, gpu="Runner", domain=None):
        with redirect_stdout(io.StringIO()):
            team.main(["start", "--state", str(self.path), "--run-id", "first", "--goal", "按申报日找联系人",
                       "--owners", str(self.path/"owners.json"), "--contact", "@james", "--target", "#lab",
                       *(["--domain", domain] if domain else []),
                       "--message-id", "abcd1234", "--mode", mode, "--gpu-owner", gpu, "--budget", str(budget), "--apply", *(["--assemble"] if assemble else [])])

    @property
    def s(self):
        return read(self.j.path)

    def step(self, action="tick", **options):
        self.api.actor = "@master"
        with self.j.locked():
            Master(self.j).update(action, **options)

    def take(self):
        self.api.actor = self.api.owners[self.s["role"]]
        return team.take("#lab", self.s["current"])

    def deliver(self, kind, **kwargs):
        return team.deliver("#lab", self.s["current"], kind, "E-12", "已核查边界条件。", **kwargs)

    def generate(self):
        brief = self.take()
        self.pack = self.path / brief["ticket"]
        workflow.initialize(self.pack, brief["ticket"], brief["goal"], domain=brief.get("domain", "temporal"))
        self.deliver("generated", pack=self.pack)
        self.step()

    def approve(self):
        self.take()
        self.deliver("approved", pack=self.pack)
        self.step()

    def until_generator(self):
        self.take()
        self.deliver("hypothesis")
        self.step()

    def until_runner(self):
        self.until_generator()
        self.generate()
        self.approve()

    def report(self, rule="previous"):
        self.take()
        dest = self.pack / "report"
        if self.s["mode"] == "rehearsal":
            result = team.rehearse("#lab", self.s["current"], self.pack, dest)
        else:
            # Exercise routing with fabricated, shape-compatible fixtures, never a live model.
            rows = [dict(r, source="polar", policy="fixture", version="v1")
                    for r in workflow.mock_rows(self.pack, rule)]
            result = workflow.propose(self.pack, rows, dest)
        self.report_path = dest/"diagnosis.json"
        self.deliver("reported", pack=self.pack, diagnosis=self.report_path)
        return result

    def test_assemble_current_team_and_live_gate(self):
        self.start("live", 48, assemble=True)
        self.assertTrue((self.path/"bootstrap.json").is_file())
        self.until_runner()
        self.api.actor = "@runner"
        n = self.s["current"]
        self.assertFalse(team.preflight("#lab", n, self.pack)["training_authorized"])
        self.step("pause")
        self.api.actor = "@runner"
        with self.assertRaises(ValueError):
            team.preflight("#lab", n, self.pack)

    def test_master_is_only_gpu_holder(self):
        self.start("live", 48, gpu="Master")
        self.until_runner()
        brief = self.take()
        n = self.s["current"]
        with self.assertRaisesRegex(ValueError, "delegated"):
            team.preflight("#lab", n, self.pack)
        with redirect_stdout(io.StringIO()):
            team.main(["prepare", "--target", "#lab", "--number", str(n), "--pack", str(self.pack),
                       "--ref", "P1", "--apply"])
        self.step()
        self.assertEqual(self.s["phase"], "execution")
        self.step("pause")
        with self.assertRaises(ValueError), self.j.locked():
            team.reserve(Master(self.j), self.pack, "polar", brief["plan_digest"])
        self.step("resume")
        with self.assertRaises(ValueError), self.j.locked():
            team.reserve(Master(self.j), self.pack, "polar", "bad")
        with redirect_stdout(io.StringIO()):
            team.main(["reserve", "--state", str(self.path), "--pack", str(self.pack), "--backend",
                       "polar", "--approved-digest", brief["plan_digest"], "--apply"])
        with self.assertRaisesRegex(ValueError, "already reserved"), self.j.locked():
            team.reserve(Master(self.j), self.pack, "polar", brief["plan_digest"])
        rows = [dict(r, source="polar", policy="fixture", version="v1")
                for r in workflow.mock_rows(self.pack, "reference")]
        dest = self.path / "backend"
        result = workflow.propose(self.pack, rows, dest)
        path = dest / "diagnosis.json"
        write(path, dict(result, source="lrm_eval"))
        with self.assertRaisesRegex(ValueError, "unexpected report"):
            self.step("handoff", diagnosis=path, ref="E-12")
        write(path, result)
        with redirect_stdout(io.StringIO()):
            team.main(["handoff", "--state", str(self.path), "--diagnosis", str(path),
                       "--ref", "E-12", "--apply"])
        self.assertEqual(self.take()["gpu_report"]["ref"], "E-12")
        write(path, dict(result, passed=0))
        with self.assertRaisesRegex(ValueError, "matching Master report"):
            self.deliver("reported", pack=self.pack, diagnosis=path)
        write(path, result)
        self.deliver("reported", pack=self.pack, diagnosis=path)
        self.step(diagnosis=path)
        self.assertEqual(self.s["phase"], "stopped")
        self.assertEqual(self.s["reserved"], 48)
        self.assertEqual(len(self.api.tasks), 5)

    def test_regressed_cell_can_be_reviewed_without_being_weakest(self):
        # Two separately approved batches, on the same development set. No GPU.
        self.start("live", 96)
        parent = None
        for i, rule in enumerate(("previous", "tradeoff")):
            self.until_runner()
            self.take()
            dest = self.pack / "report"
            rows = [dict(r, source="polar", policy=f"fixture-{i}", version="v1",
                         session_id=f"{i}-" + r["session_id"])
                    for r in workflow.mock_rows(self.pack, rule)]
            report = workflow.propose(self.pack, rows, dest, strategy="rebalance",
                                      parent=parent)
            self.assertEqual(report["passed"], [40, 42][i])
            path = dest / "diagnosis.json"
            self.deliver("reported", pack=self.pack, diagnosis=path)
            self.step(diagnosis=path)
            parent = dest
        self.assertEqual(self.s["phase"], "review_training")
        decision = self.s["decision"]
        self.assertEqual((decision["weakest"], decision["target"]), ("distance", "boundary"))
        self.assertEqual(decision["strategy"], "rebalance_ab")
        self.assertEqual(self.s["reserved"], 96)
        self.assertFalse(self.s["training_authorized"])
        self.assertEqual(self.api.messages[-1][0], "@james~human")

    def test_disguised_simulation_rejected_at_master_handoff(self):
        self.start("live", 48, gpu="Master")
        self.until_runner()
        brief = self.take()
        with redirect_stdout(io.StringIO()):
            team.main(["prepare", "--target", "#lab", "--number", str(self.s["current"]),
                       "--pack", str(self.pack), "--ref", "P1", "--apply"])
        self.step()
        with self.j.locked():
            team.reserve(Master(self.j), self.pack, "polar", brief["plan_digest"])
        dest = self.path / "backend"
        report = workflow.propose(self.pack, workflow.mock_rows(self.pack, "mixed"), dest)
        path = dest / "diagnosis.json"
        write(path, dict(report, source="polar"))
        with self.assertRaisesRegex(ValueError, "unexpected report"):
            self.step("handoff", diagnosis=path, ref="E-12")
        self.assertEqual(self.s["phase"], "execution")
        self.assertNotIn("gpu_report", self.s)

    def test_five_account_rehearsal(self):
        self.start()
        self.assertEqual(len(self.api.tasks), 2)
        self.step()
        self.assertEqual(len(self.api.messages), 1)
        self.until_runner()
        self.assertEqual(self.report()["passed"], 40)
        self.step()
        self.assertNotIn("awaiting_report", self.s)
        self.assertEqual(self.s["phase"], "stopped")
        self.assertEqual(self.s["decision"]["strategy"], "simulation")
        self.assertFalse(self.s["training_authorized"])
        self.assertTrue(all(t["status"] == "done" for t in self.api.tasks.values()))
        self.assertEqual([m.split()[0] for t, m in self.api.messages if m.startswith("@")],
                         ["@diagnosis", "@master", "@generator", "@master",
                          "@verifier", "@master", "@runner", "@master"])
        self.step()
        self.assertEqual(self.s["reserved"], 0)
        self.assertEqual(len(self.api.tasks), 5)

    def test_ops_rehearsal_reconstructed_by_master(self):
        self.start(domain="ops")
        self.until_runner()
        self.assertEqual(self.report()["passed"], 16)
        self.step()
        self.assertEqual(self.s["phase"], "stopped")
        self.assertEqual(self.s["decision"]["strategy"], "simulation")
        self.assertFalse(self.s["training_authorized"])
        self.assertTrue(all(t["status"] == "done" for t in self.api.tasks.values()))

    def test_pause_resume_then_different_direction(self):
        self.start()
        self.take()
        self.step("pause")
        with self.assertRaisesRegex(ValueError, "paused"):
            self.take()
        self.step("resume")
        self.take()
        self.step("redirect", goal="只测真实时间差")
        self.assertEqual(self.s["ticket"], "first-v2-r1-a1")
        self.assertEqual(self.api.tasks[2]["status"], "closed")
        self.api.actor = "@diagnosis"
        with self.assertRaises(ValueError):
            team.deliver("#lab", 2, "hypothesis", "old", "过期记录")
        self.assertEqual(self.take()["goal"], "只测真实时间差")
        self.assertEqual(self.s["current"], 3)

    def test_verifier_reject_replaces_pack_and_stops_on_repeat(self):
        self.start()
        self.until_generator()
        for attempt in range(3):
            self.generate()
            self.take()
            self.deliver("rejected")
            self.step()
            if attempt < 2:
                self.assertEqual(self.s["role"], "Generator")
        self.assertEqual(self.s["phase"], "blocked")
        self.assertEqual(self.api.messages[-1][0], "@james~human")
        self.assertFalse(any("Runner" in t["title"] for t in self.api.tasks.values()))
        with self.assertRaises(ValueError):
            self.step("retry")

    def test_budget_reserved_once_and_review_private(self):
        self.start("live")
        self.until_runner()
        self.assertEqual(self.s["phase"], "budget")
        self.assertEqual(len(self.api.tasks), 4)
        self.assertEqual(self.api.messages[-1][0], "@james~human")
        with self.assertRaises(ValueError):
            self.step("budget", budget=47)
        self.step("budget", budget=48)
        self.step()
        self.assertEqual(self.s["reserved"], 48)
        self.report("mixed")
        self.step(diagnosis=self.report_path)
        self.assertEqual(self.s["phase"], "review_training")
        self.assertFalse(self.s["training_authorized"])
        self.assertEqual(self.api.messages[-1][0], "@james~human")
        self.assertNotIn("单题 A", "".join(m for t, m in self.api.messages if t == "#lab"))
        with self.assertRaises(ValueError):
            self.step("resume")
        self.step("redirect", goal="聚焦边界条件")
        self.assertEqual(self.s["reserved"], 48)

    def test_bad_or_modified_report_never_promotes(self):
        self.start("live", 48)
        self.until_runner()
        report = self.report()
        self.step()
        self.assertIn("awaiting_report", self.s)
        write(self.report_path, dict(report, passed=48))
        with self.assertRaisesRegex(ValueError, "wrong diagnosis"):
            self.step(diagnosis=self.report_path)
        self.assertEqual(self.s["round"], 1)
        self.assertEqual(self.s["history"], [])
        write(self.report_path, report)
        self.step(diagnosis=self.report_path)
        self.assertEqual(self.s["role"], "Diagnosis")
        self.assertEqual(self.s["round"], 2)
        self.assertEqual(self.s["plan"], self.s["history"][0]["plan"])
        self.assertEqual(self.take()["ticket"], "first-v1-r2-a1")
        self.until_runner()
        self.assertEqual(self.s["phase"], "budget")

    def test_pack_must_match_before_verifier_or_runner_can_advance(self):
        self.start()
        self.until_generator()
        self.generate()
        brief = self.take()
        other = self.path / "other"
        workflow.initialize(other, brief["ticket"], brief["goal"], domain="temporal", seed=100)
        with self.assertRaisesRegex(ValueError, "unapproved"):
            self.deliver("approved", pack=other)
        with self.assertRaisesRegex(ValueError, "unexpected outcome"):
            self.deliver("hypothesis")
        self.assertEqual(len(self.api.tasks), 4)

    def test_receipt_provenance_and_state_mismatch(self):
        self.start()
        self.take()
        self.deliver("hypothesis")
        self.api.history[2][-2]["actorName"] = "runner"
        with self.assertRaisesRegex(ValueError, "author"):
            self.step()
        self.api.history[2][-2]["actorName"] = "diagnosis"
        self.api.history[2][-1]["actorType"] = "user"
        with self.assertRaisesRegex(ValueError, "assigned agent"):
            self.step()
        self.assertEqual(self.s["role"], "Diagnosis")
        self.api.ids["@runner"] = "replaced"
        with self.assertRaisesRegex(ValueError, "changed team"):
            self.step()

    def test_pause_supersedes_uncertain_mention(self):
        with patch("coforge_evolve.comms.send", side_effect=RuntimeError("unknown")), \
                self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            self.start()
        self.step("pause")
        self.assertEqual(self.s["phase"], "paused")
        with self.assertRaisesRegex(ValueError, "paused"):
            self.take()
        self.assertTrue(self.api.messages[-1][1].startswith("@diagnosis "))

    def test_reparented_task_cannot_be_claimed(self):
        self.start()
        self.api.tasks[2]["parent"]["number"] = 9900
        with self.assertRaisesRegex(ValueError, "dependencies"):
            self.take()

    def test_duplicate_failed_send_no_silent_replay(self):
        def lose(cmd, **kwargs):
            r = self.api(cmd, **kwargs)
            if cmd[1:3] == ["message", "send"]:
                raise subprocess.TimeoutExpired(cmd, 5)
            return r
        self.mock.side_effect = lose
        with self.assertRaisesRegex(SystemExit, "2"), patch("sys.stderr", io.StringIO()):
            self.start()
        self.mock.side_effect = self.api
        item, = self.s["outbox"]
        self.assertTrue(item["issued"])
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.step()
        self.step("recover", op_id=item["id"], result="delivered")
        self.step()
        self.assertEqual(len(self.api.messages), 1)

    def test_lost_create_adopt_only_matching_task(self):
        def lose(cmd, **kwargs):
            r = self.api(cmd, **kwargs)
            if cmd[1:3] == ["task", "create"] and len(self.api.tasks) == 2:
                raise subprocess.TimeoutExpired(cmd, 5)
            return r
        self.mock.side_effect = lose
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            self.start()
        self.mock.side_effect = self.api
        self.step()
        self.assertEqual(self.s["current"], 2)
        self.assertEqual(len(self.api.tasks), 2)
        self.assertEqual(len(self.api.messages), 1)

    def test_role_separation_blocking_and_bounded_retry(self):
        self.start()
        self.api.actor = "@runner"
        with self.assertRaises(ValueError):
            team.take("#lab", 2)
        self.take()
        self.deliver("blocked")
        self.step()
        self.assertEqual(self.s["phase"], "blocked")
        self.step("retry")
        self.assertEqual(self.take()["ticket"], "first-v1-r1-a2")
        self.assertEqual(self.api.messages[-1][0], "#lab")

    def test_fail_closed_public_input_and_lock(self):
        for value in ("@person", "sk-private", "url https://sample", "secret\nextra"):
            with self.assertRaises(ValueError):
                board.public(value)
        with self.j.locked(), self.assertRaises(BlockingIOError), Journal(self.path).locked():
            pass
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            team.main(["pause", "--state", str(self.path)])
        self.mock.assert_not_called()
