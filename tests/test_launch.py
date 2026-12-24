"""Exercise the actual Python CLI against an offline CoForge transport."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from coforge_evolve import team, workflow
from coforge_evolve.pack import write
from tests.launch_fixture import LaunchCLI


class LaunchTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.state = self.root / "state"
        self.api = LaunchCLI()
        self.enterContext(patch("subprocess.run", side_effect=self.api))
        self.owners = self.root / "owners.json"
        write(self.owners, self.api.owners)
        self.args = ["--run-id", "pilot", "--goal", "按申报日找联系人", "--contact", "@james",
                     "--target", "#lab", "--dm-id", self.api.source_id]
        self.explicit = ["--owners", self.owners]

    def call(self, action, *args, apply=True):
        output, err = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(err):
            try:
                team.main(list(map(str, [action, "--state", self.state, *args,
                                         *(["--apply"] if apply else [])])))
            finally:
                self.assertNotIn(self.api.dm, err.getvalue() + output.getvalue())
        return json.loads(output.getvalue())

    def launch(self, *args, apply=True):
        return self.call("launch", *self.args, *self.explicit, *args, apply=apply)

    def test_preview_does_not_mutate_or_echo_private_message(self):
        r = self.launch(apply=False)
        self.assertEqual((r["visibility"], r["phase"]), ("private", "planned"))
        self.assertFalse(self.state.exists())
        self.assertEqual(self.api.writes, [])
        self.assertFalse(self.api.messages)
        self.assertEqual(r["owners"], self.api.owners)

    def test_end_to_end_dm_to_five_distinct_accounts_and_final_replay(self):
        self.assertEqual(self.launch()["phase"], "awaiting_coordinator")
        self.assertEqual(self.api.writes, ["channel", "invite", "brief", "choice"])
        self.assertEqual(self.call("advance")["phase"], "awaiting_coordinator")
        self.api.choice = "ready"
        self.assertEqual(self.call("advance")["phase"], "awaiting_coordinator")
        self.assertFalse(self.api.tasks)
        self.api.coord = "@master"
        active = self.call("advance")
        self.assertEqual((active["phase"], active["role"]), ("active", "Diagnosis"))
        self.assertEqual(self.api.writes.count("choice"), 1)
        self.assertEqual(self.api.writes.count("worker"), 4)
        self.assertEqual(self.api.writes.count("channel"), 1)
        self.assertEqual(active["gpu_owner"], "Master")
        self.assertEqual(self.call("advance"), active)
        self.assertEqual(len(self.api.tasks), 2)
        self.finish(active)
        self.assertEqual(len(self.api.tasks), 5)
        for task in self.api.tasks.values():
            self.assertEqual(task["messageId"], next(iter(self.api.posts)))
            self.assertNotEqual(task["messageId"], self.api.source_id)
        private = self.api.dm
        self.assertNotIn(private, repr(self.api.messages) + repr(self.api.tasks) + repr(self.api.cards))
        self.assertNotIn(self.api.source_id, repr(self.api.messages) + repr(self.api.tasks) + repr(self.api.cards))
        for file in self.state.iterdir():
            self.assertNotIn(private, file.read_text())

    def finish(self, state):
        pack = self.root / "experiment"
        for role, outcome in [("Diagnosis", "hypothesis"), ("Generator", "generated"),
                              ("Verifier", "approved"), ("Runner", "reported")]:
            self.assertEqual(state["role"], role)
            self.api.actor = self.api.owners[role]
            n = state["current"]
            brief = team.take("#lab", n)
            self.assertEqual(self.api.tasks[n]["owner"]["handle"], self.api.actor[1:])
            if role == "Generator":
                workflow.initialize(pack, brief["ticket"], brief["goal"], domain="temporal")
            opts = dict(pack=pack) if role != "Diagnosis" else {}
            if role == "Runner":
                team.rehearse("#lab", n, pack, pack/"report")
                opts["diagnosis"] = pack/"report/diagnosis.json"
            team.deliver("#lab", n, outcome, "R01", "已核对", **opts)
            self.api.actor = "@master"
            state = self.call("tick")
        self.assertEqual(state["phase"], "stopped")
        self.assertFalse(state["training_authorized"])
        self.assertEqual(state["decision"]["strategy"], "simulation")

    def existing(self):
        self.api.created = self.api.invited = True
        self.api.coord = "@master"
        self.api.members.update(self.api.ids)
        self.args.extend(["--existing"])

    def test_explicit_existing_channel_and_human_channel_source(self):
        self.existing()
        self.args[self.args.index("--dm-id")] = "--message-id"
        r = self.launch()
        self.assertEqual(r["phase"], "active")
        self.assertEqual(self.api.writes, ["brief", "message", "parent", "child", "message"])
        self.assertEqual(r["dispatch"], "assign")

    def test_legacy_policy_can_use_individual_claims(self):
        self.existing()
        self.api.deny_assignment = True
        current = self.launch("--dispatch", "claim")
        self.assertIsNone(self.api.tasks[2]["owner"])
        self.api.actor = "@verifier"
        with self.assertRaises(ValueError):
            team.take("#lab", 2)
        self.assertIsNone(self.api.tasks[2]["owner"])
        self.finish(current)

    def test_switch_to_claim_after_confirmed_assignment_refusal(self):
        self.existing()
        self.api.deny_assignment = True
        with self.assertRaises(SystemExit):
            self.launch()
        state = self.call("status", apply=False)
        op_id = state["pending"][0]["id"]
        self.assertEqual(len(self.api.tasks), 1)
        self.call("recover", "--op-id", op_id, "--result", "absent", "--use-claim")
        current = self.call("tick")
        self.assertEqual(current["dispatch"], "claim")
        self.finish(current)
        self.assertEqual(self.api.writes.count("parent"), 1)

    def test_cannot_switch_on_lost_assignment_receipt(self):
        self.existing()
        self.api.fail_after = "child"
        with self.assertRaises(SystemExit):
            self.launch()
        state = self.call("status", apply=False)
        op_id = state["pending"][0]["id"]
        with self.assertRaises(SystemExit):
            self.call("recover", "--op-id", op_id, "--result", "absent", "--use-claim")
        self.assertEqual(self.call("tick")["current"], 2)
        self.assertEqual(self.api.writes.count("child"), 1)

    def test_candidate_pool_and_account_creation_wait_for_online(self):
        self.explicit = ["--candidate", "@diagnosis", "--candidate", "@generator"]
        self.launch()
        self.api.choice, self.api.coord = "ready", "@master"
        state = self.call("advance")
        self.assertEqual(state["phase"], "assembling")
        self.assertEqual(self.call("advance")["phase"], "assembling")
        self.assertEqual(self.api.writes.count("agent:create"), 2)
        self.assertFalse(self.api.tasks)
        self.api.approved.update(self.api.cards)
        for role in ("Verifier", "Runner"):
            h = state["owners"][role]
            self.api.ids[h] = str(uuid4())
        self.api.offline.add(h)
        self.assertEqual(self.call("advance")["phase"], "waiting_online")
        self.assertFalse(self.api.tasks)
        self.api.offline.clear()
        self.assertEqual(self.call("advance")["phase"], "active")
        self.assertEqual(self.api.writes.count("worker"), 4)
        self.assertEqual(self.api.writes.count("reminder"), 1)
        self.assertEqual(self.api.writes.count("cancel"), 1)

    def test_edited_dm_and_replaced_user_are_rejected(self):
        self.launch()
        self.api.choice, self.api.coord = "ready", "@master"
        self.api.dm += "停止"
        with self.assertRaises(SystemExit):
            self.call("advance")
        self.api.dm = self.api.dm[:-2]
        self.api.contact_id = str(uuid4())
        with self.assertRaises(SystemExit):
            self.call("advance")
        self.assertFalse(self.api.tasks)

    def test_cancellation_blocks_new_work_even_after_appointment(self):
        self.launch()
        self.api.choice = "cancel"
        self.api.coord = "@master"
        self.assertEqual(self.call("advance")["phase"], "cancelled")
        with self.assertRaises(SystemExit):
            self.call("advance")
        self.assertFalse(self.api.tasks)

    def test_no_silent_channel_reuse_or_visibility_change(self):
        self.api.created = True
        with self.assertRaises(SystemExit):
            self.launch()
        self.assertEqual(self.api.writes, [])
        self.existing()
        self.api.visibility = "public"
        with self.assertRaises(SystemExit):
            self.launch()
        self.assertEqual(self.api.writes, [])

    def test_lost_channel_receipt_requires_exact_reconciliation(self):
        self.api.fail_after = "channel"
        with self.assertRaises(SystemExit):
            self.launch()
        self.assertEqual(self.call("advance")["pending"], "channel")
        args = ("--operation", "channel", "--result", "delivered", "--receipt")
        with self.assertRaises(SystemExit):
            self.call("recover-launch", *args, str(uuid4()))
        self.call("recover-launch", *args, self.api.channel)
        self.assertEqual(self.call("advance")["phase"], "awaiting_coordinator")
        self.assertEqual(self.api.writes.count("channel"), 1)

    def test_lost_brief_receipt_requires_exact_author_and_text(self):
        self.api.fail_after = "brief"
        with self.assertRaises(SystemExit):
            self.launch()
        uid = next(iter(self.api.posts))
        self.assertEqual(self.call("advance")["pending"], "brief")
        args = ("--operation", "brief", "--result", "delivered", "--receipt", uid)
        body = self.api.posts[uid]
        self.api.posts[uid] = "不相关的总结"
        with self.assertRaises(SystemExit):
            self.call("recover-launch", *args)
        self.api.posts[uid] = body
        self.call("recover-launch", *args)
        self.assertEqual(self.call("advance")["phase"], "awaiting_coordinator")
        self.assertEqual(self.api.writes.count("brief"), 1)

    def test_lost_invitation_receipt_reconciles_with_roster(self):
        self.api.fail_after = "invite"
        with self.assertRaises(SystemExit):
            self.launch()
        self.assertEqual(self.call("advance")["phase"], "awaiting_coordinator")
        self.assertEqual(self.api.writes.count("invite"), 1)

    def test_setup_cannot_be_restarted_or_overridden(self):
        self.launch()
        with self.assertRaises(SystemExit):
            self.launch()
        with self.assertRaises(SystemExit):
            self.call("start", *self.explicit, "--target", "#lab", "--run-id", "x", "--message-id",
                      self.api.source_id, "--contact", "@james", "--goal", "绕过", "--mode", "rehearsal")
        self.assertEqual(self.call("cancel-launch")["phase"], "cancelled")
        self.assertFalse(self.api.tasks)

    def test_losing_coordinator_or_channel_scope_stops_new_work(self):
        self.existing()
        self.launch()
        self.api.actor = "@diagnosis"
        self.api.visibility = "public"
        with self.assertRaisesRegex(ValueError, "visibility"):
            team.take("#lab", 2)
        self.api.visibility = "private"
        team.take("#lab", 2)
        team.deliver("#lab", 2, "hypothesis", "E01", "核对")
        self.api.actor = "@master"
        self.api.coord = "@runner"
        with self.assertRaises(SystemExit):
            self.call("tick")
        self.assertEqual(len(self.api.tasks), 2)
        self.api.coord = "@master"
        self.assertEqual(self.call("tick")["role"], "Generator")
        self.api.members.remove("@generator")
        self.assertEqual(self.call("pause")["phase"], "paused")

    def test_pending_account_cannot_be_taken_by_an_unrelated_new_user(self):
        self.explicit = []
        self.launch("--no-reminders")
        self.api.coord, self.api.choice = "@master", "ready"
        cfg = self.call("advance")
        self.assertEqual(self.api.writes.count("agent:create"), 4)
        self.api.ids[cfg["owners"]["Runner"]] = str(uuid4())
        self.assertEqual(self.call("advance")["phase"], "assembling")
        self.assertNotIn("reminder", self.api.writes)
        self.assertNotIn("worker", self.api.writes)

    def test_uncertain_creation_card_must_match_the_exact_role(self):
        self.explicit = []
        self.launch()
        self.api.coord, self.api.choice = "@master", "ready"
        self.api.fail_after = "agent:create"
        with self.assertRaises(SystemExit):
            self.call("advance")
        uid = next(reversed(self.api.cards))
        self.assertEqual(self.call("advance")["phase"], "assembling")
        self.call("recover-launch", "--operation", "propose-Diagnosis", "--result", "delivered",
                  "--receipt", uid)
        self.call("advance")
        self.assertEqual(self.api.writes.count("agent:create"), 4)

    def test_uncertain_choice_needs_original_prompt_and_recipient(self):
        self.api.fail_after = "choice"
        with self.assertRaises(SystemExit):
            self.launch()
        uid = next(iter(self.api.cards))
        card = self.api.cards[uid]
        prompt = card["prompt"]
        args = ("--operation", "choice", "--result", "delivered", "--receipt", uid)
        card["prompt"] = "another request"
        with self.assertRaises(SystemExit):
            self.call("recover-launch", *args)
        card["prompt"] = prompt
        self.call("recover-launch", *args)
        self.api.coord, self.api.choice = "@master", "ready"
        self.assertEqual(self.call("advance")["phase"], "active")
        self.assertEqual(self.api.writes.count("choice"), 1)

    def test_project_scoped_launch_fails_early_on_unknown_slug(self):
        self.existing()
        with self.assertRaises(SystemExit):
            self.launch("--project", "missing")
        self.assertFalse(self.api.writes)
        self.launch("--project", "memory", "--mode", "live", "--code-ref", "f"*40)
        self.assertIn("f"*40, self.api.messages[-1][1])
        self.assertTrue(all(key in self.api.messages[1][1] for key in self.api.owners))
        for cmd in self.api.calls:
            if cmd[1:3] == ["task", "create"]:
                self.assertEqual(cmd[cmd.index("--project")+1], "memory")

    def test_launch_live_uses_master_for_gpu_and_runner_for_review(self):
        # Fabricated evidence for control flow only. No model, training, or network.
        self.existing()
        status = self.launch("--mode", "live", "--budget", 48)
        pack = self.root / "screen"
        for actor, outcome in (("@diagnosis", "hypothesis"), ("@generator", "generated"),
                               ("@verifier", "approved")):
            self.api.actor = actor
            n = status["current"]
            brief = team.take("#lab", n)
            if actor == "@generator":
                workflow.initialize(pack, brief["ticket"], brief["goal"], domain="temporal")
            team.deliver("#lab", n, outcome, "E1", "已核对", pack=pack if actor != "@diagnosis" else None)
            self.api.actor = "@master"
            status = self.call("tick")
        self.api.actor = "@runner"
        n = status["current"]
        brief = team.take("#lab", n)
        with self.assertRaisesRegex(ValueError, "delegated"):
            team.preflight("#lab", n, pack)
        with redirect_stdout(io.StringIO()):
            team.main(["prepare", "--target", "#lab", "--number", str(n), "--pack", str(pack),
                       "--ref", "P01", "--apply"])
        self.api.actor = "@master"
        self.assertEqual(self.call("tick")["phase"], "execution")
        reserve = ["--backend", "polar", "--pack", pack, "--approved-digest", brief["plan_digest"]]
        self.api.coord = "@runner"
        with self.assertRaises(SystemExit):
            self.call("reserve", *reserve)
        self.api.coord = "@master"
        self.assertFalse(self.call("reserve", *reserve)["training_authorized"])
        with self.assertRaises(SystemExit):
            self.call("reserve", *reserve)
        rows = [dict(row, source="polar", version="fixture", policy="fixture")
                for row in workflow.mock_rows(pack, "mixed")]
        workflow.propose(pack, rows, self.root / "result")
        report = self.root / "result/diagnosis.json"
        self.call("handoff", "--diagnosis", report, "--ref", "R01")
        self.api.actor = "@runner"
        self.assertEqual(team.take("#lab", n)["gpu_report"]["ref"], "R01")
        team.deliver("#lab", n, "reported", "R01", "独立复核", pack=pack, diagnosis=report)
        self.api.actor = "@master"
        final = self.call("tick", "--diagnosis", report)
        self.assertEqual((final["phase"], final["reserved"]), ("review_training", 48))
        self.assertFalse(final["training_authorized"])
        self.assertEqual(self.api.messages[-1][0], "@james~human")
