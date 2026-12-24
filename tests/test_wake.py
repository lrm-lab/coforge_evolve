"""The native reminder CLI returns text and short write receipts, not JSON."""
import json
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from coforge_evolve import wake
from coforge_evolve.pack import read
from coforge_evolve.state import Journal


class WakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Journal(Path(temp.name))
        self.store.path = self.store.directory / "launch.json"
        self.anchor = str(uuid4())
        self.store.data = dict(phase="assembling", workspace="w", channel="c",
                               identities=dict(agents=dict(Master="m")),
                               config=dict(run_id="launch", owners=dict(Master="@master"),
                                           target="#lab", goal="sensitive"),
                               receipts=dict(brief=self.anchor))
        self.store.save()
        self.jobs = {}
        self.writes = []
        self.lost = None
        self.unsupported = False
        self.paged = False
        self.actor = "m"
        self.cursor = "cursor." + "A" * 43
        runner = patch("subprocess.run", side_effect=self.cli)
        self.calls = runner.start()
        self.addCleanup(runner.stop)

    def render(self, uid, short=False):
        title, status = self.jobs[uid]
        key = uid[:8] if short else uid
        return (f'#{key} [{status}] (one-time) next=2026-12-25 09:00 Asia/Shanghai '
                f'(2026-12-25T01:00:00.000Z) {json.dumps(title, ensure_ascii=False)}')

    def cli(self, cmd, **kwargs):
        self.assertFalse(kwargs.get("shell"))
        self.assertEqual(cmd[0], "coforge")
        if cmd[1:] == ["whoami", "--json"]:
            agent = dict(name="master", id=self.actor)
            result = dict(ok=True, data=dict(serverConfirmed=True, workspaceId="w", server=dict(agent=agent)))
            return subprocess.CompletedProcess(cmd, 0, json.dumps(result))
        self.assertEqual(cmd[1], "reminder")
        self.assertNotIn("--json", cmd)
        op = cmd[2]
        if op == "list":
            self.assertEqual(cmd[3:6], ["--all", "--limit", "100"])
            if self.unsupported:
                raise subprocess.CalledProcessError(1, cmd, stderr="private profile details")
            if self.paged and "--cursor" not in cmd:
                output = (f'#{uuid4()} [scheduled] (recurring · every:1h) next=2026-12-25T01:00:00.000Z '
                          '(UTC; account time zone unknown) [OVERDUE] "unrelated"\n'
                          f"Next page: coforge reminder list --all --limit 100 --cursor {self.cursor}")
            else:
                if self.paged:
                    self.assertEqual(cmd[6:], ["--cursor", self.cursor])
                output = "\n".join(self.render(key) for key in self.jobs) or "No reminders."
            return subprocess.CompletedProcess(cmd, 0, output + "\n")
        self.assertIn(op, ("schedule", "cancel"))
        intent = read(self.store.path)["wake"]
        self.assertEqual(intent["pending"], op)
        self.writes.append(op)
        if self.lost == "before":
            raise subprocess.TimeoutExpired(cmd, 45)
        if op == "schedule":
            self.assertEqual(cmd[3], "--title")
            self.assertNotIn("sensitive", cmd[4])
            self.assertEqual(cmd[5:], ["--target", "#lab", "--message-id", self.anchor, "--in", "30m"])
            uid = str(uuid4())
            self.jobs[uid] = [cmd[4], "scheduled"]
        else:
            self.assertEqual(cmd[3:], ["--id", intent["id"]])
            uid = cmd[4]
            self.jobs[uid][1] = "canceled"
        if self.lost == "after":
            raise subprocess.TimeoutExpired(cmd, 45)
        return subprocess.CompletedProcess(cmd, 0, self.render(uid, short=True) + "\n")

    def reboot(self):
        self.store.data = read(self.store.path)

    def test_online_gate_pagination_and_cancel_once(self):
        self.assertEqual(wake.cancel(self.store), {})
        self.store.data["phase"] = "awaiting_coordinator"
        self.assertEqual(wake.schedule(self.store), {})
        self.calls.assert_not_called()
        self.store.data["phase"] = "waiting_online"
        self.paged = True
        first = wake.schedule(self.store)
        self.assertEqual(first["status"], "scheduled")
        self.assertIn(first["id"], self.jobs)
        self.reboot()
        self.assertEqual(wake.schedule(self.store)["id"], first["id"])
        self.assertEqual(wake.cancel(self.store)["status"], "canceled")
        self.reboot()
        self.assertEqual(wake.cancel(self.store)["status"], "canceled")
        self.assertEqual(self.writes, ["schedule", "cancel"])

    def test_three_one_shots_across_wait_phases(self):
        for attempt in range(1, 4):
            job = wake.schedule(self.store)
            self.assertEqual((job["status"], job["attempts"]), ("scheduled", attempt))
            self.reboot()
            self.assertEqual(wake.schedule(self.store)["id"], job["id"])
            self.store.data["phase"] = "waiting_online"
            self.jobs[job["id"]][1] = "fired"
        for _ in range(2):
            self.assertEqual(wake.schedule(self.store)["status"], "exhausted")
            self.reboot()
        self.assertEqual(self.writes, ["schedule"] * 3)

    def test_uncertain_writes_recovered_from_live_status(self):
        self.lost = "after"
        self.assertEqual(wake.schedule(self.store)["status"], "reconcile")
        self.reboot()
        self.assertEqual(wake.recover(self.store, absent=True)["status"], "scheduled")
        self.assertEqual(wake.cancel(self.store)["status"], "reconcile")
        self.reboot()
        self.assertEqual(wake.cancel(self.store)["status"], "canceled")
        self.assertEqual(self.writes, ["schedule", "cancel"])

    def test_unconfirmed_schedule_needs_independent_absence(self):
        self.lost = "before"
        wake.schedule(self.store)
        self.reboot()
        self.lost = None
        self.assertEqual(wake.schedule(self.store)["status"], "reconcile")
        self.assertEqual(wake.recover(self.store)["status"], "reconcile")
        self.assertEqual(wake.recover(self.store, absent=True)["status"], "absent")
        self.assertEqual(self.writes, ["schedule"])
        self.assertEqual(wake.schedule(self.store)["attempts"], 2)

    def test_uncertain_cancel_cannot_be_replayed_blindly(self):
        wake.schedule(self.store)
        self.lost = "before"
        wake.cancel(self.store)
        self.reboot()
        self.lost = None
        self.assertEqual(wake.cancel(self.store)["status"], "reconcile")
        self.assertEqual(wake.schedule(self.store)["status"], "reconcile")
        self.assertEqual(self.writes, ["schedule", "cancel"])
        self.assertEqual(wake.recover(self.store, absent=True)["status"], "scheduled")
        self.assertEqual(wake.cancel(self.store)["status"], "canceled")

    def test_short_receipt_requires_matching_full_uuid_and_complete_list(self):
        base_cli = self.cli

        def malformed_list(cmd, **kwargs):
            reply = base_cli(cmd, **kwargs)
            if cmd[1:3] == ["reminder", "list"] and self.jobs:
                reply.stdout += "Next page: coforge reminder list --all --limit 100 --cursor invalid\n"
            return reply

        self.calls.side_effect = malformed_list
        job = wake.schedule(self.store)
        uid = next(iter(self.jobs))
        self.assertEqual((job["status"], job["prefix"], job["id"]), ("reconcile", uid[:8], None))
        self.reboot()
        self.assertEqual(wake.schedule(self.store)["status"], "reconcile")
        self.calls.side_effect = base_cli
        record = self.jobs.pop(uid)
        self.assertEqual(wake.recover(self.store, absent=True)["status"], "reconcile")
        other = ("0" if uid[0] != "0" else "1") + uid[1:]
        self.jobs[other] = record
        self.assertEqual(wake.cancel(self.store)["status"], "reconcile")
        self.jobs[uid] = self.jobs.pop(other)
        self.assertEqual(wake.schedule(self.store)["id"], uid)
        self.assertEqual(self.writes, ["schedule"])

    def test_no_stale_owner_duplicate_or_renamed_title_can_be_canceled(self):
        job = wake.schedule(self.store)
        self.actor = "other"
        self.assertEqual(wake.cancel(self.store)["status"], "reconcile")
        self.actor = "m"
        other = str(uuid4())
        self.jobs[other] = [job["title"], "scheduled"]
        self.assertEqual(wake.cancel(self.store)["status"], "reconcile")
        self.jobs[job["id"]][0] = "another title"
        self.assertEqual(wake.cancel(self.store)["status"], "reconcile")
        self.jobs.clear()
        self.assertEqual(wake.recover(self.store, absent=True)["status"], "reconcile")
        self.assertEqual(self.writes, ["schedule"])

    def test_cli_unavailable_does_not_block_or_leak(self):
        self.unsupported = True
        self.assertEqual(wake.schedule(self.store)["status"], "unavailable")
        self.assertNotIn("private profile", self.store.path.read_text())
        self.assertFalse(self.writes)
