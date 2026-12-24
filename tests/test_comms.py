import json
import subprocess
import unittest
from unittest.mock import patch

from coforge_evolve import comms


class CommsTests(unittest.TestCase):
    def setUp(self):
        self.run_cli = self.enterContext(patch("coforge_evolve.comms.subprocess.run"))
        self.agent = {"id": "01a246fa-f410-7229-a51a-6183ea8b96e6", "name": "runner"}
        self.roster = self.enterContext(patch(
            "coforge_evolve.comms.channel_roster",
            return_value={"humans": [{"username": "owner"}], "agents": [self.agent]},
        ))
        self.receipt = {"state": "sent", "target": "#lab", "messageId": "message-9"}
        self.run_cli.return_value.stdout = json.dumps(self.receipt)

    def test_report_on_main_timeline_without_incidental_pings(self):
        comms.send("#lab", "等待 @owner 审核。")
        cmd, = self.run_cli.call_args.args
        self.assertEqual(cmd, ["coforge", "message", "send", "--target", "#lab",
                               "--json", "--post-to-channel"])
        self.assertEqual(self.run_cli.call_args.kwargs["input"], "等待 ＠owner 审核。")
        self.assertFalse(self.run_cli.call_args.kwargs.get("shell"))
        self.roster.assert_not_called()

    def test_single_bound_agent(self):
        comms.send("#lab", "开始诊断 @other @all", "@runner")
        self.roster.assert_called_once_with("#lab")
        cmd, = self.run_cli.call_args.args
        self.assertEqual(cmd[-2:], ["--mention", f"agent:{self.agent['id']}:runner"])
        self.assertEqual(self.run_cli.call_args.kwargs["input"], "@runner 开始诊断 ＠other ＠all")

    def test_qualified_dm_receipt_must_match_the_literal_cli_target(self):
        # message-send-run.ts echoes invocation.target, even for unambiguous users.
        self.run_cli.return_value.stdout = json.dumps({**self.receipt, "target": "@owner"})
        with self.assertRaises(RuntimeError):
            comms.send("@owner", "私聊内容")
        self.run_cli.assert_called_once()

    def test_human_dm_is_never_addressed_to_an_agent(self):
        self.roster.return_value["agents"].append({"name": "owner"})
        comms.check_human("#lab", "@owner")
        self.run_cli.return_value.stdout = json.dumps({**self.receipt, "target": "@owner~human"})
        comms.send("@owner", "私聊内容")
        cmd, = self.run_cli.call_args.args
        self.assertEqual(cmd, ["coforge", "message", "send", "--target", "@owner~human", "--json"])
        self.assertEqual(self.run_cli.call_args.kwargs["input"], "私聊内容")
        with self.assertRaises(RuntimeError):
            comms.check_human("#lab", "@runner")

    def test_no_guessing_a_missing_or_ambiguous_agent(self):
        for agents in [[], [self.agent, self.agent], [{"name": "runner"}],
                       [{"name": "runner", "id": "malformed"}]]:
            self.roster.return_value["agents"] = agents
            with self.assertRaises(RuntimeError):
                comms.send("#lab", "开始诊断", "@runner")
        self.run_cli.assert_not_called()

    def test_invalid_input_never_posts_or_uploads(self):
        for args in [("@user~agent", "text"), ("#lab:thread", "text"), ("#lab", "  "),
                     ("#lab", "🚀" * 4001), ("#lab", "nul\0"), ("@owner", "text", "@runner"),
                     ("#lab", "text", "@runner @other"), ("--anyway", "text")]:
            with self.assertRaises(ValueError):
                comms.send(*args)
        self.run_cli.assert_not_called()

    def test_ambiguous_or_incomplete_receipts_halt_without_replay(self):
        for changes in [{"state": "committed", "receiptComplete": False}, {"state": "partial"},
                        {"state": "held"}, {"target": "@else"}, {"messageId": ""},
                        {"pendingMentionActions": [{"name": "runner"}]}]:
            self.run_cli.reset_mock()
            self.run_cli.return_value.stdout = json.dumps({**self.receipt, **changes})
            with self.assertRaises(RuntimeError):
                comms.send("#lab", "handoff", "@runner")
            self.run_cli.assert_called_once()

    def test_failed_send_never_echoes_or_replays_draft(self):
        for error in [subprocess.TimeoutExpired(["coforge"], 145, output="private"),
                      subprocess.CalledProcessError(1, ["coforge"], stderr="private"),
                      OSError("private"), None]:
            self.run_cli.reset_mock()
            self.run_cli.side_effect = error
            self.run_cli.return_value.stdout = "private"
            with self.assertRaises(RuntimeError) as caught:
                comms.send("@owner", "private")
            self.assertNotIn("private", str(caught.exception))
            self.run_cli.assert_called_once()
