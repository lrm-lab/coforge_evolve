import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from coforge_evolve import bootstrap as team


class TeamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name) / "team"
        self.owners = {"Master": "@research", "Diagnosis": "@dx", "Generator": "@gen",
                       "Verifier": "@verify", "Runner": "@gpu-run"}
        self.names = [value[1:] for value in self.owners.values()]
        self.roster = {
            "workspaceId": "w", "channelId": "c", "target": "#lab", "archived": False,
            "agents": [dict(id=f"id-{n}", name=n, self=n == "research", status="online")
                       for n in self.names],
            "humans": [{"username": "dev"}],
        }
        self.inventory = {"workspace": {"id": "w"}, "agents": [{"name": n} for n in self.names],
                          "humans": [{"name": "dev"}]}
        self.whoami = {"ok": True, "data": {"workspaceId": "w", "serverConfirmed": True,
                       "server": {"agent": {"id": "id-research", "name": "research"}}}}
        self.message = "00000000-0000-4000-8000-000000000123"
        self.writes = []
        self.timeout = False
        self.invite_takes_effect = True
        fake = patch("coforge_evolve.bootstrap.subprocess.run", side_effect=self.cli)
        self.run = fake.start()
        self.addCleanup(fake.stop)

    def cli(self, args, **kw):
        self.assertFalse(kw.get("shell"))
        self.assertTrue(kw["check"])
        self.assertEqual(args[0], "coforge")
        if args[1:] == ["whoami", "--json"]:
            response = self.whoami
        elif args[1:] == ["channel", "members", "--target", "#lab", "--json"]:
            response = self.roster
        elif args[1:] == ["workspace", "info", "--json"]:
            response = self.inventory
        elif args[1:] == ["action", "prepare", "--target", "#lab"]:
            card = json.loads(kw["input"])
            self.assertEqual(set(card), {"type", "name", "description"})
            self.assertEqual(card["type"], "agent:create")
            self.writes.append(card["name"])
            if self.timeout:
                raise subprocess.TimeoutExpired(["coforge", "private data"], 45)
            text = f"Action card posted to #lab as message {self.message} (short 00000000-0000)."
            return subprocess.CompletedProcess(args, 0, text)
        elif args[1:] == ["channel", "add-member", "--target", "#lab", "--agent", "@gpu-run", "--json"]:
            self.writes.append("invite")
            if self.invite_takes_effect:
                self.roster["agents"].append(dict(id="created", name="gpu-run", status="offline"))
            response = {"target": "#lab", "added": True, "alreadyMember": False,
                        "member": {"kind": "agent", "handle": "@gpu-run"}}
        else:
            self.fail(args)
        return subprocess.CompletedProcess(args, 0, json.dumps(response))

    def bootstrap(self, **kwargs):
        return team.bootstrap("#lab", self.owners, self.state, **kwargs)

    def test_visible_team_and_ids(self):
        self.assertEqual(team.identity(), "@research")
        team.check_team("#lab", self.owners)
        self.assertEqual(team.team_ids("#lab", self.owners),
                         {"workspace": "w", "channel": "c",
                          "agents": {k: "id-" + v[1:] for k, v in self.owners.items()}})
        self.assertTrue(self.bootstrap()["all_online"])
        self.assertFalse(self.state.exists())
        self.assertFalse(self.writes)

    def test_cli_preview_no_writes(self):
        self.roster["agents"].pop()
        self.inventory["agents"].pop()
        self.roster["agents"].pop()
        owners = self.state.parent / "owners.json"
        owners.write_text(json.dumps(self.owners))
        args = ["cli", "--owners", str(owners), "--target", "#lab", "--state", str(self.state)]
        out = io.StringIO()
        with patch("sys.argv", args), redirect_stdout(out):
            team.main()
        result = json.loads(out.getvalue())
        self.assertFalse(result["ready"])
        self.assertEqual(result["roles"]["Runner"]["state"], "propose")
        self.assertEqual(result["roles"]["Verifier"]["state"], "invite")
        self.assertFalse(self.state.exists())
        self.assertFalse(self.writes)
        with self.assertRaises(RuntimeError):
            team.check_team("#lab", self.owners)

    def test_propose_once_wait_for_human_then_join_and_recheck(self):
        self.roster["agents"].pop()
        self.inventory["agents"].pop()
        for _ in range(2):
            result = self.bootstrap(apply=True, add_existing=True)
            self.assertEqual(result["roles"]["Runner"]["state"], "await_human")
            self.assertEqual(result["roles"]["Runner"]["message_id"], self.message)
        self.assertEqual(self.writes, ["gpu-run"])
        self.inventory["agents"].append({"name": "gpu-run"})
        self.assertEqual(self.bootstrap(apply=True)["roles"]["Runner"]["state"], "invite")
        self.assertEqual(self.writes, ["gpu-run"])
        for _ in range(2):
            result = self.bootstrap(apply=True, add_existing=True)
            self.assertTrue(result["ready"])
            self.assertFalse(result["all_online"])
        self.assertEqual(self.writes, ["gpu-run", "invite"])

    def test_timeout_stays_fenced_until_live_recovery(self):
        member = self.roster["agents"].pop()
        self.inventory["agents"].pop()
        self.timeout = True
        with self.assertRaises(RuntimeError) as error:
            self.bootstrap(apply=True)
        self.assertNotIn("private", str(error.exception))
        self.assertEqual(self.bootstrap(apply=True)["roles"]["Runner"]["state"], "reconcile")
        self.assertEqual(self.writes, ["gpu-run"])
        self.roster["agents"].append(member)
        self.assertTrue(self.bootstrap(apply=True)["ready"])
        self.assertEqual(self.writes, ["gpu-run"])

    def test_no_blind_reinvitation(self):
        self.roster["agents"].pop()
        self.invite_takes_effect = False
        for _ in range(2):
            result = self.bootstrap(apply=True, add_existing=True)
            self.assertEqual(result["roles"]["Runner"]["state"], "reconcile")
        self.assertEqual(self.writes, ["invite"])

    def test_four_proposals_use_role_handles_and_do_not_repeat(self):
        self.roster["agents"] = self.roster["agents"][:1]
        self.inventory["agents"] = self.inventory["agents"][:1]
        for _ in range(2):
            self.assertFalse(self.bootstrap(apply=True)["ready"])
        self.assertEqual(self.writes, self.names[1:])
        self.assertTrue((self.state / "bootstrap.json").is_file())
        self.assertFalse((self.state / "team.json").exists())

    def test_invalid_creation_name_rejected_before_any_card(self):
        self.roster["agents"] = self.roster["agents"][:1]
        self.inventory["agents"] = self.inventory["agents"][:1]
        self.owners["Runner"] = "@gpu_runner"
        with self.assertRaises(ValueError):
            self.bootstrap(apply=True)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.writes)

    def test_scope_is_pinned(self):
        self.bootstrap(apply=True)
        self.roster["channelId"] = "other"
        self.roster["agents"].pop()
        with self.assertRaises(ValueError):
            self.bootstrap(apply=True, add_existing=True)
        self.assertFalse(self.writes)

    def test_invalid_input_before_cli(self):
        with self.assertRaises(ValueError):
            self.bootstrap(add_existing=True)
        with self.assertRaises(ValueError):
            team.check_team("@dm", self.owners)
        self.owners["Runner"] = self.owners["Master"]
        with self.assertRaises(ValueError):
            self.bootstrap(apply=True)
        self.run.assert_not_called()

    def test_spoofed_missing_or_unconfirmed_identity_refused(self):
        for role, replacement in [(self.whoami["data"], {"serverConfirmed": False}),
                                  (self.roster, {"archived": True}),
                                  (self.roster, {"workspaceId": "another"}),
                                  (self.roster["agents"][0], {"id": "hijacked"}),
                                  (self.roster["agents"][0], {"self": False}),
                                  (self.roster["agents"][1], {"self": True}),
                                  (self.roster["agents"][1], {"id": "id-gen"}),
                                  (self.roster, {"humans": [{"username": "dx"}]}),
                                  (self.roster, {"humans": [{"username": "x"}] * 2}),
                                  (self.inventory["humans"][0], {"name": "verify"}),
                                  (self.inventory["workspace"], {"id": "wrong"})]:
            with patch.dict(role, replacement), self.assertRaises(RuntimeError):
                self.bootstrap(apply=True, add_existing=True)
        self.assertFalse(self.writes)

    def test_recovery_needs_independent_non_delivery_and_preserves_history(self):
        self.roster["agents"].pop()
        self.inventory["agents"].pop()
        self.timeout = True
        with self.assertRaises(RuntimeError):
            self.bootstrap(apply=True)
        self.assertEqual(team.reconcile(self.state, "Runner", "propose")["state"], "reconcile")
        self.assertEqual(self.bootstrap(apply=True)["roles"]["Runner"]["state"], "reconcile")
        with patch.dict(self.roster, channelId="other"), self.assertRaises(RuntimeError):
            team.reconcile(self.state, "Runner", "propose", absent=True)
        self.assertEqual(team.reconcile(self.state, "Runner", "propose", absent=True)["state"],
                         "retry")
        self.assertEqual(len(list(self.state.glob("Runner-propose-absent-*.jsonl"))), 1)
        self.assertEqual(self.writes, ["gpu-run"])
        self.timeout = False
        self.bootstrap(apply=True)
        self.assertEqual(team.reconcile(self.state, "Runner", "propose", absent=True)["state"],
                         "await_human")
        self.bootstrap(apply=True)
        self.assertEqual(self.writes, ["gpu-run", "gpu-run"])
        self.inventory["agents"].append({"name": "gpu-run"})
        self.assertEqual(team.reconcile(self.state, "Runner", "propose", absent=True)["state"],
                         "invite")

    def test_invite_timeout_but_member_joined_is_never_retried(self):
        member = self.roster["agents"].pop()

        def lose(*args):
            self.roster["agents"].append(member)
            raise RuntimeError("timeout")

        with patch.object(team, "_invite", side_effect=lose) as invite:
            with self.assertRaises(RuntimeError):
                self.bootstrap(apply=True, add_existing=True)
            self.assertEqual(team.reconcile(self.state, "Runner", "invite", absent=True)["state"],
                             "member")
            self.assertTrue(self.bootstrap(apply=True, add_existing=True)["ready"])
            invite.assert_called_once()

    def test_reconcile_invite_only_when_original_target_is_confirmed(self):
        ids = {role: "id-" + name[1:] for role, name in self.owners.items()}
        self.roster["agents"].pop()
        runner = self.inventory["agents"][-1]
        runner["id"] = ids["Runner"]
        with patch.object(team, "_invite", side_effect=RuntimeError("timeout")):
            with self.assertRaises(RuntimeError):
                self.bootstrap(apply=True, add_existing=True, expected_ids=ids)
        with patch.dict(runner, id="replacement"), self.assertRaisesRegex(RuntimeError, "identity"):
            team.reconcile(self.state, "Runner", "invite", absent=True)
        self.assertEqual(team.reconcile(self.state, "Runner", "invite", absent=True)["state"],
                         "retry")
        self.assertFalse(self.writes)

    def test_selected_ids_checked_before_and_after_invitation(self):
        self.roster["agents"].pop()
        ids = {role: "id-" + name[1:] for role, name in self.owners.items()}
        self.inventory["agents"][-1]["id"] = "replacement"
        with self.assertRaisesRegex(RuntimeError, "identity"):
            self.bootstrap(apply=True, add_existing=True, expected_ids=ids)
        self.assertFalse(self.writes)
        self.inventory["agents"][-1]["id"] = ids["Runner"]
        with self.assertRaisesRegex(RuntimeError, "identity"):
            self.bootstrap(apply=True, add_existing=True, expected_ids=ids)
        self.assertEqual(self.writes, ["invite"])

    def test_fresh_scope_required_before_inviting_newly_visible_agent(self):
        ids = {role: "id-" + name[1:] for role, name in self.owners.items() if role != "Runner"}
        self.roster["agents"].pop()
        with self.assertRaisesRegex(RuntimeError, "roster changed"):
            self.bootstrap(apply=True, add_existing=True, expected_ids=ids)
        self.assertFalse(self.writes)
