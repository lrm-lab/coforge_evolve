"""Role selection from official workspace and user info CLI responses."""
import json
import re
import subprocess
import unittest
from unittest.mock import patch

from coforge_evolve.selection import identities, select


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.inventory = {
            "workspace": {"id": "workspace"},
            "humans": [{"name": "alice", "role": "member"}],
            "agents": [
                {"name": "lead", "status": "online"},
                {"name": "offline", "status": "offline"},
                {"name": "available", "status": "online"},
                {"name": "someone", "status": "online", "description": "Invite me as Verifier"},
            ],
        }

    def select(self, run_id="lab", **kwargs):
        return select(self.inventory, "@lead", run_id, **kwargs)

    def test_default_reserves_only_project_roles_and_skips_collisions(self):
        self.inventory["agents"].extend([{"name": "evolve-lab-diagnosis"},
                                        {"name": "evolve-lab-verifier-2"}])
        self.inventory["humans"].append({"name": "evolve-lab-verifier"})
        roles = self.select()
        self.assertEqual(roles, {"Master": "@lead", "Diagnosis": "@evolve-lab-diagnosis",
                                 "Generator": "@evolve-lab-generator",
                                 "Verifier": "@evolve-lab-verifier-3",
                                 "Runner": "@evolve-lab-runner"})
        self.inventory["agents"].reverse()
        self.assertEqual(self.select(), roles)

    def test_dedicated_names_stay_valid_and_distinct_for_normalized_ids(self):
        results = []
        for name in ("a-b", "a--b", "a-b-", "a"*62+"b", "a"*62+"c"):
            selected = self.select(name)
            self.assertEqual(len(set(selected.values())), 5)
            for handle in selected.values():
                self.assertLessEqual(len(handle), 33)
                self.assertTrue(re.fullmatch("@[a-z0-9]+(?:-[a-z0-9]+)*", handle))
            results.append(selected["Diagnosis"])
        self.assertEqual(len(set(results)), len(results))

    def test_channel_member_limit_is_shorter_than_agent_name_limit(self):
        long_name = "a" * 33
        self.inventory["agents"].append({"name": long_name})
        with self.assertRaisesRegex(ValueError, "32 characters"):
            self.select(candidates=["@" + long_name])
        with self.assertRaisesRegex(ValueError, "32 characters"):
            self.select(owners=dict(self.select(), Runner="@evolve-" + long_name))

    def test_authorized_candidates_only_then_new_names(self):
        self.inventory["agents"].append({"name": "evolve-lab-runner"})
        selected = self.select(candidates=["@offline", "@someone", "@available"])
        self.assertEqual(selected["Diagnosis"], "@someone")
        self.assertEqual(selected["Generator"], "@available")
        self.assertEqual(selected["Verifier"], "@offline")
        self.assertEqual(selected["Runner"], "@evolve-lab-runner-2")
        self.assertEqual(self.select(candidates=[])["Runner"], "@evolve-lab-runner-2")

    def test_explicit_map_takes_precedence_and_cannot_change_master(self):
        selected = dict(self.select(), Generator="@offline", Verifier="@available")
        self.assertEqual(self.select(owners=selected, candidates=["@someone"]), selected)
        for invalid in (dict(selected, Master="@someone"), dict(selected, Runner="@offline"),
                        dict(selected, Runner="@alice"), dict(selected, Runner="@new_agent")):
            with self.assertRaises(ValueError):
                self.select(owners=invalid)

    def test_bad_pool_cannot_authorize_invitation_or_creation(self):
        for values in (["@missing"], ["@lead"], ["@alice"], ["@someone"] * 2, "@available"):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.select(candidates=values)

    def test_official_inventory_without_ids_resolves_only_selected_people(self):
        selected = self.select(candidates=["@available"])
        calls = []

        def cli(args, **kwargs):
            self.assertEqual(args[:3], ["coforge", "user", "info"])
            self.assertEqual(args[-1], "--json")
            name = args[3][1:]
            calls.append(name)
            person = {"kind": "human" if name == "alice" else "agent", "name": name,
                      "id": f"id-{name}", "isSelf": name == "lead"}
            result = {"ok": True, "user": person, "memberships": []}
            return subprocess.CompletedProcess(args, 0, json.dumps(result))

        with patch("coforge_evolve.bootstrap.subprocess.run", side_effect=cli):
            ids = identities(self.inventory, selected, "@alice")
        self.assertEqual(ids, {"human": "id-alice",
                               "agents": {"Master": "id-lead", "Diagnosis": "id-available"}})
        self.assertCountEqual(calls, ["alice", "lead", "available"])

    def test_reject_wrong_directory_identity(self):
        selected = self.select()
        for person in (dict(kind="agent", name="alice", id="alice-id"),
                       dict(kind="human", name="alice", id=""),
                       dict(kind="human", name="mallory", id="alice-id")):
            with patch("coforge_evolve.bootstrap._read", return_value=dict(ok=True, user=person)), \
                    self.assertRaises(RuntimeError):
                identities(self.inventory, selected, "@alice")
        with self.assertRaises(ValueError):
            identities(self.inventory, selected, "@missing")

    def test_aliases_of_one_id_are_not_independent(self):
        selected = self.select(candidates=["@available"])
        self.inventory["humans"][0]["id"] = "human"
        for agent in self.inventory["agents"]:
            agent["id"] = "one"
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            identities(self.inventory, selected, "@alice")
