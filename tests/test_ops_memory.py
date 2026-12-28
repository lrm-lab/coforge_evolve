import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from coforge_evolve import ops_memory as mem


def note(text="Check whether training steps are progressing."):
    return {"cell": "experiment", "text": text, "source_id": "ops-demo"}


class PrivateMemoryTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "store"

    def test_isolation_reactivation_and_atomic_rejection(self):
        self.assertEqual(mem.recall(self.root, "a"), [])
        self.assertFalse(self.root.exists())
        a, = mem.remember(self.root, "a", [note(), note()])
        b, = mem.remember(self.root, "b", [note()])
        self.assertNotEqual(a["id"], b["id"])
        with self.assertRaises(ValueError):
            mem.retire(self.root, "a", [a["id"], b["id"]])
        self.assertEqual(mem.recall(self.root, "a"), [a])
        self.assertEqual(mem.retire(self.root, "a", [a["id"]]), [])
        self.assertEqual(mem.remember(self.root, "a", [note()]), [])
        self.assertEqual(mem.recall(self.root, "b"), [b])
        self.assertEqual(mem.restore(self.root, "a", [a["id"]]), [a])
        with self.assertRaises(ValueError):
            mem.remember(self.root, "b", [a])

    def test_non_note_or_unsafe_input(self):
        for bad in [dict(note(), split="blind"), dict(note(), owner="b"),
                    note("  "), note("x\0y"), note("api_key=unsafe"), dict(note(), cell="../")]:
            with self.assertRaises(ValueError):
                mem.remember(self.root, "a", [note(), bad])
        self.assertEqual(mem.recall(self.root, "a"), [])
        with self.assertRaises(ValueError):
            mem.remember(self.root, "../b", [note()])
        self.root.mkdir()
        (self.root / "a").symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            mem.remember(self.root, "a", [note()])

    def test_metadata_only(self):
        stored = mem.remember(self.root, "a", [note("private")])
        with redirect_stdout(io.StringIO()) as output:
            mem.main(["list", "--root", str(self.root), "--owner", "a"])
        self.assertIn(stored[0]["id"], output.getvalue())
        self.assertNotIn("private", output.getvalue())

    def test_two_rounds_cannot_commit_over_the_same_snapshot(self):
        baseline = mem.remember(self.root, "a", [note()])
        first = mem.remember(self.root, "a", [note("first")], expected=baseline)
        with self.assertRaisesRegex(ValueError, "rebase"):
            mem.remember(self.root, "a", [note("second")], expected=baseline)
        self.assertEqual(mem.recall(self.root, "a"), first)
        self.assertEqual(mem.remember(self.root, "a", [note("first")], expected=baseline), first)


def identity():
    return dict(ok=True, data=dict(serverConfirmed=True, clientMode="daemon-managed",
                                  workspaceId="ws", agentId="alice", server={"agent": {"id": "alice"}}))


def entry(key="experience", **kw):
    return {"entries": [dict(key=key, status="active", kind="experience",
                             revision="f"*64, content="watch progress", **kw)]}


@patch.object(mem, "_cli")
class BridgeTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = self.root, "alice", "ws"

    def test_pull_pinned_identity_and_revision(self, cli):
        get = dict(key="experience", cell="monitor")
        cli.side_effect = [identity(), entry()]
        plan = mem.bridge(*self.args, **get)
        self.assertEqual(mem.recall(self.root, "alice"), [])
        self.assertNotIn("watch progress", json.dumps(plan))
        cli.assert_called_with("memory", "get", "--scope", "local", "--key", "experience")
        changed = entry()
        changed["entries"][0]["revision"] = "a"*64
        cli.side_effect = [identity(), changed, identity(), entry()]
        with self.assertRaises(ValueError):
            mem.bridge(*self.args, **get, execute=True, approved_digest=plan["approval"])
        self.assertEqual(mem.recall(self.root, "alice"), [])
        mem.bridge(*self.args, **get, execute=True, approved_digest=plan["approval"])
        row, = mem.recall(self.root, "alice")
        self.assertEqual(row["text"], "watch progress")
        self.assertEqual(row["id"], plan["note_id"])

    def test_push_is_explicit_create_only_with_receipt(self, cli):
        local, = mem.remember(self.root, "alice", [note("watch progress")])
        cli.return_value = identity()
        opts = dict(note_id=local["id"])
        plan = mem.bridge(*self.args, **opts)
        cli.assert_called_once_with("whoami")
        opts.update(execute=True, approved_digest=plan["approval"])
        receipt = entry(plan["key"], source="coforge-evolve/" + local["id"])
        cli.side_effect = [identity(), receipt]
        self.assertTrue(mem.bridge(*self.args, **opts)["executed"])
        args = cli.call_args.args
        self.assertEqual(args[:4], ("memory", "save", "--scope", "local"))
        self.assertEqual(args[args.index("--revision")+1], "new")
        cli.side_effect = [identity(), RuntimeError(), receipt]
        self.assertTrue(mem.bridge(*self.args, **opts)["executed"])
        self.assertEqual(cli.call_args.args[1], "get")
        cli.side_effect = [identity(), RuntimeError(), entry(plan["key"], source="different")]
        with self.assertRaises(ValueError):
            mem.bridge(*self.args, **opts)

    def test_no_other_scope_or_conversation(self, cli):
        get = dict(key="experience", cell="monitor")
        cli.return_value = identity()
        for owner, ws in (("alice", "other"), ("bob", "ws")):
            with self.assertRaises(ValueError):
                mem.bridge(self.root, owner, ws, **get)
            cli.assert_called_with("whoami")
        cli.side_effect = [identity(), entry(conversationId="other")]
        with self.assertRaises(ValueError):
            mem.bridge(*self.args, **get)


class CliTest(TestCase):
    @patch("subprocess.run")
    def test_no_private_exception(self, run):
        run.side_effect = subprocess.CalledProcessError(1, "private")
        with self.assertRaises(RuntimeError) as error:
            mem._cli("memory", "save", "--content", "private")
        self.assertNotIn("private", str(error.exception))
        self.assertEqual(run.call_args.args[0][-1], "--json")
