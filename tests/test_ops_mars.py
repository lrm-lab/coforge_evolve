"""The default tests use synthetic fixtures. Set EVOLVE_TEST_MARS=1 for the local API test."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, skipUnless
from unittest.mock import patch
from uuid import uuid4

from coforge_evolve import ops_mars, ops_memory
from coforge_evolve.ops_sources import require_clean


class MarsBridge(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / "source"
        self.other = self.home / "dest"
        self.note, = ops_memory.remember(self.root, "agent-a", [
            dict(source_id="supervised-" + "a"*64, text="按目标卷核算", cell="storage")])
        self.space = dict(workspace="lab", kind="agent", owner="agent-a", space=str(uuid4()))
        self.grant = dict(role="write", subject="agent-a", space=self.space["space"],
                          token="mars_" + "a"*43, credential=str(uuid4()))
        self.profile()
        self.record = dict(id=str(uuid4()), space=self.space["space"], version=1, collection="memories",
                           title="CoForge Evolve/storage", kind="insight", body=self.note["text"])

    def profile(self):
        for name, row in (("space.json", self.space), ("grant.json", self.grant)):
            path = self.home / name
            path.write_text(json.dumps(row))
            path.chmod(0o600)

    def transfer(self, approval=None, *, pull=False):
        return ops_mars.bridge(self.other if pull else self.root, "agent-a", "lab", self.home,
                               "pull" if pull else "push", self.record["id"] if pull else self.note["id"],
                               execute=approval is not None, approved_digest=approval)

    def test_one_reviewed_note_and_idempotent_retries(self):
        with patch.object(ops_mars, "_request", return_value=self.record) as request:
            plan = self.transfer()
            self.assertNotIn(self.note["text"], str(plan))
            self.assertNotIn(self.grant["token"], str(plan))
            with self.assertRaisesRegex(ValueError, "review"):
                self.transfer("wrong")
            request.assert_not_called()
            self.assertEqual(self.transfer(plan["approval"]), self.transfer(plan["approval"]))
            self.assertEqual(request.call_args_list[0], request.call_args_list[1])
            self.assertNotIn(self.note["source_id"], str(request.call_args.kwargs["payload"]))
            approval = self.transfer(pull=True)["approval"]
            self.assertEqual(ops_memory.recall(self.other, "agent-a"), [])
            self.transfer(approval, pull=True)
            self.transfer(approval, pull=True)
            imported, = ops_memory.recall(self.other, "agent-a")
            self.assertTrue(imported["source_id"].startswith("mars/"))
            ops_memory.retire(self.other, "agent-a", [imported["id"]])
            with self.assertRaises(ValueError):
                self.transfer(approval, pull=True)

    def test_pull_does_not_reactivate_retired_supervised_text(self):
        self.other = self.root
        ops_memory.retire(self.root, "agent-a", [self.note["id"]])
        with patch.object(ops_mars, "_request", return_value=self.record):
            approval = self.transfer(pull=True)["approval"]
            with self.assertRaisesRegex(ValueError, "retired"):
                self.transfer(approval, pull=True)
        self.assertEqual(ops_memory.recall(self.root, "agent-a"), [])

    def test_readback_must_match_approved_version(self):
        with patch.object(ops_mars, "_request", return_value=self.record):
            approval = self.transfer(pull=True)["approval"]
            self.record.update(version=2, body="已修订")
            with self.assertRaisesRegex(ValueError, "review"):
                self.transfer(approval, pull=True)
            self.assertEqual(ops_memory.recall(self.other, "agent-a"), [])
            with self.assertRaisesRegex(ValueError, "conflict"):
                self.transfer(self.transfer()["approval"])

    def test_wrong_scope_or_grant_or_permissions(self):
        with patch.object(ops_mars, "_request") as request:
            for target, field, value in ((self.space, "kind", "shared"), (self.space, "workspace", "other"),
                                         (self.space, "owner", "agent-b"), (self.grant, "subject", "other"),
                                         (self.grant, "role", "read"), (self.grant, "space", str(uuid4()))):
                with self.subTest(field=field), patch.dict(target, {field: value}):
                    self.profile()
                    with self.assertRaises(ValueError):
                        self.transfer()
            self.profile()
            (self.home / "grant.json").chmod(0o644)
            with self.assertRaises(ValueError):
                self.transfer()
            request.assert_not_called()
        with self.assertRaisesRegex(ValueError, "secret"):
            require_clean(self.grant["token"])

    def test_redirect_refused_and_errors_redacted(self):
        with patch.object(ops_mars, "HTTPConnection") as conn, redirect_stderr(io.StringIO()) as log:
            conn.return_value.getresponse.return_value.__enter__.return_value.status = 302
            with self.assertRaises(SystemExit):
                ops_mars.main(["pull", "--root", str(self.other), "--owner", "agent-a",
                               "--workspace", "lab", "--profile", str(self.home), "--id", self.record["id"]])
            conn.assert_called_once_with("127.0.0.1", 14244, timeout=15)
            self.assertNotIn(self.grant["token"], log.getvalue())
            self.assertEqual(ops_memory.recall(self.other, "agent-a"), [])

    @skipUnless(os.environ.get("EVOLVE_TEST_MARS") == "1", "optional standalone MARS checkout")
    def test_standalone_agent_space(self):
        from ledger.scoped import ScopedHandler, SpaceCatalog, ThreadingHTTPServer

        catalog = SpaceCatalog(self.home / "isolated")
        self.space = catalog.create_space("lab", "agent", "agent-a")
        self.grant = catalog.issue(self.space["space"], "agent-a", "write")
        self.profile()
        with ThreadingHTTPServer(("127.0.0.1", 0), ScopedHandler) as server:
            server.catalog = catalog
            server.app_manifest = server.browser_login = None
            server.verbose = False
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(ops_mars, "_PORT", server.server_port):
                    approval = self.transfer()["approval"]
                    export = self.transfer(approval)
                    self.assertEqual(export, self.transfer(approval))
                    self.record["id"] = export["entry"]
                    pull = self.transfer(pull=True)
                    self.transfer(pull["approval"], pull=True)
                    imported, = ops_memory.recall(self.other, "agent-a")
                    self.assertEqual(imported["text"], self.note["text"])
                    catalog.revoke(self.grant["credential"])
                    with self.assertRaisesRegex(ValueError, "denied"):
                        self.transfer(pull=True)
            finally:
                server.shutdown()
                thread.join()
