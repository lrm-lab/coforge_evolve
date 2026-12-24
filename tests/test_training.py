"""Offline launch gates. Fixtures emulate deployment, never import a trainer."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coforge_evolve.__main__ import main
from coforge_evolve.domains import digest
from coforge_evolve.pack import read, write
from coforge_evolve.workflow import initialize, mock_rows, propose


def deployment(root):
    framework, trl = root / "framework", root / "trl"
    for path in [framework / "train.py", framework / "training_grpo.py", framework / "harbor.toml",
                 trl / "examples/async_grpo_harbor/async_grpo_harbor.py"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n", encoding="utf-8")
    runtime = dict(base_weights_sha256=digest("weights"), framework_sha256=digest("framework"),
                   trl_sha256=digest("trl"), sampling_sha256=digest("sampling"))
    return framework, trl, runtime


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.framework, self.trl, self.runtime = deployment(self.work)
        self.root, self.dest = self.work / "dev", self.work / "review"
        initialize(self.root, "dev", "日期", domain="temporal")
        self.receipt = self.work / "deployment.json"
        mock = patch("subprocess.run")
        self.run = mock.start()
        self.addCleanup(mock.stop)
        self.run.return_value.returncode = 0

    def proposal(self, source="polar", version="pi-v1"):
        rows = [dict(r, source=source, policy="fixture", version=version)
                for r in mock_rows(self.root, "mixed")]
        return propose(self.root, rows, self.dest, strategy="rebalance")

    def cli(self, arm="a", *, approval=None, framework=None, trl=None, server="s", vllm="v"):
        args = ["train", self.dest, "--arm", arm, "--framework", framework or self.framework,
                "--trl", trl or self.trl, "--server", server, "--vllm", vllm, "--model", "model",
                "--sandbox", "docker", "--output", self.work/arm]
        if approval:
            args.extend(["--execute", "--registration", self.receipt, "--approved-digest", approval])
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(io.StringIO()):
            self.assertEqual(main(list(map(str, args))), 0)
        return json.loads(buf.getvalue())["binding"] if not approval else None

    def test_live_label_does_not_override_simulated_version(self):
        for backend, version in (("polar", "simulated"), ("lrm_eval", " Simulated ")):
            self.dest = self.work / backend
            self.proposal(backend, version)
            with self.assertRaises(SystemExit):
                self.cli()
        self.run.assert_not_called()

    def test_linked_but_inconsistent_trial_is_rejected(self):
        report = self.proposal()
        trial = read(self.dest / "control/trial.json")
        for change in (dict(version="simulated"), dict(source="lrm_eval"), dict(wins={}),
                       dict(session_hashes=[]), dict(harness="other")):
            altered = dict(trial, **change)
            write(self.dest / "control/trial.json", altered)
            write(self.dest / "diagnosis.json", dict(report, trial_digest=digest(altered)))
            with self.assertRaises(SystemExit):
                self.cli()
        self.run.assert_not_called()

    def test_registration_requires_real_digests_and_unchanged_code(self):
        self.proposal()
        binding = self.cli()
        for extras in ({}, dict(runtime={}), dict(runtime=dict(self.runtime, trl_sha256="tip"))):
            write(self.receipt, dict(binding, **extras))
            with self.assertRaises(SystemExit):
                self.cli(approval=binding["digest"])
        write(self.receipt, dict(binding, runtime=self.runtime))
        (self.framework / "harbor.toml").write_text("# different revision")
        with self.assertRaises(SystemExit):
            self.cli(approval=binding["digest"])
        (self.framework / "train.py").unlink()
        self.assertIsNone(self.cli()["code_digest"])
        with self.assertRaises(SystemExit):
            self.cli(approval=binding["digest"])
        self.assertFalse((self.dest / "train-contract.json").exists())
        self.run.assert_not_called()

    def test_second_arm_rejects_different_runtime_even_with_new_receipt(self):
        self.proposal()
        first = self.cli()
        write(self.receipt, dict(first, runtime=self.runtime))
        self.cli(approval=first["digest"])
        other_f, other_t, _ = deployment(self.work / "other")
        for opts in (dict(framework=other_f), dict(trl=other_t), dict(vllm="new"), dict(server="new")):
            second = self.cli("b", **opts)
            write(self.receipt, dict(second, runtime=self.runtime))
            with self.assertRaises(SystemExit):
                self.cli("b", approval=second["digest"], **opts)
        second = self.cli("b")
        self.assertEqual(first["argv_digest"], second["argv_digest"])
        for key in self.runtime:
            write(self.receipt, dict(second, runtime={**self.runtime, key: digest("changed")}))
            with self.assertRaises(SystemExit):
                self.cli("b", approval=second["digest"])
        self.assertFalse((self.dest / "train-b.intent.json").exists())
        self.run.assert_called_once()
