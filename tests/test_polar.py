"""No servers, credentials, GPUs or network requests."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coforge_evolve import polar


class PolarClientTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.templates = self.root / "control" / "polar_templates"
        self.templates.mkdir(parents=True)
        self.logs = self.root / "control" / "polar" / "pilot"
        self.task = dict(task_id="REPLACE_RUN_ID-a", num_samples=4, instruction="test",
                         agent={"harness": "pi", "model_name": "openai/REPLACE_MODEL"},
                         metadata={"group_id": "REPLACE_RUN_ID-a", "policy_version": "REPLACE_POLICY"},
                         evaluator=dict(strategy="harbor", refresh_runtime=False, config={}),
                         runtime=dict(backend="docker", allow_internet=False), result_delivery="inline")
        (self.templates / "a.json").write_text(json.dumps(self.task))
        self.address = ["--url", "https://polar.invalid", "--run-id", "pilot"]
        self.execute = self.address + [
            "--execute", "--proxy-only-confirmed", "--gateway-root", "/srv/data",
            "--image", "pi@sha256:" + "0" * 64, "--network", "private_proxy",
            "--policy", "v1", "--model", "team/model"
        ]
        self.ack = dict(task_id="pilot-a", status="running")
        self.end = dict(task_id="pilot-a", status="completed", results=[
            dict(session_id=str(i), status="COMPLETED", task_id="pilot-a", trajectory={})
            for i in range(4)])
        fake = patch.object(polar, "_request")
        self.mock = fake.start()
        self.addCleanup(fake.stop)

    def invoke(self, options=()):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return polar.main([str(self.root), *options])

    def test_plan_does_not_touch_network_or_disk(self):
        self.assertEqual(self.invoke(), 0)
        self.mock.assert_not_called()
        self.assertFalse(self.logs.exists())

    def test_budget_and_network_are_checked_first(self):
        for args in [self.execute + ["--max-sessions", "3"],
                     self.execute + ["--network", "host"],
                     self.execute + ["--image", "pi:latest"],
                     self.execute + ["--run-id", "../x"],
                     [x for x in self.execute if x != "--proxy-only-confirmed"]]:
            self.assertEqual(self.invoke(args), 2)
        self.mock.assert_not_called()

    def test_idempotent_and_unverified(self):
        self.mock.side_effect = [self.ack, self.end]
        self.assertEqual(self.invoke(self.execute), 0)
        self.assertEqual(self.invoke(self.execute), 0)
        self.assertEqual(self.invoke(self.execute + ["--policy", "v2"]), 2)
        self.assertEqual(self.mock.call_count, 2)
        url, body = self.mock.call_args_list[0].args
        self.assertTrue(url.endswith("/rollout/task/submit"))
        self.assertEqual(body["agent"]["model_name"], "openai/team/model")
        self.assertEqual(body["runtime"]["prepare"][0]["source"], "/srv/data/public/a/inputs")
        self.assertEqual(body["evaluator"]["config"]["tests_dir"], "/srv/data/control/tests/a")
        self.assertEqual(body["runtime"]["network"], "private_proxy")
        self.assertTrue(body["runtime"]["allow_internet"])
        saved = json.loads((self.logs / "pilot-a.result.json").read_text())
        self.assertEqual(saved["gate"], "UNVERIFIED")

    def test_interrupted_post_never_reposted(self):
        self.mock.side_effect = [TimeoutError("lost POST response"), self.end]
        self.assertEqual(self.invoke(self.execute), 2)
        self.assertEqual(self.invoke(self.address + ["--poll-only"]), 0)
        self.assertEqual(self.mock.call_count, 2)
        self.assertEqual(self.mock.call_args_list[1].args, ("https://polar.invalid/rollout/task/pilot-a",))

    def test_bad_session_stops_batch(self):
        self.task["task_id"] = "REPLACE_RUN_ID-b"
        (self.templates / "b.json").write_text(json.dumps(self.task))
        self.end["results"][0]["status"] = "TIMEOUT"
        self.mock.side_effect = [self.ack, self.end]
        self.assertEqual(self.invoke(self.execute + ["--max-tasks", "2", "--max-sessions", "8"]), 2)
        self.assertEqual(self.mock.call_count, 2)
        self.assertTrue((self.logs / "pilot-a.result.json").exists())


class OnlineGateTests(unittest.TestCase):
    def setUp(self):
        self.trace = dict(prompt_ids=[9], response_ids=[1, 2, 3], loss_mask=[1, 0, 1],
                          response_logprobs=[-0.1, 0, -0.3])
        self.proof = dict(source="engine", traces=[dict(prompt_ids=[9], spans=[
            dict(kind="sampled", policy="v1", ids=[1], logprobs=[-0.1]),
            dict(kind="context", ids=[2]),
            dict(kind="sampled", policy="v1", ids=[3], logprobs=[-0.3]),
        ])])

    def check(self, **new):
        return polar.validate_online_trajectory(dict(status="COMPLETED", traces=[self.trace | new]),
                                                policy="v1", evidence=self.proof)

    def test_valid(self):
        self.assertEqual(self.check(), 2)

    def test_rejects_bad_tokens_versions_and_masks(self):
        for change in [dict(prompt_ids=[0]), dict(loss_mask=[1, 1, 1]), dict(loss_mask=[1, 0]),
                       dict(response_logprobs=None), dict(response_logprobs=[0, 0, 0]),
                       dict(response_logprobs=[-0.1, float("nan"), -0.3]),
                       dict(engine_data={"completions": [{"weight_version": "v2"}]}),
                       dict(response_ids=[1, 2, 6])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(**change)
        self.proof["traces"][0]["spans"][2]["policy"] = "v2"
        with self.assertRaises(ValueError):
            self.check()
