"""Offline comparisons of evaluator settings, independent of model or run identity."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from coforge_evolve import polar
from coforge_evolve.evidence import polar_rows
from coforge_evolve.lrm import episodes
from coforge_evolve.pack import write
from coforge_evolve.workflow import initialize, load_plan


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def polar_protocol(self, batch, *, image="0", network="private", temperature=0.2, ops_seed=None):
        root = self.work / batch
        initialize(root, batch, "test", domain="temporal" if ops_seed is None else "ops", seed=ops_seed)
        task = min(load_plan(root)[1], key=lambda entry: entry["task"])
        key = batch + "-" + task["task"]
        session = dict(task_id=key, session_id="s", status="COMPLETED",
                       trajectory=dict(status="COMPLETED", traces=[{"reward": 0}]))
        response = dict(task_id=key, status="completed", results=[dict(session, session_id=str(i))
                                                                  for i in range(4)])
        args = [str(root), "--url", "https://polar.invalid", "--run-id", batch]
        with patch.object(polar, "_request", side_effect=[{"task_id": key}, response]), redirect_stdout(io.StringIO()):
            self.assertEqual(polar.main(args + ["--execute", "--proxy-only-confirmed", "--network", network,
                                                 "--model", batch, "--policy", batch, "--gateway-root", "/" + batch,
                                                 "--image", "pi@sha256:" + image * 64]), 0)
            self.assertEqual(polar.main(args + ["--poll-only"]), 0)
        proof = dict(task_id=key, session_id="0", verifier_exit_code=0, verifier_timeout=False,
                     task_sha256=task["task_sha256"], key_sha256=task["key_sha256"], reward=0,
                     pi_version="v1", policy=batch, sampling_params={"temperature": temperature})
        path = root / "receipts.jsonl"
        path.write_text(json.dumps(proof))
        row = list(polar_rows(root, batch, path))[0]
        self.assertTrue(row["verified"])
        if ops_seed is not None:
            return row["comparison_protocol"], row["evaluation_protocol"]
        return row["evaluation_protocol"]

    def test_ops_polar_settings_independent_of_task_identity(self):
        first, full = self.polar_protocol("dev", ops_seed=1)
        second, different = self.polar_protocol("train", ops_seed=2)
        self.assertNotEqual(full, different)
        self.assertEqual(first, second)
        self.assertNotEqual(first, self.polar_protocol("new", image="2", ops_seed=1)[0])

    def test_polar_tracks_settings_across_runs(self):
        first = self.polar_protocol("first")
        self.assertEqual(first, self.polar_protocol("second"))
        self.assertNotEqual(first, self.polar_protocol("third", image="1"))
        self.assertNotEqual(first, self.polar_protocol("fourth", network="different"))
        self.assertNotEqual(first, self.polar_protocol("fifth", temperature=0.7))

    def test_lrm_uses_observed_settings_and_validated_gateway(self):
        root = self.work / "run"
        initialize(root, "run", "test", domain="temporal")
        task = load_plan(root)[1][0]["task"]
        path = self.work / "episodes.jsonl"
        row = dict(trial_id="s", dataset="run-train", task_id=task, task_checksum="c",
                   harness="pi", harness_version="1", model_route="p", runner="harbor",
                   status="scored", reward=1, verifier_rewards={"reward": 1}, result="result.json")
        proof = dict(id="s", task_name=task, task_checksum="c", verifier_rewards={"reward": 1},
                     reward_key="reward", agent_info={"name": "pi", "version": "1"})

        def protocol():
            path.write_text(json.dumps(row))
            write(self.work / row["result"], proof)
            return next(episodes(root, path))["evaluation_protocol"]

        original = protocol()
        self.assertIsNone(original["runtime"])
        self.assertIsNone(original["sampling"])
        proof["agent_info"]["version"] = "2"
        with self.assertRaisesRegex(ValueError, "harness version"):
            protocol()
        proof["agent_info"]["version"] = "1"
        proof["runtime"] = {"image": "different"}
        self.assertNotEqual(original, protocol())
        row.update(gateway_status="captured", gateway_trace="gateway.json")
        turn = dict(sampling_params={"top_p": 0.9})
        trace = dict(trial_id="s", purpose="eval", validated=True, turns=[turn])
        write(self.work / "gateway.json", trace)
        captured = protocol()
        write(self.work / "gateway.json", dict(trace, turns=[turn, turn]))
        self.assertEqual(captured, protocol())
        turn["sampling_params"]["top_p"] = 0.7
        write(self.work / "gateway.json", trace)
        self.assertNotEqual(captured, protocol())
        write(self.work / "gateway.json", dict(trace, trial_id="other"))
        with self.assertRaisesRegex(ValueError, "invalid gateway capture"):
            protocol()
        row["gateway_trace"] = "../other.json"
        with self.assertRaisesRegex(ValueError, "outside batch"):
            protocol()
