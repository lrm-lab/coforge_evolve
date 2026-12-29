"""Offline integration using fixture Harbor receipts. No SSH or real serving in these tests."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from coforge_evolve import ops_grid, spark, spark_data, spark_node, spark_registry
from coforge_evolve.pack import read, write
from tests import test_ops, test_compare


class Nodes(unittest.TestCase):
    def test_ssh_and_torchrun_are_explicit(self):
        for hosts in ("-oProxyCommand", "s1;s2", "s1,S1", "s1,s2,s3,s4,s5"):
            with self.assertRaises(ValueError):
                spark_node.topology(hosts, 29500, sys.executable, 600)
        c = spark_node.topology("s1,s2,s3,s4", 29500, sys.executable, 600)
        b = dict(cluster=c, output="/private/job 3", backend="sft")
        commands = spark_node.commands(b, "a"*64)
        self.assertEqual([cmd[-2] for cmd in commands], c["hosts"])
        self.assertIn("'/private/job 3'", commands[1][-1])
        cmd = spark_node.worker_argv(b, 3)
        self.assertEqual(cmd[cmd.index("--nnodes")+1], "4")
        self.assertEqual(cmd[cmd.index("--node-rank")+1], "3")
        self.assertIn("torch.distributed.run", cmd)
        self.assertIn("coforge_evolve.spark_sft", cmd)
        c["world_size"] = 1
        self.assertNotIn("torch.distributed.run", spark_node.worker_argv(b, 0))

    def test_lock_and_cancellation(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch("tempfile.gettempdir", return_value=str(root)), spark_node.reserve() as lock:
            with self.assertRaises(BlockingIOError), spark_node.reserve():
                self.fail("double booked")
            script = "import pathlib,sys,time; time.sleep(1); pathlib.Path(sys.argv[1]).touch()"
            command = [sys.executable, "-c", script, str(root / "late")]
            with self.assertRaisesRegex(ValueError, "time"):
                spark_node._supervise(command, lock, root / "cancel", time.monotonic()+0.1)
            time.sleep(0.65)
            self.assertFalse((root / "late").exists())

    def test_serving_route_must_exist(self):
        with patch("coforge_evolve.ops_grid.HTTPConnection") as client, patch.dict(
                os.environ, OPENAI_BASE_URL="http://127.0.0.1:8000/v1", OPENAI_API_KEY="local-test"):
            response = client.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"data":[{"id":"ops-abc"}]}'
            ops_grid.check_route("ops-abc")
            self.assertEqual(client.return_value.request.call_args.args, ("GET", "/v1/models"))
            with self.assertRaisesRegex(ValueError, "route"):
                ops_grid.check_route("ops-changed")

    def test_runtime_mismatch(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write(root / "runtime-0.json", dict(host="a", version="1"))
        for record in [dict(host="b", version="2"), dict(host="a", version="1")]:
            write(root / "runtime-1.json", record)
            with self.assertRaisesRegex(ValueError, "distinct hosts"):
                spark_node.runtimes(root, 2)


@unittest.skipUnless(os.environ.get("EVOLVE_TEST_HARBOR") == "1", "optional upstream Harbor parser")
class Harbor(unittest.TestCase):
    def test_real_task_loader(self):
        from harbor.models.task.task import Task
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        spark_data._render(root, {"target": "storage"}, {"dev": [], "transfer": []}, 2)
        from coforge_evolve.ops_sources import load_sources
        sources = load_sources(Path(__file__).resolve().parents[1] / "examples/ops", "ops-1")
        ops_grid.prepare(root / "baseline", "local", "baseline", sources["dev"], [])
        for folder, expected in [(root, 4), (root / "baseline", 12)]:
            tasks = list((folder / "control/harbor/train").iterdir())
            self.assertEqual(len(tasks), expected)
            for path in tasks:
                task = Task(path)
                self.assertEqual(task.name, path.name)
                self.assertIn("/app/answer.json", task.instruction)


class Training(unittest.TestCase):
    def setUp(self):
        fixture = self.fixture = test_ops.OpsRound()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.base = fixture.base
        self.run_dir = fixture.root
        self.model = self.base / "model"
        write(self.model / "config.json", {"model_type":"qwen3_5"})
        (self.model / "model.safetensors").write_bytes(b"fixture")
        self.base_sha = spark.snapshot(self.model)["weights"]
        evaluate = fixture.evaluate
        fixture.evaluate = lambda group: evaluate(group, extra=["--weights", self.base_sha])
        fixture.learn()
        fixture.evaluate = evaluate
        approval = fixture.cli("promote")["approval"]
        fixture.cli("promote", "--execute", "--approved-digest", approval)
        design = self.base / "design.json"
        write(design, dict(signals=["checkpoint", "watchdog"], bounds=[[10,9,11],[20,19,22]]))
        fixture.cli("distill", "--pairs", 2, "--generator-reply", design)
        self.check_route = self.enterContext(patch.object(ops_grid, "check_route"))
        self.launch = self.enterContext(patch.object(spark_node, "launch", side_effect=self.finish))
        self.out = self.base / "trained"

    def cli(self, command, *args, module=spark):
        argv = [command, *map(str, args), "--owner", "ops-1"]
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            module.main(argv)
        return json.loads(out.getvalue())

    def finish(self, binding, approval):
        folder = Path(binding["output"])
        recipe = binding["recipe"]
        n = binding["cluster"]["world_size"]
        for rank in range(n):
            self.assertEqual(spark_node._validate(folder, rank, approval), binding)
            write(folder / f"runtime-{rank}.json", dict(host=f"node-{rank}"))
        write(folder / "metrics.json", dict(global_step=recipe["max_steps"], start_step=0,
                                             updated_lora=True, world_size=n))
        write(folder / "adapter/adapter_config.json",
              dict(peft_type="LORA", r=recipe["lora_rank"], target_modules=["q_proj","k_proj","v_proj","o_proj"]))
        header = json.dumps({"lora_A":dict(data_offsets=[0,2], dtype="F16",shape=[1])}).encode()
        payload = bytes([recipe["seed"], int(binding["backend"] == "sft")])
        (folder / "adapter/adapter_model.safetensors").write_bytes(len(header).to_bytes(8,"little")+header+payload)

    def train(self, *args, execute=True, backend="sft", out=None):
        opts = [self.run_dir, "--backend", backend, "--output", out or self.out, "--model", self.model, *args]
        plan = self.cli("train", *opts)
        if not execute:
            return plan
        return self.cli("train", *opts, "--execute", "--approved-digest", plan["plan_digest"])

    def test_gate_pack_sft_grpo_post(self):
        pack = self.base / "harbor"
        manifest = self.cli("pack", self.run_dir, "--output", pack, "--pairs", 2)
        split = Path(manifest["split"])
        self.assertEqual(len(list(split.iterdir())), 4)
        self.assertFalse(any(split.glob("*/environment/**/key.json")))
        self.assertEqual(len({p.read_text() for p in split.glob("*/instruction.md")}), 2)
        options = ["--pack", pack, "--server", "http://cpu:8200", "--vllm", "http://s2:8000"]
        sft = self.train("--hosts", "s1,s2,s3,s4")
        rl = self.base / "rl"
        with self.assertRaises(SystemExit):
            self.train(*options, "--parent", self.out, "--seed", 11, backend="grpo", out=rl)
        receipt = self.train(*options, "--parent", self.out, backend="grpo", out=rl)
        self.assertNotEqual(sft["adapter_sha256"], receipt["adapter_sha256"])
        route = self.cli("serve", self.run_dir, "--training-run", rl)
        self.assertIn(route["model"].removeprefix("openai/")+"="+str(rl / "adapter"), route["command"])
        opts = ["--training-run", rl, "--weights", route["weights"]]
        with self.assertRaises(SystemExit):
            self.fixture.evaluate("post", False, extra=opts)
        self.fixture.evaluate("post", extra=[*opts, "--model", route["model"]])
        self.check_route.assert_called_once_with(receipt["route"])
        self.assertEqual(self.fixture.cli("check")["action"], "REVIEW_ON_BLIND")
        write(rl / "metrics.json", dict(updated_lora=False))
        with self.assertRaises(SystemExit):
            self.fixture.cli("check")
        next(split.glob("*/tests/test.sh")).write_text("changed")
        with self.assertRaises(SystemExit):
            self.train(*options, out=self.base / "different", backend="grpo", execute=False)

    def test_refuses_changed_inputs_budget_and_unbound_recovery(self):
        plan = self.train("--quantization", "nf4", execute=False)
        self.assertFalse(self.out.exists())
        with self.assertRaises(SystemExit):
            self.cli("train", self.run_dir, "--backend", "sft", "--output", self.out,
                     "--model", self.model, "--execute", "--approved-digest", plan["plan_digest"])
        self.launch.assert_not_called()
        (self.model / "model.safetensors").write_bytes(b"new")
        with self.assertRaises(SystemExit):
            self.train(execute=False)
        (self.model / "model.safetensors").write_bytes(b"fixture")
        self.launch.side_effect = ValueError("interrupted")
        with self.assertRaises(SystemExit):
            self.train("--steps", 5)
        self.assertFalse((self.out / "receipt.json").exists())
        ckpt = self.out / "checkpoints/checkpoint-2"
        write(ckpt / "trainer_state.json", {"global_step":2})
        for name in ("optimizer.pt", "scheduler.pt", "adapter_config.json", "adapter_model.safetensors",
                     "rng_state.pth"):
            (ckpt / name).write_bytes(b"fixture")
        out = self.base / "resumed"
        resume = self.train("--steps", 5, "--resume", ckpt, execute=False, out=out)
        self.assertEqual(resume["binding"]["resume"]["step"], 2)
        with self.assertRaises(SystemExit):
            self.train("--steps", 6, "--resume", ckpt, execute=False, out=out)
        (ckpt / "optimizer.pt").write_bytes(b"changed")
        other = self.train("--steps", 5, "--resume", ckpt, execute=False, out=out)
        self.assertNotEqual(other["plan_digest"], resume["plan_digest"])
        write(self.run_dir / "synthesis/teacher.reply.json", dict(signals=[], bounds=[]))
        with self.assertRaises(SystemExit):
            self.train(out=out)

    def test_independent_comparison_registry_rollback(self):
        other = self.base / "second"
        candidates = [self.train("--seed", 1), self.train("--seed", 2, out=other)]
        self.fixture.evaluate("post", extra=["--training-run", self.out, "--model", "openai/"+candidates[0]["route"],
                                             "--weights", candidates[0]["adapter_sha256"]])
        blind = test_compare.BlindComparisonTests()
        blind.setUp()
        self.addCleanup(blind.doCleanups)
        arms = blind.plan["arms"]
        arms["M0"] = self.base_sha
        arms["B"] = {str(i): c["adapter_sha256"] for i,c in enumerate(candidates,1)}
        for row in blind.rows:
            row["model"] = arms["M0"] if row["arm"] == "M0" else arms[row["arm"]][str(row["seed"])]
        folder = self.base / "registry"
        args = [folder, "--run", self.run_dir, "--plan", blind.plan_file, "--results", blind.results,
                "--plan-sha256", blind.freeze(), "--candidates", self.out]
        with self.assertRaises(SystemExit):
            self.cli("promote", *args, module=spark_registry)
        args.append(other)
        plan = self.cli("promote", *args, module=spark_registry)
        self.assertFalse(folder.exists())
        self.cli("promote", *args, "--execute", "--approved-digest", plan["approval"], module=spark_registry)
        self.assertEqual(spark_registry.active(folder, "ops-1")["weights"], candidates[0]["adapter_sha256"])
        rollback = self.cli("rollback", folder, "--version", 0, module=spark_registry)
        self.cli("rollback", folder, "--version", 0, "--execute",
                 "--approved-digest", rollback["approval"], module=spark_registry)
        self.assertEqual(spark_registry.active(folder, "ops-1")["weights"], self.base_sha)
        with self.assertRaises(SystemExit):
            self.cli("rollback", folder, "--version", 1, "--execute",
                     "--approved-digest", rollback["approval"], module=spark_registry)
        with self.assertRaises(ValueError):
            spark_registry.active(folder, "other")
