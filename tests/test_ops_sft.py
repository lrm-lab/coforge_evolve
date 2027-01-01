"""Validate a local LoRA plan and the trainer contract without any accelerator."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coforge_evolve.domains import digest
from coforge_evolve.ops_sft import main
from coforge_evolve.pack import file_hash, read, write


class OpsSftTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "experiment"
        self.rows = self.root / "sft.jsonl"
        self.evidence = self.root / "evidence.json"
        self.example = {"messages": [{"role": "user", "content": "private input"},
                                     {"role": "assistant", "content": "private answer"}]}
        self.rows.write_text(json.dumps(self.example) + "\n")
        self.index = self.root / "index.json"
        index = [dict(origin="approved-pair", example_digest=digest(self.example))]
        write(self.index, index)
        self.proof = dict(schema=1, owner="ops", source="lrm_eval", decision="REVIEW_SFT",
                          sft_sha256=file_hash(self.rows), count=1, target="storage",
                          index_digest=digest(index), sources_digest=digest(4), control_digest=digest(5),
                          student=dict(model="openai/Qwen/Qwen3.5-4B", weights=digest("weights")),
                          memory_digest=digest(0), baseline_digest=digest(1),
                          replay_digest=digest(2), transfer_digest=digest(3))
        write(self.evidence, self.proof)
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2", USE_V1="1", FORCE_TORCHRUN="1"))
        self.trainer = self.root / "llamafactory-cli"
        self.trainer.write_text("fixture")
        self.enterContext(patch("shutil.which", return_value=str(self.trainer)))
        self.runner = self.enterContext(patch("subprocess.run"))
        self.runner.return_value.returncode = 0

    def cli(self, *options, approval=None, revision="a"*40):
        argv = [str(self.root), "--output", str(self.out), *options]
        if revision:
            argv.extend(["--revision", revision])
        if approval:
            argv.extend(["--execute", "--approved-digest", approval])
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(io.StringIO()):
            self.assertEqual(main(argv), 0)
        self.assertNotIn("private answer", buf.getvalue())
        return json.loads(buf.getvalue())

    def test_plan_and_approval_bind_data_model_seed_launcher(self):
        plan = self.cli("--model", "Qwen/Qwen3.5-35B-A3B")
        recipe = plan["binding"]["recipe"]
        self.assertEqual(recipe["template"], "qwen3_5")
        self.assertFalse(recipe["enable_thinking"])
        self.assertFalse(recipe["train_on_prompt"])
        self.assertTrue(recipe["bf16"])
        self.assertEqual(recipe["finetuning_type"], "lora")
        approval = self.cli()["plan_digest"]
        for opts in (("--seed", "11"), ("--rank", "16"), ("--cutoff", "8192"), ("--steps", "10"),
                     ("--model", "Qwen/Qwen3.5-9B")):
            with self.assertRaises(SystemExit):
                self.cli(*opts, approval=approval)
        with self.assertRaises(SystemExit):
            self.cli(approval=approval, revision="b"*40)
        with self.assertRaises(SystemExit):
            self.cli(approval=self.cli(revision=None)["plan_digest"], revision=None)
        write(self.evidence, dict(self.proof, memory_digest=digest("changed")))
        with self.assertRaises(SystemExit):
            self.cli(approval=approval)
        write(self.evidence, self.proof)
        self.trainer.write_text("different backend")
        with self.assertRaises(SystemExit):
            self.cli(approval=approval)
        self.assertFalse(self.out.exists())
        self.runner.assert_not_called()

    def test_refuses_missing_evidence_bad_data_and_simulations(self):
        for changes in (dict(version="simulated"), dict(source="simulation"), dict(source="blind"),
                        dict(count=2), dict(transfer_digest=""), dict(decision="REPAIR_EVIDENCE")):
            write(self.evidence, dict(self.proof, **changes))
            with self.assertRaises(SystemExit):
                self.cli()
        write(self.evidence, self.proof)
        self.rows.write_text(json.dumps(dict(self.example, reference="extra field")))
        with self.assertRaises(SystemExit):
            self.cli()
        write(self.evidence, dict(self.proof, sft_sha256=file_hash(self.rows)))
        with self.assertRaises(SystemExit):
            self.cli()
        self.runner.assert_not_called()

    def test_matching_plan_cannot_silently_change_model_or_device(self):
        opts = ["--model", "Qwen/Qwen3.5-9B"]
        changed = self.cli(*opts)
        self.assertFalse(changed["binding"]["model_matches"])
        with self.assertRaises(SystemExit):
            self.cli(*opts, approval=changed["plan_digest"])
        with self.assertRaises(SystemExit):
            self.cli(*opts, "--allow-model-change", approval=changed["plan_digest"])
        approval = self.cli()["plan_digest"]
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3"):
            with self.assertRaises(SystemExit):
                self.cli(approval=approval)
        for bad in ("", "-1", "0,1"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=bad), self.assertRaises(SystemExit):
                self.cli()
        self.runner.assert_not_called()

    def test_index_template_and_rehashed_row_fail_closed(self):
        index = read(self.index)
        write(self.index, [dict(index[0], origin="other")])
        with self.assertRaises(SystemExit):
            self.cli()
        write(self.index, index)
        for bad in ("<think>hidden</think>", "<|im_start|>user", "api_key=private-token"):
            self.example["messages"][1]["content"] = bad
            self.rows.write_text(json.dumps(self.example) + "\n")
            proof = dict(self.proof, sft_sha256=file_hash(self.rows))
            write(self.evidence, proof)
            with self.assertRaises(SystemExit):
                self.cli()
            updated = [dict(index[0], example_digest=digest(self.example))]
            write(self.index, updated)
            write(self.evidence, dict(proof, index_digest=digest(updated)))
            with self.assertRaises(SystemExit):
                self.cli()
            write(self.index, index)
        self.runner.assert_not_called()

    def test_local_snapshot_and_incomplete_run(self):
        model = self.root / "checkpoint"
        write(model / "config.json", {"model_type": "qwen3_5_moe"})
        shard = model / "model.safetensors"
        shard.write_bytes(b"example shard")
        cmd = ["--model", str(model), "--allow-model-change"]
        approval = self.cli(*cmd, revision=None)["plan_digest"]
        shard.write_bytes(b"different shard")
        with self.assertRaises(SystemExit):
            self.cli(*cmd, revision=None, approval=approval)
        self.runner.assert_not_called()
        approval = self.cli(*cmd, revision=None)["plan_digest"]
        with self.assertRaises(SystemExit):
            self.cli(*cmd, revision=None, approval=approval)
        self.runner.assert_called_once()
        self.assertTrue((self.out / "intent.json").exists())
        self.assertFalse((self.out / "receipt.json").exists())

    def test_executes_once_and_binds_candidate(self):
        def fake_train(argv, **kwargs):
            self.assertEqual(argv[1], "train")
            self.assertEqual(kwargs["env"]["USE_V1"], "0")
            self.assertEqual(kwargs["env"]["FORCE_TORCHRUN"], "0")
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2")
            recipe = read(Path(argv[2]))
            folder = Path(recipe["dataset_dir"])
            self.assertEqual((folder / "sft.jsonl").read_bytes(), self.rows.read_bytes())
            self.assertEqual(read(folder / "dataset_info.json")["ops"]["formatting"], "sharegpt")
            target = Path(recipe["output_dir"])
            write(target / "adapter_config.json", {"peft_type": "LORA", "r": recipe["lora_rank"]})
            header = json.dumps({"lora_A": {"data_offsets": [0, 2], "dtype": "F16", "shape": [1]}}).encode()
            (target / "adapter_model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"01")
            return self.runner.return_value

        self.runner.side_effect = fake_train
        approval = self.cli()["plan_digest"]
        receipt = self.cli(approval=approval)
        self.assertEqual(receipt, read(self.out / "receipt.json"))
        self.assertEqual(receipt["adapter_sha256"], file_hash(self.out / "adapter/adapter_model.safetensors"))
        with self.assertRaises(SystemExit):
            self.cli(approval=approval)
        self.runner.assert_called_once()
