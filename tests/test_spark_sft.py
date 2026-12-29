"""Offline contracts plus optional real, tiny CPU updates without downloading any model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from coforge_evolve.domains import digest
from coforge_evolve.ops_sft import _verify
from coforge_evolve.pack import file_hash, read, write
from coforge_evolve.spark_sft import _encode, _inputs, _train


_MESSAGES = [{"role": "user", "content": "status"}, {"role": "assistant", "content": "idle"}]


class Tokenizer:
    eos_token = "#"
    eos_token_id = ord("#")

    def apply_chat_template(self, turns, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and not enable_thinking
        return "status?" if add_generation_prompt else "status?idle#\n"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))


class SparkSftTests(unittest.TestCase):
    def test_mask_and_end_of_turn(self):
        example = _encode(Tokenizer(), _MESSAGES, 12)
        self.assertEqual(example["input_ids"], list(map(ord, "status?idle#")))
        self.assertEqual(example["labels"], [-100] * 7 + list(map(ord, "idle#")))
        with self.assertRaisesRegex(ValueError, "cutoff"):
            _encode(Tokenizer(), _MESSAGES, 11)
        with self.assertRaisesRegex(ValueError, "template"):
            _encode(Tokenizer(), [_MESSAGES[0], dict(_MESSAGES[1], content="wrong")], 128)

    def test_worker_checks_each_node_against_intent(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        model = root / "model"
        (root / "sft.jsonl").write_text(json.dumps({"messages": _MESSAGES}))
        recipe = dict(world_size=4, model_name_or_path=str(model), quantization="none")
        binding = dict(backend="sft", recipe=recipe, sft_sha256=file_hash(root / "sft.jsonl"))
        write(root / "intent.json", dict(plan_digest=digest(binding), binding=binding))
        write(root / "recipe.json", recipe)
        with patch.dict(os.environ, WORLD_SIZE="4", LOCAL_WORLD_SIZE="1", LOCAL_RANK="0"):
            self.assertEqual(_inputs(root)[0], recipe)
            with patch.dict(os.environ, WORLD_SIZE="2"), self.assertRaisesRegex(ValueError, "process"):
                _inputs(root)
            write(root / "recipe.json", dict(recipe, max_steps=100))
            with self.assertRaisesRegex(ValueError, "inputs"):
                _inputs(root)
            write(root / "recipe.json", recipe)
            (root / "sft.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "inputs"):
                _inputs(root)


def _tiny_snapshot(path, moe):
    from transformers import (Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5MoeConfig,
                              Qwen3_5MoeForConditionalGeneration, Qwen3_5Tokenizer, set_seed)

    set_seed(123)
    config, model = ((Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration) if moe else
                     (Qwen3_5Config, Qwen3_5ForConditionalGeneration))
    text = dict(vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                num_key_value_heads=1, head_dim=16, layer_types=["linear_attention", "full_attention"],
                linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                linear_num_value_heads=2, eos_token_id=2)
    if moe:
        text.update(num_experts=2, num_experts_per_tok=1, moe_intermediate_size=16,
                    shared_expert_intermediate_size=16)
    else:
        text.update(intermediate_size=32)
    vision = dict(hidden_size=32, intermediate_size=32, out_hidden_size=32, num_heads=2, depth=1)
    model(config(text_config=text, vision_config=vision)).save_pretrained(path)
    words = ["<|endoftext|>", "[PAD]", "[EOS]", "Ġ", *"abcdefghijklmnopqrstuvwxyz"]
    tokenizer = Qwen3_5Tokenizer(vocab={w: i for i, w in enumerate(words)}, merges=[],
                                 pad_token="[PAD]", eos_token="[EOS]")
    tokenizer.chat_template = ("user {{ messages[0].content }} assistant "
                               "{% if not add_generation_prompt %}{{ messages[1].content }}{{ eos_token }}{% endif %}")
    tokenizer.save_pretrained(path)


@unittest.skipUnless(os.environ.get("EVOLVE_TEST_TRL") == "1", "optional TRL CPU test")
class SparkSftIntegration(unittest.TestCase):
    def run_tiny(self, world_size, moe, quantization="none"):
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
                                     CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false"))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        _tiny_snapshot(root / "model", moe)
        recipe = dict(model_name_or_path=str(root / "model"), lora_rank=2, cutoff_len=128, seed=42,
                      max_steps=2, world_size=world_size, quantization=quantization, gradient_accumulation_steps=1,
                      learning_rate=5e-4)
        data = (json.dumps({"messages": _MESSAGES}) + "\n").encode() * 4
        stages = ["initial", "resumed"]
        if quantization == "none":
            stages.append("continued")
        for name in stages:
            out = root / name
            settings = dict(recipe)
            if name == "resumed":
                settings["resume_from_checkpoint"] = str(root / "initial/checkpoints/checkpoint-1")
            if name == "continued":
                settings["adapter"] = str(root / "initial/adapter")
            if world_size > 1:
                write(out / "recipe.json", settings)
                (out / "sft.jsonl").write_bytes(data)
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       "--local-addr=127.0.0.1", f"--nproc-per-node={world_size}",
                       "--module", "tests.test_spark_sft", str(out)]
                subprocess.run(cmd, env=dict(os.environ, GLOO_SOCKET_IFNAME="lo"), check=True, timeout=180)
            else:
                _train(out, settings, data, cpu=True)
            metrics = read(out / "metrics.json")
            self.assertTrue(metrics["updated_lora"])
            self.assertEqual(metrics["world_size"], world_size)
            self.assertEqual(metrics["global_step"], 2)
            self.assertEqual(metrics["start_step"], int(name == "resumed"))
            self.assertEqual(metrics["input_tokens"], 27 * world_size * (2 - metrics["start_step"]))
            _verify(out / "adapter", recipe)
        original = file_hash(root / "initial/adapter/adapter_model.safetensors")
        self.assertEqual(original, file_hash(root / "resumed/adapter/adapter_model.safetensors"))
        if "continued" in stages:
            self.assertNotEqual(original, file_hash(root / "continued/adapter/adapter_model.safetensors"))
        if world_size == 1 and not moe and quantization == "none":
            with self.assertRaisesRegex(ValueError, "unchanged adapter"):
                _train(root / "no-op", dict(recipe, learning_rate=0.0), data, cpu=True)
            self.assertFalse((root / "no-op/adapter").exists())

    def test_single_dense(self):
        self.run_tiny(1, False)

    def test_single_moe(self):
        self.run_tiny(1, True)

    @unittest.skipUnless(os.environ.get("EVOLVE_TEST_NF4") == "1", "requires bitsandbytes")
    def test_nf4(self):
        self.run_tiny(1, False, "nf4")
        self.run_tiny(1, True, "nf4")

    @unittest.skipUnless(os.environ.get("EVOLVE_TEST_DDP") == "1", "requires loopback Gloo support")
    def test_ddp_moe(self):
        self.run_tiny(2, True)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    _train(directory, read(directory / "recipe.json"), (directory / "sft.jsonl").read_bytes(), cpu=True)
