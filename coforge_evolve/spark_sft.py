"""Internal TRL worker for a reviewed Spark SFT job. One process per Spark."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from .domains import digest, require
from .pack import read, write


def _inputs(output):
    intent = read(output / "intent.json")
    binding = intent["binding"]
    recipe = read(output / "recipe.json")
    data = (output / "sft.jsonl").read_bytes()
    require(binding["backend"] == "sft" and not (output / "receipt.json").exists()
            and digest(binding) == intent["plan_digest"] and digest(recipe) == digest(binding["recipe"])
            and hashlib.sha256(data).hexdigest() == binding["sft_sha256"], "changed training inputs")
    require(int(os.environ.get("WORLD_SIZE", "1")) == recipe["world_size"]
            and int(os.environ.get("LOCAL_WORLD_SIZE", "1")) == 1
            and int(os.environ.get("LOCAL_RANK", "0")) == 0, "expected one process per allocated Spark")
    require(recipe["quantization"] in ("none", "nf4"), "unexpected quantization")
    require(Path(recipe["model_name_or_path"]).is_absolute(), "expected a local model directory")
    if recipe.get("adapter"):
        require(recipe["quantization"] == "none" and Path(recipe["adapter"]).is_absolute(),
                "use an absolute approved adapter path with an unquantized base")
    return recipe, data


def _encode(tokenizer, messages, cutoff):
    """Use the inference prefix, including the empty thinking block, as a loss-free prompt."""
    prompt = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    answer = messages[1]["content"].strip()
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         enable_thinking=False)
    require(tokenizer.eos_token and full.rstrip("\n") == prompt + answer + tokenizer.eos_token,
            "unexpected chat template or end-of-turn token")
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(answer, add_special_tokens=False)
    require(prefix and target and tokenizer.eos_token_id is not None, "empty prompt or completion")
    target.append(tokenizer.eos_token_id)
    require(len(prefix) + len(target) <= cutoff, "SFT example exceeds cutoff, refusing to truncate")
    return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}


def _train(output, recipe, data, *, cpu=False):
    # CPU is for the tiny offline integration test only. The launcher never falls back to it.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    if not cpu:
        require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
                "expected one allocated BF16-capable GPU")
    model_path = recipe["model_name_or_path"]
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_path, **local)
    rows = [_encode(tokenizer, json.loads(line)["messages"], recipe["cutoff_len"])
            for line in data.decode("utf-8").split("\n") if line]
    require(rows, "empty SFT dataset")
    set_seed(recipe["seed"])
    options = dict(dtype=torch.float32 if cpu else torch.bfloat16, use_safetensors=True,
                   output_loading_info=True, **local)
    if not cpu:
        options["device_map"] = {"": 0}
    if recipe["quantization"] == "nf4":
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    # Read the text tower of the original multimodal snapshot. Never train the visual encoder.
    model, info = AutoModelForCausalLM.from_pretrained(model_path, **options)
    require(not info["missing_keys"] and not info["mismatched_keys"] and not info.get("error_msgs"),
            "incomplete text model weights")
    nf4 = recipe["quantization"] == "nf4"
    require(model.config.model_type in {"qwen3_5_text", "qwen3_5_moe_text"}
            and bool(getattr(model, "is_quantized", False)) == nf4
            and bool(getattr(model, "is_loaded_in_4bit", False)) == nf4,
            "wrong text model or quantization")
    model.config.use_cache = False
    rank = recipe["lora_rank"]
    adapter = None
    if recipe.get("adapter"):
        model = PeftModel.from_pretrained(model, recipe["adapter"], is_trainable=True,
                                          local_files_only=True, strict_adapter_check="error")
    else:
        adapter = LoraConfig(r=rank, lora_alpha=2 * rank, task_type="CAUSAL_LM",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    steps = recipe["max_steps"]
    args = SFTConfig(
        output_dir=str(output / "checkpoints"), seed=recipe["seed"], max_steps=steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=recipe["gradient_accumulation_steps"],
        learning_rate=recipe["learning_rate"], optim="adamw_torch", use_cpu=cpu, bf16=not cpu,
        ddp_find_unused_parameters=False, activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_length=None, pad_to_multiple_of=None, dataset_kwargs={"skip_prepare_dataset": True},
        completion_only_loss=True, save_strategy="steps", save_steps=max(1, min(25, steps // 4)),
        save_total_limit=2, logging_steps=1, logging_nan_inf_filter=False, report_to="none",
        push_to_hub=False, disable_tqdm=True, include_num_input_tokens_seen="non_padding")

    class UpdateCheck(TrainerCallback):
        def on_train_begin(self, args, state, control, model, **kwargs):
            # After loading a checkpoint. A resumed but skipped run must not count as an update.
            self.before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
            require(self.before and all(".lora_" in k for k in self.before), "expected only trainable LoRA weights")
            self.start = state.global_step
            self.tokens = state.num_input_tokens_seen

    check = UpdateCheck()
    trainer = SFTTrainer(model=model, args=args, processing_class=tokenizer, peft_config=adapter,
                         train_dataset=Dataset.from_list(rows), callbacks=[check])
    require(trainer.accelerator.num_processes == recipe["world_size"]
            and trainer.accelerator.device.type == ("cpu" if cpu else "cuda"), "unexpected trainer topology")
    result = trainer.train(resume_from_checkpoint=recipe.get("resume_from_checkpoint"))
    require(check.start < result.global_step == steps and math.isfinite(result.training_loss),
            "training incomplete or nonfinite loss")
    after = dict(trainer.model.named_parameters())
    require(all(torch.isfinite(after[k]).all() for k in check.before)
            and any(not torch.equal(p, after[k]) for k, p in check.before.items()), "invalid or unchanged adapter")
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        trainer.model.save_pretrained(output / "adapter", safe_serialization=True, save_embedding_layers=False)
        write(output / "metrics.json", dict(global_step=result.global_step, start_step=check.start,
                                            train_loss=result.training_loss, updated_lora=True,
                                            input_tokens=trainer.state.num_input_tokens_seen - check.tokens,
                                            world_size=recipe["world_size"], examples=len(rows)))
    trainer.accelerator.wait_for_everyone()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args(argv).output
    _train(output, *_inputs(output))


if __name__ == "__main__":
    main()
