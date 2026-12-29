"""Plan or run a reviewed Qwen3.5 LoRA SFT job with LlamaFactory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from .domains import digest, require, slug
from .feedback import is_simulation
from .ops_sources import require_clean
from .pack import file_hash, read, write


_DATASET = {"ops": {
    "file_name": "sft.jsonl", "formatting": "sharegpt", "columns": {"messages": "messages"},
    "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
             "assistant_tag": "assistant"},
}}


def _review(folder):
    proof = read(folder / "evidence.json")
    require(proof.get("schema") == 1 and proof.get("source") == "lrm_eval"
            and proof.get("decision") == "REVIEW_SFT" and not is_simulation(proof)
            and not any(proof.get(k) for k in ("simulation", "simulated", "demo")),
            "expected a live reviewed SFT candidate")
    slug(proof["owner"])
    slug(proof["target"])
    student = proof["student"]
    require(isinstance(student["model"], str) and student["model"].strip()
            and re.fullmatch("[a-f0-9]{64}", student["weights"]), "invalid student binding")
    for name in ("memory_digest", "baseline_digest", "replay_digest", "control_digest",
                 "transfer_digest", "sources_digest"):
        require(re.fullmatch("[a-f0-9]{64}", proof[name]), f"invalid {name}")
    index = read(folder / "index.json")
    require(isinstance(index, list) and digest(index) == proof["index_digest"], "changed SFT index")
    # Hash the exact bytes later handed to LlamaFactory, not a re-rendered transcript.
    data = (folder / "sft.jsonl").read_bytes()
    require(hashlib.sha256(data).hexdigest() == proof["sft_sha256"], "changed SFT data")
    rows = data.decode("utf-8").removesuffix("\n").split("\n")
    require(type(proof["count"]) is int and len(rows) == len(index) == proof["count"] > 0, "wrong SFT count")
    for line, item in zip(rows, index, strict=True):
        row = json.loads(line)
        require(isinstance(item["origin"], str) and item["origin"].strip()
                and item["example_digest"] == digest(row), "SFT row does not match index")
        require_clean(row)
        turns = row["messages"]
        require(set(row) == {"messages"} and isinstance(turns, list) and len(turns) == 2
                and all(isinstance(m, dict) and set(m) == {"role", "content"} and m["role"] == role
                        and isinstance(m["content"], str) and m["content"].strip()
                        for m, role in zip(turns, ("user", "assistant"))), "invalid SFT messages")
        # Qwen's non-thinking template removes thought blocks. Require final answers only.
        require(all(not re.search(r"<\|[^>]*\|>|</?think>", m["content"], re.I) for m in turns),
                "remove chat control tokens and thinking blocks before SFT")
    return proof, data


def _device_env():
    """Pin the classic launcher to one visible GPU, respecting scheduler assignments."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    require(re.fullmatch(r"(?:\d+|(?:GPU|MIG)-[A-Za-z0-9-]+)", device),
            "select one allocated GPU in CUDA_VISIBLE_DEVICES")
    return dict(CUDA_VISIBLE_DEVICES=device, USE_V1="0", FORCE_TORCHRUN="0",
                USE_MCA="0", USE_MEGATRON_BRIDGE="0", USE_RAY="0", USE_KT="0")


def _model(model, revision):
    path = Path(model)
    if path.is_dir():
        require(not revision, "local snapshots do not use --revision")
        require(read(path / "config.json").get("model_type") in {"qwen3_5", "qwen3_5_moe"},
                "expected a Qwen3.5 model snapshot")
        # Large shards must not be materialized in host memory.
        files = {}
        for entry in path.iterdir():
            if entry.is_file():
                with entry.open("rb") as f:
                    files[entry.name] = hashlib.file_digest(f, "sha256").hexdigest()
        require(any(name.endswith(".safetensors") for name in files), "missing model weights")
        return str(path.resolve()), digest(files)
    require(re.fullmatch(r"Qwen/Qwen3\.5-(4B|9B|27B|35B-A3B)", model),
            "use an official Qwen3.5 model or a local snapshot")
    require(revision is None or re.fullmatch("[a-f0-9]{40}", revision), "expected a Hub commit SHA")
    return model, revision


def _verify(directory, recipe):
    config = directory / "adapter_config.json"
    weights = directory / "adapter_model.safetensors"
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size > 0 for p in (config, weights)),
            "missing LoRA adapter artifacts")
    meta = read(config)
    require(meta["peft_type"] == "LORA" and meta["r"] == recipe["lora_rank"], "wrong adapter type or rank")
    # Reject empty and truncated files without requiring any GPU dependencies at the controller.
    with weights.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        require(0 < size <= 16_000_000, "invalid safetensors header")
        header = json.loads(f.read(size))
        offsets = [v["data_offsets"] for k, v in header.items() if k != "__metadata__"]
        require(offsets and max(end for _, end in offsets) == weights.stat().st_size - 8 - size
                and all(0 <= start < end for start, end in offsets), "invalid adapter data")
        f.seek(0)
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(adapter_sha256=checksum, adapter_config_sha256=file_hash(config))


def run(a):
    proof, data = _review(a.folder)
    require(0 < a.steps <= 100_000 and 0 <= a.seed < 2**32 and 128 <= a.cutoff <= 131072
            and 1 <= a.rank <= 256, "invalid SFT budget, seed, rank or cutoff")
    model, snapshot = _model(a.model, a.revision)
    student = proof["student"]
    model_matches = student["model"].removeprefix("openai/") == model
    device_env = _device_env()
    output = a.output.resolve()
    require(not a.output.is_symlink() and not output.exists(), "choose a fresh output directory")
    recipe = dict(model_name_or_path=model, trust_remote_code=False,
                  stage="sft", do_train=True, finetuning_type="lora", bf16=True,
                  lora_rank=a.rank, lora_alpha=2*a.rank, lora_target="q_proj,k_proj,v_proj,o_proj",
                  template="qwen3_5", enable_thinking=False, train_on_prompt=False,
                  dataset_dir=str(output), dataset="ops", cutoff_len=a.cutoff,
                  seed=a.seed, per_device_train_batch_size=1, gradient_accumulation_steps=4,
                  max_steps=a.steps, learning_rate=5e-5, logging_steps=1, save_strategy="no",
                  output_dir=str(output / "adapter"), report_to="none", push_to_hub=False)
    if a.revision:
        recipe["model_revision"] = a.revision
    launcher = shutil.which("llamafactory-cli")
    cmd = [launcher or "llamafactory-cli", "train", str(output / "recipe.json")]
    binding = dict(owner=proof["owner"], target=proof["target"], count=proof["count"],
                   evidence_digest=digest(proof), sft_sha256=proof["sft_sha256"],
                   student_model=student["model"], student_weights=student["weights"],
                   model_matches=model_matches, allow_model_change=a.allow_model_change,
                   device_env=device_env,
                   model_snapshot=snapshot, dataset_info=_DATASET, recipe=recipe, argv=cmd,
                   launcher_sha256=file_hash(Path(launcher)) if launcher else None)
    plan_digest = digest(binding)
    if not a.execute:
        return dict(mode="plan", plan_digest=plan_digest, binding=binding)
    require(model_matches or a.allow_model_change,
            "training model differs from student; verify the mapping and re-plan with --allow-model-change")
    require(snapshot, "pin the Hub model with --revision or use a local snapshot")
    require(launcher, "install llamafactory-cli in the execution environment")
    require(a.approved_digest == plan_digest, "review and supply the SFT plan digest")
    # One exclusive directory per attempt. Preserve the intent on failure, never auto-retry.
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(output / "intent.json", dict(plan_digest=plan_digest, binding=binding))
    write(output / "recipe.json", recipe)
    write(output / "dataset_info.json", _DATASET)
    (output / "sft.jsonl").write_bytes(data)
    # Trainer logs can include complete input examples. Keep logs and dataset caches private.
    env = dict(os.environ, **device_env, HF_DATASETS_CACHE=str(output / "datasets-cache"),
               HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
    with (output / "trainer.log").open("xb") as log:
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0, f"training failed ({result.returncode}), check private trainer.log")
    receipt = dict(mode="adapter_candidate", plan_digest=plan_digest, **_verify(output / "adapter", recipe))
    write(output / "receipt.json", receipt)
    return receipt


def candidate(folder, training_run, data_digest):
    """Reconcile an off/on comparison with this exact local trainer output."""
    evidence, _ = _review(folder)
    receipt = read(training_run / "receipt.json")
    intent = read(training_run / "intent.json")
    binding = intent["binding"]
    require(digest(evidence) == data_digest == binding["evidence_digest"] and
            digest(binding) == intent["plan_digest"] == receipt["plan_digest"] and
            receipt["mode"] == "adapter_candidate" and
            binding["student_weights"] == evidence["student"]["weights"], "unrelated training receipt")
    verified = _verify(training_run / "adapter", binding["recipe"])
    require(all(receipt[k] == v for k, v in verified.items()), "adapter changed after training")
    if "backend" in binding:
        records = [read(training_run / f"runtime-{i}.json") for i in range(binding["cluster"]["world_size"])]
        require((binding["model_snapshot"] == binding["student_weights"] or binding["parent"])
                and receipt["route"] == "ops-" + verified["adapter_sha256"]
                and digest(read(training_run / "metrics.json")) == receipt["metrics_digest"]
                and digest(records) == receipt["runtime_digest"], "changed Spark training evidence")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--allow-model-change", action="store_true",
                        help="approve an explicitly reviewed route change or equivalent local snapshot")
    parser.add_argument("--revision", help="full Hub commit SHA for remote models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--cutoff", type=int, default=2048)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approved-digest")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    except (ValueError, TypeError, AttributeError, KeyError, OSError) as e:
        parser.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
