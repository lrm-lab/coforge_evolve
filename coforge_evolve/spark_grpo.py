"""Single-trainer OpenEnv/Harbor + TRL Async GRPO worker. No GPU imports during planning."""
import argparse
from functools import partial
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import urlopen

from .domains import digest, require
from .pack import read, tree_hash, write

_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def _endpoint(value):
    url = urlsplit(value)
    require(url.scheme in ("http", "https") and url.hostname and url.path in ("", "/")
            and url.username is None and url.password is None and not url.query and not url.fragment
            and not any(c.isspace() for c in value) and url.port != 0,
            "expected a service root URL, without credentials or /v1")
    return value.rstrip("/")


def recipe(model, split, server, vllm, *, steps=1, seed=42, rank=8, cutoff=2048,
           generations=4, concurrent=2, adapter=None):
    """Bind the approved local training-only split before making any network call."""
    model, split = Path(model), Path(split)
    require(model.is_absolute() and model.is_dir() and split.is_absolute() and split.is_dir(),
            "expected absolute model snapshot and Harbor split directories")
    require(all(type(x) is int for x in (steps, seed, rank, cutoff, generations, concurrent))
            and 1 <= steps <= 100_000 and 0 <= seed < 2**32 and 1 <= rank <= 256
            and 128 <= cutoff <= 131072 and 2 <= generations <= 32 and 1 <= concurrent <= 32,
            "invalid GRPO steps, seed, LoRA rank, cutoff or rollout settings")
    tasks = list(split.iterdir())
    require(0 < len(tasks) <= 2000 and not any(p.is_symlink() for p in split.rglob("*"))
            and all(all((task / name).is_file() for name in
                        ("task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh"))
                    for task in tasks), "expected a flat, complete Harbor training split")
    server, vllm = _endpoint(server), _endpoint(vllm)
    require(server != vllm, "OpenEnv and vLLM require separate endpoints")
    if adapter is not None:
        adapter = Path(adapter)
        require(adapter.is_absolute() and adapter.is_dir(), "expected local initial LoRA adapter")
        cfg = read(adapter / "adapter_config.json")
        require(cfg["peft_type"] == "LORA" and cfg["r"] == rank
                and set(cfg["target_modules"]) == set(_TARGETS), "incompatible initial adapter")
    return dict(model_name_or_path=str(model), split=str(split), server=server, vllm=vllm,
                split_digest=tree_hash(split), tasks=len(tasks), seed=seed, max_steps=steps,
                lora_rank=rank, cutoff=cutoff, generations=generations, concurrent=concurrent,
                adapter=str(adapter) if adapter else None, adapter_digest=tree_hash(adapter) if adapter else None,
                max_rollouts=steps*generations*8, agent_timeout_sec=300, agent_step_limit=12,
                harness="pi", sandbox="docker")


def _tasks(env, cfg):
    """Compare the full live catalog to the reviewed, read-only mount, including order."""
    split = cfg["split"]
    tasks = sorted(Path(split).iterdir())
    require(env.num_tasks(split) == len(tasks) == cfg["tasks"], "unexpected OpenEnv task count")
    rows = []
    for start in range(0, len(tasks), 64):
        rows.extend(env.get_task_range(split, start, min(len(tasks), start+64)))
    result = {}
    for i, (path, row) in enumerate(zip(tasks, rows, strict=True)):
        text = (path / "instruction.md").read_text(encoding="utf-8").strip()
        preview = text if len(text) <= 4000 else text[:4000] + "\n…"
        require(text and row.index == i and row.task_id == str(path) and row.dataset == split
                and row.task_name == path.name and row.instruction == preview,
                "OpenEnv task index, path or instruction differs from the reviewed split")
        result[path.name] = (i, text)
    return result


class IndexedSessions:
    """Picklable factory target. The TRL worker constructs one instance for all rollout threads."""

    def __init__(self, cfg, tasks, *, sampling):
        self.cfg, self.tasks, self.sampling = cfg, tasks, sampling
        self.model = cfg["model_name_or_path"]  # TRL sets this to trl-policy-vN on each sync.
        self.remaining = cfg["max_rollouts"]
        self.lock = Lock()

    def create(self, task, seed=None, episode_id=None):
        from harbor_env.harness import HarborSession
        from openenv.harbor.client import HarborEnv

        # TRL only forwards prompt. HarborSessionFactory resolves identical instructions to
        # the first task, but paired cases deliberately share instructions. The dispatch key
        # never goes to the model. Harbor runs the original instruction at the explicit index.
        name = task[-1]["content"]
        index, instruction = self.tasks[name]
        cfg = self.cfg
        with self.lock:
            require(self.remaining > 0, "Harbor rollout budget exhausted")
            self.remaining -= 1

        class CheckedSession(HarborSession):
            def fetch_training_trace(self):
                result = self.result
                require(result is not None and result.ok and result.trainable
                        and result.dataset == cfg["split"] and result.task_name == name
                        and result.task_id == str(Path(cfg["split"]) / name)
                        and result.harness == cfg["harness"] and result.sandbox == cfg["sandbox"]
                        and result.reward in (0, 1) and result.n_trainable_tokens > 0,
                        "wrong Harbor task or missing verifier reward / trainable capture")
                return super().fetch_training_trace()

        return CheckedSession(env=HarborEnv(base_url=cfg["server"], max_message_size_mb=4096),
                              owns_env=True, split=cfg["split"], task_index=index, instruction=instruction,
                              harness=cfg["harness"], sandbox=cfg["sandbox"], reward_key="reward",
                              llm_url=cfg["vllm"], model=self.model, purpose="train", sampling=self.sampling,
                              agent_timeout_sec=cfg["agent_timeout_sec"], agent_step_limit=cfg["agent_step_limit"])


def _check_engine(cfg, info):
    model = info["model_config"]
    lora = info.get("lora_config")
    require(model["model"] == cfg["model_name_or_path"] and model["logprobs_mode"] == "processed_logprobs"
            and model["dtype"] in ("bfloat16", "torch.bfloat16") and model["max_model_len"] > cfg["cutoff"]
            and info["parallel_config"]["data_parallel_size"] == 1 and lora
            and lora["max_lora_rank"] >= cfg["lora_rank"] and lora["max_loras"] >= 3,
            "vLLM must serve the reviewed base, processed logprobs and three concurrent LoRA versions")


def _fingerprint(model):
    import torch

    weights = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            require("lora_" in name and torch.isfinite(param).all().item(),
                    "unexpected trainable parameter or non-finite LoRA weights")
            raw = param.detach().contiguous().view(torch.uint8).cpu().numpy()
            weights[name] = hashlib.sha256(raw).hexdigest()
    require(weights, "missing trainable LoRA parameters")
    return digest(weights)


def _metrics(first, last, start, state, loss, steps):
    logs = [r for r in state.log_history if r.get("step", 0) > start and "batch/trained_tokens_per_step" in r]
    tokens = sum(r["batch/trained_tokens_per_step"] for r in logs)
    require(first and first != last and state.global_step == steps > start and math.isfinite(loss)
            and math.isfinite(tokens) and tokens > 0
            and any(math.isfinite(r.get("reward_group_std") or 0) and (r.get("reward_group_std") or 0) > 0
                    for r in logs), "no verified GRPO update with reward variation and training tokens")
    return dict(global_step=steps, world_size=1, start_step=start, updated_lora=True, train_loss=loss, trained_tokens=tokens)


def _validate(output):
    cfg = read(output / "recipe.json")
    intent = read(output / "intent.json")
    require(digest(intent["binding"]) == intent["plan_digest"] and cfg == intent["binding"]["recipe"],
            "unbound GRPO recipe")
    checked = recipe(cfg["model_name_or_path"], cfg["split"], cfg["server"], cfg["vllm"],
                     steps=cfg["max_steps"], seed=cfg["seed"], rank=cfg["lora_rank"], cutoff=cfg["cutoff"],
                     generations=cfg["generations"], concurrent=cfg["concurrent"], adapter=cfg["adapter"])
    require(all(cfg[k] == v for k, v in checked.items()), "changed GRPO recipe or training data")
    if cfg.get("resume_from_checkpoint"):
        snapshot = Path(cfg["resume_from_checkpoint"])
        require(snapshot.is_absolute() and (snapshot / "rollout_state.json").is_file(),
                "cannot resume GRPO without TRL rollout state")
    return cfg


def _trainer(output, cfg, tasks, *, cpu=False):
    # CPU construction is for local ABI checks. The worker cannot train without CUDA.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import AsyncGRPOConfig
    from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer

    dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": name}]} for name in tasks])
    args = AsyncGRPOConfig(
        output_dir=str(output / "checkpoints"), save_strategy="steps", save_steps=max(1, min(10, cfg["max_steps"] // 4)),
        save_total_limit=3, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        num_generations=cfg["generations"], max_completion_length=cfg["cutoff"], max_steps=cfg["max_steps"],
        learning_rate=1e-5, temperature=1.0, top_p=1.0, top_k=-1, score_centering=False,
        chat_template_kwargs={"enable_thinking": False}, max_concurrent_rollouts=cfg["concurrent"],
        max_staleness=1, vllm_server_base_url=cfg["vllm"], optim="adamw_torch", dtype="float32" if cpu else "bfloat16",
        bf16=not cpu, use_cpu=cpu, activation_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", logging_steps=1, logging_nan_inf_filter=False, push_to_hub=False, seed=cfg["seed"],
    )
    # Use the same text tower as SFT. Loading a VLM instead can skip adapter keys.
    model_path = cfg["model_name_or_path"]
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_path, **local)
    model, info = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32 if cpu else torch.bfloat16, output_loading_info=True, use_safetensors=True, **local)
    require(not info["missing_keys"] and not info["mismatched_keys"] and not info.get("error_msgs"),
            "incomplete text model weights")
    model.config.use_cache = False
    rank = cfg["lora_rank"]
    peft = LoraConfig(r=rank, lora_alpha=2*rank, target_modules=_TARGETS, task_type="CAUSAL_LM")
    if cfg["adapter"]:
        model = PeftModel.from_pretrained(model, cfg["adapter"], is_trainable=True,
                                          local_files_only=True, strict_adapter_check="error")
        peft = None

    class BeforeUpdate(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self.initial, self.start = _fingerprint(model), state.global_step

    before = BeforeUpdate()
    trainer = HarnessAsyncGRPOTrainer(
        model=model, args=args, processing_class=tokenizer, peft_config=peft, callbacks=[before],
        harness_session_factory=partial(IndexedSessions, cfg, tasks), train_dataset=dataset)
    return trainer, before


def check_attention():
    """Exercise the Blackwell client GPU kernel required by TRL, before charging any rollouts."""
    import torch
    from kernels import get_kernel

    if torch.cuda.get_device_capability()[0] != 12:
        return
    fa = get_kernel("kernels-community/flash-attn2", version=4)
    lengths = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    q, k, v = [torch.randn(8, heads, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
               for heads in (2, 1, 1)]
    result = fa.flash_attn_varlen_func(q, k, v, cu_seqlens_q=lengths, cu_seqlens_k=lengths,
                                     max_seqlen_q=8, max_seqlen_k=8, causal=True)
    out = result[0] if isinstance(result, tuple) else result
    out.float().mean().backward()
    require(all(torch.isfinite(t).all().item() for t in (out, q.grad, k.grad, v.grad)),
            "nonfinite FlashAttention forward/backward")


def train(output):
    cfg = _validate(output)
    require(os.getenv("WORLD_SIZE", "1") == "1", "GRPO requires a single trainer")
    require(version("trl") == "1.21.0" and version("openenv") == "0.15.0", "wrong TRL / OpenEnv versions")
    import torch
    from openenv.harbor.client import HarborEnv
    from packaging.version import Version

    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "allocate one BF16 CUDA device")
    check_attention()
    with urlopen(cfg["vllm"] + "/version", timeout=20) as response:
        engine_version = Version(json.load(response)["version"])
    require(Version("0.30") <= engine_version < Version("0.36"), "use a vLLM 0.30-0.35 server")
    write(output / "rollout-runtime.json", {"vllm": str(engine_version)})
    with urlopen(cfg["vllm"] + "/server_info?config_format=json", timeout=20) as response:
        _check_engine(cfg, json.load(response)["vllm_config"])
    env = HarborEnv(base_url=cfg["server"])
    try:
        tasks = _tasks(env, cfg)
    finally:
        env.close()
    trainer, before = _trainer(output, cfg, tasks)
    require(trainer.accelerator.num_processes == 1 and trainer.accelerator.device.type == "cuda",
            "expected one trainer on the allocated GPU")
    require(trainer._lora_sync, "refusing fallback to merged-weight transfer")
    result = trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))
    metrics = _metrics(before.initial, _fingerprint(trainer.model), before.start, trainer.state,
                       result.training_loss, cfg["max_steps"])
    trainer.save_model(str(output / "adapter"))
    write(output / "metrics.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    train(parser.parse_args().output.resolve())
