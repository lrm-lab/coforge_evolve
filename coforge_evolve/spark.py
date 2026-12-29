"""Review and dispatch a private ops training job to one to four Spark hosts."""
import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

from . import ops_sft, spark_data, spark_node, spark_registry
from .domains import digest, require
from .pack import persist_once, read, write


def snapshot(path):
    require(path.is_dir(), "use a local immutable Qwen3.5 snapshot")
    model, sha = ops_sft._model(str(path.resolve()), None)
    return dict(model=model, model_type=read(path / "config.json")["model_type"], weights=sha)


def _parent(path, run, evidence, model, rank, seed):
    receipt = ops_sft.candidate(run / "post/data", path, digest(evidence))
    binding = read(path / "intent.json")["binding"]
    require(binding.get("backend") == "sft" and binding["model_snapshot"] == model["weights"]
            and binding["recipe"]["seed"] == seed and binding["recipe"]["lora_rank"] == rank, "need a matching SFT LoRA from this round")
    return dict(path=str(path.resolve()), receipt_digest=digest(receipt),
                hashes=ops_sft._verify(path / "adapter", binding["recipe"]))


def _resume(path, binding):
    """Only restore an interrupted job. Never silently enlarge its approved step budget."""
    require(not path.is_symlink() and re.fullmatch(r"checkpoint-[1-9][0-9]*", path.name)
            and path.parent.name == "checkpoints", "select a trainer checkpoint-N")
    path = path.resolve(strict=True)
    root = path.parents[1]
    intent = read(root / "intent.json")
    old = intent["binding"]
    require(not (root / "receipt.json").exists() and intent["plan_digest"] == digest(old)
            and old["output"] == str(root), "not an interrupted training run")
    def contract(b):
        recipe = {k: v for k, v in b["recipe"].items() if k != "resume_from_checkpoint"}
        return {**{k: v for k, v in b.items() if k not in ("output", "resume", "cluster")},
                "recipe": recipe, "nodes": b["cluster"]["world_size"]}
    require(contract(old) == contract(binding), "recovery requires identical data, code, base and recipe")
    step = int(path.name.split("-")[1])
    require(step == read(path / "trainer_state.json")["global_step"] < binding["recipe"]["max_steps"]
            and all((path / x).is_file() for x in ("adapter_config.json", "adapter_model.safetensors",
                                                    "optimizer.pt", "scheduler.pt")), "invalid resume state")
    n = binding["cluster"]["world_size"]
    files = ["rng_state.pth"] if n == 1 else [f"rng_state_{i}.pth" for i in range(n)]
    if binding["backend"] == "grpo":
        files.append("rollout_state.json")
    require(all((path / name).is_file() for name in files), "missing RNG or rollout state")
    binding["recipe"]["resume_from_checkpoint"] = str(path)
    return dict(plan_digest=intent["plan_digest"], step=step, sha256=spark_node.checkpoint_digest(path))


def _plan(a):
    require(not a.output.is_symlink() and not a.output.exists(), "choose a fresh training output")
    require(0 < a.steps <= 100000 and 0 <= a.seed < 2**32 and 128 <= a.cutoff <= 131072
            and 1 <= a.rank <= 256, "invalid training budget")
    cluster = spark_node.topology(a.hosts, a.port, a.python, a.timeout)
    evidence, data, sources = spark_data.reviewed(a.run, a.owner)
    model = snapshot(a.model)
    student = evidence["student"]["weights"]
    active = spark_registry.active(a.registry, a.owner) if a.registry else None
    if active:
        require(active["snapshot"] == model["weights"] and active["weights"] == student,
                "wrong registered base or adapter")
    if student != model["weights"]:
        require(active and active["path"] and evidence["student"]["model"] == "openai/ops-" + student,
                "baseline weights differ from snapshot, run a fresh baseline or select --registry")
    binding = dict(owner=a.owner, target=evidence["target"], backend=a.backend, cluster=cluster,
                   code_digest=spark_node.code_digest(), output=str(a.output.resolve()),
                   evidence_digest=digest(evidence), sft_sha256=evidence["sft_sha256"],
                   student_weights=student, model_snapshot=model["weights"],
                   parent=None, resume=None)
    if a.backend == "sft":
        require(not (a.pack or a.parent or a.server or a.vllm), "unexpected rollout options on SFT")
        require(1 <= a.accumulate <= 1024, "invalid accumulation")
        recipe = dict(model_name_or_path=model["model"], lora_rank=a.rank, cutoff_len=a.cutoff,
                      seed=a.seed, max_steps=a.steps, world_size=cluster["world_size"],
                      quantization=a.quantization, gradient_accumulation_steps=a.accumulate,
                      learning_rate=5e-5)
        binding["examples"] = evidence["count"]
        if active and active["path"]:
            require(a.quantization == "none", "continued SFT requires BF16")
            recipe["adapter"] = str(Path(active["path"]) / "adapter")
            binding["parent"] = dict(path=active["path"], receipt_digest=active["receipt_digest"],
                                     hashes=ops_sft._verify(Path(recipe["adapter"]), recipe))
    else:
        from . import spark_grpo
        require(cluster["world_size"] == 1 and a.quantization == "none"
                and a.server and a.vllm and a.pack, "GRPO needs one trainer, BF16, pack, OpenEnv and vLLM")
        split, manifest = spark_data.checked_split(a.pack, evidence, sources)
        require(a.parent or student == model["weights"], "continue from this round's SFT with --parent")
        if a.parent:
            binding["parent"] = _parent(a.parent, a.run, evidence, model, a.rank, a.seed)
        binding.update(split=str(split), split_digest=manifest["split_digest"], tasks=manifest["tasks"])
        recipe = spark_grpo.recipe(model["model"], split, a.server, a.vllm, steps=a.steps,
                                   seed=a.seed, rank=a.rank, cutoff=a.cutoff, generations=a.generations,
                                   concurrent=a.concurrent, adapter=(a.parent.resolve() / "adapter") if a.parent else None)
    binding["recipe"] = recipe
    if a.resume:
        binding["resume"] = _resume(a.resume, binding)
    return binding, data


def _finish(output, binding, approval):
    require(read(output / "intent.json") == dict(plan_digest=approval, binding=binding)
            and read(output / "recipe.json") == binding["recipe"], "changed launch intent")
    n = binding["cluster"]["world_size"]
    records = spark_node.runtimes(output, n)
    recipe = binding["recipe"]
    metrics = read(output / "metrics.json")
    require(metrics["global_step"] == recipe["max_steps"] and metrics["world_size"] == n
            and metrics["start_step"] == (binding["resume"]["step"] if binding["resume"] else 0)
            and metrics["updated_lora"] is True, "missing weight update or incomplete training")
    artifacts = ops_sft._verify(output / "adapter", recipe)
    require(not binding["parent"] or artifacts["adapter_sha256"] != binding["parent"]["hashes"]["adapter_sha256"],
            "trainer returned unchanged weights")
    receipt = dict(mode="adapter_candidate", plan_digest=approval, metrics_digest=digest(metrics),
                   runtime_digest=digest(records), route="ops-" + artifacts["adapter_sha256"], **artifacts)
    require(persist_once(output / "receipt.json", receipt), "receipt already exists")
    return receipt


def train(a):
    binding, data = _plan(a)
    approval = digest(binding)
    if not a.execute:
        return dict(mode="plan", plan_digest=approval, binding=binding,
                    commands=spark_node.commands(binding, approval))
    require(a.approved_digest == approval, "review and approve this exact plan first")
    output = Path(binding["output"])
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(output / "intent.json", dict(plan_digest=approval, binding=binding))
    write(output / "recipe.json", binding["recipe"])
    if a.backend == "sft":
        (output / "sft.jsonl").write_bytes(data)
    spark_node.launch(binding, approval)
    return _finish(output, binding, approval)


def serve(a):
    """Return a static vLLM launch command for evaluation, never the mutable RL endpoint."""
    proof, _ = ops_sft._review(a.run / "post/data")
    require(proof["owner"] == a.owner, "wrong owner")
    out = a.training_run.resolve()
    receipt = ops_sft.candidate(a.run / "post/data", out, digest(proof))
    binding = read(out / "intent.json")["binding"]
    model = snapshot(Path(binding["recipe"]["model_name_or_path"]))
    require(model["weights"] == binding["model_snapshot"] and "route" in receipt, "wrong deployment base")
    route = receipt["route"]
    require(1024 <= a.port <= 65535, "invalid port")
    command = ["vllm", "serve", model["model"], "--host", a.host, "--port", str(a.port),
               "--served-model-name", "base-" + model["weights"], "--enable-lora",
               "--max-lora-rank", str(max(8, 1 << (binding["recipe"]["lora_rank"] - 1).bit_length())),
               "--lora-modules", f"{route}={out / 'adapter'}", "--max-model-len", "16384",
               "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml",
               "--default-chat-template-kwargs", '{"enable_thinking":false}']
    return dict(command=command, model="openai/" + route, weights=receipt["adapter_sha256"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("snapshot")
    p.add_argument("model", type=Path)
    p.set_defaults(handler=lambda a: snapshot(a.model))
    for name, handler in (("pack", lambda a: spark_data.prepare(a.run, a.owner, a.output, a.pairs)),
                          ("train", train), ("serve", serve)):
        p = sub.add_parser(name)
        p.set_defaults(handler=handler)
        p.add_argument("run", type=Path)
        p.add_argument("--owner", required=True)
        if name != "serve":
            p.add_argument("--output", type=Path, required=True)
    p.add_argument("--training-run", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    sub.choices["pack"].add_argument("--pairs", type=int, default=8)
    p = sub.choices["train"]
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--backend", choices=list(spark_node.WORKERS), required=True)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--cutoff", type=int)
    p.add_argument("--quantization", choices=["none", "nf4"], default="none")
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--hosts", help="comma separated SSH hostnames, omit for local execution")
    p.add_argument("--port", type=int, default=29500)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--resume", type=Path)
    p.add_argument("--registry", type=Path, help="continue from the active approved adapter")
    p.add_argument("--pack", type=Path)
    p.add_argument("--server")
    p.add_argument("--vllm")
    p.add_argument("--parent", type=Path, help="reviewed SFT training run for GRPO")
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--concurrent", type=int, default=2)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--approved-digest")
    a = parser.parse_args(argv)
    if a.action == "train" and a.cutoff is None:
        a.cutoff = 2048
    try:
        print(json.dumps(a.handler(a), ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
