"""Read LRM Eval receipts and construct explicit Harbor/TRL commands."""
import json
from collections import defaultdict
from pathlib import Path
import re
import sys

from .domains import digest, require
from .evidence import receipt_protocol
from .pack import read
from .workflow import load_plan


def _protocol(folder, row, proof):
    agent = proof.get("agent_info") or {}
    require(not agent.get("version") or agent["version"] == row.get("harness_version"),
            "harness version disagrees with receipt")
    protocol = dict(receipt_protocol(row, proof, agent), runner=row.get("runner"),
                    agent=agent.get("name"), gateway_sampling=None)
    if row.get("gateway_status") == "captured":
        path = (folder / row["gateway_trace"]).resolve()
        require(path.is_relative_to(folder), "gateway trace outside batch")
        trace = read(path)
        turns = trace.get("turns")
        require(trace.get("trial_id") == row["trial_id"] and trace.get("purpose") == "eval"
                and trace.get("validated") is True and isinstance(turns, list) and turns
                and all(isinstance(t, dict) for t in turns), "invalid gateway capture")
        # Turn counts vary by solution. Compare settings, never messages or sampled responses.
        settings = {receipt_protocol(turn)["sampling"] for turn in turns}
        if settings != {None}:
            protocol["gateway_sampling"] = digest(sorted(settings, key=str))
    return protocol


def episodes(root, path):
    spec, plan = load_plan(root)
    tasks = {p["task"] for p in plan}
    rows, checksums = defaultdict(list), {}
    path = path.resolve()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        task = row["task_id"]
        require(row["dataset"] == spec["run_id"] + "-train" and task in tasks,
                "unexpected dataset or task")
        checksum = row.get("task_checksum")
        require(checksum and checksum == checksums.setdefault(task, checksum), "missing or changed task checksum")
        receipt = (path.parent / row["result"]).resolve()
        require(receipt.is_relative_to(path.parent), "receipt outside batch")
        proof = read(receipt) if receipt.is_file() else {}
        reward = row.get("reward")
        key = proof.get("reward_key")
        valid = (row.get("status") == "scored" and not row.get("exception_type")
                 and proof.get("id") == row["trial_id"] and proof.get("task_name") == task
                 and proof.get("task_checksum") == checksum and not proof.get("exception_type")
                 and key == "reward" and
                 all(type(x) in (int, float) and x == reward for x in (
                     row.get("verifier_rewards", {}).get(key), proof.get("verifier_rewards", {}).get(key))))
        rows[task].append(dict(task=task, session_id=row["trial_id"], source="lrm_eval",
                               policy=row["model_route"], checkpoint=row.get("checkpoint"),
                               harness=row["harness"], version=row.get("harness_version"),
                               evaluation_protocol=_protocol(path.parent, row, proof),
                               reward=reward, verified=valid))
    checkpoints = {json.dumps(row["checkpoint"],sort_keys=True)
                   for group in rows.values() for row in group}
    require(len(checkpoints) <= 1, "mixed checkpoint IDs")
    # Harbor exports one trial per row. Order by stable trial ID, never by outcome.
    for group in rows.values():
        for i, result in enumerate(sorted(group, key=lambda r: r["session_id"]), 1):
            yield dict(result, repeat=i)


def screen_command(root, framework, model, pi_version):
    spec, _ = load_plan(root)
    folder = root.resolve() / "control"
    return [sys.executable, str(framework.resolve()/"run.py"), spec["run_id"]+"-train",
            "--config", str(folder/"harbor/harbor.toml"), "--all", "--agent", "pi",
            "--agent-version", pi_version, "--model", model, "--api-format", "openai_chat_completions",
            "--attempts", "4", "--concurrent", "1", "--batch", spec["run_id"],
            "--output", str(folder/"batches")]


def training_command(framework, trl, server, vllm, model, split, output, steps, sandbox, n_tasks, *,
                     lora_r=0, lora_alpha=None, lora_target_modules=None):
    require(0 < steps <= 100_000, "invalid training steps")
    require(type(n_tasks) is int and 0 < n_tasks <= 2000, "invalid task count")
    require(Path(split).is_absolute() and Path(split).name == "train",
            "expected an absolute training directory from the proposal")
    require(type(lora_r) is int and 0 <= lora_r <= 4096, "invalid LoRA rank")
    adapter = []
    if lora_r:
        alpha = lora_alpha if lora_alpha is not None else 2 * lora_r
        targets = lora_target_modules if lora_target_modules is not None else "all-linear"
        require(type(alpha) is int and alpha > 0, "invalid LoRA alpha")
        require(targets == "all-linear" or re.fullmatch(r"[A-Za-z0-9_.]+(,[A-Za-z0-9_.]+)*", targets),
                "invalid LoRA target modules")
        adapter = ["--lora-r", str(lora_r), "--lora-alpha", str(alpha), "--lora-target-modules", targets]
    else:
        require(lora_alpha is None and lora_target_modules is None, "adapter settings require positive rank")
    return [sys.executable, str(framework.resolve()/"train.py"), "--backend", "trl",
            "--trl-root", str(trl.resolve()), "--", "--server", server, "--vllm-url", vllm,
            "--model", model, "--split", split, "--harness", "pi", "--num-generations", "4",
            "--sandbox", sandbox, "--max-concurrent-rollouts", "1", "--n-tasks", str(n_tasks),
            "--max-staleness", "0", "--save-steps", str(steps), "--max-steps", str(steps),
            *adapter, "--output-dir", str(output.resolve())]
