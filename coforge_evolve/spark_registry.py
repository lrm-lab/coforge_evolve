"""Append-only per-role candidate selection. Never redirects a production endpoint."""
import argparse
import json
import os
from pathlib import Path
import sqlite3

from . import compare, ops, ops_sft
from .domains import digest, require, slug
from .pack import file_hash, persist_once, read


def _state(folder, owner):
    previous = None
    history = []
    if folder.exists():
        for i, path in enumerate(sorted(folder.glob("*.json")), 1):
            entry = read(path)
            require(path.name == f"{i:08}.json" and entry["previous"] == previous
                    and entry["owner"] == slug(owner) and entry["version"] == i
                    and entry["approval"] == digest({k:v for k,v in entry.items() if k != "approval"}),
                    "inconsistent registry history")
            previous = entry["approval"]
            history.append(entry)
    return history


def verified(item):
    if item["path"]:
        out = Path(item["path"])
        intent = read(out / "intent.json")
        receipt = read(out / "receipt.json")
        require(digest(intent["binding"]) == intent["plan_digest"] == receipt["plan_digest"]
                and digest(receipt) == item["receipt_digest"]
                and receipt["adapter_sha256"] == item["weights"]
                and receipt["route"] == "ops-" + item["weights"]
                and intent["binding"]["model_snapshot"] == item["snapshot"],
                "registry candidate no longer matches its receipt")
        for k, v in ops_sft._verify(out / "adapter", intent["binding"]["recipe"]).items():
            require(receipt[k] == v, "changed registered adapter")
    return item


def active(folder, owner):
    history = _state(folder, owner)
    require(history, "no registered candidate")
    return verified(history[-1]["selected"])


def _promote(a, current):
    # Blind raw rows never enter the registry. Seed-specific B routes are the
    # hashes of the actual adapters, including the one evaluated with notes off.
    report = compare.compare(a.plan, a.results, plan_sha256=a.plan_sha256)
    require(report["status"] == "REVIEW_CANDIDATE", "blind comparison did not clear the gate")
    plan = read(a.plan)
    require(file_hash(a.plan) == a.plan_sha256, "blind plan changed")
    require(ops.check(a)["action"] == "REVIEW_ON_BLIND", "failed post-training evaluation")
    evidence, _ = ops_sft._review(a.run / "post/data")
    base = evidence["student"]["weights"]
    require(plan["arms"]["M0"] == base and (not current or current["weights"] == base),
            "blind M0 must match this round and the active registry baseline")
    post = read(a.run / "post/training.json")
    seeds = set()
    selected = None
    common = None
    for out in a.candidates:
        receipt = ops_sft.candidate(a.run / "post/data", out, digest(evidence))
        binding = read(out / "intent.json")["binding"]
        recipe = dict(binding["recipe"])
        seed = recipe.pop("seed")
        require(seed not in seeds and seed in plan["seeds"] and binding["owner"] == a.owner
                and binding.get("backend") in {"sft","grpo"}
                and plan["arms"]["B"][str(seed)] == receipt["adapter_sha256"],
                "blind model or training seed mismatch")
        # SFT parents for GRPO may differ by seed, but must use the
        # same frozen dataset and settings. Verify their receipts too.
        parent = binding["parent"]
        if binding["backend"] == "grpo" and parent:
            path = Path(parent["path"])
            upstream = ops_sft.candidate(a.run / "post/data", path, digest(evidence))
            upstream_plan = read(path / "intent.json")["binding"]
            parent = dict(upstream_plan["recipe"])
            require(digest(upstream) == binding["parent"]["receipt_digest"]
                    and parent.pop("seed") == seed, "GRPO must match the SFT seed")
            parent.pop("resume_from_checkpoint", None)
            parent.update(code=upstream_plan["code_digest"], nodes=upstream_plan["cluster"]["world_size"])
            recipe.pop("adapter")
            recipe.pop("adapter_digest")
        recipe.pop("resume_from_checkpoint", None)
        settings = digest([binding["code_digest"], binding["backend"], binding["model_snapshot"],
                           parent, binding["cluster"]["world_size"], recipe])
        require(common in (None, settings), "different training conditions across B seeds")
        common = settings
        seeds.add(seed)
        if digest(receipt) == post["receipt_digest"]:
            selected = dict(path=str(out.resolve()), weights=receipt["adapter_sha256"],
                            snapshot=binding["model_snapshot"], receipt_digest=digest(receipt))
    require(seeds == set(plan["seeds"]) and selected, "need every B seed and the post-tested candidate")
    require(current or selected["snapshot"] == base, "initialize the registry from the base model")
    previous = current or dict(weights=base, snapshot=base, path=None)
    return previous, selected, report["memory_candidate"]["evidence_ref"]


def change(a):
    history = _state(a.registry, a.owner)
    current = history[-1]["selected"] if history else None
    if a.action == "promote":
        if current:
            verified(current)
        previous, selected, proof = _promote(a, current)
    else:
        require(history and 0 <= a.version < len(history), "choose an earlier registry version")
        previous, proof = current, None
        selected = verified(history[a.version - 1]["selected"] if a.version else history[0]["baseline"])
        require(selected != previous, "already selected")
    record = dict(owner=a.owner, action=a.action, previous=history[-1]["approval"] if history else None,
                  registry=str(a.registry.resolve()), version=len(history) + 1,
                  selected=selected, baseline=previous, blind_evidence=proof)
    record["approval"] = digest(record)
    if a.execute:
        require(record["approval"] == a.approved_digest, "review the exact registry transition")
        a.registry.mkdir(parents=True, exist_ok=True, mode=0o700)
        require(persist_once(a.registry / f'{record["version"]:08}.json', record), "registry advanced")
    return dict(record, executed=a.execute, deployed=False)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for job in ("promote", "rollback", "active"):
        p = sub.add_parser(job)
        p.add_argument("registry", type=Path)
        p.add_argument("--owner", required=True)
        if job != "active":
            p.add_argument("--execute", action="store_true")
            p.add_argument("--approved-digest")
    p = sub.choices["promote"]
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--candidates", nargs="+", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    sub.choices["rollback"].add_argument("--version", type=int, required=True)
    a = cli.parse_args(argv)
    try:
        print(json.dumps(active(a.registry, a.owner) if a.action == "active" else change(a), indent=2))
    except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError, sqlite3.Error) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
