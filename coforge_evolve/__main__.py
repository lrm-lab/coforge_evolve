"""CoForge Evolve command line. The default path runs entirely offline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .domains import require, slug
from .evidence import polar_rows
from .feedback import load_trial
from .lrm import episodes, screen_command, training_command
from .pack import persist_once, read, tree_hash
from .workflow import initialize, load_plan, mock_rows, propose


def show(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def launch(cmd, execute, marker, details):
    if not execute:
        pos = cmd.index("--") if "--" in cmd else len(cmd)
        cmd.insert(pos, "--plan")
        show({"mode": "plan", "argv": cmd, **details})
        return 0
    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as f:
        json.dump(details, f)
    return subprocess.run(cmd, check=False).returncode


def dispatch(a):
    if a.action == "init":
        show(initialize(a.run, a.run_id, a.goal, domain=a.domain, seed=a.seed,
                        cases_path=a.cases, cap=a.cap))
        return 0
    if a.action == "demo":
        initialize(a.run, "demo", "按申报日选择当时生效的联系人", domain="temporal")
        report = propose(a.run, mock_rows(a.run, a.rule), a.run / "next",
                         pairs=a.pairs, strategy=a.strategy, parent=a.parent, replace=a.replace_pairs)
        show(report)
        return 0
    if a.action == "diagnose":
        if a.episodes:
            rows = episodes(a.run, a.episodes)
        else:
            require(a.receipts, "Polar requires independent --receipts")
            rows = polar_rows(a.run, a.polar_batch, a.receipts)
        report = propose(a.run, rows, a.out, pairs=a.pairs, strategy=a.strategy,
                         parent=a.parent, replace=a.replace_pairs, pool=a.train_pool)
        show(report)
        return int(report["decision"] == "REPAIR_EVIDENCE")
    if a.action == "lrm":
        cmd = screen_command(a.run, a.framework, a.model, a.pi_version)
        spec, _ = load_plan(a.run)
        if a.execute:
            require(a.approved_digest == spec["plan_digest"], "review and provide --approved-digest")
            require(a.pi_version not in {"main", "latest", "stable", "master"}, "pin Pi version")
        return launch(cmd, a.execute, a.run / "control" / "screen.intent.json", {
            "backend": "lrm_eval", "sessions": spec["planned_sessions"],
            "plan_digest": spec["plan_digest"], "model": a.model, "pi_version": a.pi_version})
    if a.action == "train":
        report = read(a.proposal / "diagnosis.json")
        require(report.get("source") in {"lrm_eval", "polar"} and
                report.get("decision") == "REVIEW_TRAINING_HYPOTHESIS" and
                report.get("proposal") in {"equal_size_ab", "rebalance_ab"},
                "requires a reviewed live A/B proposal")
        load_trial(a.proposal, report)
        pack = a.proposal / a.arm / "control/harbor"
        split = str((pack / "train").resolve())
        data_hash = tree_hash(pack)
        require(data_hash == report["arm_digests"][a.arm], "changed training pack")
        cmd = training_command(a.framework, a.trl, a.server, a.vllm, a.model,
                               split, a.output, a.steps, slug(a.sandbox), report["tasks_per_pack"])
        binding = {"server": a.server, "model": a.model, "vllm": a.vllm, "split": split,
                   "trial_digest": report["trial_digest"], "arm": a.arm,
                   "digest": data_hash, "tasks": report["tasks_per_pack"], "sandbox": a.sandbox,
                   "steps": a.steps}
        if a.execute:
            require(a.registration and read(a.registration) == binding,
                    "a matching deployment-side --registration receipt is required")
            require(a.approved_digest == data_hash, "review and provide --approved-digest for this arm")
            require(not a.output.exists(), "choose a new checkpoint output directory")
            # One immutable contract even if the two arms launch concurrently.
            contract = {k: binding[k] for k in ("trial_digest", "model", "tasks", "sandbox", "steps")}
            lock = a.proposal / "train-contract.json"
            persist_once(lock, contract)
            require(read(lock) == contract, "training settings differ between A and B")
        marker = a.proposal / f"train-{a.arm}.intent.json"
        return launch(cmd, a.execute, marker, {"binding": binding})


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="synthetic demonstration; zero model calls")
    commands.add_parser("init", help="create a reviewable project and five CoForge task specs")
    commands.add_parser("diagnose", help="review scored sessions and propose a new experiment")
    commands.add_parser("lrm", help="plan an LRM Eval Pi batch; --execute to actually run")
    commands.add_parser("train", help="plan a reviewed A/B arm with LRM Eval TRL GRPO")
    parsers = commands.choices
    for name in ("init", "diagnose", "demo", "lrm"):
        parsers[name].add_argument("run", type=Path)
    parsers["demo"].add_argument("--rule", choices=["previous", "latest", "fixed", "reference",
                                                   "mixed", "tradeoff"], default="previous")
    p = parsers["init"]
    p.add_argument("--goal", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cap", type=int, default=48)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--domain", choices=["temporal"])
    group.add_argument("--cases", type=Path)
    p = parsers["diagnose"]
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--episodes", type=Path)
    group.add_argument("--polar-batch")
    p.add_argument("--receipts", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-pool", type=Path, help="separate JSON training families for rebalancing")
    for name in ("diagnose", "demo"):
        p = parsers[name]
        p.add_argument("--pairs", type=int, default=6, help="pair budget per arm")
        p.add_argument("--strategy", choices=["paired", "rebalance"], default="paired")
        p.add_argument("--replace-pairs", type=int, help="cap on whole-pair replacements in B")
        p.add_argument("--parent", type=Path, help="previous development proposal directory")
    for name in ("lrm", "train"):
        p = parsers[name]
        p.add_argument("--framework", type=Path, required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--approved-digest")
        p.add_argument("--execute", action="store_true")
    parsers["lrm"].add_argument("--pi-version", required=True)
    p = parsers["train"]
    p.add_argument("proposal", type=Path)
    p.add_argument("--arm", choices=["a", "b"], required=True)
    p.add_argument("--trl", type=Path, required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--vllm", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sandbox", required=True)
    p.add_argument("--registration", type=Path)
    p.add_argument("--steps", type=int, default=1)
    args = cli.parse_args(argv)
    try:
        return dispatch(args)
    except (ValueError, TypeError, KeyError, OSError, AttributeError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
