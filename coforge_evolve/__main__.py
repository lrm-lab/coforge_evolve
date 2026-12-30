"""CoForge Evolve command line. The default path runs entirely offline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .domains import require
from .grid import check_controls, grid, invariance, with_evidence
from .evidence import polar_rows
from .lrm import episodes, screen_command
from .training import training_plan
from .synthesis import synthesize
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
        spec = initialize(a.run, a.run_id, a.goal, domain=a.domain, seed=a.seed,
                          cases_path=a.cases, cap=a.cap, split=a.split,
                          per_cell=a.per_cell, variant=a.variant)
        if a.split == "blind":
            spec.pop("seed")
        show(spec)
        return 0
    if a.action == "synthesize":
        require((a.chat and not a.generator and not a.critic)
                or (not a.chat and a.generator and a.critic),
                "choose --chat or a pair of --generator and --critic executables")
        show(synthesize(a.out, a.seed, a.split, a.per_cell, a.generator, a.critic, a.rounds))
        return 0
    if a.action == "harbor-check":
        show(check_controls(a.run, a.oracle, a.nop))
        return 0
    if a.action == "grid":
        show(grid(a.dev, a.train, a.blind, screening=a.screening, pool_out=a.pool_out,
                  blind_trials=a.blind_trials, target=a.target))
        return 0
    if a.action == "invariance":
        show(invariance(a.base, a.variant, a.before, a.after))
        return 0
    if a.action == "demo":
        if a.domain == "ops":
            initialize(a.run, "demo", "中断作业恢复", domain="ops")
        else:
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
        spec, plan = load_plan(a.run)
        if spec["domain"] == "ops":
            require(a.ops_evidence, "provide --ops-evidence from the independent verifier")
            rows = with_evidence(rows, a.ops_evidence, plan)
        else:
            require(not a.ops_evidence, "--ops-evidence requires ops")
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
        cmd, binding = training_plan(a)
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
    p = commands.add_parser("synthesize", help="generate and independently critique recovery pairs")
    p.add_argument("out", type=Path)
    p.add_argument("--chat", action="store_true", help="use the configured Chat Completions providers")
    p.add_argument("--generator", type=Path)
    p.add_argument("--critic", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-cell", type=int, default=2)
    p.add_argument("--split", choices=["dev", "train"], default="dev")
    p = commands.add_parser("harbor-check", help="check native recovery oracle and no-op controls")
    p.add_argument("run", type=Path)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--nop", type=Path, required=True)
    p = commands.add_parser("grid", help="check recovery splits and export intact training pairs")
    for name in ("dev", "train", "blind"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("screening", "pool-out", "blind-trials"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--target", choices=["status", "permission", "takeover"])
    p = commands.add_parser("invariance", help="compare matched original and perturbed trials")
    for name in ("base", "variant", "before", "after"):
        p.add_argument("--" + name, type=Path, required=True)
    parsers = commands.choices
    for name in ("init", "diagnose", "demo", "lrm"):
        parsers[name].add_argument("run", type=Path)
    parsers["demo"].add_argument("--domain", choices=["ops", "temporal"], default="temporal")
    parsers["demo"].add_argument("--rule", choices=["previous", "latest", "fixed", "reference",
                                                   "mixed", "tradeoff"], default="previous")
    p = parsers["init"]
    p.add_argument("--goal", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--cap", type=int, default=48)
    p.add_argument("--domain", choices=["temporal", "ops"])
    p.add_argument("--cases", type=Path)
    p.add_argument("--split", choices=["train", "dev", "blind"], default="dev")
    p.add_argument("--per-cell", type=int, default=2)
    p.add_argument("--variant", action="store_true")
    p = parsers["diagnose"]
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--episodes", type=Path)
    group.add_argument("--polar-batch")
    p.add_argument("--receipts", type=Path)
    p.add_argument("--ops-evidence", type=Path)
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
    p.add_argument("--lora-r", type=int, help="adapter rank, 0 for full weights")
    p.add_argument("--lora-alpha", type=int, help="adapter scaling numerator, defaults to twice rank")
    p.add_argument("--lora-target-modules", help="all-linear or comma-separated module names")
    args = cli.parse_args(argv)
    try:
        return dispatch(args)
    except (ValueError, TypeError, KeyError, OSError, AttributeError, SyntaxError, RuntimeError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
