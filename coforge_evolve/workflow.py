"""Deterministic gates around the five roles. No model or hidden-test access."""

from dataclasses import replace as replace_case
import secrets

from . import ops
from .coforge import build_tasks
from .domains import Case, digest, probe_counts, require, slug, solve, temporal, validate
from .feedback import PAIR_METRIC, analyze, development_trial
from .pack import export, fresh_dir, read, tree_hash, write
from .recipes import TRAIN, allocation, development_inputs, materialize


def initialize(dest, run_id, goal, *, domain=None, cases_path=None, seed=None, cap=48,
               split="dev", per_cell=2, variant=False):
    if seed is None:
        seed = secrets.randbits(128) if split == "blind" else 42
    roles = build_tasks(goal, slug(run_id))
    require(len(run_id) <= 50, "run_id too long for split names")
    require(domain == "ops" or (split == "dev" and per_cell == 2 and not variant),
            "split, per-cell and variant require ops")
    require(domain == "ops" or not (domain and cases_path), "choose a domain or a case file")
    require(0 < cap <= 100_000, "invalid session budget")
    stats = None
    if domain == "ops":
        require(split in ("dev", "train", "blind"), "unknown split")
        if cases_path is not None:
            require(per_cell == 2, "imported cases define their own size")
            cases = ops.audit([Case(**row) for row in read(cases_path)])
            if variant:
                cases = ops.audit([replace_case(c, inputs=ops.perturb(c.inputs)) for c in cases])
        else:
            cases = ops.generate(seed, split, per_cell, variant=variant)
    elif cases_path is not None:
        domain = "json-pairs"
        cases = validate([Case(**row) for row in read(cases_path)])
    elif domain == "temporal":
        cases = temporal(seed)
        stats = probe_counts(cases)
        require(stats.pop("reference") == len(cases) and max(stats.values()) < len(cases),
                "one of the known shortcuts escaped")
    else:
        require(domain is None, "unknown domain")
        cases = []
    sessions = len(cases) * 4
    require(sessions <= cap, "screen exceeds session budget")
    spec = dict(run_id=run_id, goal=goal, domain=domain, seed=seed, harness="pi",
                planned_sessions=sessions, session_cap=cap, shortcut_passes=stats,
                phase="AWAITING_REVIEW" if cases else "NEED_DOMAIN",
                training_authorized=False)
    if domain == "ops":
        require(not variant or split == "dev", "perturbations are development-only")
        spec.update(split=split, variant=variant)
        if split == "blind":
            spec["phase"] = "BLIND_ONLY"
    with fresh_dir(dest) as out:
        write(out / "tasks.json", roles)
        if cases:
            plan = export(out, cases, run_id, ops=domain == "ops",
                          split="blind" if split == "blind" else "train")
            if domain == "ops":
                ops.register(out, spec, cases)
            spec["plan_digest"] = snapshot(out, plan)
        write(out / "project.json", spec)
    return spec


def snapshot(root, plan):
    paths = ["public", "control/harbor", "control/tests", "control/polar_templates"]
    items = [plan, *(tree_hash(root / name) for name in paths)]
    if (root / "control/ops.json").exists():
        items.extend([read(root / "control/ops.json"), read(root / "control/cases.json")])
    return digest(items)


def load_plan(root, *, allow_blind=False):
    spec = read(root / "project.json")
    manifest = root / "control/ops.json"
    if spec["domain"] == "ops" or manifest.exists():
        meta = read(manifest)
        require(spec["domain"] == "ops" and all(spec[k] == meta[k] for k in ("split", "variant")),
                "recovery metadata changed")
        if meta["split"] == "blind":
            require(allow_blind and spec["phase"] == "BLIND_ONLY", "blind pack reserved for comparison")
        else:
            require(spec["phase"] == "AWAITING_REVIEW", "invalid development phase")
    else:
        require(spec["phase"] == "AWAITING_REVIEW", "select a domain or supply pairs first")
    plan = read(root / "control/plan.json")
    require(snapshot(root, plan) == spec["plan_digest"], "changed plan or task files")
    require(sum(p["repeats"] for p in plan) == spec["planned_sessions"] <= spec["session_cap"],
            "invalid budget")
    development_inputs(plan)
    for p in plan:
        require(digest(_public_inputs(root, p)) == p["inputs_digest"],
                "inputs_digest differs from public inputs")
    return spec, plan


def _public_inputs(root, entry):
    folder = root / "public" / slug(entry["task"]) / "inputs"
    return {f.stem: read(f) for f in folder.glob("*.json")}


def mock_rows(root, rule="previous"):
    spec, plan = load_plan(root)
    if spec["domain"] == "ops":
        yield from ops.simulate(root, plan, rule)
        return
    require(spec["domain"] == "temporal", "mock uses the temporal domain only")
    for p in plan:
        inputs = _public_inputs(root, p)
        key = read(root/"control/tests"/p["task"]/"key.json")
        prediction = solve(inputs, "previous" if rule in ("mixed", "tradeoff") else rule)
        reward = int(prediction == key)
        for i in range(1, p["repeats"] + 1):
            value = reward
            if rule == "mixed" and i == 1:
                value = 1
            if rule == "tradeoff":
                # Scripted partial recovery on distant filings, but one miss
                # per family on the effective day. No trained weights involved.
                if p["cell"] == "distance" and i <= 2:
                    value = 1
                if p["cell"] == "boundary" and i == 1:
                    value = int(not any(row["effective"] == inputs["case"]["date"]
                                        for row in inputs["assignments"]))
            yield dict(task=p["task"], repeat=i, session_id=f'{p["task"]}-{i}',
                       source="simulation", harness="pi", policy="rule-" + rule,
                       version="simulated", reward=value, verified=True)


def _review(spec, plan, rows, *, parent=None, protocol=None):
    """One session counts once irrespective of its number of traces."""
    expected = {(p["task"], i): p for p in plan for i in range(1, p["repeats"] + 1)}
    profiles, sessions, seen = set(), set(), set()
    scores = {}
    severe = set()
    checkpoints, protocols, settings = set(), set(), set()
    for row in rows:
        key = (row["task"], row["repeat"])
        require(type(key[1]) is int and key in expected and key not in seen, "unexpected/duplicate attempt")
        sid = row["session_id"]
        require(isinstance(sid, str) and sid and sid not in sessions, "invalid/duplicate session")
        sessions.add(sid)
        seen.add(key)
        profile = tuple(row.get(k) for k in ("source", "policy", "harness", "version"))
        if row.get("verified") is True:
            profiles.add(profile)
            checkpoints.add(digest(row.get("checkpoint")))
            protocols.add(digest(row.get("evaluation_protocol")))
            if spec["domain"] == "ops":
                settings.add(digest(row.get("comparison_protocol", row.get("evaluation_protocol"))))
        r = row.get("reward")
        if (row.get("verified") is True and type(r) in (int, float) and r in (0, 1)
                and all(isinstance(x, str) and x.strip() for x in profile)):
            scores[key] = int(r)
            if spec["domain"] == "ops":
                require(type(row.get("severe")) is bool and not (r and row["severe"]),
                        "missing or inconsistent recovery evidence")
                if row["severe"]:
                    severe.add(key)
    require(len(profiles) <= 1 and len(checkpoints) <= 1, "mixed runs, policies or harness versions")
    require(len(protocols) <= 1 and len(settings) <= 1, "mixed evaluation protocols")
    result = dict(run_id=spec["run_id"], plan_digest=spec["plan_digest"],
                  planned=len(expected), valid=len(scores), missing=len(expected)-len(seen),
                  invalid=len(seen)-len(scores), training_authorized=False)
    if spec["domain"] == "ops":
        result["routing"], lanes = ops.screening(plan, scores, severe)
        result["severe"] = len(severe)
    if len(scores) != len(expected):
        return dict(result, decision="REPAIR_EVIDENCE"), None
    source, policy, harness, version = profiles.pop()
    require(harness == "pi" and source in {"lrm_eval", "simulation", "polar"}, "unexpected source")
    result.update(source=source, policy=policy, harness=harness, version=version,
                  pair_metric=PAIR_METRIC, protocol_digest=protocols.pop(),
                  checkpoint_digest=checkpoints.pop())
    wins = {p["task"]: sum(scores[p["task"], i] for i in range(1, p["repeats"] + 1))
            for p in plan}
    trial, previous = development_trial(spec, plan, result, wins, sessions, parent, protocol)
    trial["checkpoint_digest"] = result["checkpoint_digest"]
    if spec["domain"] == "ops":
        result["settings_digest"] = settings.pop()
        trial["lanes"] = lanes
    cells, slices = analyze(plan, wins, previous)
    weakest = min(cells, key=lambda k: cells[k]["pair_rate"])
    result.update(passed=sum(scores.values()), cells=cells, slices=slices, weakest=weakest,
                  target=weakest, decision=cells[weakest]["decision"])
    return result, trial


def diagnose(spec, plan, rows):
    return _review(spec, plan, rows)[0]


def _export_arms(out, spec, plan, report, arms):
    known = {p["family"] for p in plan}
    prompts = {p["task"] for p in plan}
    known_inputs = development_inputs(plan)
    report["arm_digests"] = {}
    report["lrm_datasets"] = {}
    for folder, items in arms.items():
        groups = {item.family for item in items}
        require(not groups & known and not prompts.intersection(item.task for item in items),
                "family or task leakage")
        inputs = {item.inputs_digest for item in items}
        require(len(inputs) == len(items) and inputs.isdisjoint(known_inputs), "input leakage")
        if report["proposal"] != "rebalance_ab":
            known |= groups
            known_inputs |= inputs
        name = f'{spec["run_id"][:34]}-{digest([x.task for x in items])[:12]}-{folder}'
        report["lrm_datasets"][folder] = name + "-train"
        export(out / folder, items, name, screening=False, ops=spec["domain"] == "ops")
        report["arm_digests"][folder] = tree_hash(out / folder / "control/harbor")
        report["tasks_per_pack"] = len(items)


def _propose_arms(spec, plan, report, pairs, strategy, replace, pool):
    if report.get("severe"):
        report["decision"] = "REPAIR_EVIDENCE"
        return {}
    if spec["domain"] == "ops" and (spec["split"] == "train" or spec["variant"]):
        require(pool is None, "screen training candidates separately from development")
        report["proposal"] = "screen_only"
        return {}
    require(strategy in {"paired", "rebalance"}, "unknown strategy")
    require(strategy == "rebalance" or (replace is None and pool is None),
            "pool and replacement cap require --strategy rebalance")
    if strategy == "rebalance":
        recipe = allocation(report["cells"], pairs, replace)
        report["recipe"] = recipe
        report["pair_budget"] = pairs
        report["replacement_cap"] = replace
        if "hold" not in recipe:
            report.update(target=recipe["target"], decision=TRAIN)
            if spec["domain"] != "temporal" and pool is None:
                report["proposal"] = "need_training_pool"
                return {}
            report["proposal"] = "rebalance_ab"
            seed = digest([spec["seed"], spec["run_id"], spec["plan_digest"]])
            if spec["domain"] == "ops":
                return materialize(recipe, seed, plan, pool, screening=report)
            return materialize(recipe, seed, plan, pool)
        if report["decision"] == TRAIN:
            report["proposal"] = "hold"
            return {}
    if spec["domain"] != "temporal" or report["decision"] == "CHECK_SATURATION":
        return {}
    target = report["target"]
    require(report["decision"] != TRAIN or pairs <= 500, "paired control supports at most 500 pairs")
    seed = digest([spec["seed"], spec["run_id"], spec["plan_digest"], target])
    treatment = temporal(seed + "b", pairs=pairs, target=target)
    if report["decision"] != TRAIN:
        report["proposal"] = "probe_only"
        return {"probe": treatment}
    report["proposal"] = "equal_size_ab"
    return {"a": temporal(seed + "a", pairs=2*pairs, target=target, paired=False),
            "b": treatment}


def propose(root, rows, dest, *, pairs=6, strategy="paired", parent=None, replace=None, pool=None):
    """Issue a development proposal. Never feed blind results or screening traces to GRPO."""
    spec, plan = load_plan(root)
    protocol = tree_hash(root / "control/harbor/train")
    report, trial = _review(spec, plan, rows, parent=parent, protocol=protocol)
    report.update(source_domain=spec["domain"], strategy=strategy)
    with fresh_dir(dest) as out:
        if trial is not None:
            if pool and spec["domain"] == "ops":
                candidate_pool = read(pool)
                require(set(trial["session_hashes"]).isdisjoint(candidate_pool["session_hashes"]),
                        "development sessions reused for training screening")
                report["screening_digest"] = digest(candidate_pool)
            arms = _propose_arms(spec, plan, report, pairs, strategy, replace, pool)
            if arms:
                _export_arms(out, spec, plan, report, arms)
            # A fork names its evidence parent, not the ancestry of model weights.
            report.update(parent_digest=trial["parent"], depth=trial["depth"])
            trial["summary_digest"] = digest(report)
            report["trial_digest"] = digest(trial)
            write(out / "control/trial.json", trial)
        write(out / "diagnosis.json", report)
    return report
