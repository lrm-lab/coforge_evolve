"""Deterministic gates around the five roles. No model or hidden-test access."""

from collections import Counter, defaultdict

from .coforge import build_tasks
from .domains import Case, digest, probe_counts, require, slug, solve, temporal, validate
from .pack import export, fresh_dir, read, tree_hash, write


def initialize(dest, run_id, goal, *, domain=None, cases_path=None, seed=42, cap=48):
    roles = build_tasks(goal, slug(run_id))
    require(len(run_id) <= 50, "run_id too long for split names")
    require(not (domain and cases_path), "choose a domain or a case file")
    require(0 < cap <= 100_000, "invalid session budget")
    stats = None
    if cases_path is not None:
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
    with fresh_dir(dest) as out:
        write(out / "tasks.json", roles)
        if cases:
            plan = export(out, cases, run_id)
            spec["plan_digest"] = snapshot(out, plan)
        write(out / "project.json", spec)
    return spec


def snapshot(root, plan):
    paths = ["public", "control/harbor", "control/tests", "control/polar_templates"]
    return digest([plan, *(tree_hash(root / name) for name in paths)])


def load_plan(root):
    spec = read(root / "project.json")
    require(spec["phase"] == "AWAITING_REVIEW", "select a domain or supply pairs first")
    plan = read(root / "control/plan.json")
    require(snapshot(root, plan) == spec["plan_digest"], "changed plan or task files")
    require(sum(p["repeats"] for p in plan) == spec["planned_sessions"] <= spec["session_cap"],
            "invalid budget")
    return spec, plan


def mock_rows(root, rule="previous"):
    spec, plan = load_plan(root)
    require(spec["domain"] == "temporal", "mock uses the temporal domain only")
    for p in plan:
        inputs = {f.stem: read(f) for f in (root/"public"/p["task"]/"inputs").glob("*.json")}
        key = read(root/"control/tests"/p["task"]/"key.json")
        prediction = solve(inputs, "previous" if rule == "mixed" else rule)
        reward = int(prediction == key)
        for i in range(1, p["repeats"] + 1):
            yield dict(task=p["task"], repeat=i, session_id=f'{p["task"]}-{i}',
                       source="simulation", harness="pi", policy="rule-" + rule,
                       version="simulated", reward=1 if rule == "mixed" and i == 1 else reward, verified=True)


def diagnose(spec, plan, rows):
    """One session counts once irrespective of its number of traces."""
    expected = {(p["task"], i): p for p in plan for i in range(1, p["repeats"] + 1)}
    profiles, sessions, seen = set(), set(), set()
    scores = {}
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
        r = row.get("reward")
        if (row.get("verified") is True and type(r) in (int, float) and r in (0, 1)
                and all(isinstance(x, str) and x.strip() for x in profile)):
            scores[key] = int(r)
    require(len(profiles) <= 1, "mixed runs, policies or harness versions")
    result = dict(run_id=spec["run_id"], plan_digest=spec["plan_digest"],
                  planned=len(expected), valid=len(scores), missing=len(expected)-len(seen),
                  invalid=len(seen)-len(scores), training_authorized=False)
    if len(scores) != len(expected):
        return dict(result, decision="REPAIR_EVIDENCE")
    source, policy, harness, version = profiles.pop()
    require(harness == "pi" and source in {"lrm_eval", "simulation", "polar"}, "unexpected source")
    families = defaultdict(list)
    for p in plan:
        families[(p["cell"], p["family"])].append(p)
    cells = defaultdict(Counter)
    for (cell, _), (a, b) in families.items():
        counts = cells[cell]
        counts["families"] += 1
        failed = False
        for member in (a, b):
            n = member["repeats"]
            wins = sum(scores[member["task"], i] for i in range(1, n+1))
            counts["passes"] += wins
            counts["attempts"] += n
            counts["mixed" if 0 < wins < n else "all_pass" if wins else "all_fail"] += 1
            failed |= wins < n
        counts["failing_families"] += int(failed)
        counts["paired_attempts"] += a["repeats"]
        counts["both_pass"] += sum(scores[a["task"], i] * scores[b["task"], i]
                                   for i in range(1, a["repeats"] + 1))
    weakest = min(sorted(cells), key=lambda c: cells[c]["both_pass"]/cells[c]["paired_attempts"])
    c = cells[weakest]
    if not c["failing_families"]:
        decision = "CHECK_SATURATION"
    elif c["failing_families"] < 2:
        decision = "COLLECT_MORE_FAMILIES"
    elif c["mixed"] == 0:
        decision = "REVIEW_SOLVABILITY"
    else:
        decision = "REVIEW_TRAINING_HYPOTHESIS"
    return dict(result, source=source, policy=policy, harness=harness, version=version,
                passed=sum(scores.values()), cells=dict(cells), target=weakest, decision=decision)


def propose(root, rows, dest, *, pairs=6):
    """Produce evidence for human review. Never reuse screening rollouts in GRPO."""
    spec, plan = load_plan(root)
    report = diagnose(spec, plan, rows)
    with fresh_dir(dest) as out:
        if (spec["domain"] == "temporal" and report["decision"] in
                {"REVIEW_TRAINING_HYPOTHESIS", "REVIEW_SOLVABILITY", "COLLECT_MORE_FAMILIES"}):
            target = report["target"]
            seed = digest([spec["seed"], spec["run_id"], spec["plan_digest"], target])
            # Even a probe-only round uses new event IDs. No control sees the paired events.
            approved_for_review = report["decision"] == "REVIEW_TRAINING_HYPOTHESIS"
            arms = {"b": temporal(seed + "b", pairs=pairs, target=target)}
            if approved_for_review:
                arms["a"] = temporal(seed + "a", pairs=2*pairs, target=target, paired=False)
            known = {p["family"] for p in plan}
            report["arm_digests"] = {}
            report["lrm_datasets"] = {}
            for name, items in arms.items():
                groups = {item.family for item in items}
                require(not groups & known, "family leakage")
                known |= groups
                folder = name if approved_for_review else "probe"
                name = f'{spec["run_id"][:34]}-{digest([x.task for x in items])[:12]}-{folder}'
                report["lrm_datasets"][folder] = name + "-train"
                export(out / folder, items, name, screening=False)
                report["arm_digests"][folder] = tree_hash(out / folder / "control/harbor")
            report["proposal"] = "equal_size_ab" if approved_for_review else "probe_only"
            report["tasks_per_pack"] = pairs*2
        # Preserve a parent reference, without copying historical task records.
        report["source_domain"] = spec["domain"]
        write(out / "diagnosis.json", report)
    return report
