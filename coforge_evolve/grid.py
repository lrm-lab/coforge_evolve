"""Cross-split recovery checks. Run on the independent reviewer's machine."""
from collections import Counter, defaultdict
import json

from .domains import digest, require
from .feedback import is_simulation, load_trial
from .ops import CELLS, perturb, profile
from .pack import persist_once, read
from .workflow import load_plan


def with_evidence(rows, path, plan):
    """Join trusted verifier files to sessions without reading model self-reports."""
    keys = {entry["task"]: entry["key_sha256"] for entry in plan}
    records = {}
    if path.is_dir():
        for result_path in path.glob("*/result.json"):
            result = read(result_path)
            evidence = result_path.parent / "verifier/evidence.json"
            if not evidence.is_file():
                continue
            sid = result["id"]
            require(sid and sid not in records, "duplicate Harbor verifier evidence")
            record = read(evidence)
            rewards = (result.get("verifier_result") or {}).get("rewards") or {}
            reward = rewards.get("reward")
            if (result.get("exception_info") or result.get("reward_valid") is False
                    or type(reward) not in (int, float)
                    or reward != record.get("reward")):
                record = None
            records[sid] = dict(record, session_id=sid, task=result["task_name"]) if record else None
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                sid = item["session_id"]
                require(sid and sid not in records, "duplicate verifier evidence")
                records[sid] = item
    for row in rows:
        sid = row["session_id"]
        item = records.pop(sid, None)
        valid = bool(item and item["task"] == row["task"]
                     and item["key_sha256"] == keys[row["task"]]
                     and type(item["reward"]) is int and item["reward"] == row["reward"]
                     and type(item["severe"]) is bool and not (item["severe"] and item["reward"]))
        yield dict(row, verified=valid and row["verified"], severe=valid and item["severe"])
    require(not records, "unmatched verifier evidence")


def report_for(root, folder):
    spec, plan = load_plan(root)
    report = read(folder / "diagnosis.json")
    require(report["plan_digest"] == spec["plan_digest"] and report["run_id"] == spec["run_id"],
            "diagnosis belongs to a different pack")
    trial = load_trial(folder, report)
    require(set(trial["wins"]) == {row["task"] for row in plan}, "incomplete trial")
    return report, trial


def invariance(base, variant, before, after):
    a, first = load_plan(base)
    b, second = load_plan(variant)
    require(a["domain"] == b["domain"] == "ops" and a["split"] == b["split"] == "dev"
            and not a["variant"] and b["variant"], "need original and perturbed development packs")
    left, old = report_for(base, before)
    right, new = report_for(variant, after)
    require(profile(left) == profile(right), "different evaluation settings")
    require(set(old["session_hashes"]).isdisjoint(new["session_hashes"]), "reused sessions")
    def index(plan, trial):
        return {(p["family"], p["cell"], p["event"], p["key_sha256"]): trial["wins"][p["task"]]
                for p in plan}
    x, y = index(first, old), index(second, new)
    original = {p["family"]: {} for p in first}
    for p in first:
        snapshot = read(base / "control/tests" / p["task"] / "snapshot.json")
        instruction = (base / "public" / p["task"] / "instruction.md").read_bytes()
        original[p["family"]][p["key_sha256"]] = (digest(perturb(snapshot)), instruction)
    for p in second:
        instruction = (variant / "public" / p["task"] / "instruction.md").read_bytes()
        require(original.get(p["family"], {}).get(p["key_sha256"]) == (p["inputs_digest"], instruction),
                "unexpected changes beyond the approved perturbation")
    require(all(p["task"] not in old["wins"] for p in second), "unchanged perturbation")
    require(x.keys() == y.keys() and len(x) == len(first) == len(second), "incompatible variants")
    changes = {}
    for cell in CELLS:
        diffs = [y[k]-x[k] for k in x if k[1] == cell]
        if diffs:
            changes[cell] = dict(tasks=len(diffs), changed_counts=sum(d != 0 for d in diffs),
                                 delta_pp=25*sum(diffs)/len(diffs))
    return changes


def grid(dev, train, blind, *, screening=None, pool_out=None, blind_trials=None, target=None):
    counts = {cell: {} for cell in CELLS}
    seen = defaultdict(set)
    plans = {}
    for name, root in (("dev", dev), ("train", train), ("blind", blind)):
        spec, plan = load_plan(root, allow_blind=True)
        require(spec["domain"] == "ops" and spec["split"] == name and not spec["variant"],
                f"expected original {name} pack")
        for field in ("family", "event", "inputs_digest", "task"):
            values = {p[field] for p in plan}
            require(seen[field].isdisjoint(values), f"cross-split {field} overlap")
            seen[field].update(values)
        families = Counter(p["cell"] for p in plan)
        for cell in counts:
            counts[cell][name] = families[cell] // 2
        plans[name] = plan
    missing = [cell for cell, row in counts.items() if not all(row.values())]
    result = dict(families=counts, missing_cells=missing, training_authorized=False)
    require(bool(screening) == bool(pool_out) and bool(blind_trials) == bool(target),
            "pair --screening with --pool-out and --blind-trials with --target")
    if pool_out or blind_trials:
        require(not missing, "incomplete coverage")
    if blind_trials:
        require(target in CELLS, "choose the target cell for blind evaluation")
        trials = [dict(panel="target" if p["cell"] == target else "regression", family=p["family"],
                       task=p["task"], repeat=i) for p in plans["blind"] for i in range(1, 5)]
        persist_once(blind_trials, trials)
        require(read(blind_trials) == trials, "existing blind plan differs")
    if pool_out:
        report, trial = report_for(train, screening)
        require(not is_simulation(report), "simulated sessions cannot supply training tasks")
        require(report.get("severe") == 0 and report.get("proposal") == "screen_only",
                "review severe recovery events before publishing the pool")
        lanes = trial["lanes"]
        groups = defaultdict(list)
        for row, case in zip(plans["train"], read(train / "control/cases.json"), strict=True):
            groups[row["family"]].append((lanes[row["task"]], case))
        selected = [case for pair in groups.values() if all(lane == "grpo" for lane, _ in pair)
                    for _, case in pair]
        require(selected, "no intact mixed-outcome training pairs")
        pool = dict(split="train", dev_digest=digest(plans["dev"]), cases=selected,
                    cases_digest=digest(selected), trial_digest=report["trial_digest"],
                    profile=profile(report), session_hashes=trial["session_hashes"],
                    blind_events=sorted({p["event"] for p in plans["blind"]}))
        persist_once(pool_out, pool)
        require(read(pool_out) == pool, "existing pool differs")
        result["eligible_pairs"] = len(selected) // 2
    return result


def check_controls(root, oracle, nop):
    """Require a full native Harbor run in both directions before accepting a pack."""
    spec, plan = load_plan(root)
    require(spec["domain"] == "ops", "expected a recovery pack")
    tasks = {p["task"] for p in plan}
    checksums = {}
    sessions = set()
    for path, agent, reward in ((oracle, "oracle", 1), (nop, "nop", 0)):
        rows = []
        for result_path in path.glob("*/result.json"):
            trial = read(result_path)
            task, sid = trial["task_name"], trial["id"]
            checksum = trial.get("task_checksum")
            require(task in tasks and sid and sid not in sessions and trial.get("finished_at")
                    and trial.get("reward_valid") is True and trial["agent_info"]["name"] == agent,
                    "unexpected or unfinished Harbor control")
            require(checksum and checksums.setdefault(task, checksum) == checksum,
                    "different Harbor task checksums")
            sessions.add(sid)
            rows.append(dict(session_id=sid, task=task, reward=reward, verified=True))
        require(len(rows) == len(tasks) and {r["task"] for r in rows} == tasks,
                f"incomplete or duplicate {agent} controls")
        verified = list(with_evidence(rows, path, plan))
        require(all(r["verified"] and not r["severe"] for r in verified), f"failed {agent} control")
    return dict(tasks=len(tasks), controls=len(sessions), oracle_passed=len(tasks), nop_passed=0,
                training_authorized=False)
