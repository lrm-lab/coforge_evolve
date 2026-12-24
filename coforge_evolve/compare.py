"""Independent evaluation of a precommitted, matched M0/A/B experiment."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

ARMS = ("M0", "A", "B")
PANELS = ("target", "regression")
DRAWS = 5000
MIN_TARGET_PP = 5
REGRESSION_FLOOR_PP = -2


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def _fields(obj, names):
    _require(isinstance(obj, dict) and obj.keys() == set(names.split()),
             "missing or unexpected fields; see docs/compare.md")


def _id(value):
    return isinstance(value, str) and value and value.strip() == value


def _natural(value):
    return type(value) is int and value >= 0


def _plan(plan):
    _fields(plan, "schema_version run_id data_source seeds training_budget_tokens arms trials")
    _require(type(plan["schema_version"]) is int and plan["schema_version"] == 1
             and _id(plan["run_id"]) and plan["data_source"] == "blind",
             "expected a v1 blind plan with run_id")
    seeds = plan["seeds"]
    _require(isinstance(seeds, list) and seeds and all(map(_natural, seeds))
             and len(set(seeds)) == len(seeds), "invalid or duplicate training seed")
    budget = plan["training_budget_tokens"]
    _require(_natural(budget) and budget > 0, "expected positive integer token budget")
    arms = plan["arms"]
    _fields(arms, "M0 A B")
    ids = [arms["M0"]]
    for arm in ("A", "B"):
        _require(isinstance(arms[arm], dict) and arms[arm].keys() == {str(s) for s in seeds},
                 "expected one checkpoint per training seed")
        ids.extend(arms[arm].values())
    _require(all(map(_id, ids)) and len(set(ids)) == len(ids), "invalid or reused checkpoint")

    slots, owners, scope = {}, {}, {}
    _require(isinstance(plan["trials"], list), "expected a list of trials")
    for row in plan["trials"]:
        _fields(row, "panel family task repeat")
        panel, family, task, repeat = (row[k] for k in ("panel", "family", "task", "repeat"))
        _require(panel in PANELS and _id(family) and _id(task) and _natural(repeat),
                 "invalid planned trial")
        _require(owners.setdefault(family, panel) == panel, "family shared across panels")
        _require(scope.setdefault(task, family) == family, "ambiguous task")
        _require((task, repeat) not in slots, "duplicate planned trial")
        slots[task, repeat] = (panel, family)
    _require(set(owners.values()) == set(PANELS), "both panels required")
    return slots


def _read(plan, digest, slots, results_path):
    scores = {}
    severe = Counter()
    counts = Counter(panel for panel, _ in slots.values())
    coverage = {p: {a: dict(planned=counts[p] * len(plan["seeds"]), valid=0, invalid=0)
                    for a in ARMS} for p in PANELS}
    stream_hash = hashlib.sha256()
    with Path(results_path).open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            stream_hash.update(raw)
            row = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
            _fields(row, "plan_sha256 source seed arm model task repeat outcome severe train_tokens")
            _require(row["source"] == "blind" and row["plan_sha256"] == digest,
                     f"line {line}: wrong source or plan")
            seed, arm = row["seed"], row["arm"]
            task, repeat = row["task"], row["repeat"]
            _require(_natural(seed) and seed in plan["seeds"] and arm in ARMS
                     and _id(task) and _natural(repeat) and (task, repeat) in slots,
                     f"line {line}: unplanned result")
            key = (seed, task, repeat, arm)
            _require(key not in scores, f"line {line}: duplicate result")
            model = plan["arms"][arm]
            tokens = 0 if arm == "M0" else plan["training_budget_tokens"]
            _require(row["model"] == (model if arm == "M0" else model[str(seed)])
                     and _natural(row["train_tokens"]) and row["train_tokens"] == tokens,
                     f"line {line}: wrong checkpoint or token budget")
            value = row["outcome"]
            _require((value == "invalid" or (_natural(value) and value <= 1))
                     and type(row["severe"]) is bool, f"line {line}: invalid score or severity")
            scores[key] = value
            severe[arm] += int(row["severe"])
            panel, _ = slots[task, repeat]
            coverage[panel][arm]["invalid" if value == "invalid" else "valid"] += 1
    for panel in coverage.values():
        for c in panel.values():
            c["missing"] = c["planned"] - c["valid"] - c["invalid"]
    return scores, coverage, dict(severe), stream_hash.hexdigest()


def _family_scores(slots, scores, seeds, panel):
    # Keep exact fractions until the bootstrap. Equal weight per task within family,
    # irrespective of repeat count. Seeds share the same held-out families.
    tasks = defaultdict(lambda: defaultdict(list))
    for (task, repeat), (p, family) in slots.items():
        if p == panel:
            tasks[family][task].append(repeat)
    rows = {}
    for seed in seeds:
        rows[seed] = {}
        for arm in ARMS:
            rows[seed][arm] = [
                mean(Fraction(sum(scores[seed, task, i, arm] for i in reps), len(reps))
                     for task, reps in tasks[family].items())
                for family in sorted(tasks)
            ]
    return rows


def _effect(rows, baseline):
    per_seed = [[100 * (b - ref) for b, ref in zip(r["B"], r[baseline])] for r in rows.values()]
    diffs = [mean(group) for group in zip(*per_seed)]
    seed_means = [mean(line) for line in per_seed]
    changed = sum(x != 0 for x in diffs)
    interval = None
    if len(diffs) >= 30 and changed >= 10 and len(set(diffs)) > 1:
        # Resample matched differences, never individual rows or repeated seeds.
        rng = random.Random(42)
        values = sorted(map(float, diffs))
        draws = sorted(math.fsum(rng.choices(values, k=len(values))) / len(values)
                       for _ in range(DRAWS))
        interval = [draws[DRAWS // 40 - 1], draws[39 * DRAWS // 40 - 1]]
    return {"delta_pp": float(mean(diffs)), "changed_families": changed, "ci95_pp": interval,
            "min_seed_delta_pp": float(min(seed_means))}


def _decision(target, strategy, regression, n_seeds):
    if regression["min_seed_delta_pp"] <= REGRESSION_FLOOR_PP:
        return "BLOCK_REGRESSION"
    effects = (target, strategy, regression)
    if n_seeds < 2 or any(d["ci95_pp"] is None for d in effects):
        return "INSUFFICIENT_EVIDENCE"
    if target["delta_pp"] < MIN_TARGET_PP or strategy["delta_pp"] <= 0:
        return "NO_UPLIFT"
    if (regression["ci95_pp"][0] <= REGRESSION_FLOOR_PP or
            any(d["ci95_pp"][0] <= 0 or d["min_seed_delta_pp"] <= 0
                for d in (target, strategy))):
        return "INSUFFICIENT_EVIDENCE"
    return "REVIEW_CANDIDATE"


def compare(plan_path, results_path, *, plan_sha256):
    """Return an aggregate review report. Store the expected digest before evaluation."""
    raw = Path(plan_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(plan_sha256 == digest, "plan differs from frozen digest")
    plan = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    slots = _plan(plan)
    scores, coverage, severe, result_digest = _read(plan, digest, slots, results_path)
    seeds = plan["seeds"]
    report = dict(plan_sha256=digest, results_sha256=result_digest, coverage=coverage,
                  seed_count=len(seeds), severe=severe, memory_candidate=None)
    if severe.get("B", 0):
        return dict(report, status="BLOCK_REGRESSION")
    if any(c["valid"] != c["planned"] for p in coverage.values() for c in p.values()):
        return dict(report, status="BLOCK_INCOMPLETE")

    panels = report["panels"] = {}
    for panel in PANELS:
        rows = _family_scores(slots, scores, seeds, panel)
        panels[panel] = {
            "families": len(rows[seeds[0]]["B"]),
            "family_macro_pct": {a: float(100 * mean(mean(r[a]) for r in rows.values()))
                                 for a in ARMS},
            "B-M0": _effect(rows, "M0"),
        }
        if panel == "target":
            panels[panel]["B-A"] = _effect(rows, "A")
    target = panels["target"]["B-M0"]
    strategy = panels["target"]["B-A"]
    regression = panels["regression"]["B-M0"]
    status = _decision(target, strategy, regression, len(seeds))
    report["status"] = status
    if status == "REVIEW_CANDIDATE":
        # Allowlist aggregates only. Neither training content nor free-form identifiers
        # are safe to copy into a shared memory store.
        report["memory_candidate"] = {
            "state": "pending_human_review",
            "evidence_ref": hashlib.sha256((digest + result_digest).encode("ascii")).hexdigest(),
            "seed_count": len(seeds),
            "training_budget_tokens": plan["training_budget_tokens"],
            "families": {p: panels[p]["families"] for p in PANELS},
            "target_B-M0": target, "target_B-A": strategy, "regression_B-M0": regression,
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("results")
    parser.add_argument("--plan-sha256", required=True, help="externally frozen plan SHA-256")
    args = parser.parse_args(argv)
    try:
        report = compare(args.plan, args.results, plan_sha256=args.plan_sha256)
    except (UnicodeError, OSError, RecursionError):
        parser.error("cannot read input as UTF-8 JSON")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "REVIEW_CANDIDATE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
