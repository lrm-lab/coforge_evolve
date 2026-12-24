"""Comparable development trials and family-level diagnostics, isolated from blind tests."""

from collections import Counter, defaultdict

from .domains import digest, require
from .pack import read


def load_trial(folder, report):
    """Check both directions of the link before using a prior result."""
    trial = read(folder / "control/trial.json")
    summary = {k: v for k, v in report.items() if k != "trial_digest"}
    require(trial["schema"] == 1 and trial["kind"] == "development"
            and digest(trial) == report["trial_digest"]
            and digest(summary) == trial["summary_digest"],
            "changed development trial or summary")
    return trial


def development_trial(spec, plan, report, wins, sessions, parent, protocol):
    # run_id affects deployment paths. The frozen questions, answers, scorer and
    # harness must still match across separately budgeted development batches.
    cohort = digest([protocol, spec["goal"], spec["domain"], sorted(plan, key=lambda p: p["task"]),
                     report["source"], report["harness"], report["version"]])
    trial = dict(schema=1, kind="development", run_id=spec["run_id"], cohort=cohort,
                 source=report["source"], policy=report["policy"], harness=report["harness"],
                 version=report["version"], plan_digest=spec["plan_digest"],
                 session_hashes=sorted(digest(s) for s in sessions), wins=wins, parent=None, depth=0)
    if parent is None:
        return trial, None

    summary = read(parent / "diagnosis.json")
    previous = load_trial(parent, summary)
    require(previous["cohort"] == cohort and previous["source"] == report["source"],
            "incompatible parent development trial")
    require(set(previous["wins"]) == set(wins)
            and all(type(previous["wins"][p["task"]]) is int
                    and 0 <= previous["wins"][p["task"]] <= p["repeats"] for p in plan),
            "invalid parent win counts")
    if report["source"] != "simulation":
        require(set(previous["session_hashes"]).isdisjoint(trial["session_hashes"]),
                "reused sessions cannot be evaluated as a new trial")
    trial.update(parent=summary["trial_digest"], depth=previous["depth"] + 1)
    return trial, previous


def _action(c):
    if not c["failing_families"]:
        return "CHECK_SATURATION"
    if c["failing_families"] < 2:
        return "COLLECT_MORE_FAMILIES"
    if not c["mixed"]:
        return "REVIEW_SOLVABILITY"
    return "REVIEW_TRAINING_HYPOTHESIS"


def _summary(pairs, wins, previous):
    c = Counter(families=len(pairs), failing_families=0, mixed=0, all_pass=0, all_fail=0)
    rates, old_rates = [], []
    for a, b in pairs:
        x, y = wins[a["task"]], wins[b["task"]]
        n, m = a["repeats"], b["repeats"]
        # Sessions have no common random seed. Integrate over all pairings,
        # then weight independent families equally, not n*m times.
        rates.append((x * y) / (n * m))
        c["both_pass"] += x * y
        c["paired_attempts"] += n * m
        c["passes"] += x + y
        c["attempts"] += n + m
        c["failing_families"] += int(x < n or y < m)
        for k, attempts in ((x, n), (y, m)):
            c["all_pass" if k == attempts else "all_fail" if not k else "mixed"] += 1
        if previous:
            old = previous["wins"]
            old_rates.append((old[a["task"]] * old[b["task"]]) / (n * m))
    result = dict(c, pair_rate=sum(rates) / len(rates), decision=_action(c))
    if previous:
        result["change"] = {
            "delta_pp": 100 * (result["pair_rate"] - sum(old_rates) / len(old_rates)),
            "improved_families": sum(r > p for r, p in zip(rates, old_rates)),
            "worsened_families": sum(r < p for r, p in zip(rates, old_rates)),
        }
    return result


def analyze(plan, wins, previous):
    families = defaultdict(list)
    for p in plan:
        families[p["family"]].append(p)
    groups, slices = defaultdict(list), defaultdict(list)
    for pair in families.values():
        a, _ = pair
        groups[a["cell"]].append(pair)
        for axis, value in a.get("tags", {}).items():
            slices[a["cell"], axis, value].append(pair)
    cells = {cell: _summary(pairs, wins, previous) for cell, pairs in sorted(groups.items())}
    details = [dict(cell=cell, axis=axis, value=value, **_summary(pairs, wins, previous))
               for (cell, axis, value), pairs in sorted(slices.items())]
    return cells, details
