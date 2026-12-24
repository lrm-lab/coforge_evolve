"""Comparable development trials and family-level diagnostics, isolated from blind tests."""

from collections import Counter, defaultdict

from .domains import digest, require
from .pack import read


PAIR_METRIC = "independent_product_v1"


def is_simulation(report):
    """A live source label cannot override an explicitly simulated version."""
    return (report.get("source") == "simulation"
            or str(report.get("version", "")).strip().casefold() == "simulated")


def load_trial(folder, report):
    """Check both directions of the link before using a prior result."""
    trial = read(folder / "control/trial.json")
    summary = {k: v for k, v in report.items() if k != "trial_digest"}
    require(trial["schema"] == 2 and trial["kind"] == "development"
            and digest(trial) == report["trial_digest"]
            and digest(summary) == trial["summary_digest"],
            "changed development trial or summary")
    require(report["pair_metric"] == PAIR_METRIC and
            all(report[key] == trial[key] for key in ("run_id", "source", "policy", "harness",
                                                       "version", "plan_digest", "checkpoint_digest",
                                                       "protocol_digest", "depth"))
            and report.get("parent_digest") == trial["parent"], "inconsistent development trial")
    return trial


def development_trial(spec, plan, report, wins, sessions, parent, protocol):
    # run_id affects deployment paths. The frozen questions, answers, scorer and
    # harness must still match across separately budgeted development batches.
    cohort = digest([PAIR_METRIC, protocol, report["protocol_digest"], spec["goal"], spec["domain"], sorted(plan, key=lambda p: p["task"]),
                     report["source"], report["harness"], report["version"]])
    trial = dict(schema=2, kind="development", run_id=spec["run_id"], cohort=cohort,
                 source=report["source"], policy=report["policy"], harness=report["harness"],
                 version=report["version"], plan_digest=spec["plan_digest"],
                 protocol_digest=report["protocol_digest"],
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


def signal(c):
    if not c["failing_families"]:
        return "CHECK_SATURATION"
    if c["failing_families"] < 2:
        return "COLLECT_MORE_FAMILIES"
    if not c["mixed"]:
        return "REVIEW_SOLVABILITY"
    return "REVIEW_TRAINING_HYPOTHESIS"


def summarize_histogram(bins):
    """Anonymous [wins on one task, wins on the other, family count] bins.

    There are at most 15 bins. Each family consumes eight sessions. The 16
    cross-products describe the independent-draw estimate, not the sample size.
    """
    require(isinstance(bins, list) and 0 < len(bins) <= 15, "invalid pair histogram")
    c = Counter(families=0, failing_families=0, mixed=0, all_pass=0, all_fail=0)
    last = (-1, -1)
    for row in bins:
        require(isinstance(row, list) and len(row) == 3 and all(type(v) is int for v in row),
                "invalid histogram entry")
        x, y, count = row
        require(0 <= x <= y <= 4 and last < (x, y) and 0 < count <= 12_500, "invalid family counts")
        last = (x, y)
        c["families"] += count
        c["failing_families"] += count * (x < 4)
        c["both_pass"] += count * x * y
        c["passes"] += count * (x + y)
        for k in (x, y):
            c["all_pass" if k == 4 else "all_fail" if not k else "mixed"] += count
    n = c["families"]
    return dict(c, attempts=8*n, paired_attempts=16*n, pair_rate=c["both_pass"] / (16*n),
                decision=signal(c), pair_histogram=bins)


def _summary(pairs, wins, previous):
    bins = Counter()
    prior_wins = improved = worsened = 0
    for a, b in pairs:
        require(a["repeats"] == b["repeats"] == 4, "expected four attempts per task")
        x, y = wins[a["task"]], wins[b["task"]]
        bins[min(x, y), max(x, y)] += 1
        if previous:
            old = previous["wins"]
            before = old[a["task"]] * old[b["task"]]
            prior_wins += before
            improved += x*y > before
            worsened += x*y < before
    result = summarize_histogram([[x, y, n] for (x, y), n in sorted(bins.items())])
    if previous:
        result["change"] = {
            "delta_pp": 100 * (result["both_pass"] - prior_wins) / result["paired_attempts"],
            "improved_families": improved,
            "worsened_families": worsened,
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
