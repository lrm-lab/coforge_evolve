"""Plan a fixed-size intervention and materialize matched training arms."""

from collections import defaultdict
from math import ceil
import random
import re

from .domains import Case, digest, require, temporal, validate
from .pack import read
from .ops import check_training_pool

TRAIN = "REVIEW_TRAINING_HYPOTHESIS"
STABLE = "CHECK_SATURATION"


def _regressed(cell):
    change = cell.get("change", {})
    return change.get("worsened_families", 0) >= 2 and change["delta_pp"] < 0


def allocation(cells, pairs, replace):
    """Move whole pairs. Preserve coverage and never turn a probe into training."""
    require(type(pairs) is int and 1 <= pairs <= 1000, "pairs out of range")
    if replace is None:
        replace = ceil(pairs / 10)
    require(type(replace) is int and 0 < replace <= pairs, "invalid replacement budget")
    # Cells without enough independent evidence stay on the probe list.
    eligible = sorted(k for k, c in cells.items()
                      if c["families"] >= 2 and c["decision"] in (TRAIN, STABLE))
    actionable = [k for k in eligible if cells[k]["decision"] == TRAIN]
    if not actionable:
        return {"hold": "NO_TRAINABLE_CELL"}
    if pairs < len(eligible):
        return {"hold": "INSUFFICIENT_PAIR_BUDGET"}
    target = min(actionable, key=lambda k: (not _regressed(cells[k]), cells[k]["pair_rate"], k))
    # Both arms draw prefixes of the same shuffled lists. Only moved pairs differ.
    a = {k: pairs // len(eligible) + int(i < pairs % len(eligible)) for i, k in enumerate(eligible)}
    b = a.copy()
    donors = [k for k in eligible if k != target and not _regressed(cells[k])
              and cells[k]["pair_rate"] > cells[target]["pair_rate"]]
    for _ in range(replace):
        candidates = [k for k in donors if b[k] > 1]
        if not candidates:
            break
        donor = max(candidates, key=lambda k: (cells[k]["pair_rate"], b[k]))
        b[donor] -= 1
        b[target] += 1
    moved = b[target] - a[target]
    if not moved:
        return {"hold": "NO_SAFE_REALLOCATION"}
    return dict(target=target, reason="regression" if _regressed(cells[target]) else "weakness",
                a=a, b=b, replace_cap=replace, moved_pairs=moved)


def development_inputs(plan):
    """Require the input-only identities committed by the original screening plan."""
    hashes = [p.get("inputs_digest") for p in plan]
    require(hashes and all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            and len(set(hashes)) == len(hashes),
            "missing, duplicate or invalid inputs_digest. Re-export the development pack")
    return set(hashes)


def _pool(path, plan, screening=None):
    data = read(path)
    cases = (check_training_pool(data, plan, screening) if screening is not None
             else validate([Case(**r) for r in data]))
    # Inspect the entire pool before sampling, even cells that get zero allocation.
    seen = development_inputs(plan)
    require(not {p["family"] for p in plan}.intersection(c.family for c in cases)
            and not {p["task"] for p in plan}.intersection(c.task for c in cases)
            and seen.isdisjoint(c.inputs_digest for c in cases),
            "training pool overlaps development families, prompts or inputs")
    groups = defaultdict(list)
    for case in cases:
        groups[case.family].append(case)
    return list(groups.values())


def materialize(recipe, seed, plan, pool=None, *, screening=None):
    """Select nested, intact families from a disjoint training source."""
    sources = defaultdict(list)
    if pool is not None:
        for group in _pool(pool, plan, screening):
            sources[group[0].cell].append(group)
    arms = {"a": [], "b": []}
    for cell in sorted(recipe["a"]):
        needed = max(recipe["a"][cell], recipe["b"][cell])
        if pool is None:
            cases = temporal(digest([seed, cell]), target=cell, pairs=needed)
            groups = [cases[i:i+2] for i in range(0, len(cases), 2)]
        else:
            groups = sorted(sources[cell], key=lambda g: g[0].family)
            require(len(groups) >= needed, f"need {needed} independent training pairs in {cell}")
        random.Random(digest([seed, cell, "draw"])).shuffle(groups)
        for name, items in arms.items():
            for group in groups[:recipe[name][cell]]:
                items.extend(group)
    for items in arms.values():
        validate(items)
    return arms
