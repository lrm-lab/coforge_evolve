"""Domain contract and a reproducible, synthetic historical-record exercise."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
import hashlib
import json
import random
import re


def digest(obj):
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def slug(text):
    require(isinstance(text, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", text),
            "use lowercase letters, digits and dashes for identifiers")
    return text


@dataclass(frozen=True)
class Case:
    family: str
    cell: str
    instruction: str
    inputs: dict
    expected: dict
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def task(self):
        return "case-" + digest([self.instruction, self.inputs])[:16]

    @property
    def inputs_digest(self):
        """Stable across instruction rewrites, relabeling and JSON object key order."""
        return digest(self.inputs)


def validate(cases):
    """Require complete pairs, no duplicate prompts and an observable target flip."""
    families = defaultdict(list)
    require(bool(cases), "empty batch")
    for c in cases:
        slug(c.cell)
        slug(c.family)
        require(isinstance(c.instruction, str) and c.instruction.strip(), "missing instruction")
        require(isinstance(c.inputs, dict) and c.inputs, "missing inputs")
        for key in c.inputs:
            slug(key)
        require(isinstance(c.expected, dict) and c.expected, "expected a JSON object")
        require(isinstance(c.tags, dict) and len(c.tags) <= 32, "expected up to 32 family tags")
        for axis, value in c.tags.items():
            slug(axis)
            slug(value)
        digest(c.expected)
        families[c.family].append(c)
    require(len({c.task for c in cases}) == len(cases), "duplicate public task")
    # Rephrasing an existing example cannot create an independent family.
    require(len({c.inputs_digest for c in cases}) == len(cases), "duplicate public inputs")
    for group in families.values():
        require(len(group) == 2, "each family needs one complete contrast pair")
        a, b = group
        require(a.cell == b.cell and a.instruction == b.instruction, "unmatched pair")
        require(a.tags == b.tags, "pair must share the same tags")
        require(digest(a.expected) != digest(b.expected), "pair has no answer change")
    return cases


INSTRUCTION = (
    "Read /app/inputs/case.json, assignments.json and directory.json. "
    "Find the contact for the requested item on the filing date. "
    "Use the latest assignment effective on or before that date. "
    "Write /app/answer.json as a JSON object with contact (the desk ID) "
    "and evidence (the assignment ID and directory entry ID, sorted as strings)."
)


def solve(inputs, rule="reference"):
    event = inputs["case"]
    choices = sorted((a for a in inputs["assignments"] if a["item"] == event["item"]),
                     key=lambda a: a["effective"])
    d = date.fromisoformat(event["date"])
    newest = date.fromisoformat(choices[-1]["effective"])
    if rule == "fixed":
        d = date(2025, 6, 10)
    if rule == "previous":
        pick = choices[0] if (newest - d).days == 1 else choices[-1]
    elif rule == "latest":
        pick = choices[-1]
    elif rule in {"fixed", "reference"}:
        pick = [c for c in choices if date.fromisoformat(c["effective"]) <= d][-1]
    else:
        raise ValueError("unknown probe")
    row, = [r for r in inputs["directory"] if r["provider"] == pick["provider"]]
    return {"contact": row["contact"], "evidence": sorted([pick["id"], row["id"]])}


def temporal(seed=42, *, pairs=6, target=None, paired=True):
    """Generate cases by construction. The separate solver uses only public fields."""
    cells = ["effective", "boundary", "distance"]
    require(target is None or target in cells, "unknown temporal cell")
    require(type(pairs) is int and 1 <= pairs <= 1000, "pairs out of range")
    rng = random.Random(seed)

    def identifier(prefix):
        return f"{prefix}-{rng.getrandbits(64):016x}"

    result = []
    controls = []
    for index in range(pairs):
        cell = target or cells[index % len(cells)]
        family = identifier("event")
        anchor = date(2024, 1, 1) + timedelta(days=rng.randrange(340))
        gap = 2 if target is None else rng.randrange(2, 46)
        focus = identifier("item")
        records = [
            {"id": identifier("a"), "item": focus if i < 2 else identifier("item"),
             "provider": identifier("provider"), "effective": "2023-01-01"}
            for i in range(4)
        ]
        directory = [{"id": identifier("entry"), "provider": a["provider"],
                      "contact": identifier("desk")} for a in records]
        order = list(range(4))
        rng.shuffle(order)
        visible = list(directory)
        rng.shuffle(visible)
        for new in rng.sample([0, 1], 2):
            day = anchor + timedelta(days=gap if new else -gap)
            cutoff = anchor
            if cell == "effective":
                day = date(2025, 6, 10)
                cutoff = day + timedelta(days=-1 if new else 1)
            elif cell == "boundary":
                day = anchor + timedelta(days=new - 1)
            assignments = [dict(records[i]) for i in order]
            assignments[order.index(1)]["effective"] = cutoff.isoformat()
            inputs = {"case": {"item": focus, "date": day.isoformat()},
                      "assignments": assignments, "directory": visible}
            expected = {"contact": directory[new]["contact"],
                        "evidence": sorted([records[new]["id"], directory[new]["id"]])}
            require(solve(inputs) == expected, "independent reference disagrees")
            case = Case(family, cell, INSTRUCTION, inputs, expected, {
                "assignment-order": "old-first" if order.index(0) < order.index(1) else "new-first",
                "directory-order": "old-first" if visible.index(directory[0]) < visible.index(directory[1])
                else "new-first",
            })
            result.append(case)
            if new == index % 2:
                controls.append(case)
    if paired:
        return validate(result)
    # Keep one case per event, balancing old/new outcomes in the control arm.
    rng.shuffle(controls)
    return controls


def probe_counts(cases):
    return {rule: sum(solve(c.inputs, rule) == c.expected for c in cases)
            for rule in ("reference", "fixed", "previous", "latest")}
