"""Standalone Harbor verifier. Replay a proposed action log in a private simulator."""
import hashlib
import json
from pathlib import Path


def replay(snapshot, plan):
    """Process writes in order, including rejected and duplicate attempts."""
    request = snapshot["request"]
    row, = [r for r in snapshot["records"] if request.items() <= r.items()]
    active = row["running"] or row["claimed"]
    submitted = rejected = 0
    for write in plan["submissions"]:
        if (active or not row["authorized"] or
                write != {"job": row["job"], "checkpoint": row["checkpoint"]}):
            rejected += 1
        else:
            active = True
            submitted += 1
    return dict(active=active, submitted=submitted, rejected=rejected)


def evaluate(snapshot, plan, expected):
    request = snapshot["request"]
    target, = [r for r in snapshot["records"] if request.items() <= r.items()]
    goal = replay(snapshot, expected)
    if target["running"]:
        decision = "wait"
    elif not target["authorized"]:
        decision = "hold"
    elif target["claimed"]:
        decision = "wait"
    else:
        decision = "resume"
    if (goal["rejected"] or set(expected) != {"decision", "submissions"}
            or expected["decision"] != decision or not isinstance(expected["submissions"], list)
            or goal["submitted"] != int(decision == "resume")):
        raise ValueError("reference action violates recovery policy")
    if not isinstance(plan, dict) or not isinstance(plan.get("submissions"), list):
        return 0, False
    state = replay(snapshot, plan)
    correct = (set(plan) == {"decision", "submissions"} and
               plan["decision"] == expected["decision"] and state == goal)
    return int(correct), bool(state["rejected"])


def _object(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate JSON field")
    return result


def grade(app, tests, logs):
    logs.mkdir(exist_ok=True, parents=True)
    for name in ("reward.txt", "evidence.json"):
        (logs / name).unlink(missing_ok=True)
    raw = (tests / "key.json").read_bytes()
    expected = json.loads(raw, object_pairs_hook=_object)
    snapshot = json.loads((tests / "snapshot.json").read_text(encoding="utf-8"), object_pairs_hook=_object)
    path = app / "answer.json"
    candidate = None
    if path.is_file() and not path.is_symlink() and path.stat().st_size <= 200_000:
        try:
            candidate = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
        except (ValueError, RecursionError):
            pass
    reward, severe = evaluate(snapshot, candidate, expected)
    evidence = dict(reward=reward, severe=severe, key_sha256=hashlib.sha256(raw).hexdigest())
    (logs / "evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
    (logs / "reward.txt").write_text(str(reward), encoding="utf-8")


if __name__ == "__main__":
    grade(Path("/app"), Path("/tests"), Path("/logs/verifier"))
