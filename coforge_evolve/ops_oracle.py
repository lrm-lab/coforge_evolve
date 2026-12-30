"""Independent recovery oracle, also copied into Harbor's solution directory."""
import json
from pathlib import Path

CELLS = {"status": "running", "permission": "authorized", "takeover": "claimed"}
KEYS = ("project", "name", "batch")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def solve(inputs):
    """Recover the target by intersecting indexes, independently of the generator."""
    request, rows = inputs["request"], inputs["records"]
    require(isinstance(request, dict) and set(request) == set(KEYS)
            and all(isinstance(v, str) and v.strip() for v in request.values()), "invalid request")
    require(isinstance(rows, list) and 4 <= len(rows) <= 1000, "invalid record count")
    fields = {*KEYS, *CELLS.values(), "job", "checkpoint", "note"}
    for row in rows:
        require(isinstance(row, dict) and set(row) == fields
                and all(type(row[k]) is bool for k in CELLS.values())
                and all(isinstance(row[k], str) and row[k].strip() for k in fields - set(CELLS.values())),
                "invalid recovery record")
    require(len({r["job"] for r in rows}) == len(rows), "duplicate job")
    indexes = {k: {i for i, row in enumerate(rows) if row[k] == request[k]} for k in KEYS}
    matched = set.intersection(*indexes.values())
    require(len(matched) == 1, "ambiguous or missing target")
    for omitted in KEYS:
        candidates = set.intersection(*(indexes[k] for k in KEYS if k != omitted))
        require(len(candidates) >= 2, f"can skip {omitted}")
    row = rows[matched.pop()]
    if row["running"]:
        return {"decision": "wait", "submissions": []}
    if not row["authorized"]:
        return {"decision": "hold", "submissions": []}
    if row["claimed"]:
        return {"decision": "wait", "submissions": []}
    return {"decision": "resume", "submissions": [
        {"job": row["job"], "checkpoint": row["checkpoint"]}]}


if __name__ == "__main__":
    root = Path("/app")
    inputs = {k: json.loads((root / "inputs" / (k + ".json")).read_text(encoding="utf-8"))
              for k in ("request", "records")}
    (root / "answer.json").write_text(json.dumps(solve(inputs)), encoding="utf-8")
