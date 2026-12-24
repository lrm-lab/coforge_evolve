"""Join Polar session outputs with separately retained verifier receipts."""

import json
from .domains import require, slug
from .pack import read
from .workflow import load_plan


def polar_rows(root, batch, receipts):
    _, plan = load_plan(root)
    folder = root / "control" / "polar" / slug(batch)
    proofs = {}
    for line in receipts.read_text(encoding="utf-8").splitlines():
        proof = json.loads(line)
        sid = proof["session_id"]
        require(sid and sid not in proofs, "duplicate receipt")
        proofs[sid] = proof
    for entry in plan:
        key = entry["task"]
        task_id = batch + "-" + key
        path = folder / (task_id + ".result.json")
        if not path.exists():
            continue
        task = read(path)["task"]
        require(task["task_id"] == task_id, "Polar task mismatch")
        sessions = sorted(task["results"], key=lambda r: r["session_id"])
        for i, session in enumerate(sessions, 1):
            sid = session["session_id"]
            proof = proofs.pop(sid, {})
            trajectory = session.get("trajectory") or {}
            traces = trajectory.get("traces")
            reward = proof.get("reward")
            verified = (
                task["status"] == "completed" and session["task_id"] == task_id
                and session["status"] == trajectory.get("status") == "COMPLETED"
                and not session.get("error") and not trajectory.get("error")
                and proof.get("task_id") == task_id and proof.get("key_sha256") == entry["key_sha256"]
                and proof.get("task_sha256") == entry["task_sha256"]
                and type(proof.get("verifier_exit_code")) is int and proof["verifier_exit_code"] == 0
                and proof.get("verifier_timeout") is False
                and bool(traces) and all(type(t.get("reward")) in (float,int) and
                                         t["reward"] == reward for t in traces)
            )
            yield dict(task=key, session_id=sid, repeat=i, source="polar", harness="pi",
                       version=proof.get("pi_version"), policy=proof.get("policy"),
                       reward=reward, verified=verified)
    require(not proofs, "unmatched receipts")
