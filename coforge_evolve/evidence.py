"""Join Polar session outputs with separately retained verifier receipts."""

import json
import re
from .domains import digest, require, slug
from .pack import read
from .workflow import load_plan


def receipt_protocol(*sources):
    """Fingerprint only observed settings. Absent evidence stays unknown."""
    def fingerprint(fields, containers):
        selected = {}
        for i, source in enumerate(sources):
            for name in ("", *containers):
                record = source.get(name) if name else source
                if isinstance(record, dict):
                    for key in fields:
                        if record.get(key) is not None:
                            selected[f"{i}.{name}.{key}"] = record[key]
        return digest(selected) if selected else None

    return dict(
        runtime=fingerprint(("runtime_sha256", "harness_sha256", "framework_sha256",
                             "backend", "image", "image_digest", "network", "allow_internet",
                             "sandbox", "api_format"), ("runtime",)),
        sampling=fingerprint(("sampling_sha256", "temperature", "top_p", "top_k", "min_p",
                              "max_tokens", "max_new_tokens", "max_completion_tokens",
                              "frequency_penalty", "presence_penalty", "repetition_penalty",
                              "stop", "seed"), ("sampling", "sampling_params", "requested_sampling_params")))


def polar_rows(root, batch, receipts):
    _, plan = load_plan(root)
    folder = root / "control" / "polar" / slug(batch)
    index = folder / "batch.json"
    batch_meta = read(index) if index.is_file() else {}
    rendered = batch_meta.get("rendered_sha256")
    settings = batch_meta.get("settings_sha256")
    if (root / "control/ops.json").exists():
        require(rendered and settings and re.fullmatch(r"[a-f0-9]{64}", settings),
                "missing recovery evaluation settings")
    require(rendered is None or re.fullmatch(r"[a-f0-9]{64}", rendered), "invalid Polar protocol")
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
                       evaluation_protocol=dict(receipt_protocol(proof), rendered_sha256=rendered),
                       comparison_protocol=dict(receipt_protocol(proof), settings_sha256=settings),
                       checkpoint=proof.get("checkpoint"), reward=reward, verified=verified)
    require(not proofs, "unmatched receipts")
