"""Isolated exact-JSON-object scorer copied to the private Harbor verifier."""
import hashlib
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def score(candidate, expected):
    # A model error scores zero. Do not hide verifier I/O errors or invalid keys.
    expected_text = canonical(expected)
    if candidate.is_symlink() or not candidate.is_file() or candidate.stat().st_size > 200_000:
        return 0
    try:
        return int(canonical(json.loads(candidate.read_text(encoding="utf-8"))) == expected_text)
    except (ValueError, RecursionError):
        return 0


def grade(app, testdir, logs):
    logs.mkdir(exist_ok=True, parents=True)
    for name in ("reward.txt", "evidence.json"):
        (logs / name).unlink(missing_ok=True)
    raw = (testdir / "key.json").read_bytes()
    key = json.loads(raw)
    if not isinstance(key, dict) or not key:
        raise ValueError("invalid reference")
    reward = score(app / "answer.json", key)
    evidence = {"reward": reward, "key_sha256": hashlib.sha256(raw).hexdigest()}
    (logs / "evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
    (logs / "reward.txt").write_text(str(reward), encoding="utf-8")


if __name__ == "__main__":
    grade(Path("/app"), Path("/tests"), Path("/logs/verifier"))
