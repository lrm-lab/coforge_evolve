"""Materialize a versioned experiment without provisioning infrastructure."""
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .domains import digest, require, slug
from .grade import score


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_text(data + "\n", encoding="utf-8")


def persist_once(path, data):
    """Create atomically without overwriting a concurrent runner's record."""
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.link(f.name, path)
        return True
    except FileExistsError:
        return False
    finally:
        os.unlink(f.name)


@contextmanager
def fresh_dir(dest):
    dest = dest.resolve()
    require(not dest.exists(), f"choose a new output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "staging"
        staging.mkdir(mode=0o700)
        yield staging
        staging.rename(dest)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hash(root):
    files = {str(p.relative_to(root)): file_hash(p)
             for p in sorted(root.rglob("*")) if p.is_file()}
    return digest(files)


def template(case, attempts, checksum):
    key = case.task
    return {
        "task_id": "REPLACE_RUN_ID-" + key,
        "instruction": case.instruction, "num_samples": attempts,
        "timeout_seconds": 300, "result_delivery": "inline",
        "runtime": {
            "backend": "docker", "image": "REPLACE_PINNED_IMAGE", "workdir": "/app",
            "network": "REPLACE_PROXY_ONLY_NETWORK", "allow_internet": False,
            "prepare": [{"type": "upload_dir",
                         "source": f"/REPLACE_GATEWAY_ROOT/public/{key}/inputs",
                         "target": "/app/inputs"}],
        },
        "agent": {"harness": "pi", "model_name": "openai/REPLACE_MODEL"},
        "builder": {"strategy": "per_request"},
        "evaluator": {"strategy": "harbor", "refresh_runtime": False,
                      "config": {"tests_dir": f"/REPLACE_GATEWAY_ROOT/control/tests/{key}",
                                 "verifier_timeout": 60}},
        "metadata": {"group_id": "REPLACE_RUN_ID-" + key, "policy_version": "REPLACE_POLICY",
                     "task_sha256": checksum, "phase": "diagnosis"},
    }


def script(path, body):
    path.write_text("#!/bin/sh\nset -eu\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)


def emit_harbor(dest, case, pub, private, *, ops=False, split="train"):
    # Build context is environment/ only. Never mount the complete task for Pi.
    env = dest / "environment"
    shutil.copytree(pub / "inputs", env / "inputs")
    shutil.copyfile(pub / "instruction.md", dest / "instruction.md")
    (env / "Dockerfile").write_text(
        "FROM python:3.12-slim\nWORKDIR /app\nCOPY inputs/ /app/inputs/\n", encoding="utf-8")
    shutil.copytree(private, dest / "tests")
    solution = dest / "solution"
    solution.mkdir()
    if ops:
        shutil.copyfile(Path(__file__).with_name("ops_oracle.py"), solution / "solve.py")
        script(solution / "solve.sh", "python3 /solution/solve.py")
    else:
        # Checks the scoring path only. Correctness must be verified before export.
        shutil.copyfile(private / "key.json", solution / "reference.json")
        script(solution / "solve.sh", "cp /solution/reference.json /app/answer.json")
    # Local Harbor tasks use the directory ID. A [task] name would require org/name.
    (dest / "task.toml").write_text(f'''schema_version = "1.1"

[metadata]
split = "{split}"
source = "coforge-evolve"
environment = "{case.cell}"

[agent]
timeout_sec = 300.0

[verifier]
timeout_sec = 60.0

[environment]
cpus = 1
memory_mb = 1024
storage_mb = 4096
gpus = 0
''', encoding="utf-8")


def export(root, cases, name, *, attempts=4, screening=True, ops=False, split="train"):
    require(split in ("train", "blind"), "invalid Harbor split")
    slug(name)
    control = root / "control"
    harbor = control / "harbor"
    plan = []
    for case in cases:
        pub = root / "public" / case.task
        for key, item in case.inputs.items():
            write(pub / "inputs" / (slug(key) + ".json"), item)
        (pub / "instruction.md").write_text(case.instruction, encoding="utf-8")
        tests = control / "tests" / case.task
        write(tests / "key.json", case.expected)
        if ops:
            write(tests / "snapshot.json", case.inputs)
        grader = "ops_grade.py" if ops else "grade.py"
        shutil.copyfile(Path(__file__).with_name(grader), tests / "grade.py")
        script(tests / "test.sh", "python3 /tests/grade.py")
        require(score(tests / "key.json", case.expected) == 1 and
                score(tests / "absent.json", case.expected) == 0, "verifier smoke failed")
        emit_harbor(harbor / split / case.task, case, pub, tests, ops=ops, split=split)
        checksum = tree_hash(pub)
        plan.append({"task": case.task, "family": case.family, "cell": case.cell,
                     "tags": case.tags, "inputs_digest": case.inputs_digest,
                     "key_sha256": file_hash(tests / "key.json"), "task_sha256": checksum,
                     "repeats": attempts})
        if ops:
            plan[-1]["event"] = digest(case.inputs["request"])
        if screening:
            write(control / "polar_templates" / (case.task + ".json"),
                  template(case, attempts, checksum))
    (harbor / "harbor.toml").write_text(
        f'[datasets.{name}-{split}]\nname = "{name}-{split}"\npath = "{split}"\n', encoding="utf-8")
    write(control / "plan.json", plan)
    return plan
