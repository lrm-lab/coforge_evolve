"""Validate development evidence, deployment registration and matched A/B execution."""
from collections import Counter
import re

from .domains import digest, require, slug
from .evolution import decide
from .feedback import is_simulation, load_trial
from .lrm import training_command
from .pack import file_hash, persist_once, read, tree_hash


_RUNTIME = {"base_weights_sha256", "framework_sha256", "trl_sha256", "sampling_sha256"}


def _live_proposal(folder):
    report = read(folder / "diagnosis.json")
    require(report.get("source") in {"lrm_eval", "polar"} and not is_simulation(report)
            and report.get("decision") == "REVIEW_TRAINING_HYPOTHESIS"
            and report.get("proposal") in {"equal_size_ab", "rebalance_ab"}
            and decide(report, [], 1)["action"] == "review_training",
            "requires a reviewed live A/B proposal")
    trial = load_trial(folder, report)
    # load_trial checked exact identity across the two files. Compare the
    # reported histogram with the private evidence without exposing task IDs.
    expected = Counter()
    for cell in report["cells"].values():
        for x, y, families in cell["pair_histogram"]:
            expected[x] += families
            expected[y] += families
    counts = trial["wins"]
    sessions = trial["session_hashes"]
    require(isinstance(counts, dict) and len(counts) * 4 == report["planned"]
            and all(type(n) is int and 0 <= n <= 4 for n in counts.values())
            and Counter(counts.values()) == expected
            and isinstance(sessions, list) and len(sessions) == len(set(sessions)) == report["planned"]
            and all(re.fullmatch("[a-f0-9]{64}", h) for h in sessions),
            "inconsistent development trial evidence")
    require(isinstance(report["arm_digests"], dict) and set(report["arm_digests"]) == {"a", "b"},
            "both A/B arms are required")
    return report


def _deployment(a, cmd):
    # Pin the actual launcher, config and recipe. A deployment-side record additionally
    # identifies the full immutable packages, model weights and effective sampler.
    framework = a.framework.resolve()
    trl = a.trl.resolve()
    entries = [framework / name for name in ("train.py", "training_grpo.py", "harbor.toml")]
    entries.append(trl / "examples/async_grpo_harbor/async_grpo_harbor.py")
    code = digest([file_hash(p) for p in entries]) if all(p.is_file() for p in entries) else None
    common = cmd.copy()
    for option in ("--split", "--output-dir"):
        common[common.index(option) + 1] = "<arm-specific>"
    return dict(framework=str(framework), trl=str(trl), code_digest=code, argv_digest=digest(common))


def _authorize(a, binding):
    require(binding["code_digest"] is not None, "missing framework or TRL recipe files")
    require(a.registration, "a matching deployment-side --registration receipt is required")
    receipt = read(a.registration)
    require(isinstance(receipt, dict), "expected a deployment registration object")
    runtime = receipt.pop("runtime", None)
    require(digest(receipt) == digest(binding), "registration does not match the reviewed plan")
    require(isinstance(runtime, dict) and set(runtime) == _RUNTIME
            and all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in runtime.values()),
            "registration must pin base weights, framework, TRL and sampling with SHA-256")
    require(a.approved_digest == binding["digest"], "review and provide --approved-digest for this arm")
    require(not a.output.exists(), "choose a new checkpoint output directory")
    # Only the dataset, its path and arm label may differ. The execution paths and
    # effective options must agree even when an endpoint reuses a mutable model alias.
    contract = {k: v for k, v in binding.items() if k not in {"arm", "split", "digest"}}
    contract["runtime"] = runtime
    lock = a.proposal / "train-contract.json"
    persist_once(lock, contract)
    require(digest(read(lock)) == digest(contract), "training settings differ between A and B")
    return runtime


def training_plan(a):
    report = _live_proposal(a.proposal)
    require(all(s.strip() for s in (a.model, a.server, a.vllm)), "empty model or endpoint")
    for arm, expected in report["arm_digests"].items():
        folder = a.proposal / arm / "control/harbor"
        require(tree_hash(folder) == expected and
                sum(p.is_dir() for p in (folder / "train").iterdir()) == report["tasks_per_pack"],
                "changed training pack or task count")
    split = str((a.proposal / a.arm / "control/harbor/train").resolve())
    cmd = training_command(a.framework, a.trl, a.server, a.vllm, a.model, split, a.output,
                           a.steps, slug(a.sandbox), report["tasks_per_pack"])
    binding = dict(server=a.server, model=a.model, vllm=a.vllm, split=split, arm=a.arm,
                   trial_digest=report["trial_digest"], digest=report["arm_digests"][a.arm],
                   tasks=report["tasks_per_pack"], sandbox=a.sandbox, steps=a.steps,
                   **_deployment(a, cmd))
    if a.execute:
        binding["runtime"] = _authorize(a, binding)
    return cmd, binding
