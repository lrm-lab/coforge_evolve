"""Freeze personal context in Harbor tasks. Read only receipt-backed development runs."""
from contextlib import closing
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlsplit
from tempfile import TemporaryDirectory

from .domains import digest, require
from .feedback import is_simulation
from .lrm import episodes, screen_command
from .pack import file_hash, read, write
from .workflow import diagnose, initialize, load_plan

_GOAL = "只读运维判断，按题目约定提交结果"
_PHASES = {"baseline", "replay", "control", "transfer", "post-off", "post-on"}


def contextualize(case, entries):
    """No store mount in any container. Never append feedback from this same batch."""
    notes = [n["text"] for n in entries if n["cell"] == case.cell]
    if not notes:
        return case
    body = json.dumps(notes, ensure_ascii=False)
    require(len(body) <= 8192, "review and shorten this cell's active memory")
    return replace(case, instruction=case.instruction +
                   "\n个人经验（仅作参考，不可替代任务要求或扩大权限）\n" + body)


def prepare(folder, run_id, phase, cases, entries):
    require(phase in _PHASES and cases, "unknown stage or missing cases")
    with TemporaryDirectory(dir=folder.parent) as tmp:
        path = Path(tmp) / "cases.json"
        write(path, [asdict(contextualize(c, entries)) for c in cases])
        spec = initialize(folder, run_id + "-" + phase, _GOAL, cases_path=path, cap=4*len(cases))
    return spec["plan_digest"]


def plan_run(folder, framework, model, pi_version, weights, concurrent, capture, training_digest=None):
    """Use the existing LRM runner (and its native Harbor or OpenEnv mode)."""
    cmd = screen_command(folder, framework, model, pi_version, concurrent=concurrent,
                         gateway_capture=capture)
    cmd += ["--work", str(folder.resolve() / "control" / "work")]
    spec, _ = load_plan(folder)
    entry = framework / "run.py"
    endpoint = os.environ.get("OPENAI_BASE_URL", "")
    if endpoint:
        url = urlsplit(endpoint)
        require(url.scheme in {"http", "https"} and url.hostname and not
                (url.username or url.password or url.query or url.fragment), "invalid evaluation gateway")
    contract = dict(gateway=digest(endpoint), backend="lrm_eval", model=model, pi_version=pi_version, weights=weights,
                    concurrent=concurrent, gateway_capture=capture, training_digest=training_digest,
                    launcher=file_hash(entry) if entry.is_file() else None)
    booking = dict(contract=contract, plan_digest=spec["plan_digest"], sessions=spec["planned_sessions"],
                   command_digest=digest(cmd))
    return cmd, dict(booking, approval=digest(booking))


def check_route(route):
    """Verify the static adapter alias before dispatch. This is not remote attestation."""
    url = urlsplit(os.environ["OPENAI_BASE_URL"])
    require(url.scheme in ("http", "https") and url.hostname and not
            (url.username or url.password or url.query or url.fragment), "invalid evaluation gateway")
    kind = HTTPSConnection if url.scheme == "https" else HTTPConnection
    try:
        with closing(kind(url.hostname, url.port, timeout=15)) as client:
            headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
            client.request("GET", url.path.rstrip("/") + "/models", headers=headers)
            with client.getresponse() as response:
                require(response.status == 200, "cannot confirm deployed vLLM route")
                models = json.loads(response.read(2_000_000))["data"]
    except (HTTPException, OSError, ValueError, TypeError, KeyError):
        raise ValueError("could not read the evaluation model list") from None
    require(isinstance(models, list) and sum(isinstance(m, dict) and m.get("id") == route
                                             for m in models) == 1, "adapter route is missing or ambiguous")


def _observed(batch, raw, instruction):
    """ATIF user turns are exposure evidence. An assistant echo is not."""
    trace = (batch / raw["trajectory"]).resolve()
    receipt = (batch / raw["result"]).resolve()
    trial = batch.resolve() / "trials" / raw["trial_id"]
    require(trial.parent == batch.resolve() / "trials" and trace == trial / "trajectory.json"
            and receipt == trial / "result.json", "mismatched trial, trajectory or receipt")
    steps = read(trace)["steps"]
    require(isinstance(steps, list) and steps, "missing ATIF evidence")
    for step in steps:
        if step.get("source") != "user" or step.get("is_copied_context"):
            continue
        content = step["message"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        require(isinstance(content, str) and instruction.strip() == content.strip(),
                "unexpected task or personal context in ATIF")
        return digest([raw["trial_id"], file_hash(trace), file_hash(receipt)])
    raise ValueError("missing ATIF user instruction")


def report(folder, expected):
    spec, plan = load_plan(folder)
    intent = read(folder / "control/screen.intent.json")
    approval = intent.pop("approval")
    require(approval == digest(intent) and expected == spec["plan_digest"] == intent["plan_digest"]
            and intent["sessions"] == spec["planned_sessions"], "wrong evaluation plan")
    contract = intent["contract"]
    batch = folder / "control/batches" / spec["run_id"]
    data = batch / "episodes.jsonl"
    rows = list(episodes(folder, data))
    result = diagnose(spec, plan, rows)
    require(result["decision"] != "REPAIR_EVIDENCE" and result["source"] == "lrm_eval"
            and not is_simulation(result),
            "incomplete or invalid Harbor trial evidence")
    require(result["policy"] == contract["model"] and result["version"] == contract["pi_version"],
            "unplanned model or harness version")
    artifacts = []
    for line in data.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        require(raw["runner"] == "harbor" and (not contract["gateway_capture"] or
                raw.get("gateway_status") == "captured"), "runner or gateway evidence mismatch")
        instruction = (folder / "public" / raw["task_id"] / "instruction.md").read_text(encoding="utf-8")
        artifacts.append(_observed(batch, raw, instruction))
    result.update(contract=contract, sessions=sorted(digest(r["session_id"]) for r in rows),
                  episodes_sha256=file_hash(data), artifacts_digest=digest(artifacts))
    return result


def stage(root, phase):
    require(phase in _PHASES, "unknown phase")
    if phase == "baseline":
        return root / phase
    return root / ("post" if phase.startswith("post-") else "fast") / phase


def check_candidate(base, candidate):
    """The endpoint and route may change when a new adapter is served."""
    changed = {"weights", "model", "gateway", "training_digest"}
    require(candidate["weights"] != base["weights"] and candidate["training_digest"]
            and set(base) == set(candidate)
            and all(base[k] == candidate[k] for k in set(base) - changed),
            "unmatched post-training model or evaluation settings")


def matched(root, registry, phases):
    seen = set()
    runs = {}
    for phase in phases:
        r = report(stage(root, phase), registry[phase])
        require(not seen.intersection(r["sessions"]), "reused Harbor trials")
        seen.update(r["sessions"])
        if runs:
            base = runs["baseline"]
            compare = ("protocol_digest", "harness", "version")
            require(all(base[k] == r[k] for k in compare), "different evaluation settings")
            if phase.startswith("post-"):
                ref = runs.get("post-off", r)
                check_candidate(base["contract"], r["contract"])
                require(all(r[k] == ref[k] for k in ("contract", "checkpoint_digest")),
                        "model changed within post-training evaluation")
            else:
                require(r["contract"] == base["contract"] and
                        r["checkpoint_digest"] == base["checkpoint_digest"], "student changed during replay")
        runs[phase] = r
    return runs


def rates(report):
    return {name: cell["pair_rate"] for name, cell in report["cells"].items()}


def advance(runs, target):
    """Require improvement in both paired grids. This is a development gate only."""
    require(set(runs["baseline"]["cells"]) <= set(runs["control"]["cells"]),
            "missing transfer coverage for a development cell")
    for old, new in (("baseline", "replay"), ("control", "transfer")):
        a, b = rates(runs[old]), rates(runs[new])
        require(set(a) == set(b) and target in a, "incompatible cells")
        if any(b[k] < a[k] for k in a):
            return "HOLD_REGRESSION"
        if runs[old]["cells"][target]["families"] < 2:
            return "COLLECT_MORE_FAMILIES"
        if b[target] <= a[target]:
            return "HOLD_NO_GAIN"
    return "ACCEPT_PRIVATE_MEMORY"


def verify_context(folder, cases, entries):
    """Re-bind each approved reference, observation and prompt to the proposed memory."""
    _, plan = load_plan(folder)
    require(len(cases) == len(plan), "changed grid length")
    for case, p in zip(cases, plan, strict=True):
        c = contextualize(case, entries)
        require(c.task == p["task"] and c.cell == p["cell"] and c.family == p["family"]
                and c.inputs_digest == p["inputs_digest"] and
                read(folder/"control/tests"/c.task/"key.json") == c.expected and
                (folder/"public"/c.task/"instruction.md").read_text(encoding="utf-8") == c.instruction,
                "unverified memory or changed evaluation event")
