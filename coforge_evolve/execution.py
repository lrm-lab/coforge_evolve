"""Broker an evaluation between a CPU Runner and GPU-enabled Master, without secrets."""
import re

from . import board, comms
from .domains import digest, require
from .feedback import is_simulation
from .pack import read
from .workflow import load_plan


def verify_pack(brief, pack):
    require(pack is not None, "provide the reviewed --pack")
    spec, _ = load_plan(pack)
    require(spec["run_id"] == brief["ticket"] and spec["goal"] == brief["goal"],
            "wrong ticket or objective in pack")
    if "domain" in brief or spec["domain"] == "ops":
        require(brief.get("domain") == spec["domain"] and spec.get("split", "dev") == "dev",
                "wrong domain or development split")
    if "plan_digest" in brief:
        require(spec["plan_digest"] == brief["plan_digest"]
                and spec["planned_sessions"] == brief["sessions"], "unapproved pack or cost")
    return spec


def validate_request(brief, request):
    board.public(request["ref"], 80)
    require(brief["role"] == "Runner" and brief["mode"] == "live" and brief["gpu_owner"] == "Master"
            and request == {"ref": request["ref"], "plan_digest": brief["plan_digest"]}
            and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", request["ref"]), "invalid GPU request")


def request_gpu(target, number, actor, pack, ref):
    row, brief = board.work_item(target, number, actor)
    require(row["status"] == "in_progress", "claim the task before requesting evaluation")
    spec = verify_pack(brief, pack)
    request = dict(ref=ref, plan_digest=spec["plan_digest"])
    validate_request(brief, request)
    require("request" not in brief and "receipt" not in brief, "request already recorded. Check with Master")
    brief["request"] = request
    row = board.change(target, row, "amend", "--description", board.description(brief))
    require(board.parse(row) == brief, "request write unconfirmed")
    comms.send(target, f"[{brief['ticket']}] #{number} 已核对题包 {ref}，申请 Master 在执行端"
               f"核对并提交 {brief['sessions']} 次评测。请先运行 team tick。", "@"+brief["master"])
    return request


def reserve(master, pack, backend, approved_digest):
    """Persist one intent before any external submission, even if the pack is copied."""
    s = master.s
    master.check_identity()
    require(not s["outbox"] and s["phase"] == "execution" and s["gpu_owner"] == "Master"
            and s["mode"] == "live" and backend in ("lrm_eval", "polar"), "no active GPU request")
    require(s["ticket"] not in s["jobs"], "already reserved. Reconcile external jobs, never resubmit")
    require(board.parse(master._parent()) == s["gate"], "parent changed")
    row = board.checked(s, s["current"], "Runner")
    board.relations(row, s["brief"])
    board.verify_history(s["target"], row, s["owners"]["Runner"])
    require(row["status"] == "in_progress" and board.parse(row) == s["brief"], "Runner request changed")
    spec = verify_pack(s["brief"], pack)
    require(spec["plan_digest"] == approved_digest, "check the independently approved digest")
    job = dict(ticket=s["ticket"], backend=backend, plan_digest=approved_digest,
               sessions=spec["planned_sessions"], training_authorized=False)
    s["jobs"][s["ticket"]] = job
    master.j.record("reserved_backend", backend=backend)
    master.j.save()
    return job


def handoff(master, diagnosis, ref):
    s = master.s
    job = s["jobs"].get(s["ticket"])
    require(s["phase"] == "execution" and job and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", ref),
            "expected a reserved job and public report ID")
    board.public(ref, 80)
    report = read(diagnosis)
    require(not is_simulation(report) and report["training_authorized"] is False
            and report["run_id"] == s["ticket"]
            and report["plan_digest"] == job["plan_digest"] and report["planned"] == job["sessions"]
            and (report.get("source") == job["backend"] or
                 (report.get("source") is None and report["decision"] == "REPAIR_EVIDENCE")),
            "unexpected report from execution host")
    s.update(phase="active", gpu_report=dict(ref=ref, digest=digest(report)))
    master.j.record("handoff", **s["gpu_report"])
    master._gate()
    master.j.queue("message", role="Runner")
