"""Run from the actual CoForge account for this step. No agent impersonation."""
import argparse
import json
from pathlib import Path

from . import board, bootstrap, comms, launch
from .domains import digest, require
from .execution import verify_pack, request_gpu, reserve
from .feedback import is_simulation
from .orchestrator import Master
from .pack import read
from .state import Journal
from .workflow import mock_rows, propose


def take(target, n):
    actor = bootstrap.identity()
    row, brief = board.work_item(target, n, actor)
    if row["status"] == "todo":
        rows = board._call("claim", "--target", target, "--number", str(n))
        require(len(rows) == 1 and rows[0]["number"] == n, "claim refused")
        row, brief = board.work_item(target, n, actor)
    require(row["status"] == "in_progress", "not an active claim")
    if brief["role"] == "Runner" and brief["gpu_owner"] == "Master" and "request" in brief:
        root = board.parse(board.fetch(target, brief["parent"]))
        brief["gpu_report"] = root.get("gpu_report")
    return brief


def preflight(target, n, pack):
    """Recheck a live evaluation immediately before invoking the chosen backend."""
    brief = take(target, n)
    require(brief["role"] == "Runner" and brief["mode"] == "live"
            and brief["gpu_owner"] == "Runner", "only the delegated GPU Runner may execute")
    spec = verify_pack(brief, pack)
    return dict(ticket=brief["ticket"], plan_digest=spec["plan_digest"],
                sessions=brief["sessions"], training_authorized=False)


def rehearse(target, n, pack, out):
    """Exercise the real five-account handoff with zero model calls."""
    brief = take(target, n)
    require(brief["role"] == "Runner" and brief["mode"] == "rehearsal",
            "only for the rehearsal Runner")
    verify_pack(brief, pack)
    return propose(pack, mock_rows(pack), out)


def deliver(target, n, outcome, ref, summary, *, pack=None, diagnosis=None):
    actor = bootstrap.identity()
    row, brief = board.work_item(target, n, actor)
    require(row["status"] == "in_progress", "claim first. If already done, ask Master to tick")
    receipt = dict(outcome=outcome, ref=ref, summary=summary)
    if outcome in ("generated", "approved", "reported"):
        spec = verify_pack(brief, pack)
        receipt.update(plan_digest=spec["plan_digest"], sessions=spec["planned_sessions"])
    if outcome == "reported":
        require(diagnosis is not None, "provide --diagnosis")
        report = read(diagnosis)
        require(report["run_id"] == brief["ticket"] and report["plan_digest"] == brief["plan_digest"]
                and report["planned"] == brief["sessions"] and report["training_authorized"] is False,
                "unexpected report")
        if report["decision"] != "REPAIR_EVIDENCE":
            require(is_simulation(report) == (brief["mode"] == "rehearsal"),
                    "simulation/live evidence mismatch")
        receipt["report_digest"] = digest(report)
        if brief["gpu_owner"] == "Master" and brief["mode"] == "live":
            gate = board.parse(board.fetch(target, brief["parent"]))
            require(gate.get("gpu_report") == {"ref": ref, "digest": receipt["report_digest"]},
                    "wait for the matching Master report")
    board.receipt_ok(brief, receipt)
    if "receipt" in brief:
        require(brief["receipt"] == receipt, "conflicting prior receipt")
    else:
        brief["receipt"] = receipt
        board.change(target, row, "amend", "--description", board.description(brief))
    row, current = board.work_item(target, n, actor)
    require(current == brief and row["status"] == "in_progress", "delivery changed")
    final = board.change(target, row, "update", "--status", "done")
    require(final["status"] == "done", "task completion unconfirmed")
    # The done state prevents a retry from automatically sending a second mention.
    comms.send(target, f"[{brief['ticket']}] #{n} {brief['role']} · {outcome}。"
               f"{summary} 证据编号 {ref}。请核对回执并执行 team tick。", "@"+brief["master"])
    return receipt


def view(s):
    require(s, "no team state")
    keys = ("target", "dispatch", "goal", "phase", "mode", "gpu_owner", "ticket", "parent", "current", "role", "round",
            "budget", "reserved", "decision", "awaiting_report", "training_authorized")
    return {**{k: s[k] for k in keys if k in s},
            "pending": [{k: op[k] for k in ("id", "op", "issued")} for op in s["outbox"]]}


def dispatch(a):
    if a.action == "take":
        return take(a.target, a.number)
    if a.action == "prepare":
        return request_gpu(a.target, a.number, bootstrap.identity(), a.pack, a.ref)
    if a.action == "preflight":
        return preflight(a.target, a.number, a.pack)
    if a.action == "rehearse":
        return rehearse(a.target, a.number, a.pack, a.out)
    if a.action == "deliver":
        return deliver(a.target, a.number, a.outcome, a.ref, a.summary,
                       pack=a.pack, diagnosis=a.diagnosis)
    j = Journal(a.state)
    if a.action == "launch" and not a.apply:
        return launch.view(launch.plan(a))
    if a.action == "status":
        if j.path.exists():
            return view(read(j.path))
        return launch.view(read(j.directory / "launch.json"))
    with j.locked():
        if a.action in ("launch", "advance", "cancel-launch", "recover-launch"):
            if a.action == "advance" and j.data:
                # team.json owns the outbox once the first dispatch begins.
                # Never re-run setup or advance a round on a duplicate wakeup.
                return view(j.data)
            setup = launch.Launch(j)
            if a.action == "cancel-launch":
                return setup.cancel()
            if a.action == "recover-launch":
                return setup.recover(a.operation, a.result, a.receipt)
            result = setup.begin(a) if a.action == "launch" else setup.advance()
            return result if result is not None else view(j.data)
        controller = Master(j)
        if a.action == "reserve":
            return reserve(controller, a.pack, a.backend, a.approved_digest)
        if a.action == "start":
            require(not (a.state / "launch.json").exists(), "use advance for an existing launch")
            owners = read(a.owners)
            if a.assemble:
                controller.validate_start(a.run_id, a.goal, a.message_id, a.mode, a.rounds, a.budget)
                comms.check_human(a.target, a.contact)
                result = bootstrap.bootstrap(a.target, owners, a.state, apply=True, add_existing=True)
                if not result["ready"]:
                    return dict(phase="assembling", **result)
            controller.start(a.run_id, a.goal, a.target, a.message_id, owners,
                             a.contact, a.mode, a.rounds, a.budget, a.gpu_owner)
        else:
            options = {k: v for k, v in vars(a).items() if k not in ("action", "state", "apply")}
            controller.update(a.action, **options)
        return view(j.data)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    command = sub.add_parser("launch", help="verify a request and assemble a five-Agent channel")
    command.add_argument("--state", type=Path, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--contact", required=True, help="original human @handle")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--dm-id", help="human request in the original 1:1 conversation")
    source.add_argument("--message-id", help="human request in the selected existing channel")
    command.add_argument("--goal", required=True, help="one approved public line, never the DM transcript")
    command.add_argument("--target", help="default #evolve-<run-id>")
    command.add_argument("--existing", action="store_true", help="explicitly reuse a named channel")
    command.add_argument("--code-ref", help="checked-out 40-character Git SHA to share with workers")
    command.add_argument("--project", help="existing CoForge Project slug, defaults to unfiled")
    command.add_argument("--no-reminders", action="store_true", help="recheck pending members only on explicit wakeups")
    command.add_argument("--visibility", choices=("private", "public"), default="private")
    members = command.add_mutually_exclusive_group()
    members.add_argument("--owners", type=Path, help="explicit five-role account map")
    members.add_argument("--candidate", action="append", help="authorized @agent, repeatable")
    command.add_argument("--mode", choices=("rehearsal", "live"), default="rehearsal")
    command.add_argument("--rounds", type=int, default=3)
    command.add_argument("--budget", type=int, default=0)
    command.add_argument("--gpu-owner", choices=("Master", "Runner"), default="Master")
    command.add_argument("--dispatch", choices=("assign", "claim"), default="assign")
    command.add_argument("--apply", action="store_true", help="perform the approved launch, default preview")
    for name in ("advance", "cancel-launch", "recover-launch"):
        command = sub.add_parser(name)
        command.add_argument("--state", type=Path, required=True)
        command.add_argument("--apply", action="store_true", required=True)
        if name == "recover-launch":
            command.add_argument("--operation", required=True)
            command.add_argument("--result", choices=("absent", "delivered"), required=True)
            command.add_argument("--receipt", help="verified original channel, message or card ID")
    for name in ("start", "tick", "pause", "resume", "redirect", "retry", "budget", "recover",
                 "status", "reserve", "handoff", "take", "prepare", "preflight", "rehearse", "deliver"):
        p = sub.add_parser(name)
        if name in ("start", "take", "prepare", "preflight", "rehearse", "deliver"):
            p.add_argument("--target", required=True)
        if name in ("take", "prepare", "preflight", "rehearse", "deliver"):
            p.add_argument("--number", required=True, type=int)
        else:
            p.add_argument("--state", required=True, type=Path)
        if name != "status":
            p.add_argument("--apply", required=True, action="store_true",
                           help="perform authorized operations in the live CoForge channel")
        if name == "start":
            p.add_argument("--run-id", required=True)
            p.add_argument("--owners", required=True, type=Path)
            p.add_argument("--assemble", action="store_true",
                           help="invite existing agents and propose missing accounts before starting")
            p.add_argument("--contact", required=True)
            p.add_argument("--message-id", required=True)
            p.add_argument("--gpu-owner", choices=("Master", "Runner"), default="Master")
            p.add_argument("--mode", choices=("rehearsal", "live"), required=True)
            p.add_argument("--rounds", type=int, default=3)
        if name in ("start", "redirect"):
            p.add_argument("--goal", required=True, help="public objective, never the original DM")
        if name in ("start", "budget"):
            p.add_argument("--budget", type=int, default=0, required=name == "budget",
                           help="total authorized live evaluation sessions, excluding training")
        if name in ("tick", "deliver", "handoff"):
            p.add_argument("--diagnosis", type=Path, required=name == "handoff")
        if name == "recover":
            p.add_argument("--op-id", type=int, required=True)
            p.add_argument("--use-claim", action="store_true",
                           help="switch a confirmed absent child assignment to explicit worker claim")
            p.add_argument("--result", choices=("absent", "delivered"), required=True)
        if name == "reserve":
            p.add_argument("--backend", required=True, choices=("lrm_eval", "polar"))
            p.add_argument("--approved-digest", required=True)
        if name in ("handoff", "prepare"):
            p.add_argument("--ref", required=True)
        if name in ("deliver", "prepare", "preflight", "reserve", "rehearse"):
            p.add_argument("--pack", type=Path, required=name != "deliver")
        if name == "rehearse":
            p.add_argument("--out", type=Path, required=True)
        if name == "deliver":
            p.add_argument("--outcome", required=True)
            p.add_argument("--ref", required=True)
            p.add_argument("--summary", required=True)
    try:
        result = dispatch(cli.parse_args(argv))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()
