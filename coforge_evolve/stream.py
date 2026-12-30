"""Dispatch and validate the third tier under an active lead task."""
import re

from . import board, bootstrap
from .domains import digest, require
from .pack import persist_once, read
from .project import PURPOSE
from .state import Journal


def _jobs(brief):
    stream = brief["stream"]
    for kind in ("workers", "reviewers"):
        for index, actor in enumerate(stream[kind], 1):
            yield f"{kind}-{index}", actor


def _description(brief, key, numbers):
    role = brief["role"]
    text = (f"{brief['ticket']} · {role} · {key}。{PURPOSE[role]}。"
            f"总群根任务号 {brief['parent']}。")
    if key.startswith("reviewers"):
        refs = [str(numbers[k]) for k, _ in _jobs(brief) if k.startswith("workers")]
        text += f"独立复核任务 {', '.join(refs)}，通过后使用 approved 交付。"
    else:
        count = len(brief["stream"]["workers"])
        shard = int(key.split("-")[-1])
        text += f"按主管确认的题族清单分工，负责第 {shard}/{count} 份，使用 completed 交付。"
    return text + "核对主管当前授权后认领，使用 team finish 交付证据编号。该任务不授权训练和发布。"


def _check(brief, key, actor, numbers, lead_number, *, done):
    stream = brief["stream"]
    channel, lead = stream["channel"], stream["lead"]
    title = board.title(brief["ticket"], brief["role"] + "-" + key)
    row = board.fetch(channel, numbers[key])
    board.verify(row, actor, lead, title, ids=stream["ids"])
    project = row.get("project") or {}
    require(row["conversationId"] == stream["channel_id"] and project.get("id") == stream["project_id"]
            and project.get("slug") == stream["project"], "wrong stream scope")
    parent = row.get("parent") or {}
    expected_parent = lead_number if stream["hub"] == channel else None
    require(parent.get("number") == expected_parent and not parent.get("channel")
            and not parent.get("hidden"), "changed stream parent")
    blockers = row.get("blockedBy", [])
    required = {n for k, n in numbers.items() if k.startswith("workers")} if key.startswith("reviewers") else set()
    require({b.get("number") for b in blockers} == required
            and not any(b.get("channel") or b.get("hidden") for b in blockers),
            "workstream dependencies changed")
    expected = _description(brief, key, numbers)
    body, _, receipt = row["description"].partition("\nEvolve-result ")
    require(body == expected, "changed stream assignment")
    if done or row["status"] == "done":
        outcome = "approved" if key.startswith("reviewers") else "completed"
        require(row["status"] == "done" and re.fullmatch(outcome + r" [A-Za-z0-9][A-Za-z0-9_.-]{0,79}", receipt),
                "stream still needs signed delivery")
        board.verify_history(channel, row, actor, done=True)
    else:
        require(row["status"] in ("todo", "in_progress"), "inactive stream assignment")
    return row


def verify(brief, numbers, lead_number):
    require(set(numbers) == {key for key, _ in _jobs(brief)}
            and all(type(n) is int and n > 0 for n in numbers.values())
            and len(set(numbers.values())) == len(numbers), "incomplete stream references")
    for key, actor in _jobs(brief):
        _check(brief, key, actor, numbers, lead_number, done=True)


def distribute(target, number, state, message_id):
    """A durable creation intent precedes every remote call, including on retry."""
    actor = bootstrap.identity()
    row, brief = board.work_item(target, number, actor)
    require(row["status"] == "in_progress" and "stream" in brief, "claim a staffed lead task")
    stream = brief["stream"]
    channel = stream["channel"]
    require(target == stream["hub"] and (row.get("project") or {}).get("id") == stream["project_id"],
            "wrong lead project")
    require(stream["lead"] == actor and re.fullmatch(r"[a-zA-Z0-9_-]{4,80}", message_id),
            "need the lead and a source message from the work channel")
    roster = bootstrap.channel_roster(channel)
    agents = bootstrap._index(roster, "agents")
    require(roster["channelId"] == stream["channel_id"]
            and all(agents[name]["id"] == uid for name, uid in stream["ids"].items()),
            "changed stream roster")
    scope = dict(ticket=brief["ticket"], lead_task=row["id"], source=message_id, stream=digest(stream))
    path = state / "dispatch.json"
    with Journal(state).locked():
        persist_once(path, scope)
        require(read(path) == scope, "different dispatch in this directory")
        numbers = {}
        for key, member in _jobs(brief):
            marker = state / (key + ".intent")
            receipt = state / (key + ".json")
            title = board.title(brief["ticket"], brief["role"] + "-" + key)
            if receipt.exists():
                numbers[key] = read(receipt)
            else:
                current, live = board.work_item(target, number, actor)
                require(current["status"] == "in_progress" and live == brief, "lead assignment changed")
                matches = [t for t in board._call("list", "--target", channel, "--status", "all")
                           if t["title"] == title]
                if marker.exists():
                    require(len(matches) == 1, "uncertain task creation, reconcile before retry")
                    numbers[key] = matches[0]["number"]
                else:
                    require(not matches, "duplicate stream assignment")
                    args = ["create", "--target", channel, "--message-id", message_id,
                            "--project", stream["project"], "--title", title,
                            "--description", _description(brief, key, numbers),
                            "--assignee", member, "--status", "todo"]
                    if channel == target:
                        args.extend(["--alongside", "--parent", str(number)])
                    elif numbers:
                        args.append("--alongside")
                    if key.startswith("reviewers"):
                        workers = [str(n) for k, n in numbers.items() if k.startswith("workers")]
                        args.extend(["--blocked-by", ",".join(workers)])
                    persist_once(marker, scope)
                    created, = board._call(*args)
                    numbers[key] = created["number"]
            _check(brief, key, member, numbers, number, done=False)
            persist_once(receipt, numbers[key])
        persist_once(state / "numbers.json", numbers)
        return dict(channel=channel, tasks=numbers)


def finish(target, number, outcome, ref):
    actor = bootstrap.identity()
    row = board.fetch(target, number)
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", ref), "invalid evidence reference")
    require(outcome in ("approved", "rejected", "completed"), "invalid workstream outcome")
    role = "workers" if outcome == "completed" else "reviewers"
    require(re.fullmatch(r"\[Evolve/[a-z0-9-]+\] (Diagnosis|Generator|Verifier|Runner)-"
                         + role + r"-[1-9][0-9]*", row["title"])
            and "使用 team finish" in row["description"]
            and row["creator"]["kind"] == "agent" and row["creator"]["handle"] != actor[1:]
            and row["owner"]["handle"] == actor[1:] and row["owner"]["kind"] == "agent"
            and not row.get("blocked") and row["status"] == "in_progress",
            "claim the matching unblocked stream task first")
    body, _, previous = row["description"].partition("\nEvolve-result ")
    receipt = outcome + " " + ref
    require(not previous or previous == receipt, "conflicting delivery")
    expected = body + "\nEvolve-result " + receipt
    if not previous:
        row = board.change(target, row, "amend", "--description", expected)
    require(row["description"] == expected, "stream delivery not confirmed")
    final = board.change(target, row, "update", "--status", "done")
    require(final["status"] == "done", "completion not confirmed")
    board.verify_history(target, final, actor, done=True)
    return dict(number=number, outcome=outcome, ref=ref)
