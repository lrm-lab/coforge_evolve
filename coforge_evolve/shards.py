"""Temporary, offline work below a lead. CoForge owns scheduling and task history."""
import json
from uuid import UUID

from . import board, bootstrap
from .domains import require, slug


MARK = "\nEvolveShard/1 "


def _stage(s):
    return f"{s['ticket']}/{s['role']}"


def _bindings(s):
    return s.get("shards", {}).get(_stage(s), {})


def _check(s, shard, binding):
    row = board.fetch(s["target"], binding["number"])
    parent, creator = row.get("parent") or {}, row["creator"]
    require(row["id"] == binding["taskId"] and row["conversationId"] == s["ids"]["channel"]
            and parent.get("number") == s["current"] and not parent.get("channel")
            and not parent.get("hidden") and creator["kind"] == "agent"
            and creator["id"] == s["ids"]["agents"]["Master"]
            and row["title"] == board.title(s["ticket"], s["role"] + "/" + shard),
            "changed shard, parent, creator or board")
    owner = row.get("owner")
    if owner:
        require(owner["kind"] == "agent" and owner["id"] in binding["workers"]
                and binding["workers"][owner["id"]] == owner["handle"],
                "unrecognized shard assignee. Reconcile on the board")
    return row


def _accepted(s, row):
    """Only an unchanged report followed immediately by the owning lead's acceptance counts."""
    result = board._response("history", "--target", s["target"], "--number", str(row["number"]))
    events = sorted(result["history"], key=lambda e: e["seq"])
    require(len(result["tasks"]) == 1 and all(result["tasks"][0][k] == row[k]
            for k in ("id", "revision", "description", "owner", "status")) and events,
            "shard changed during review")
    if row["status"] == "closed":
        close = events[-1]
        require(close["eventType"] == "status_changed" and close["payload"]["to"] == "closed"
                and close["actorType"] == "agent" and "@" + close["actorName"] in
                (s["owners"]["Master"], s["owners"][s["role"]]), "unauthorized cancellation")
        return None
    require(len(events) >= 2 and row.get("claimedAt") and row.get("owner")
            and not row["owner"].get("left") and not row["owner"].get("deleted")
            and MARK in (row["description"] or ""), "live claimant and report required")
    edit, done = events[-2:]
    require(edit["eventType"] == "amended"
            and edit["actorType"] == "agent" and edit["actorName"] == row["owner"]["handle"]
            and edit["payload"]["changes"]["description"]["to"] == row["description"]
            and done["eventType"] == "status_changed" and done["payload"]["from"] == "in_progress"
            and done["payload"]["to"] == "done" and done["actorType"] == "agent"
            and done["actorName"] == s["owners"][s["role"]][1:], "lead acceptance required")
    report = json.loads(row["description"].split(MARK, 1)[1])
    require(report["taskId"] == row["id"] and report["worker"] == row["owner"]["id"]
            and report["revision"] + 2 == row["revision"]
            and edit["payload"]["revision"] == row["revision"] - 1, "stale shard report")
    return slug(report["ref"])


def roster(s):
    rows = []
    for shard, binding in _bindings(s).items():
        row = _check(s, shard, binding)
        rows.append(dict(shard=shard, number=row["number"], taskId=row["id"],
                         revision=row["revision"], status=row["status"],
                         owner=(row.get("owner") or {}).get("handle"),
                         accepted=_accepted(s, row) if row["status"] in ("done", "closed") else None))
    return dict(ticket=s["ticket"], role=s["role"], units=rows)


def require_settled(s):
    rows = roster(s)["units"]
    require(all(item["status"] in ("done", "closed") for item in rows),
            "drain and review or close outstanding shards first")
    return {item["shard"]: item["accepted"] for item in rows if item["accepted"]}


def coordinate(master, plan, apply):
    """Only the current Master submits work facts. Never infer authority from the role name."""
    s = master.s
    master.check_identity()
    require(s["phase"] == "active" and not s["outbox"]
            and board.parse(master._parent()) == s["gate"], "paused or pending handoff")
    lead = board.checked(s, s["current"], s["role"])
    require(lead["status"] in ("todo", "in_progress") and not lead["blocked"]
            and board.parse(lead) == s["brief"], "lead changed or already delivered")
    board.relations(lead, s["brief"])
    require(set(plan) <= {"ticket", "role", "units", "available", "limit"}
            and plan["ticket"] == s["ticket"] and plan["role"] == s["role"]
            and 1 <= len(plan["units"]) <= 12, "wrong ticket, stage or batch")
    people = bootstrap.channel_roster(s["target"])
    require(people["channelId"] == s["ids"]["channel"]
            and people["workspaceId"] == s["ids"]["workspace"], "changed channel")
    # A helper that may have seen Generator material cannot independently verify it.
    exposed = {uid for batch, work in s.get("shards", {}).items() if batch.endswith("/Generator")
               for item in work.values() for uid in item["workers"]}
    pool = {a["name"]: a["id"] for a in people["agents"]
            if a["id"] not in s["ids"]["agents"].values()
            and (s["role"] != "Verifier" or a["id"] not in exposed)}
    available = plan["available"]
    require(isinstance(available, list) and all(name in pool for name in available),
            "only eligible temporary Agents may join the pool")
    bindings = _bindings(s).copy()
    facts, selected = [], set()
    for spec in plan["units"]:
        unit = dict(spec)
        shard = slug(unit.pop("shard"))
        require(shard not in selected and str(UUID(unit["taskId"])) == unit["taskId"]
                and type(unit["revision"]) is int and not any(
                    key != shard and (b["number"] == unit["number"] or b["taskId"] == unit["taskId"])
                    for key, b in bindings.items()), "invalid or duplicate shard")
        selected.add(shard)
        item = dict(bindings.get(shard, dict(number=unit["number"], taskId=unit["taskId"], workers={})))
        row = _check(s, shard, item)
        if shard not in bindings:
            require(row["status"] == "todo" and not row["owner"] and not row.get("claimedAt")
                    and row.get("description") and MARK not in row["description"],
                    "new shards must be unassigned tasks with a brief")
        require(unit["number"] == item["number"] and unit["taskId"] == item["taskId"]
                and unit["revision"] == row["revision"], "stale shard assignment")
        require(isinstance(unit["candidates"], list) and all(h in pool for h in unit["candidates"]),
                "ineligible worker, lead or author")
        item["workers"] = {**item["workers"], **{pool[h]: h for h in unit["candidates"] if h in available}}
        bindings[shard] = item
        facts.append(unit)
    for shard in bindings.keys() - selected:
        require(_check(s, shard, bindings[shard])["status"] in ("done", "closed"),
                "include all open shards, including draining workers")
    payload = dict(units=facts, available=available)
    if "limit" in plan:
        payload["limit"] = plan["limit"]
    args = ["task", "coordinate", "--target", s["target"], "--facts", json.dumps(payload)]
    if apply:
        if selected - _bindings(s).keys():
            # Never register a new shard before the platform has validated the full batch.
            preview = json.loads(bootstrap._run(*args))
            require(preview["target"] == s["target"] and preview["applied"] is False
                    and preview["committed"] == [], "platform preflight failed")
        # Persist task identities before the first possible write. A lost response is
        # reconciled with roster and fresh revisions, never by retrying the old batch.
        s.setdefault("shards", {})[_stage(s)] = bindings
        master.j.record("shard_intent", role=s["role"], units=[(u["taskId"], u["revision"]) for u in facts])
        master.j.save()
        args.append("--apply")
    result = json.loads(bootstrap._run(*args))
    require(result["target"] == s["target"] and result["applied"] is apply
            and [(step["number"], step["revision"]) for step in result["steps"]]
            == [(u["number"], u["revision"]) for u in facts], "unexpected coordination response")
    committed = [step["number"] for step in result["steps"]
                 if apply and step["action"] in ("assign", "unassign")]
    require(committed == result["committed"], "partial dispatch. Reconcile with roster")
    if apply:
        for spec, step in zip(plan["units"], result["steps"]):
            if step["number"] in committed:
                changed = _check(s, spec["shard"], bindings[spec["shard"]])
                expected = pool[step["assignee"]] if step["action"] == "assign" else None
                require((changed.get("owner") or {}).get("id") == expected
                        and changed["revision"] > step["revision"], "assignment changed. Reconcile")
        master.j.record("shard_plan", role=s["role"], policy=result["policy"],
                        committed=committed, limit=result["limit"])
        master.j.save()
    return result


def report(target, number, task_id, revision, ref):
    """A helper provides one public evidence ID. Only the lead can accept the work."""
    actor, worker, _ = bootstrap._caller()
    row = board.fetch(target, number)
    parent = row["parent"]
    require(row["id"] == task_id and row["revision"] == revision and not row["blocked"]
            and row["status"] == "in_progress" and row.get("claimedAt") and row.get("owner")
            and row["owner"]["kind"] == "agent" and not row["owner"].get("left")
            and not row["owner"].get("deleted")
            and row["owner"]["id"] == worker and row["owner"]["handle"] == actor[1:]
            and parent and not parent.get("channel") and not parent.get("hidden"),
            "wrong, stale or unclaimed shard")
    lead = board.fetch(target, parent["number"])
    owner = "@" + lead["owner"]["handle"]
    checked, brief = board.work_item(target, lead["number"], owner)
    prefix = board.title(brief["ticket"], brief["role"] + "/")
    require(checked["status"] in ("todo", "in_progress") and checked["conversationId"] == row["conversationId"]
            and row["title"].startswith(prefix) and slug(row["title"][len(prefix):])
            and row["creator"]["kind"] == "agent" and row["creator"]["id"] == checked["creator"]["id"]
            and actor not in (owner, "@" + brief["master"]) and MARK not in (row["description"] or ""),
            "unexpected shard or prior report")
    data = dict(taskId=task_id, revision=revision, worker=worker, ref=slug(ref))
    description = (row["description"] or "") + MARK + json.dumps(data, sort_keys=True)
    updated = board.change(target, row, "amend", "--description", description)
    require(updated["id"] == task_id and updated["revision"] == revision + 1
            and updated["owner"] == row["owner"] and updated["description"] == description,
            "report outcome uncertain. Inspect the task")
    return dict(number=number, revision=updated["revision"], awaiting=owner, ref=ref)
