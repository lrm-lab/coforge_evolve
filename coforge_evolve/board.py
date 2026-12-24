"""CoForge Task protocol for the interactive team. All descriptions are public."""
import json
import re

from .coforge import _call, _response, _CHANNEL, _HANDLE
from .domains import require, slug

ROLES = ("Diagnosis", "Generator", "Verifier", "Runner")
ACTIONS = {
    "Diagnosis": "复现问题并提交可证伪的假设",
    "Generator": "按假设构造对照题包",
    "Verifier": "独立验算、查泄漏，核准或退回",
    "Runner": "仅执行核准的诊断，提交 diagnosis.json",
}
OUTCOMES = {"Diagnosis": ("hypothesis",), "Generator": ("generated",),
            "Verifier": ("approved", "rejected"), "Runner": ("reported",)}
MARK = "\nEvolve/1 "
REPO = "lrm-lab/coforge_evolve"


def public(value, limit=240):
    require(isinstance(value, str) and 0 < len(value.strip()) <= limit and value.isprintable()
            and not re.search(r"@|://|(?:\bsk[-_]|\bBearer\s|API[_ -]?KEY\s*[:=])", value, re.I),
            "use one public line without mentions, secrets or URLs")
    return value.strip()


def title(ticket, role):
    return f"[Evolve/{ticket}] {role}"


def description(data):
    role = data["role"]
    intro = ("Master 维护当前目标和预算。只有本任务记录的当前阶段可以继续。" if role == "Master"
             else f"{ACTIONS[role]}。先读 {REPO} 的 SKILL.md 和 roles/{role}.md，"
                  "用 team take 认领，team deliver 交付。禁止擅自训练、发布或公开盲题。")
    return intro + MARK + json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def parse(row):
    _, sep, payload = row["description"].partition(MARK)
    require(sep, "missing Evolve task metadata")
    data = json.loads(payload)
    require(isinstance(data, dict) and description(data) == row["description"], "changed task brief")
    return data


def verify(row, owner, master, name, *, ids=None, allow_claim=False):
    require(row["title"] == name and type(row["number"]) is int and row["number"] > 0,
            "unexpected task identity")
    for key, handle in (("owner", owner), ("creator", master)):
        if key == "owner" and allow_claim and row["status"] == "todo" and row.get(key) is None:
            continue
        person = row.get(key) or {}
        require(person.get("kind") == "agent" and person.get("handle") == handle[1:],
                "task identity or assignment changed")
        if ids:
            require(person["id"] == ids[handle], "agent replaced")
    require(type(row.get("revision")) is int, "missing task revision")
    return row


def fetch(target, number):
    require(_CHANNEL.fullmatch(target) and type(number) is int and number > 0, "invalid task ref")
    rows = _call("show", "--target", target, "--number", str(number))
    require(len(rows) == 1 and rows[0].get("number") == number, "task not found")
    return rows[0]


def change(target, row, op, *args):
    _call(op, "--target", target, "--number", str(row["number"]),
          "--expected-revision", str(row["revision"]), *args)
    return fetch(target, row["number"])


def create(s, brief, uncertain):
    """Look up a timed-out creation, never duplicate it or adopt an unrelated task."""
    role, channel = brief["role"], s["target"]
    root = role == "Master"
    name = title(s["run_id"] if root else brief["ticket"], role)
    stage = "in_progress" if root else "todo"
    matches = [r for r in _call("list", "--target", channel, "--status", "all")
               if r.get("title") == name]
    if matches or uncertain:
        require(uncertain and len(matches) == 1,
                "duplicate or uncertain task creation. Inspect board before recovery")
        n = matches[0]["number"]
    else:
        args = ["create", "--target", channel, "--message-id", s["message_id"], "--title", name,
                "--description", description(brief), "--status", stage]
        if "launch" in s:
            project = s["launch"]["project"]
            args.extend(["--project", project] if project else ["--no-project"])
        if root or s.get("dispatch") != "claim":
            args.extend(["--assignee", s["owners"][role]])
        if not root:
            args.extend(["--alongside", "--parent", str(s["parent"])])
            if brief.get("previous"):
                args.extend(["--blocked-by", str(brief["previous"])])
        rows = _call(*args)
        require(len(rows) == 1 and rows[0]["title"] == name, "unexpected creation receipt")
        n = rows[0]["number"]
    row = checked(s, n, role)
    actual = parse(row)
    if not root:
        actual.pop("receipt", None)
    allowed = (stage,) if root else (stage, "in_progress", "done")
    require(actual == brief and row["status"] in allowed, "inspect ambiguous board state")
    return n


def checked(s, n, role):
    row = fetch(s["target"], n)
    ids = {handle: s["ids"]["agents"][r] for r, handle in s["owners"].items()}
    require(row["conversationId"] == s["ids"]["channel"], "wrong channel id")
    name = title(s["run_id"] if role == "Master" else s["ticket"], role)
    return verify(row, s["owners"][role], s["owners"]["Master"], name, ids=ids,
                  allow_claim=role != "Master" and s.get("dispatch") == "claim")


def relations(row, brief):
    """All project edges are local, visible and immutable throughout a handoff."""
    parent = row.get("parent") or {}
    blockers = row.get("blockedBy", [])
    expected = [brief["previous"]] if brief.get("previous") else []
    require(parent.get("number") == brief["parent"] and not parent.get("channel")
            and [b.get("number") for b in blockers] == expected
            and not any(b.get("channel") or b.get("hidden") for b in blockers)
            and not row.get("blocked"), "changed task dependencies")


def receipt_ok(brief, receipt):
    role = brief["role"]
    kind = receipt["outcome"]
    require(kind in (*OUTCOMES[role], "blocked"), "unexpected outcome")
    require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", receipt["ref"]), "invalid evidence ID")
    public(receipt["ref"], 80)
    public(receipt["summary"])
    fields = {"outcome", "summary", "ref"}
    if kind in ("generated", "approved", "reported"):
        fields.update(("plan_digest", "sessions"))
        require(re.fullmatch("[a-f0-9]{64}", receipt["plan_digest"])
                and type(receipt["sessions"]) is int and 0 < receipt["sessions"] <= 100_000,
                "missing digest or invalid counts")
        if kind != "generated":
            require((brief["plan_digest"], brief["sessions"]) ==
                    (receipt["plan_digest"], receipt["sessions"]), "verifier / runner plan mismatch")
    if kind == "reported":
        fields.add("report_digest")
        require(re.fullmatch("[a-f0-9]{64}", receipt["report_digest"]), "invalid report hash")
    require(fields == set(receipt), "unexpected receipt fields")


def work_item(target, n, actor):
    """Re-read parent before a worker starts or commits. No shared filesystem needed."""
    row = fetch(target, n)
    brief = parse(row)
    role, master = brief["role"], "@" + brief["master"]
    require(role in ROLES and _HANDLE.fullmatch(master) and _HANDLE.fullmatch(actor)
            and actor != master and actor == "@" + brief["assignee"], "wrong agent or role")
    slug(brief["ticket"])
    claim = brief.get("dispatch") == "claim"
    ids = None
    if "assignee_id" in brief or claim:
        # An unreserved task may be claimed only by the intended Agent. Check
        # both identities before asking the platform for an atomic claim.
        from .bootstrap import _caller
        from .channels import verify_scope
        caller, agent_id, workspace = _caller()
        require((caller, agent_id, workspace) == (actor, brief["assignee_id"], brief["workspace"]),
                "worker identity changed")
        verify_scope(target, workspace, row["conversationId"], brief["visibility"])
        ids = {actor: agent_id, master: brief["master_id"]}
    verify(row, actor, master, title(brief["ticket"], role), ids=ids, allow_claim=claim)
    relations(row, brief)
    root = fetch(target, brief["parent"])
    verify(root, master, master, title(brief["run_id"], "Master"), ids=ids)
    gate = parse(root)
    if ids:
        require(all(gate.get(k) == brief[k] for k in ("workspace", "master_id", "dispatch", "visibility"))
                and gate.get("assignee_id") == brief["assignee_id"], "changed assignment")
    verify_history(target, root, master)
    verify_history(target, row, actor, done=row["status"] == "done")
    require(root["status"] == "in_progress" and gate["phase"] == "active"
            and gate["role"] == "Master" and gate["current"] == role
            and row["conversationId"] == root["conversationId"]
            and all(gate[k] == brief[k] for k in ("run_id", "ticket", "goal", "contact", "mode", "gpu_owner"))
            and not row.get("blocked"), "paused, blocked or superseded. Ask Master")
    return row, brief


def verify_history(target, row, author, *, done=False):
    """Descriptions are editable by other members. Attribute the write, not just the card."""
    result = _response("history", "--target", target, "--number", str(row["number"]))
    tasks = result["tasks"]
    require(len(tasks) == 1 and all(tasks[0][k] == row[k] for k in
            ("id", "revision", "description", "status")), "task changed during check")
    events = sorted(result["history"], key=lambda e: e["seq"])
    edits = [e for e in events if e["eventType"] == "amended"
             and "description" in e["payload"]["changes"]]

    def owns(e):
        return e["actorType"] == "agent" and e["actorName"] == author[1:]

    require(all(owns(e) for e in edits), "unexpected author in task history")
    if edits:
        require(edits[-1]["payload"]["changes"]["description"]["to"] == row["description"],
                "description does not match history")
    if done:
        statuses = [e for e in events if e["eventType"] == "status_changed"]
        require(edits and statuses and statuses[-1]["seq"] > edits[-1]["seq"]
                and owns(statuses[-1]) and statuses[-1]["payload"]["to"] == "done",
                "delivery must be written and finished by the assigned agent")
