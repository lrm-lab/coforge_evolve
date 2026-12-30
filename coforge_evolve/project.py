"""A project coordinator, four accountable leads and independently staffed workstreams."""
from . import board
from .coforge import _CHANNEL, _HANDLE, _validate_owners
from .domains import digest, require, slug

PURPOSE = {
    "Diagnosis": "核查环境、分格覆盖和失败证据",
    "Generator": "合成成对任务和无关扰动，交付题包摘要",
    "Verifier": "独立复算答案，检查泄漏、错误捷径和副作用",
    "Runner": "复核执行合同、预算、权重与采样记录",
}


def plan(config):
    require(set(config) == {"project", "hub", "master", "streams"}, "invalid project team")
    project, hub, master = slug(config["project"]), config["hub"], config["master"]
    require(_CHANNEL.fullmatch(hub) and set(config["streams"]) == set(board.ROLES),
            "provide a hub and all four streams")
    owners = {"Master": master}
    for role, stream in config["streams"].items():
        owners[role] = stream["lead"]
    _validate_owners(owners)
    people = set(owners.values())
    channels = {hub: dict(owners)}
    steps = []
    for role in board.ROLES:
        stream = config["streams"][role]
        channel = stream["channel"]
        require(set(stream) - {"provision_by"} == {"lead", "channel", "workers", "reviewers"}
                and stream.get("provision_by", "master") in ("master", "lead")
                and _CHANNEL.fullmatch(channel), "invalid workstream")
        seats = channels.setdefault(channel, {"Master": master})
        seats[role] = stream["lead"]
        workers, reviewers = stream["workers"], stream["reviewers"]
        require(isinstance(workers, list) and isinstance(reviewers, list)
                and bool(workers) == bool(reviewers), "staff both execution and independent review")
        for kind, handles in (("worker", workers), ("reviewer", reviewers)):
            for index, actor in enumerate(handles, 1):
                require(isinstance(actor, str) and _HANDLE.fullmatch(actor) and actor not in people,
                        "each execution/review seat requires a distinct Agent")
                people.add(actor)
                seats[f"{role}-{kind}-{index}"] = actor
        steps.append(dict(role=role, channel=channel, lead=stream["lead"], workers=workers,
                          reviewers=reviewers, deliver_to=hub, purpose=PURPOSE[role]))
    coordinators = {hub: master}
    for channel in channels:
        leads = [step["lead"] for step in steps if step["channel"] == channel]
        if channel != hub:
            coordinators[channel] = leads[0] if len(leads) == 1 else master
    return dict(project=project, hub=hub, owners=owners, channels=channels, steps=steps,
                proposed_coordinators=coordinators,
                agent_count=len(people), team_digest=digest(config), training_authorized=False)


def inspect_project(config, target):
    from .bootstrap import _read
    result = plan(config)
    require(target == result["hub"], "project hub mismatch")
    context = _read("project", "context", result["project"])
    project = context.get("project") or {}
    require(project.get("slug") == result["project"] and project.get("id"),
            "project coordinator context unavailable")
    return result, project["id"]


def team_ids(config, target):
    from .bootstrap import team_ids as roster_ids
    topology, project_id = inspect_project(config, target)
    all_ids = {}
    members = {}
    for channel, seats in topology["channels"].items():
        group = roster_ids(channel, seats, project=True)
        for role, handle in seats.items():
            identity = group["agents"][role]
            require(members.setdefault(handle, identity) == identity, "changed Agent across channels")
        all_ids[channel] = group
    hub = all_ids[target]
    require(len({g["workspace"] for g in all_ids.values()}) == 1
            and len({g["channel"] for g in all_ids.values()}) == len(all_ids)
            and len(set(members.values())) == len(members), "project roster mismatch")
    return dict(workspace=hub["workspace"], channel=hub["channel"], project=project_id,
                agents={role: hub["agents"][role] for role in topology["owners"]},
                channels=all_ids, members=members)


def assemble(config, target, state, *, apply, add_existing):
    from .bootstrap import bootstrap
    from .pack import persist_once, read
    topology, project_id = inspect_project(config, target)
    scope = dict(project_id=project_id, team_digest=topology["team_digest"])
    manifest = state / "project-team.json"
    if apply:
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        persist_once(manifest, scope)
    if manifest.exists():
        require(read(manifest) == scope, "project team changed during assembly")
    status = {}
    delegated = {role for role, step in config["streams"].items() if step.get("provision_by") == "lead"}
    for channel, seats in topology["channels"].items():
        owned = {key: name for key, name in seats.items()
                 if not any(key.startswith(role + "-") for role in delegated)}
        current = bootstrap(channel, owned, state / channel[1:], apply=apply,
                            add_existing=add_existing, project=topology["project"])
        if owned != seats:
            from .bootstrap import _index, channel_roster
            roster = _index(channel_roster(channel), "agents")
            for key in seats.keys() - owned.keys():
                name = seats[key]
                current["roles"][key] = dict(handle=name, state="member" if name in roster else "await_lead",
                                             status=roster.get(name, {}).get("status", "unknown"))
                current["ready"] &= name in roster
                current["all_online"] &= current["roles"][key]["status"] == "online"
        status[channel] = current
        # Propose a missing lead once in the hub before inviting them elsewhere.
        if channel == target and not status[channel]["ready"] and apply:
            break
    return dict(project=topology["project"], channels=status,
                ready=all(s["ready"] for s in status.values()),
                all_online=all(s["all_online"] for s in status.values()))


def assemble_stream(config, role, target, state, *, apply, add_existing):
    """A lead can provision only the explicitly delegated third tier."""
    from .bootstrap import bootstrap
    topology = plan(config)
    step = config["streams"][role]
    require(target == step["channel"] and step.get("provision_by") == "lead",
            "stream must delegate provisioning to the lead in this channel")
    seats = {key: value for key, value in topology["channels"][target].items()
             if key == role or key.startswith(role + "-")}
    return bootstrap(target, seats, state / role, apply=apply, add_existing=add_existing,
                     project=topology["project"], coordinator=role)
