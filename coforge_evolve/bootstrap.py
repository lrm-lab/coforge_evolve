"""Inspect a CoForge team, propose missing Agents, and optionally invite existing ones."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from .coforge import _CHANNEL, _HANDLE, _ROLES, _validate_owners


def _run(*args: str, body: str | None = None) -> str:
    try:
        return subprocess.run(
            ["coforge", *args], input=body, stdin=subprocess.DEVNULL if body is None else None,
            capture_output=True, timeout=45, check=True, encoding="utf-8",
        ).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        # Never echo profile paths, credentials, or untrusted proxy responses.
        raise RuntimeError(f"coforge {args[0]} failed. Check login and reconcile any pending write.") from None


def _read(*args: str) -> dict:
    try:
        result = json.loads(_run(*args, "--json"))
    except ValueError:
        result = None
    if not isinstance(result, dict):
        raise RuntimeError(f"unexpected coforge {args[0]} response")
    return result


def _caller() -> tuple[str, str, str]:
    answer = _read("whoami")
    try:
        data = answer["data"]
        agent = data["server"]["agent"]
        handle = "@" + agent["name"]
        if (answer["ok"] is True and data["serverConfirmed"] is True
                and _HANDLE.fullmatch(handle) and isinstance(agent["id"], str) and agent["id"]
                and isinstance(data["workspaceId"], str) and data["workspaceId"]):
            return handle, agent["id"], data["workspaceId"]
    except (KeyError, TypeError):
        pass
    raise RuntimeError("coforge whoami did not confirm the Agent and Workspace")


def identity() -> str:
    """Return the server-confirmed @handle, never a local profile name."""
    return _caller()[0]


def _index(result: dict, key: str, field: str = "name") -> dict:
    rows = result.get(key)
    if not isinstance(rows, list):
        raise RuntimeError(f"missing {key} roster")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(field), str) or not row[field]:
            raise RuntimeError(f"invalid {key} roster")
        handle = "@" + row[field]
        if handle in indexed:
            raise RuntimeError(f"duplicate {key} handle")
        indexed[handle] = row
    return indexed


def channel_roster(target: str) -> dict:
    """A named, active channel only. Never infer membership from a DM or display name."""
    if not isinstance(target, str) or not _CHANNEL.fullmatch(target):
        raise ValueError("expected a regular #channel")
    result = _read("channel", "members", "--target", target)
    if (result.get("target") != target or result.get("archived") is not False
            or not isinstance(result.get("workspaceId"), str) or not result["workspaceId"]
            or not isinstance(result.get("channelId"), str) or not result["channelId"]):
        raise RuntimeError("channel identity missing, mismatched, or archived")
    ids = [agent.get("id") for agent in _index(result, "agents").values()]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise RuntimeError("expected distinct stable Agent IDs on the channel roster")
    _index(result, "humans", "username")
    return result


def workspace_info() -> dict:
    result = _read("workspace", "info")
    if not isinstance(result.get("workspace"), dict) or not result["workspace"].get("id"):
        raise RuntimeError("missing Workspace identity")
    _index(result, "agents")
    _index(result, "humans")
    return result


def _team(target: str, owners: dict, *, project=False, coordinator="Master") -> tuple[dict, dict]:
    if not project:
        _validate_owners(owners)
    if not isinstance(target, str) or not _CHANNEL.fullmatch(target):
        raise ValueError("expected a regular #channel")
    handle, agent_id, workspace_id = _caller()
    if handle != owners[coordinator]:
        raise RuntimeError(f"run as the specified {coordinator} Agent")
    roster = channel_roster(target)
    agents = _index(roster, "agents")
    caller = agents.get(handle, {})
    if (workspace_id != roster["workspaceId"] or caller.get("id") != agent_id
            or [row.get("id") for row in agents.values() if row.get("self") is True] != [agent_id]):
        raise RuntimeError("Master is not the caller in this Workspace and channel")
    if set(owners.values()).intersection(_index(roster, "humans", "username")):
        raise RuntimeError("a proposed handle also belongs to a human in the channel")
    return roster, agents


def check_team(target: str, owners: dict) -> None:
    """Check identity and membership. Online status alone cannot prove a working runtime."""
    team_ids(target, owners)


def team_ids(target: str, owners: dict, *, project=False) -> dict:
    """Bind a role map to the server's current Workspace, channel and stable Agent IDs."""
    roster, agents = _team(target, owners, project=project)
    missing = [role for role, name in owners.items() if name not in agents]
    if missing:
        raise RuntimeError("missing channel Agents, run bootstrap for " + ", ".join(missing))
    return {"workspace": roster["workspaceId"], "channel": roster["channelId"],
            "agents": {role: agents[name]["id"] for role, name in owners.items()}}


def _write(log, value: dict) -> None:
    log.write(json.dumps(value) + "\n")
    log.flush()
    os.fsync(log.fileno())
    # Persist the directory entry for a newly created fence before the remote write.
    directory = os.open(Path(log.name).parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _propose(target: str, name: str, role: str, project=None) -> str:
    lead = role.split("-")[0]
    brief = next(work for key, _, _, work in _ROLES if key == lead)
    if "-reviewer-" in role:
        brief = "独立复核该分项的产物，验证反例，交付证据编号。"
    elif "-worker-" in role:
        brief = "在分项主管授权范围内执行。" + brief
    body = {"type": "agent:create", "name": name[1:],
            "description": f"CoForge Evolve {role}。{brief}"}
    if project:
        body.update(project=project, roleNote=role)
    # action prepare reads JSON on stdin, but returns a human-readable receipt.
    text = _run("action", "prepare", "--target", target, body=json.dumps(body, ensure_ascii=False))
    match = re.match(rf"Action card posted to {re.escape(target)} as message "
                     r"([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}) \(short ", text, re.I)
    if not match:
        raise RuntimeError("missing action card receipt, inspect the channel before continuing")
    return match[1]


def _invite(target: str, name: str) -> None:
    result = _read("channel", "add-member", "--target", target, "--agent", name)
    if (result.get("target") != target or result.get("added") is not True
            or result.get("member") != {"kind": "agent", "handle": name}):
        raise RuntimeError("unexpected invitation receipt, check the live roster")


def bootstrap(target: str, owners: dict, state: Path, *, apply: bool = False,
              add_existing: bool = False, project=None, coordinator="Master") -> dict:
    """Reconcile against live rosters. A lost receipt never implies a safe retry."""
    if add_existing and not apply:
        raise ValueError("--add-existing requires --apply")
    roster, agents = _team(target, owners, project=project, coordinator=coordinator)
    scope = {"workspace": roster["workspaceId"], "channel": roster["channelId"],
             "master": agents[owners[coordinator]]["id"], "target": target, "owners": owners}
    if project:
        scope["project"] = project
    inventory = workspace_info()
    if inventory["workspace"]["id"] != scope["workspace"]:
        raise RuntimeError("Workspace changed during bootstrap")
    if set(owners.values()).intersection(_index(inventory, "humans")):
        raise RuntimeError("a proposed handle also belongs to a human in the Workspace")
    known = _index(inventory, "agents")
    for name in set(owners.values()) - agents.keys() - known.keys():
        if not re.fullmatch(r"@[a-z0-9]+(?:-[a-z0-9]+)*", name):
            raise ValueError(f"invalid name for an agent:create card: {name}")

    manifest = state / "bootstrap.json"
    if apply:
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            with manifest.open("x", encoding="utf-8") as out:
                _write(out, scope)
        except FileExistsError:
            pass
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != scope:
        raise ValueError("team receipt belongs to another Workspace, channel, Master, or role map")

    roles = {}
    for role, name in owners.items():
        entry = roles[role] = {"handle": name}
        if name in agents:
            entry.update(state="member", status=agents[name].get("status", "unknown"))
            continue
        action = "invite" if name in known else "propose"
        path = state / f"{role}-{action}.jsonl"
        if path.exists():
            # A timeout can occur after a successful write. Only a fresh live roster
            # can supersede the fence. Never reissue the same card or invitation.
            records = path.read_text(encoding="utf-8").splitlines()
            entry["state"] = "reconcile"
            if action == "propose" and len(records) == 2:
                message = json.loads(records[1]).get("message_id")
                if message:
                    entry.update(state="await_human", message_id=message)
            continue
        if not apply or (action == "invite" and not add_existing):
            entry["state"] = action
            continue
        with path.open("x", encoding="utf-8") as log:
            _write(log, {"pending": action, "handle": name})
            if action == "propose":
                message = _propose(target, name, role, project)
                _write(log, {"message_id": message})
                entry.update(state="await_human", message_id=message)
            else:
                _invite(target, name)
                _write(log, {"invited": name})
                entry["state"] = "invited"
    if any(row["state"] == "invited" for row in roles.values()):
        updated, members = _team(target, owners, project=project, coordinator=coordinator)
        if updated["channelId"] != scope["channel"] or updated["workspaceId"] != scope["workspace"]:
            raise RuntimeError("channel changed after invitation")
        for row in roles.values():
            live = members.get(row["handle"])
            if live:
                row.update(state="member", status=live.get("status", "unknown"))
            elif row["state"] in ("member", "invited"):
                row["state"] = "reconcile"
    return {"target": target, "roles": roles,
            "ready": all(row["state"] == "member" for row in roles.values()),
            "all_online": all(row.get("status") == "online" for row in roles.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--owners", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="persistent team receipt directory")
    parser.add_argument("--stream", choices=["Diagnosis", "Generator", "Verifier", "Runner"],
                        help="as the selected lead, assemble just your own stream")
    parser.add_argument("--apply", action="store_true", help="post missing Agent creation proposals")
    parser.add_argument("--add-existing", action="store_true", help="also invite existing workspace Agents")
    args = parser.parse_args()
    try:
        from .project import assemble, assemble_stream
        owners = json.loads(args.owners.read_text(encoding="utf-8"))
        if args.stream:
            result = assemble_stream(owners, args.stream, args.target, args.state,
                                     apply=args.apply, add_existing=args.add_existing)
        elif "streams" in owners:
            result = assemble(owners, args.target, args.state, apply=args.apply, add_existing=args.add_existing)
        else:
            result = bootstrap(args.target, owners, args.state, apply=args.apply, add_existing=args.add_existing)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
