"""Inspect a CoForge team, propose missing Agents, and optionally invite existing ones."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from uuid import uuid4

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


def person_id(handle: str, kind: str, row: dict) -> str:
    """The HTTP inventory can omit IDs. Resolve only the selected people."""
    if (kind not in ("human", "agent") or not _HANDLE.fullmatch(handle)
            or row.get("name") != handle[1:]):
        raise ValueError("expected a matching Workspace handle")
    if "id" not in row:
        result = _read("user", "info", handle)
        row = result.get("user")
        if (result.get("ok") is not True or not isinstance(row, dict)
                or row.get("name") != handle[1:] or row.get("kind") != kind):
            raise RuntimeError("user info did not confirm the requested identity")
    uid = row.get("id")
    if not isinstance(uid, str) or not uid.strip():
        raise RuntimeError("missing Workspace identity ID")
    return uid


def invitation_name(handle: str) -> None:
    if not re.fullmatch(r"@[a-z0-9][a-z0-9_-]{0,31}", handle):
        raise ValueError("channel add-member requires a handle of at most 32 characters")


def creation_name(handle: str) -> None:
    invitation_name(handle)
    if not re.fullmatch(r"@[a-z0-9]+(?:-[a-z0-9]+)*", handle):
        raise ValueError(f"invalid name for an agent:create card: {handle}")


def _team(target: str, owners: dict) -> tuple[dict, dict]:
    _validate_owners(owners)
    if not isinstance(target, str) or not _CHANNEL.fullmatch(target):
        raise ValueError("expected a regular #channel")
    handle, agent_id, workspace_id = _caller()
    if handle != owners["Master"]:
        raise RuntimeError("run as the specified Master Agent")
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


def team_ids(target: str, owners: dict) -> dict:
    """Bind a role map to the server's current Workspace, channel and stable Agent IDs."""
    roster, agents = _team(target, owners)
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


def _propose(target: str, name: str, role: str) -> str:
    brief = next(work for key, _, _, work in _ROLES if key == role)
    body = {"type": "agent:create", "name": name[1:],
            "description": f"CoForge Evolve {role}。{brief}"}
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


def _validate_ids(owners, agents, known, expected_ids):
    if expected_ids is None:
        return
    if (not isinstance(expected_ids, dict) or "Master" not in expected_ids
            or not all(isinstance(i, str) and i for i in expected_ids.values())
            or len(set(expected_ids.values())) != len(expected_ids)
            or set(expected_ids) != {role for role, name in owners.items() if name in known or name in agents}):
        raise RuntimeError("Workspace roster changed. Recheck the selected identities")
    for role, uid in expected_ids.items():
        name = owners[role]
        if name in agents:
            current = agents[name]["id"]
        else:
            current = person_id(name, "agent", known[name])
        if current != uid or known.get(name, {}).get("id", uid) != uid:
            raise RuntimeError("selected Agent identity changed")


def reconcile(state: Path, role: str, action: str, *, absent: bool = False) -> dict:
    """Check one uncertain attempt under the caller's project lock. Never sends.

    Only an operator who independently verified non-delivery may pass absent=True.
    Keep the old intent for audit before allowing a future bootstrap to retry.
    """
    manifest = json.loads((state / "bootstrap.json").read_text(encoding="utf-8"))
    target, owners = manifest["target"], manifest["owners"]
    _validate_owners(owners)
    if role not in owners or role == "Master" or action not in ("invite", "propose"):
        raise ValueError("expected a worker role and invite or propose")
    name = owners[role]
    path = state / f"{role}-{action}.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if (len(records) not in (1, 2) or records[0].get("pending") != action
            or records[0].get("handle") != name):
        raise ValueError("unexpected bootstrap intent. Inspect the original record")
    roster, agents = _team(target, owners)
    inventory = workspace_info()
    if (roster["channelId"] != manifest["channel"]
            or roster["workspaceId"] != manifest["workspace"]
            or inventory["workspace"]["id"] != manifest["workspace"]
            or agents[owners["Master"]]["id"] != manifest["master"]
            or name in _index(inventory, "humans")):
        raise RuntimeError("bootstrap scope changed")
    known = _index(inventory, "agents")
    pinned = records[0].get("agent_id")
    if pinned:
        current = agents[name]["id"] if name in agents else (
            person_id(name, "agent", known[name]) if name in known else None)
        if current != pinned:
            raise RuntimeError("invitation target identity changed")
    if name in agents:
        return dict(handle=name, state="member")
    if action == "propose" and name in known:
        return dict(handle=name, state="invite")
    if action == "invite" and name not in known:
        raise RuntimeError("invitation target no longer visible in the Workspace")
    if len(records) == 2:
        if action == "propose" and records[1].get("message_id"):
            return dict(handle=name, state="await_human", message_id=records[1]["message_id"])
        return dict(handle=name, state="reconcile")
    if absent is not True:
        return dict(handle=name, state="reconcile")
    path.rename(state / f"{role}-{action}-absent-{uuid4().hex}.jsonl")
    directory = os.open(state, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return dict(handle=name, state="retry")


def bootstrap(target: str, owners: dict, state: Path, *, apply: bool = False,
              add_existing: bool = False, expected_ids: dict | None = None) -> dict:
    """Reconcile against live rosters. A lost receipt never implies a safe retry."""
    if add_existing and not apply:
        raise ValueError("--add-existing requires --apply")
    roster, agents = _team(target, owners)
    scope = {"workspace": roster["workspaceId"], "channel": roster["channelId"],
             "master": agents[owners["Master"]]["id"], "target": target, "owners": owners}
    inventory = workspace_info()
    if inventory["workspace"]["id"] != scope["workspace"]:
        raise RuntimeError("Workspace changed during bootstrap")
    if set(owners.values()).intersection(_index(inventory, "humans")):
        raise RuntimeError("a proposed handle also belongs to a human in the Workspace")
    known = _index(inventory, "agents")
    _validate_ids(owners, agents, known, expected_ids)
    for name in set(owners.values()) - agents.keys():
        if name in known:
            invitation_name(name)
        else:
            creation_name(name)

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
            intent = {"pending": action, "handle": name}
            if action == "invite" and expected_ids is not None:
                intent["agent_id"] = expected_ids[role]
            _write(log, intent)
            if action == "propose":
                message = _propose(target, name, role)
                _write(log, {"message_id": message})
                entry.update(state="await_human", message_id=message)
            else:
                _invite(target, name)
                _write(log, {"invited": name})
                entry["state"] = "invited"
    if any(row["state"] == "invited" for row in roles.values()):
        updated, members = _team(target, owners)
        if updated["channelId"] != scope["channel"] or updated["workspaceId"] != scope["workspace"]:
            raise RuntimeError("channel changed after invitation")
        _validate_ids(owners, members, known, expected_ids)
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
    parser.add_argument("--apply", action="store_true", help="post missing Agent creation proposals")
    parser.add_argument("--add-existing", action="store_true", help="also invite existing workspace Agents")
    args = parser.parse_args()
    try:
        result = bootstrap(args.target, json.loads(args.owners.read_text(encoding="utf-8")),
                           args.state, apply=args.apply, add_existing=args.add_existing)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
