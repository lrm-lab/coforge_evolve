"""CoForge Agent CLI adapter for launching a team in a regular channel.

All writes are single attempts. The caller persists intent before invoking them
and re-reads the live roster afterwards. Never treat an error as "not found".
"""
import re

from . import bootstrap, requests
from .coforge import _CHANNEL
from .domains import require


def _target(target):
    require(isinstance(target, str) and _CHANNEL.fullmatch(target), "expected a regular #channel")


def _channel_id(channel, target, visibility):
    require(isinstance(channel, dict) and channel.get("name") == target
            and channel.get("visibility") == visibility
            and isinstance(channel.get("id"), str) and channel["id"].strip(),
            "missing or inconsistent channel identity or visibility")
    return channel["id"]


def lookup(target: str) -> dict | None:
    """Return None only if the channel is absent from the full *visible* inventory.

    A private non-member channel may still reserve the name. Only a successful
    create receipt establishes a newly created ID, never a name conflict.
    """
    _target(target)
    inventory = bootstrap.workspace_info()
    workspace = inventory["workspace"]["id"]
    rows = inventory.get("channels")
    require(isinstance(workspace, str) and isinstance(rows, list),
            "missing Workspace channel inventory")
    indexed = {}
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get("name"), str)
                and _CHANNEL.fullmatch(row["name"]) and row["name"] not in indexed,
                "ambiguous Workspace channel inventory")
        indexed[row["name"]] = row
    if target not in indexed:
        return None
    listed = indexed[target]
    visibility = listed.get("visibility")
    require(visibility in ("private", "public") and listed.get("archived") is False
            and type(listed.get("joined")) is bool, "archived channel or missing channel metadata")
    info = bootstrap._read("channel", "info", "--target", target).get("channel")
    channel_id = _channel_id(info, target, visibility)
    caps = info.get("channelCapabilities")
    require(info.get("archived") is False and info.get("joined") is listed["joined"]
            and isinstance(caps, dict)
            and all(type(caps.get(key)) is bool for key in ("post", "add_member")),
            "channel changed, archived or missing capabilities")
    result = dict(id=channel_id, target=target, workspace=workspace, visibility=visibility,
                  joined=info["joined"], post=caps["post"], add_member=caps["add_member"],
                  admin_basis=info.get("channelAdminBasis"))
    if "description" in info:
        require(isinstance(info["description"], str), "invalid channel description")
        result["description"] = info["description"]
    return result


def create(target: str, visibility: str, *, marker: str | None = None) -> str:
    """Create an empty channel. The optional intent marker is publicly visible."""
    _target(target)
    require(target != "#general" and visibility in ("private", "public"),
            "choose a non-reserved channel name and explicit visibility")
    flags = ["--private"] if visibility == "private" else []
    if marker is not None:
        require(isinstance(marker, str) and marker == marker.strip()
                and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 :=./_-]{0,119}", marker),
                "invalid public channel creation marker")
        flags.extend(["--description", marker])
    receipt = bootstrap._read("channel", "create", "--name", target[1:], *flags)
    require(receipt.get("target") == target, "unexpected channel creation receipt")
    return _channel_id(receipt.get("channel"), target, visibility)


def invite_human(target: str, contact: str) -> None:
    _target(target)
    require(isinstance(contact, str), "expected a human @handle")
    bootstrap.invitation_name(contact)
    receipt = bootstrap._read("channel", "add-member", "--target", target, "--user", contact)
    require(receipt.get("target") == target and receipt.get("added") is True
            and receipt.get("member") == {"kind": "user", "handle": contact},
            "unexpected user invitation receipt, inspect the live roster")


def authority(target: str, master: str) -> dict:
    """Read current channel coordination and the Agent's *own* Workspace role.

    The channel admin basis, workspace role and coordinator are three distinct
    facts. The server chooses the task assignment policy per Workspace. Only a
    successful task assignment proves that *this* assignment was allowed.
    """
    _target(target)
    caller, agent_id, workspace = bootstrap._caller()
    require(caller == master, "expected the designated Master Agent")
    roster = bootstrap.channel_roster(target)
    agents = bootstrap._index(roster, "agents")
    actor = agents.get(master, {})
    require(roster["workspaceId"] == workspace and actor.get("id") == agent_id
            and [h for h, a in agents.items() if a.get("self") is True] == [master],
            "Master identity or Workspace changed")
    server_role = actor.get("serverRole")
    current = requests.read_coordination(target)
    role, coordinator = current["role"], current["coordinator"]
    if role is None and coordinator is None:
        status = "unknown"
    elif role == "member" and coordinator is None:
        status = "unassigned"
    else:
        require(role in ("coordinator", "member") and coordinator in agents
                and (role == "coordinator") == (coordinator == master),
                "coordinator does not match the active channel roster")
        status = "coordinator" if coordinator == master else "other"
    return dict(channel=roster["channelId"], workspace=workspace, master_id=agent_id,
                server_role=server_role, legacy_manager=server_role in ("owner", "admin"),
                coordinator=coordinator, status=status)


def verify_scope(target, workspace, channel_id, visibility):
    """Refuse to post into a renamed, substituted, or newly public room."""
    info = lookup(target)
    require(info and info["workspace"] == workspace and info["id"] == channel_id
            and info["visibility"] == visibility and info["joined"] and info["post"],
            "channel identity, visibility or posting permission changed")
