"""Select four independent colleagues from an authorized pool or draft role handles."""

import re

from . import bootstrap
from .coforge import _HANDLE, _ROLES, _validate_owners
from .domains import digest, require, slug


def _project_name(run_id: str, role: str) -> str:
    # Run IDs may contain repeated or trailing hyphens. Agent names may not.
    # Channel invitations allow only 32 characters despite the longer account
    # limit. Leave space for "evolve-", "-generator" and a collision suffix.
    stem = re.sub("-+", "-", run_id).rstrip("-")
    if stem != run_id or len(stem) > 13:
        stem = stem[:3].rstrip("-") + "-" + digest(run_id)[:9]
    return f"@evolve-{stem}-{role.lower()}"


def _validate(inventory, master, owners):
    _validate_owners(owners)
    agents = bootstrap._index(inventory, "agents")
    humans = bootstrap._index(inventory, "humans")
    require(master == owners["Master"] and master in agents, "expected the current Master")
    require(not set(owners.values()).intersection(humans), "role handle matches a human")
    for handle in owners.values():
        if handle != master:
            bootstrap.invitation_name(handle)
        if handle not in agents:
            bootstrap.creation_name(handle)


def select(inventory, master, run_id, *, owners=None, candidates=None):
    """An explicit role map wins. Otherwise preserve the authorized pool's order
    within online/offline groups. Never choose by untrusted profile text.
    """
    slug(run_id)
    if owners is not None:
        _validate(inventory, master, owners)
        return dict(owners)
    agents = bootstrap._index(inventory, "agents")
    humans = bootstrap._index(inventory, "humans")
    require(isinstance(master, str) and master in agents, "Master absent from Workspace")
    pool = []
    if candidates is not None:
        require(isinstance(candidates, (list, tuple)), "expected a list of eligible Agents")
        for handle in candidates:
            require(isinstance(handle, str) and _HANDLE.fullmatch(handle)
                    and handle in agents and handle not in humans and handle != master
                    and handle not in pool, "invalid or ambiguous candidate")
            pool.append(handle)
        pool.sort(key=lambda name: agents[name].get("status") != "online")

    selected = {"Master": master}
    for role, *_ in _ROLES[1:]:
        if pool:
            selected[role] = pool.pop(0)
            continue
        preferred = _project_name(run_id, role)
        handle = preferred
        n = 1
        # Without an explicit pool, only the exact project-role account is reusable.
        # Never treat a similar name or a suffixed collision as evidence of ownership.
        while (handle in humans or handle in selected.values()
               or (handle in agents and (candidates is not None or handle != preferred))):
            n += 1
            suffix = f"-{n}"
            handle = preferred[:33-len(suffix)].rstrip("-") + suffix
        selected[role] = handle
    _validate(inventory, master, selected)
    return selected


def identities(inventory, owners, contact):
    """Bind known identities only. A proposed Agent still has no server ID."""
    _validate(inventory, owners["Master"], owners)
    humans = bootstrap._index(inventory, "humans")
    agents = bootstrap._index(inventory, "agents")
    require(isinstance(contact, str) and _HANDLE.fullmatch(contact)
            and contact in humans and contact not in agents, "expected a unique human contact")
    human = bootstrap.person_id(contact, "human", humans[contact])
    ids = {role: bootstrap.person_id(name, "agent", agents[name])
           for role, name in owners.items() if name in agents}
    require(len(set(ids.values())) == len(ids) and human not in ids.values(),
            "ambiguous Workspace identity")
    return {"human": human, "agents": ids}
