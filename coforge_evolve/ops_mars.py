"""Copy one approved note between an ops role and its dedicated local MARS Agent Space."""
import argparse
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from uuid import UUID, uuid5

from . import ops_memory
from .domains import digest, require, slug
from .ops_sources import _json

_PORT = 14244
_TITLE = "CoForge Evolve/"


def _uuid(value):
    require(isinstance(value, str) and str(UUID(value)) == value, "invalid MARS identifier")
    return value


def _profile(folder, owner, workspace):
    """The operator installs original create-space and issue receipts on a trusted host."""
    require(folder.absolute() == folder.resolve(strict=True), "expected a direct MARS profile path")
    for path in (folder, folder / "space.json", folder / "grant.json"):
        info = path.lstat()
        kind_ok = stat.S_ISDIR(info.st_mode) if path == folder else (
            stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 8192)
        require(kind_ok and info.st_mode & 0o077 == 0 and info.st_uid == os.geteuid(),
                "use a private MARS profile and regular receipt files")
    space, grant = [_json((folder / f).read_text(encoding="utf-8")) for f in ("space.json", "grant.json")]
    key = _uuid(space["space"])
    require(space == dict(kind="agent", owner=slug(owner), workspace=slug(workspace), space=key)
            and grant["space"] == key and grant["subject"] == owner
            and grant["role"] in ("read", "write")
            and re.fullmatch(r"mars_[A-Za-z0-9_-]{43}", grant["token"]), "wrong MARS role or space")
    _uuid(grant["credential"])
    return grant


def _request(grant, *, entry=None, payload=None):
    # Use the standalone scoped API on the trusted loopback only. No proxies or redirects.
    space = grant["space"]
    path = f"/v1/spaces/{space}/entries"
    if entry:
        path += "/" + _uuid(entry)
    body = json.dumps(payload, ensure_ascii=False).encode() if payload else None
    headers = {"Authorization": "Bearer " + grant["token"], "Content-Type": "application/json"}
    try:
        with closing(HTTPConnection("127.0.0.1", _PORT, timeout=15)) as client:
            client.request("POST" if body else "GET", path, body=body, headers=headers)
            with client.getresponse() as response:
                require(response.status == 200, "MARS access denied or record unavailable")
                raw = response.read(65537)
                require(len(raw) <= 65536, "unexpected MARS response size")
                record = _json(raw.decode("utf-8"))
    except (OSError, HTTPException):
        raise ValueError("MARS request failed, reconcile before retrying the same plan") from None
    key = _uuid(record["id"])
    require(record["space"] == space and (not entry or key == entry)
            and record["collection"] == "memories" and record["kind"] == "insight"
            and type(record["version"]) is int and record["version"] > 0
            and isinstance(record["title"], str) and record["title"].startswith(_TITLE),
            "expected a current Evolve insight from this Agent Space")
    return record


def bridge(root, owner, workspace, profile, operation, key, *, execute=False, approved_digest=None):
    grant = _profile(profile, owner, workspace)
    space = grant["space"]
    require(operation in ("push", "pull"), "choose push or pull")
    if operation == "pull":
        record = _request(grant, entry=_uuid(key))
        prefix = f"mars/{space}/{key}/"
        note = ops_memory._entry(owner, dict(cell=record["title"][len(_TITLE):], text=record["body"],
                                              source_id=prefix + str(record["version"])))
    else:
        require(grant["role"] == "write", "read-only MARS grant")
        note = next((n for n in ops_memory.recall(root, owner) if n["id"] == key), None)
        require(note and re.fullmatch("supervised-[a-f0-9]{64}", note["source_id"])
                and note["text"] == note["text"].strip(), "select an active supervised experience")
    binding = dict(operation=operation, owner=owner, workspace=workspace, space=space,
                   credential=grant["credential"], store_digest=digest(str(root.resolve())),
                   note_id=note["id"], cell=note["cell"])
    plan = dict(binding, approval=digest(binding), executed=False)
    if not execute:
        return plan
    require(approved_digest == plan["approval"], "review this exact memory and destination")
    if operation == "pull":
        # A new version is never appended alongside a stale one. Do not resurrect retired notes.
        active = ops_memory.recall(root, owner)
        if note not in active:
            archived = ops_memory._store(root, owner, archived=True)
            require(not any((row["cell"], row["text"]) == (note["cell"], note["text"]) for row in archived),
                    "experience retired, restore explicitly")
            for row in active:
                require(not row["source_id"].startswith(prefix) and
                        (row["cell"], row["text"]) != (note["cell"], note["text"]),
                        "conflicting or duplicate local memory")
            ops_memory.remember(root, owner, [note], expected=active)
    else:
        fields = dict(kind="insight", title=_TITLE + note["cell"], body=note["text"])
        payload = dict(fields, request_id=str(uuid5(UUID(space), key)))
        record = _request(grant, payload=payload)
        require(all(record[k] == value for k, value in fields.items()), "MARS write conflict")
    return dict(plan, executed=True, entry=record["id"], version=record["version"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("push", "pull"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--id", required=True, help="push local note SHA-256 or pull MARS entry UUID")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approved-digest")
    a = parser.parse_args(argv)
    try:
        result = bridge(a.root, a.owner, a.workspace, a.profile, a.operation, a.id,
                        execute=a.execute, approved_digest=a.approved_digest)
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, RecursionError):
        parser.error("MARS handoff failed. Check private profile, scope, record and approval before retrying.")


if __name__ == "__main__":
    main()
