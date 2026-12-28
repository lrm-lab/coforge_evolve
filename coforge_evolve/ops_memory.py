"""Private, scoped operations notes. Only the explicit bridge calls CoForge."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess

from .domains import digest, require, slug
from .ops_sources import require_clean


def _entry(owner, raw):
    fields = {"cell", "text", "source_id"}
    require(isinstance(raw, dict) and set(raw) in (fields, fields | {"id"}),
            "expected an operations note, not a transcript or evaluation record")
    text, source = raw["text"], raw["source_id"]
    require(isinstance(text, str) and 0 < len(text) <= 4096 and text.strip() and "\0" not in text,
            "invalid memory text")
    require(isinstance(source, str) and 0 < len(source) <= 256 and source.strip()
            and source.isprintable(), "invalid memory source")
    entry = dict(cell=slug(raw["cell"]), text=text, source_id=source)
    require_clean(entry)
    key = digest([owner, entry])
    require(raw.get("id", key) == key, "memory identity mismatch")
    return dict(entry, id=key)


def _store(root, owner, *, entries=(), ids=(), active=None, archived=False, expected=None):
    """One private directory per role. A batch either commits completely or rolls back."""
    folder = Path(root) / slug(owner)
    path = folder / "notes.sqlite3"
    require(not folder.parent.is_symlink() and not folder.is_symlink()
            and not path.is_symlink(), "symlink in memory store")
    if not entries and not path.exists():
        require(active is None, "unknown memory")
        return []
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = folder.stat()
    require(info.st_mode & 0o077 == 0 and (not hasattr(os, "geteuid") or info.st_uid == os.geteuid()),
            "memory directory must be private")
    try:
        path.touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        require(path.is_file() and path.stat().st_nlink == 1, "invalid memory file")
    # SQLite handles concurrent writers on the local host. Never share a writable
    # store with a sandbox, a model process, or an untrusted operating-system user.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS notes "
                   "(id TEXT PRIMARY KEY, owner TEXT, cell TEXT, text TEXT, source_id TEXT, active INTEGER)")
        if entries:
            # Replaying evidence must not reactivate a retired note.
            db.executemany("INSERT INTO notes VALUES (:id, :owner, :cell, :text, :source_id, 1) "
                           "ON CONFLICT(id) DO NOTHING",
                           (dict(row, owner=owner) for row in entries))
        if active is not None:
            require(ids and not isinstance(ids, str), "select at least one memory ID")
            for key in ids:
                require(isinstance(key, str) and db.execute(
                    "UPDATE notes SET active=? WHERE owner=? AND id=?", (active, owner, key)
                ).rowcount == 1, "unknown memory")
        rows = db.execute("SELECT id,cell,text,source_id FROM notes WHERE owner=? AND active=? "
                          "ORDER BY rowid", (owner, not archived))
        result = [_entry(owner, dict(id=k, cell=c, text=t, source_id=s)) for k, c, t, s in rows]
        if expected is not None:
            # The insert owns the SQLite write lock. Roll it back if another
            # round changed this snapshot, but let identical retries succeed.
            require(result == expected + entries, "memory advanced or retired; rebase the round")
        return result


def remember(root, owner, entries, *, expected=None):
    """Only pass approved, sanitized experience from the development side."""
    return _store(root, owner, entries=[_entry(owner, row) for row in entries], expected=expected)


def recall(root, owner):
    return _store(root, owner)


def retire(root, owner, ids):
    return _store(root, owner, ids=ids, active=False)


def restore(root, owner, ids):
    return _store(root, owner, ids=ids, active=True)


def _cli(*args):
    try:
        response = subprocess.run(["coforge", *args, "--json"], check=True, timeout=30,
                                  capture_output=True, encoding="utf-8", stdin=subprocess.DEVNULL)
        payload = json.loads(response.stdout)
    except (ValueError, OSError, subprocess.SubprocessError):
        raise RuntimeError("CoForge CLI failed; check identity and reconcile local memory") from None
    require(isinstance(payload, dict), "invalid CoForge response")
    return payload


def _one(result, key):
    rows = result.get("entries")
    require(not result.get("incomplete") and isinstance(rows, list) and len(rows) == 1 and
            isinstance(rows[0], dict), "require one complete CoForge entry")
    row = rows[0]
    require(row.get("key") == key and row.get("status") == "active"
            and row.get("kind") == "experience" and "conversationId" not in row
            and re.fullmatch("[0-9a-f]{64}", str(row.get("revision", ""))),
            "expected a current Agent-local experience")
    return row


def bridge(root, owner, workspace, *, key=None, cell=None, note_id=None,
           execute=False, approved_digest=None):
    """Copy one reviewed item. Do not grant access to team memory or scan other entries."""
    slug(workspace)
    slug(owner)
    require(bool(key) != bool(note_id), "select pull or push")
    identity = _cli("whoami")
    data = identity.get("data") or {}
    require(identity.get("ok") is True and data.get("serverConfirmed") is True
            and data.get("clientMode") == "daemon-managed" and data.get("workspaceId") == workspace
            and data.get("agentId") == owner and data["server"]["agent"]["id"] == owner,
            "expected confirmed CoForge Agent in the specified workspace")
    if key:
        require(re.fullmatch("[a-z0-9][a-z0-9_-]{0,79}", key), "invalid key")
        record = _one(_cli("memory", "get", "--scope", "local", "--key", key), key)
        note = _entry(owner, dict(cell=cell, text=record["content"],
                                  source_id=f"coforge/{workspace}/{key}/{record['revision']}"))
    else:
        note = next((n for n in recall(root, owner) if n["id"] == note_id), None)
        require(note is not None, "unknown active memory")
    operation = "pull" if key else "push"
    target = key or "evolve-" + note["id"]
    binding = dict(operation=operation, owner=owner, workspace=workspace, cell=note["cell"],
                   key=target, note_id=note["id"])
    plan = dict(binding, approval=digest(binding), executed=False)
    if not execute:
        return plan
    require(approved_digest == plan["approval"], "review this exact note and destination")
    if key:
        active = remember(root, owner, [note])
        require(any(n["id"] == note["id"] for n in active), "note retired; restore explicitly")
    else:
        source = "coforge-evolve/" + note["id"]
        args = ["--scope", "local", "--key", target]
        try:
            result = _cli("memory", "save", *args, "--revision", "new", "--kind", "experience",
                          "--title", "Ops " + note["cell"], "--source", source, "--content", note["text"])
        except RuntimeError:
            # A retry may have lost the original receipt. Never overwrite a conflict.
            result = _cli("memory", "get", *args)
        entry = _one(result, target)
        require(entry.get("content") == note["text"] and entry.get("source") == source,
                "CoForge memory conflict; reconcile manually")
        plan["revision"] = entry["revision"]
    return dict(plan, executed=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["list", "retire", "restore", "push", "pull"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--workspace")
    parser.add_argument("--key")
    parser.add_argument("--cell")
    parser.add_argument("--id")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approved-digest")
    a = parser.parse_args(argv)
    try:
        if a.operation in ("pull", "push"):
            require((a.operation == "pull" and a.key and a.cell and not a.id)
                    or (a.operation == "push" and a.id and not a.key and not a.cell),
                    "pull needs --key and --cell; push needs --id")
            result = bridge(a.root, a.owner, a.workspace, key=a.key, cell=a.cell, note_id=a.id,
                            execute=a.execute, approved_digest=a.approved_digest)
        else:
            if a.operation != "list":
                require(a.id and a.execute, "use --id and --execute for local status changes")
                (retire if a.operation == "retire" else restore)(a.root, a.owner, [a.id])
            # No text or source metadata in shared CLI logs.
            result = {state: [dict(id=n["id"], cell=n["cell"]) for n in
                              _store(a.root, a.owner, archived=archived)]
                      for state, archived in (("active", False), ("retired", True))}
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
