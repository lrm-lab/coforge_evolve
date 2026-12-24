"""Bounded follow-ups owned by the Master. The caller holds the launch lock.

The reminder CLI has no JSON output. Writes return short IDs, paged lists
return full UUIDs. Never retry an uncertain write from absence on a list.
"""
import json
import re
from secrets import token_hex

from . import bootstrap
from .coforge import _CHANNEL
from .comms import _UUID
from .domains import require, slug

_LIMIT = 3
_ROW = re.compile(r'#([a-fA-F0-9-]+) \[(scheduled|fired|canceled)\] '
                  r'\((one-time|recurring · [^"]+)\) next=[^"]+ (".*")')
_NEXT = re.compile(r"Next page: coforge reminder list --all --limit 100 "
                   r"--cursor ([A-Za-z0-9_-]+\.[A-Za-z0-9_-]{43})")
_BAD = "unconfirmed reminder result"


def _row(line, *, full):
    match = _ROW.fullmatch(line)
    require(match, _BAD)
    uid, status, kind, title = match.groups()
    require(_UUID.fullmatch(uid) if full else re.fullmatch("[0-9a-f]{8}", uid), _BAD)
    return uid, status, kind, json.loads(title)


def _list():
    """Read bounded pages without executing printed continuation commands."""
    seen, flags = set(), []
    for _ in range(10):
        output = bootstrap._run("reminder", "list", "--all", "--limit", "100", *flags)
        lines = output.rstrip("\n").split("\n")
        more = _NEXT.fullmatch(lines[-1])
        if more:
            lines.pop()
        if lines == ["No reminders."] and not more:
            return
        require(0 < len(lines) <= 100, _BAD)
        for line in lines:
            yield _row(line, full=True)
        if not more:
            return
        cursor = more[1]
        require(cursor not in seen and len(cursor) <= 1024 and not cursor.startswith("-"), _BAD)
        seen.add(cursor)
        flags = ["--cursor", cursor]
    raise ValueError(_BAD)


def _refresh(wake, *, absent=False):
    # A collision, edit or partial listing cannot certify a cancellation target.
    matches = [(uid, status, kind, title) for uid, status, kind, title in _list()
               if uid == wake["id"] or title == wake.get("title")]
    if not wake.get("title"):
        return
    if (not matches and absent is True and wake["pending"] == "schedule"
            and not wake.get("prefix") and not wake["id"]):
        wake.update(status="absent", pending=None, title=None)
        return
    require(len(matches) == 1, _BAD)
    uid, status, kind, title = matches[0]
    require(kind == "one-time" and title == wake["title"] and wake["id"] in (None, uid)
            and uid.startswith(wake.get("prefix", "")), _BAD)
    if wake["pending"] == "cancel" and status == "scheduled" and absent is not True:
        raise ValueError(_BAD)
    wake.update(id=uid, status=status, pending=None)


def _write(store, wake, operation, args, expected):
    wake.update(pending=operation, status="reconcile")
    store.save()
    response = bootstrap._run("reminder", operation, *args)
    prefix, status, kind, title = _row(response.rstrip("\n"), full=False)
    require(status == expected and title == wake["title"] and kind == "one-time"
            and (not wake["id"] or wake["id"].startswith(prefix)), _BAD)
    wake["prefix"] = prefix
    _refresh(wake)


def _sync(store, operation, absent=False):
    data = store.data
    current = data.get("wake", {})
    if operation == "schedule":
        if data["phase"] not in ("assembling", "waiting_online"):
            return current
    elif not current:
        return {}
    if current.get("status") in ("canceled", "exhausted"):
        return current
    cfg = data["config"]
    wake = data.setdefault("wake", dict(status="unavailable", attempts=0, id=None, pending=None))
    try:
        require(bootstrap._caller() == (cfg["owners"]["Master"], data["identities"]["agents"]["Master"],
                                         data["workspace"]), "wrong reminder owner")
        _refresh(wake, absent=absent)
        if operation == "cancel" and wake["status"] == "scheduled":
            _write(store, wake, "cancel", ["--id", wake["id"]], "canceled")
        elif operation == "schedule" and wake["status"] in ("fired", "absent", "unavailable"):
            if wake["attempts"] >= _LIMIT:
                wake["status"] = "exhausted"
            else:
                target, anchor = cfg["target"], data["receipts"]["brief"]
                require(_CHANNEL.fullmatch(target) and _UUID.fullmatch(anchor), _BAD)
                n = wake["attempts"] + 1
                # Event titles may be visible on the anchor. No DM, local path or goal here.
                title = f"Evolve {slug(cfg['run_id'])} 检查组队进度 {n}/{_LIMIT} [{token_hex(8)}]"
                wake.update(attempts=n, id=None, title=title)
                wake.pop("prefix", None)
                _write(store, wake, "schedule", ["--title", title, "--target", target,
                       "--message-id", anchor, "--in", "30m"], "scheduled")
    except (RuntimeError, ValueError):
        # Missing CLI capabilities or a lost response must not block experiments.
        # Preserve the intent, and keep the caller's durable-save failures visible.
        wake["status"] = "reconcile" if wake.get("title") else "unavailable"
    store.save()
    return wake


def schedule(store):
    """Schedule one 30-minute check. Only a verified fired reminder permits the next."""
    return _sync(store, "schedule")


def cancel(store):
    """Cancel only the launch's single confirmed future check by full UUID."""
    return _sync(store, "cancel")


def recover(store, *, absent=False):
    """Reconcile without writing remotely. Only pass absent after independent verification."""
    return _sync(store, "recover", absent)
