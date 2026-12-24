"""Read one top-level CoForge message without consuming it or exposing its text."""
import hashlib
import re

from . import bootstrap
from .coforge import _CHANNEL, _HANDLE
from .comms import _UUID
from .domains import require


# message read (unlike message send) has no JSON mode. The CLI renders a role
# line immediately before a message, and frames all body continuations with │.
# Parse a single, anchored page. Never search user text for identity/authority.
_ROLE = re.compile(r"\[CoForge current channel role: (coordinator|member); "
                   r"coordinator=(none|@[a-z0-9][a-z0-9_-]{0,63})\]")
_HEADER = re.compile(
    rf"\[1/1 msg=({_UUID.pattern}) seq=([0-9]+)(?: replyCount=[0-9]+)? "
    r"time=[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}Z "
    r"type=(human|agent|system) replyTarget=([^\]]+)\] (.*)")
_SHORT = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4})?")
_GUTTER = "  │ "
_BAD = "unrecognized or ambiguous CoForge message view"


def _peek(target, anchor=None):
    args = ["message", "read", "--target", target, "--limit", "1", "--peek"]
    if anchor:
        args.extend(["--around", anchor])
    lines = bootstrap._run(*args).rstrip("\n").split("\n")
    require(re.fullmatch(rf"Current read position for {re.escape(target)}: seq [0-9]+\. "
                         r"This page does not move it\.", lines[0]), _BAD)
    roles = dict(role=None, coordinator=None)
    if not anchor and lines[1:] == [f"No messages in {target}."]:
        return roles, None, None
    require("" in lines and len(lines) >= 7, _BAD)
    start = lines.index("")
    require(start >= 3 and lines[1].startswith("Read window: 1, seq ")
            and lines[2].startswith("Coverage: top-level messages in this target only;"), _BAD)
    if anchor:
        require(lines[3] == f"Around: {anchor}. Your read position did not move.", _BAD)
    records = lines[start + 1:]
    require(len(records) >= 3 and records.count("End of window: 1/1 shown.") == 1
            and sum(line.startswith("[1/1 msg=") for line in records) == 1, _BAD)
    role = _ROLE.fullmatch(records[0])
    if role:
        require(target.startswith("#"), _BAD)
        name, owner = role.groups()
        require(name != "coordinator" or owner != "none", _BAD)
        roles = dict(role=name, coordinator=None if owner == "none" else owner)
        records.pop(0)
    header = _HEADER.fullmatch(records[0])
    require(header is not None, _BAD)
    uid, seq, kind, reply, first = header.groups()
    require(reply == target + ":" + uid[:13] and lines[1].startswith(f"Read window: 1, seq {seq}. ")
            and (not anchor or uid.startswith(anchor)), "wrong conversation or message")
    end = records.index("End of window: 1/1 shown.")
    require(end >= 2 and records[end-1] == "", _BAD)
    if not anchor:
        return roles, None, None
    # Reject forwarded snapshots and out-of-frame content as launch evidence.
    tail = records[1:end-1]
    require(all(line.startswith(_GUTTER) for line in tail), _BAD)
    return roles, (uid, kind), "\n".join([first, *(line[len(_GUTTER):] for line in tail)])


def read_coordination(target):
    """Read the current channel role annotation. Empty/older views prove no role."""
    require(_CHANNEL.fullmatch(target), "expected a regular #channel")
    return _peek(target)[0]


def _read(target, message_id, author, kind):
    require(_HANDLE.fullmatch(author) and kind in ("human", "agent"), "invalid author")
    if _HANDLE.fullmatch(target):
        require(kind == "agent" or target == author, "wrong DM sender")
        target += "~human"
    else:
        require(_CHANNEL.fullmatch(target), "expected #channel or human @handle")
    anchor = message_id.lower()
    # All-digit short references are interpreted as sequence numbers by CoForge.
    require(_UUID.fullmatch(anchor) or (_SHORT.fullmatch(anchor) and not anchor.isdigit()),
            "use the full message UUID or an unambiguous CoForge short ID")
    roles, (uid, actual), rendered = _peek(target, anchor)
    require(actual == kind, "wrong author kind")
    prefix = author + ": "
    if rendered.startswith(author + " — "):
        # Descriptions can themselves contain colons or line breaks. Match the
        # exact current profile instead of treating any delimiter as the start.
        result = bootstrap._read("profile", "show", author)
        profile = result.get("profile")
        require(result.get("ok") is True and isinstance(profile, dict)
                and profile.get("kind") == kind and profile.get("name") == author[1:]
                and isinstance(profile.get("description"), str) and profile["description"],
                "CoForge did not confirm the sender profile")
        desc = re.sub(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]", "\n", profile["description"])
        prefix = author + " — " + desc + ": "
    require(rendered.startswith(prefix), "wrong message author")
    body = rendered[len(prefix):]
    require(body.strip(), "empty message")
    return uid, roles, body


def verify_message(target, message_id, author, *, kind="human", expected_text=None):
    """Return metadata only. Authentication does not infer consent from prose."""
    uid, roles, body = _read(target, message_id, author, kind)
    require(expected_text is None or body == expected_text, "message text does not match")
    return dict(id=uid, target=target, author=author, kind=kind, **roles,
                body_digest=hashlib.sha256(body.encode("utf-8")).hexdigest())


def read_choice(target, message_id, author, *, expected_prompt=None):
    """Only call with the retained UUID of Master's own fixed choice card."""
    require(_HANDLE.fullmatch(target) and _UUID.fullmatch(message_id), "expected DM and card UUID")
    _, _, body = _read(target, message_id, author, "agent")
    if expected_prompt is not None:
        require(expected_prompt and body.startswith(expected_prompt + " ("), "unexpected choice prompt")
    require(body.count("[action card:") == 1, "ambiguous choice card")
    if body.endswith(" [action card: pending]"):
        return "pending"
    choice = re.search(r" \[action card: (?:executed; choice=(ready|cancel)(?: \(recommended\))?"
                       r"|cancelled|expired)(?: by (@[a-z0-9_-]+))?"
                       r"(?: at [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}Z)?\]\Z", body)
    require(choice and choice[2] in (None, target), "unexpected choice or decision maker")
    if choice[1] == "ready":
        require(choice[2] == target, "missing human confirmation on choice card")
        return "ready"
    return "cancel"


def account_card(target, message_id, master, handle):
    """Read back the exact role request before inviting a newly visible name."""
    require(_CHANNEL.fullmatch(target) and _UUID.fullmatch(message_id) and _HANDLE.fullmatch(handle),
            "expected channel, card UUID and Agent")
    _, _, body = _read(target, message_id, master, "agent")
    match = re.fullmatch(r"Action card: create agent " + re.escape(handle[1:]) +
                         r" \[action card: (pending|executed|cancelled|expired)"
                         r"(?: by @[a-z0-9_-]+)?(?: at [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}Z)?\]", body)
    require(match, "unexpected Agent creation card")
    return match[1]
