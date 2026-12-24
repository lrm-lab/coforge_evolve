"""Post one CoForge handoff or human DM. The caller owns the durable send intent."""

import json
import re
import subprocess

from .bootstrap import channel_roster
from .coforge import _CHANNEL, _HANDLE


_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)


def check_human(target: str, handle: str) -> None:
    """Verify channel membership. This alone proves nothing about who sent a request."""
    if not _CHANNEL.fullmatch(target) or not _HANDLE.fullmatch(handle):
        raise ValueError("expected a #channel and a human @handle")
    humans = channel_roster(target)["humans"]
    if sum(member["username"] == handle[1:] for member in humans) != 1:
        raise RuntimeError("expected exactly one matching human in the channel")


def _selector(target: str, mention: str) -> str:
    if not _HANDLE.fullmatch(mention):
        raise ValueError("expected a single Agent @handle")
    name = mention[1:]
    ids = [a.get("id") for a in channel_roster(target)["agents"] if a["name"] == name]
    if len(ids) != 1 or not isinstance(ids[0], str) or not _UUID.fullmatch(ids[0]):
        raise RuntimeError("expected a unique channel Agent with a valid id")
    return f"agent:{ids[0]}:{name}"


def send(target: str, text: str, mention: str | None = None) -> str:
    """Post a summary once. A send receipt does not certify that an Agent ran."""
    if not isinstance(text, str) or not text.strip() or "\0" in text:
        raise ValueError("expected a nonempty text summary without NUL")
    # CoForge scans unstructured handles too. Only one explicitly selected actor may
    # be addressed, never an @name embedded in a goal or an Agent's free-form text.
    body = text.strip().replace("@", "＠")
    flags = []
    if _CHANNEL.fullmatch(target):
        flags.append("--post-to-channel")
        if mention is not None:
            flags.extend(["--mention", _selector(target, mention)])
            body = f"{mention} {body}"
    elif _HANDLE.fullmatch(target) and mention is None:
        target += "~human"
    else:
        raise ValueError("use a #channel with at most one Agent mention or a human @handle")
    # Avoid the CLI's implicit file upload for long messages.
    if len(body.encode("utf-16-le")) > 2 * 8000:
        raise ValueError("shorten the summary to fit a CoForge message")

    try:
        # Allow the daemon's own same-key reconciliation budget (130 s).
        result = subprocess.run(
            ["coforge", "message", "send", "--target", target, "--json", *flags],
            input=body, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=145, check=True, encoding="utf-8",
        )
        receipt = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        # Error output can contain drafts, newer messages and private text.
        raise RuntimeError("CoForge send unconfirmed. Inspect the target and draft before retrying.") from None

    if (not isinstance(receipt, dict) or receipt.get("state") != "sent"
            or receipt.get("target") != target or not isinstance(receipt.get("messageId"), str)
            or not receipt["messageId"].strip() or receipt.get("receiptComplete") is False
            or receipt.get("pendingMentionActions") or receipt.get("unresolvedMentionHandles")):
        raise RuntimeError("incomplete CoForge receipt. Reconcile the message and mention before continuing.")
    return receipt["messageId"]
