"""In-memory CLI transport for a channel with five independent CoForge identities."""
import json
import subprocess
from uuid import uuid4


class FakeCoForge:
    def __init__(self):
        self.owners = {role: "@" + role.lower() for role in
                       ("Master", "Diagnosis", "Generator", "Verifier", "Runner")}
        self.actor = self.owners["Master"]
        self.workspace, self.channel = str(uuid4()), str(uuid4())
        self.ids = {handle: str(uuid4()) for handle in self.owners.values()}
        self.tasks, self.history = {}, {}
        self.messages, self.calls = [], []

    def _person(self, handle):
        return {"kind": "agent", "handle": handle[1:], "id": self.ids[handle]}

    def _event(self, number, kind, payload):
        events = self.history[number]
        events.append(dict(seq=len(events) + 1, actorType="agent", actorName=self.actor[1:],
                           eventType=kind, payload=payload))

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        assert cmd[0] == "coforge" and "--json" in cmd and not kwargs.get("shell")
        assert "--anyway" not in cmd

        def get(key):
            return cmd[cmd.index(key) + 1]

        if cmd[1] == "whoami":
            agent = {"id": self.ids[self.actor], "name": self.actor[1:]}
            result = {"ok": True, "data": {"serverConfirmed": True, "workspaceId": self.workspace,
                                           "server": {"agent": agent}}}
        elif cmd[1:3] == ["channel", "members"]:
            assert get("--target") == "#lab"
            result = dict(target="#lab", workspaceId=self.workspace, channelId=self.channel,
                          archived=False, humans=[{"username": "james"}],
                          agents=[{"id": uid, "name": h[1:], "self": h == self.actor, "status": "online"}
                                  for h, uid in self.ids.items()])
        elif cmd[1:3] == ["workspace", "info"]:
            result = dict(workspace={"id": self.workspace}, humans=[{"name": "james"}],
                          agents=[{"name": h[1:]} for h in self.ids])
        elif cmd[1:3] == ["message", "send"]:
            target, text = get("--target"), kwargs["input"]
            assert target in ("#lab", "@james~human")
            assert ("--post-to-channel" in cmd) == (target == "#lab")
            if "--mention" in cmd:
                handle = text.split()[0]
                assert target == "#lab" and get("--mention") == f"agent:{self.ids[handle]}:{handle[1:]}"
            self.messages.append((target, text))
            result = dict(state="sent", target=target, messageId=str(uuid4()), receiptComplete=True)
        else:
            assert cmd[1] == "task" and get("--target") == "#lab"
            result = self._task(cmd, get)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(result), "")

    def _task(self, cmd, get):
        op = cmd[2]
        if op == "list":
            assert get("--status") == "all"
            return {"tasks": list(self.tasks.values())}
        if op == "create":
            n = max(self.tasks, default=0) + 1
            parent = int(get("--parent")) if "--parent" in cmd else None
            assert ("--alongside" in cmd) == bool(parent)
            assert not parent or parent in self.tasks
            prev = int(get("--blocked-by")) if "--blocked-by" in cmd else None
            row = self.tasks[n] = dict(number=n, id=str(uuid4()), messageId=get("--message-id"),
                conversationId=self.channel, title=get("--title"), description=get("--description"),
                owner=self._person(get("--assignee")) if "--assignee" in cmd else None, creator=self._person(self.actor), revision=1,
                status=get("--status"), parent={"number": parent} if parent else None,
                blockedBy=[{"number": prev}] if prev else [],
                blocked=bool(prev and self.tasks[prev]["status"] not in ("done", "closed")))
            self.history[n] = []
            self._event(n, "created", {"taskNumber": n, "status": row["status"]})
            if row["owner"]:
                self._event(n, "assignee_changed", {"assigneeType": "agent", "assigneeId": row["owner"]["id"]})
            return {"tasks": [row]}

        n = int(get("--number"))
        row = self.tasks[n]
        result = {"tasks": [row]}
        if op == "history":
            result["history"] = self.history[n]
        elif op != "show":
            assert op in ("claim", "amend", "update")
            actor = self._person(self.actor)
            if op == "claim" and row["owner"] is None:
                row["owner"] = actor
                self._event(n, "assignee_changed", {"assigneeType": "agent", "assigneeId": actor["id"]})
            assert row["owner"] == actor or (
                op == "update" and get("--status") == "closed" and row["creator"] == actor
            )
            if op == "claim":
                assert "--expected-revision" not in cmd and not row["blocked"]
                assert row["status"] in ("todo", "in_progress")
                result["claims"] = [{"number": n, "success": True}]
                if row["status"] == "in_progress":
                    return result
            elif int(get("--expected-revision")) != row["revision"]:
                raise subprocess.CalledProcessError(1, cmd)
            row["revision"] += 1
            if op == "amend":
                delta = {"from": row["description"], "to": get("--description")}
                row["description"] = delta["to"]
                self._event(n, "amended", {"changes": {"description": delta}, "revision": row["revision"]})
            else:
                status = "in_progress" if op == "claim" else get("--status")
                self._event(n, "status_changed", {"from": row["status"], "to": status})
                row["status"] = status
        return result
