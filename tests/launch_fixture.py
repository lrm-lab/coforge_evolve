"""An offline CLI with real command shapes, separate logins and mutable access."""
import json
import subprocess
from uuid import uuid4

from tests.team_fixture import FakeCoForge
from tests.test_requests import window


class LaunchCLI(FakeCoForge):
    def __init__(self):
        super().__init__()
        self.contact_id = str(uuid4())
        self.source_id = str(uuid4())
        self.dm = "Private notes 薪酬，不可转发。"
        self.created = False
        self.marker = ""
        self.reminders = {}
        self.approved = set()
        self.visibility = "private"
        self.invited = False
        self.members = {"@master"}
        self.coord = None
        self.cards = {}
        self.choice = "pending"
        self.offline = set()
        self.posts = {}
        self.writes = []
        self.fail_after = None
        self.deny_assignment = False

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "coforge" and not kwargs.get("shell")
        kind = " ".join(cmd[1:3])
        target = cmd[cmd.index("--target")+1] if "--target" in cmd else None

        def done(value, write=None):
            self.calls.append(cmd)
            if write:
                self.writes.append(write)
                if self.fail_after == write:
                    self.fail_after = None
                    raise subprocess.TimeoutExpired(cmd, timeout=45, output=self.dm)
            payload = value if isinstance(value, str) else json.dumps(value)
            return subprocess.CompletedProcess(cmd, 0, payload, "")

        listing = dict(name="#lab", archived=False, joined=True, visibility=self.visibility)
        if kind == "workspace info":
            return done(dict(workspace=dict(id=self.workspace), channels=[listing] if self.created else [],
                             projects=[dict(slug="memory")],
                             agents=[dict(name=h[1:], status="online") for h in self.ids],
                             humans=[dict(name="james", role="owner")]))
        if kind == "user info":
            h = cmd[3]
            row = dict(name=h[1:], id=self.contact_id if h == "@james" else self.ids[h],
                       kind="human" if h == "@james" else "agent")
            return done(dict(ok=True, user=row, memberships=[]))
        if kind == "channel info":
            assert self.created and target == "#lab"
            return done(dict(channel=dict(listing, id=self.channel, description=self.marker, channelAdminBasis="creator",
                                          channelCapabilities={"post": True, "add_member": True})))
        if kind == "channel create":
            assert not self.created and cmd[cmd.index("--name")+1] == "lab"
            self.created = True
            self.marker = cmd[cmd.index("--description")+1]
            self.visibility = "private" if "--private" in cmd else "public"
            return done(dict(target="#lab", channel=dict(id=self.channel, name="#lab",
                                                        visibility=self.visibility)), "channel")
        if kind == "channel members":
            assert self.created and target == "#lab"
            agents = [dict(id=self.ids[h], name=h[1:], self=h == self.actor, serverRole="member",
                           status="offline" if h in self.offline else "online") for h in self.members]
            return done(dict(target=target, workspaceId=self.workspace, channelId=self.channel,
                             archived=False, agents=agents, humans=[dict(username="james")] if self.invited else []))
        if kind == "channel add-member":
            assert self.created and target == "#lab"
            if "--user" in cmd:
                assert cmd[cmd.index("--user")+1] == "@james" and not self.invited
                self.invited = True
                return done(dict(target=target, added=True, member=dict(kind="user", handle="@james")), "invite")
            h = cmd[cmd.index("--agent")+1]
            assert h in self.ids and h not in self.members
            self.members.add(h)
            return done(dict(target=target, added=True, member=dict(kind="agent", handle=h)), "worker")
        if kind == "action prepare":
            card = json.loads(kwargs["input"])
            if card["type"] == "choice":
                assert target == "@james~human" and card["to"] == self.contact_id
                assert not card["other"]["enabled"]
            else:
                assert target == "#lab" and card["type"] == "agent:create"
            uid = str(uuid4())
            self.cards[uid] = card
            return done(f"Action card posted to {target} as message {uid} (short {uid[:13]}).", card["type"])
        if kind == "message read":
            assert "--peek" in cmd and cmd[cmd.index("--limit")+1] == "1"
            anchor = cmd[cmd.index("--around")+1] if "--around" in cmd else None
            uid, actor, author = anchor, "agent", "@master"
            if anchor and self.source_id.startswith(anchor):
                uid, actor, author, body = self.source_id, "human", "@james", self.dm
            elif anchor in self.cards and target == "#lab":
                name = self.cards[anchor]["name"]
                state = "executed by @james" if anchor in self.approved else "pending"
                body = f"Action card: create agent {name} [action card: {state}]"
            elif target == "@james~human":
                card = self.cards[uid]
                state = self.choice
                if state in ("ready", "cancel"):
                    state = f"executed; choice={state} by @james at 2026-12-24T04:30Z"
                body = card["prompt"] + " (已设置，请核验 / 取消本次启动) [action card: " + state + "]"
            else:
                uid = uid or next(reversed(self.posts))
                body = self.posts[uid]
            access = {}
            if target == "#lab":
                access = dict(role="coordinator" if self.coord == self.actor else "member",
                              coordinator=self.coord)
            return done(window(target, uid, actor, author, body, around=anchor, **access))
        if kind == "message send":
            result = super().__call__(cmd, **kwargs)
            uid = json.loads(result.stdout)["messageId"]
            self.posts[uid] = kwargs["input"]
            if len(self.posts) == 1:
                return done(result.stdout, "brief")
            self.writes.append("message")
            return result
        if kind.startswith("reminder "):
            def line(uid, state, title, full=False):
                key = uid if full else uid[:8]
                return (f'#{key} [{state}] (one-time) next=2026-12-25T01:00:00.000Z '
                        f'(UTC; account time zone unknown) "{title}"')
            if kind == "reminder schedule":
                title = cmd[cmd.index("--title")+1]
                key = str(uuid4())
                self.reminders[key] = ("scheduled", title)
                return done(line(key, *self.reminders[key]), "reminder")
            if kind == "reminder list":
                return done("\n".join(line(k, *v, full=True) for k, v in self.reminders.items())
                            or "No reminders.")
            if kind == "reminder cancel":
                key = cmd[cmd.index("--id")+1]
                self.reminders[key] = ("canceled", self.reminders[key][1])
                return done(line(key, *self.reminders[key]), "cancel")
        if kind == "task create":
            assert "--no-project" in cmd or "--project" in cmd
            if self.deny_assignment and "--parent" in cmd and "--assignee" in cmd:
                raise subprocess.CalledProcessError(1, cmd)
            result = super().__call__(cmd, **kwargs)
            return done(result.stdout, "child" if "--parent" in cmd else "parent")
        return super().__call__(cmd, **kwargs)
