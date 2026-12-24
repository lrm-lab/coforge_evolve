"""Bring a human-requested experiment from a DM to the first CoForge task.

The Master runs one bounded step per wakeup. launch.json and team.json share
the same project lock. A stored intent is not a receipt and is never retried
merely because a network response was lost.
"""
import json
import re
from uuid import uuid4

from . import board, bootstrap, channels, comms, requests, selection, wake
from .coforge import _CHANNEL, _HANDLE
from .domains import digest, require
from .orchestrator import Master
from .pack import read
from .state import Journal


def _channel(info, config, workspace, channel=None):
    require(info and info["workspace"] == workspace and info["target"] == config["target"]
            and info["visibility"] == config["visibility"] and info["joined"] and info["post"]
            and (channel is None or info["id"] == channel),
            "wrong channel, visibility, membership or posting permission")
    return info["id"]


def _source(config):
    source = config["source"]
    return requests.verify_message(source["target"], source["id"], config["contact"])


def _brief(config):
    # Use a new channel-local source. Never forward or quote a DM, its ID,
    # private attachments, or a person's profile in a task or public message.
    return (f"[Evolve/{config['run_id']}] 目标「{config['goal']}」。"
            f"模式 {config['mode']}，最多 {config['rounds']} 轮，评测上限 {config['budget']} 次。"
            f"GPU 由 {config['gpu_owner']} 负责。等待核对分工，未授权训练或发布。")


def _roster_note(config):
    # Display every role without waking the whole team in parallel.
    names = "，".join(f"{role} 由 {config['owners'][role][1:]} 负责"
                     for role in ("Master", *board.ROLES))
    revision = f"。统一提交 {config['code_ref']}" if config["code_ref"] else ""
    return (f"[Evolve/{config['run_id']}] 五个账号已上线。{names}{revision}。"
            "先派诊断任务，完成后按回执推进。验题未通过就返工，训练另行审批。")


def _choice(config, human_id):
    master = config["owners"]["Master"]
    target = config["target"]
    return dict(type="choice", to=human_id, other=dict(enabled=False),
                prompt=f"请核对 {target} 的协调 Agent（{digest(config)[:12]}）",
                description=f"在「群聊详情与设置 → 协调 Agent」选择 {master}。"
                            "若无权限，请工作区管理员设置。已有协调人时请先协商。",
                options=[dict(id="ready", label="已设置，请核验"), dict(id="cancel", label="取消本次启动")],
                draftHint="五人实验需明确群协调人。点击后只会重新检查平台权限，不会改变权限或批准训练。")


def _ask(config, human_id):
    target = config["contact"] + "~human"
    payload = json.dumps(_choice(config, human_id), ensure_ascii=False)
    text = bootstrap._run("action", "prepare", "--target", target, body=payload)
    match = re.match(rf"Action card posted to {re.escape(target)} as message (\S+) \(short ", text)
    require(match and comms._UUID.fullmatch(match[1]), "unconfirmed coordinator choice card")
    return match[1]


def _answer(cfg, s, receipt):
    prompt = _choice(cfg, s["identities"]["human"])["prompt"]
    return requests.read_choice(cfg["contact"], receipt, cfg["owners"]["Master"], expected_prompt=prompt)


def _verify_source(config):
    proof = _source(config)
    require(proof["id"] == config["source"]["id"]
            and proof["body_digest"] == config["source"]["body_digest"],
            "source request changed. Review the human request before continuing")


def plan(args):
    """Resolve the exact audience and public scope with zero remote writes."""
    master, agent_id, workspace = bootstrap._caller()
    target = args.target or "#evolve-" + args.run_id
    require(_CHANNEL.fullmatch(target) and target != "#general" and _HANDLE.fullmatch(args.contact)
            and len(args.contact) <= 33, "expected a project channel and a human contact")
    require(not args.existing or args.target, "name the existing channel explicitly")
    require(args.dm_id or args.existing, "a channel request requires --existing")
    goal = Master.validate_config(
        args.run_id, args.goal, args.dm_id or args.message_id, args.mode, args.rounds, args.budget)
    inventory = bootstrap.workspace_info()
    require(inventory["workspace"]["id"] == workspace, "wrong Workspace")
    require(not args.code_ref or re.fullmatch(r"[a-f0-9]{40}", args.code_ref),
            "expected the checked-out Git commit SHA")
    if args.project:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", args.project)
                and any(p["slug"] == args.project for p in inventory["projects"]), "unknown Project slug")
    owners = selection.select(inventory, master, args.run_id,
                              owners=read(args.owners) if args.owners else None, candidates=args.candidate)
    ids = selection.identities(inventory, owners, args.contact)
    require(ids["agents"]["Master"] == agent_id, "Master identity changed")
    config = dict(run_id=args.run_id, target=target, existing=args.existing, visibility=args.visibility,
                  goal=goal, mode=args.mode, rounds=args.rounds, budget=args.budget, gpu_owner=args.gpu_owner,
                  dispatch=args.dispatch, contact=args.contact, owners=owners, project=args.project,
                  reminders=not args.no_reminders, code_ref=args.code_ref)
    channel = channels.lookup(target)
    if args.existing:
        _channel(channel, config, workspace)
    else:
        require(channel is None, "channel exists. Choose a new name or explicitly select --existing")
    proof = requests.verify_message(args.contact if args.dm_id else target, args.dm_id or args.message_id,
                                    args.contact)
    config["source"] = {key: proof[key] for key in ("target", "id", "body_digest")}
    requested = [role for role in owners if role not in ids["agents"]]
    return dict(schema=1, config=config, workspace=workspace, identities=ids, requested=requested,
                channel=channel["id"] if channel else None, phase="planned",
                receipts={}, pending=None, events=[], marker=f"Evolve launch {uuid4()}")


def view(data):
    cfg = data["config"]
    return dict(phase=data["phase"], target=cfg["target"], channel=data["channel"],
                visibility=cfg["visibility"], existing=cfg["existing"], contact=cfg["contact"],
                owners=cfg["owners"], dispatch=cfg["dispatch"], run_id=cfg["run_id"],
                project=cfg["project"], reminders=cfg["reminders"],
                announcement=_brief(cfg), roster_note=_roster_note(cfg),
                training_authorized=False, pending=data["pending"],
                missing_accounts=[role for role in cfg["owners"] if role not in data["identities"]["agents"]],
                **{key: data[key] for key in ("authority", "roles", "next", "wake") if key in data})


class Launch:
    def __init__(self, team):
        self.team = team
        self.store = Journal(team.directory)
        self.store.path = team.directory / "launch.json"
        self.data = self.store.data = read(self.store.path) if self.store.path.exists() else {}
        require(not self.data or self.data.get("schema") == 1, "unknown launch schema")

    def begin(self, args):
        require(not self.data and not self.team.data and not (self.team.directory / "bootstrap.json").exists(),
                "project directory already used. Inspect team status and use advance or tick")
        self.data.update(plan(args))
        self.store.save()
        return self.advance()

    def _phase(self, phase, instruction):
        self.data.update(phase=phase, next=instruction)
        self.store.save()
        if phase in ("dispatching", "cancelled"):
            wake.cancel(self.store)
        return view(self.data)

    def _wait_members(self, phase, instruction):
        self._phase(phase, instruction)
        if self.data["config"]["reminders"]:
            wake.schedule(self.store)
        return view(self.data)

    def _scope(self):
        s = self.data
        require(s and not self.team.data and s["phase"] != "cancelled",
                "expected an unfinished launch. For active teams use status or tick")
        cfg = s["config"]
        caller, uid, workspace = bootstrap._caller()
        require(caller == cfg["owners"]["Master"] and workspace == s["workspace"]
                and uid == s["identities"]["agents"]["Master"], "wrong Master or Workspace")
        inventory = bootstrap.workspace_info()
        require(inventory["workspace"]["id"] == workspace, "Workspace changed")
        ids = selection.identities(inventory, cfg["owners"], cfg["contact"])
        require(ids["human"] == s["identities"]["human"] and
                all(ids["agents"].get(k) == v for k, v in s["identities"]["agents"].items()),
                "contact or selected Agent identity changed")
        s["identities"] = ids
        return cfg

    def _write(self, operation, perform):
        s = self.data
        require(s["pending"] is None and operation not in s["receipts"], "reconcile prior operation first")
        s.update(pending=operation, phase="reconcile", next="Inspect the live result before recover-launch")
        self.store.save()
        value = perform()
        self._accept(operation, value)

    def _accept(self, operation, value):
        s = self.data
        if operation == "channel":
            s["channel"] = value
        s["receipts"][operation] = value
        s["events"].append(dict(operation=operation, result="confirmed"))
        s.update(pending=None, phase="preparing", next="advance")
        self.store.save()

    def _roster(self):
        s = self.data
        cfg = s["config"]
        roster, agents = bootstrap._team(cfg["target"], cfg["owners"])
        require(roster["channelId"] == s["channel"] and roster["workspaceId"] == s["workspace"]
                and agents[cfg["owners"]["Master"]]["id"] == s["identities"]["agents"]["Master"],
                "changed channel or caller")
        return cfg["contact"] in bootstrap._index(roster, "humans", "username")

    def _prepare(self, cfg):
        s, target = self.data, cfg["target"]
        info = channels.lookup(target)
        if not s["channel"]:
            require(not cfg["existing"] and info is None, "never adopt a newly visible channel by name")
            self._write("channel", lambda: channels.create(target, cfg["visibility"], marker=s["marker"]))
            info = channels.lookup(target)
        _channel(info, cfg, s["workspace"], s["channel"])
        if not self._roster():
            require(info["add_member"] and "invite" not in s["receipts"], "contact not in channel")
            self._write("invite", lambda: channels.invite_human(target, cfg["contact"]) or True)
            require(self._roster(), "human invitation not reflected on roster")
        if "brief" not in s["receipts"]:
            self._write("brief", lambda: comms.send(target, _brief(cfg)))
        anchor = requests.verify_message(target, s["receipts"]["brief"], cfg["owners"]["Master"],
                                         kind="agent", expected_text=_brief(cfg))
        require(anchor["id"] == s["receipts"]["brief"], "wrong channel brief")
        return info

    def _verify_authority(self, cfg):
        s, master = self.data, cfg["owners"]["Master"]
        auth = channels.authority(cfg["target"], master)
        require(auth["channel"] == s["channel"] and auth["workspace"] == s["workspace"]
                and auth["master_id"] == s["identities"]["agents"]["Master"], "wrong coordinator scope")
        s["authority"] = auth
        if auth["status"] != "coordinator" and "choice" not in s["receipts"]:
            self._write("choice", lambda: _ask(cfg, s["identities"]["human"]))
            return self._phase("awaiting_coordinator", "Set the channel coordinator and answer the private card")
        if "choice" in s["receipts"]:
            answer = _answer(cfg, s, s["receipts"]["choice"])
            if answer == "cancel":
                return self._phase("cancelled", "No further tasks. Existing channel and messages retained")
            if answer != "ready":
                return self._phase("awaiting_coordinator", "Waiting for the designated human's card response")
        if auth["status"] != "coordinator":
            return self._phase("awaiting_coordinator", "Check live coordinator in channel settings, then advance")

    def _accounts(self, cfg):
        """A name appearing in the directory is not a creation-card approval."""
        s = self.data
        for role in s["requested"]:
            path = self.team.directory / f"{role}-propose.jsonl"
            if not path.exists():
                require(role not in s["identities"]["agents"], "unrequested account appeared before proposal")
                continue
            records = path.read_text(encoding="utf-8").splitlines()
            if len(records) != 2:
                return self._phase("assembling", f"Reconcile propose-{role} before continuing")
            card = json.loads(records[1])["message_id"]
            status = requests.account_card(cfg["target"], card, cfg["owners"]["Master"], cfg["owners"][role])
            if status in ("cancelled", "expired"):
                return self._phase("cancelled", f"Creation request for {role} was {status}. No tasks started")
            if status == "pending" and role in s["identities"]["agents"]:
                return self._phase("assembling", f"Verify the pending card and name collision for {role}")
            if status == "executed" and role not in s["identities"]["agents"]:
                return self._phase("assembling", f"Check the approved handle and visibility of {role}")

    def advance(self):
        s = self.data
        cfg = self._scope()
        _verify_source(cfg)
        if s["pending"]:
            if s["pending"] == "invite" and self._roster():
                self._accept("invite", True)
            else:
                return view(s)
        info = self._prepare(cfg)
        waiting = self._verify_authority(cfg)
        if waiting:
            return waiting
        blocked = self._accounts(cfg)
        if blocked:
            return blocked
        ids = s["identities"]["agents"]
        self._phase("assembling", "Reconcile Agent invitations and creation cards, then advance")
        result = bootstrap.bootstrap(cfg["target"], cfg["owners"], self.team.directory,
                                     apply=True, add_existing=info["add_member"], expected_ids=ids)
        s["roles"] = result["roles"]
        if not result["ready"]:
            return self._wait_members("assembling", "Check outstanding Agent cards or membership, then advance")
        if not result["all_online"]:
            return self._wait_members("waiting_online", "Start the missing Agent runtimes, then advance")
        if "roster" not in s["receipts"]:
            channels.verify_scope(cfg["target"], s["workspace"], s["channel"], cfg["visibility"])
            self._write("roster", lambda: comms.send(cfg["target"], _roster_note(cfg)))
        self._phase("dispatching", "Check team status before retrying")
        bound = dict(ids=dict(workspace=s["workspace"], channel=s["channel"], agents=ids),
                     human=s["identities"]["human"], dispatch=cfg["dispatch"],
                     visibility=cfg["visibility"], project=cfg["project"], code_ref=cfg["code_ref"],
                     config_digest=digest(cfg))
        Master(self.team).start(cfg["run_id"], cfg["goal"], cfg["target"], s["receipts"]["brief"],
                                cfg["owners"], cfg["contact"], cfg["mode"], cfg["rounds"], cfg["budget"],
                                cfg["gpu_owner"], launch=bound)
        self._phase("started", "Use team status and tick")
        return None

    def cancel(self):
        s = self.data
        require(s and not self.team.data and s["phase"] != "cancelled", "expected an unfinished launch")
        require(bootstrap._caller() == (s["config"]["owners"]["Master"],
                                         s["identities"]["agents"]["Master"], s["workspace"]),
                "wrong Master or Workspace")
        return self._phase("cancelled", "Existing messages, cards and members retained. Review pending writes")

    def recover(self, op, result, receipt):
        """A human has reconciled the exact operation. Do not perform the next write here."""
        s = self.data
        cfg = self._scope()
        target, master = cfg["target"], cfg["owners"]["Master"]
        require((result == "absent" and not receipt) or result == "delivered", "unexpected receipt")
        if op == "reminder":
            require(not receipt, "reminders are verified against the original title and UUID")
            return wake.recover(self.store, absent=result == "absent")
        if op.startswith(("invite-", "propose-")):
            require(not s["pending"] and s["phase"] == "assembling", "not an outstanding worker operation")
            action, role = op.split("-", 1)
            require(role in board.ROLES, "unknown role")
            if action == "propose" and result == "delivered":
                require(receipt, "provide the exact creation card UUID")
                _channel(info=channels.lookup(target), config=cfg, workspace=s["workspace"], channel=s["channel"])
                requests.account_card(target, receipt, master, cfg["owners"][role])
                path = self.team.directory / f"{role}-propose.jsonl"
                records = path.read_text(encoding="utf-8").splitlines()
                require(len(records) == 1 and json.loads(records[0]) ==
                        dict(pending="propose", handle=cfg["owners"][role]), "unknown creation attempt")
                with path.open("a", encoding="utf-8") as log:
                    bootstrap._write(log, dict(message_id=receipt))
                return view(s)
            require(not receipt, "unexpected receipt")
            return bootstrap.reconcile(self.team.directory, role, action, absent=result == "absent")
        require(s["pending"] == op, "pending launch operation mismatch")
        info = channels.lookup(target)
        if op == "channel" and result == "absent":
            require(info is None, "channel visible. Verify the creation receipt")
        else:
            _channel(info, cfg, s["workspace"], receipt if op == "channel" else s["channel"])
        if op == "invite":
            require(self._roster() == (result == "delivered"), "live membership disagrees")
        if result == "absent":
            s["events"].append(dict(operation=op, result="confirmed_absent"))
            s.update(pending=None, phase="preparing", next="advance")
            self.store.save()
        else:
            if op != "invite":
                require(receipt and comms._UUID.fullmatch(receipt), "provide the original receipt UUID")
            if op == "channel":
                require(info["admin_basis"] in ("creator", "server_role")
                    and info.get("description") == s["marker"], "missing the launch marker or creation authority")
            elif op in ("brief", "roster"):
                text = _brief(cfg) if op == "brief" else _roster_note(cfg)
                requests.verify_message(target, receipt, master, kind="agent", expected_text=text)
            elif op == "choice":
                _answer(cfg, s, receipt)
            self._accept(op, receipt if op != "invite" else True)
        return view(s)
