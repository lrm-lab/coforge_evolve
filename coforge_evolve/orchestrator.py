"""Event-driven Master. CoForge owns chat, identities, task assignment and wakeups."""
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from . import board, bootstrap, comms, project, stream
from .domains import digest, require, slug
from .evolution import decide
from .execution import validate_request, handoff
from .pack import read


def replay(ticket, goal, domain="temporal"):
    """An independent reconstruction is possible only for the fixed rehearsal."""
    from .workflow import initialize, mock_rows, propose
    with TemporaryDirectory() as temp:
        pack = Path(temp)/"screen"
        initialize(pack, ticket, goal, domain=domain)
        return propose(pack, mock_rows(pack), Path(temp)/"result")


class Master:
    def __init__(self, journal):
        self.j = journal
        self.s = journal.data

    def validate_start(self, run_id, goal, message_id, mode, rounds, budget):
        require(not self.s, "project exists. Use status and tick")
        require(len(slug(run_id)) <= 25 and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{3,80}", message_id),
                "choose a short run ID and the original channel message ID")
        require(mode in ("live", "rehearsal") and 1 <= rounds <= 20 and 0 <= budget <= 100000,
                "invalid mode or limits")
        require(mode != "rehearsal" or budget == 0, "rehearsals spend no model budget")
        return board.public(goal, 500)

    def start(self, run_id, goal, target, message_id, owners, contact, mode, rounds, budget, gpu_owner="Master", domain=None):
        goal = self.validate_start(run_id, goal, message_id, mode, rounds, budget)
        require(gpu_owner in ("Master", "Runner"), "unknown GPU owner")
        if "streams" in owners:
            config = owners
            ids = project.team_ids(config, target)
            owners = project.plan(config)["owners"]
            self.s["topology"] = config
        else:
            ids = bootstrap.team_ids(target, owners)
        comms.check_human(target, contact)
        self.s.update(schema=1, run_id=run_id, goal=goal, target=target, message_id=message_id,
                      owners=owners, ids=ids, contact=contact, mode=mode, rounds=rounds,
                      budget=budget, gpu_owner=gpu_owner, jobs={}, reserved=0, revision=1, attempt=1, round=1, history=[],
                      log=[], serial=0, outbox=[], parent=None, gate=None, plan="", receipts={},
                      phase="active", role="Diagnosis", current=None, training_authorized=False)
        if domain:
            self.s["domain"] = domain
        self._stage("Diagnosis")
        self.j.record("start", goal=goal, mode=mode)
        self.j.flush(self._send)

    def check_identity(self):
        s = self.s
        require(s, "no team state")
        ids = (project.team_ids(s["topology"], s["target"]) if "topology" in s
               else bootstrap.team_ids(s["target"], s["owners"]))
        require(ids == s["ids"],
                "wrong workspace or changed team. Reconcile before continuing")
        comms.check_human(s["target"], s["contact"])

    def _header(self):
        s = self.s
        return dict(run_id=s["run_id"], ticket=s["ticket"], goal=s["goal"], mode=s["mode"],
                    gpu_owner=s["gpu_owner"], master=s["owners"]["Master"][1:], contact=s["contact"][1:])

    def _stream(self):
        s, role = self.s, self.s["role"]
        if "topology" not in s or role not in board.ROLES:
            return None
        step = s["topology"]["streams"][role]
        if not step["workers"]:
            return None
        members = s["ids"]["members"]
        names = [step["lead"], *step["workers"], *step["reviewers"]]
        return dict(step, project=s["topology"]["project"], project_id=s["ids"]["project"],
                    hub=s["target"], channel_id=s["ids"]["channels"][step["channel"]]["channel"],
                    ids={name: members[name] for name in names})

    def _gate(self):
        s = self.s
        gate = dict(self._header(), role="Master", current=s["role"], phase=s["phase"],
                    gpu_report=s.get("gpu_report"), reserved=s["reserved"])
        assignment = self._stream()
        if assignment:
            gate["stream_digest"] = digest(assignment)
        self.j.queue("gate", data=gate)

    def _message(self, text, *, dm=False):
        self.j.queue("message", dm=dm, text=f"[{self.s['ticket']}] {text}")

    def _stage(self, role, retire=None):
        s = self.s
        s.pop("gpu_report", None)
        s.update(phase="active", role=role, current=None,
                 ticket=f"{s['run_id']}-v{s['revision']}-r{s['round']}-a{s['attempt']}")
        if role == "Runner" and s["mode"] == "live":
            sessions = s["receipts"]["Verifier"]["sessions"]
            if s["reserved"] + sessions > s["budget"]:
                return self._hold("budget", "本轮超出剩余评测额度，尚未派发 Runner。",
                                  f"需 {sessions} 次，剩余 {s['budget']-s['reserved']} 次。请确认是否调整总额度。")
            # Reserve before dispatch. A crash or failed execution never refunds this.
            s["reserved"] += sessions
        self._gate()
        if retire:
            self.j.queue("retire", **retire)
        self.j.queue("create", role=role)
        self.j.queue("message", role=role)

    def _brief(self):
        s = self.s
        role = s["role"]
        previous = {"Generator": "Diagnosis", "Verifier": "Generator", "Runner": "Verifier"}.get(role)
        brief = dict(self._header(), role=role, parent=s["parent"],
                     assignee=s["owners"][role][1:], plan=s["plan"])
        if s.get("domain"):
            brief["domain"] = s["domain"]
        assignment = self._stream()
        if assignment:
            brief["stream"] = assignment
        if previous:
            record = s["receipts"][previous]
            brief.update(previous=record["number"], evidence=record["ref"])
        if role in ("Verifier", "Runner"):
            brief.update(plan_digest=record["plan_digest"], sessions=record["sessions"])
        return brief

    def _parent(self):
        root = board.checked(self.s, self.s["parent"], "Master")
        require(root["status"] == "in_progress", "parent is no longer active")
        return root

    def _send(self, item, uncertain):
        s, channel = self.s, self.s["target"]
        if item["op"] == "gate":
            data = item["data"]
            if not s["parent"]:
                s["parent"] = board.create(s, data, uncertain)
            else:
                row = self._parent()
                if board.parse(row) != data:
                    require(board.parse(row) == s["gate"], "parent was edited outside Evolve")
                    row = board.change(channel, row, "amend", "--description", board.description(data))
                    require(board.parse(row) == data, "gate write unconfirmed")
            s["gate"] = data
        elif item["op"] == "create":
            require(board.parse(self._parent()) == s["gate"], "changed gate")
            s["brief"] = self._brief()
            s["current"] = board.create(s, s["brief"], uncertain)
            self.j.record("assigned", role=s["role"], number=s["current"])
        elif item["op"] == "retire":
            old = dict(s, ticket=item["ticket"])
            row = board.checked(old, item["number"], item["role"])
            if row["status"] not in ("closed", "done"):
                row = board.change(channel, row, "update", "--status", "closed")
            require(row["status"] in ("closed", "done"), "superseded task still open")
        elif item["op"] == "close":
            row = board.checked(s, s["parent"], "Master")
            require(board.parse(row) == s["gate"], "changed gate")
            if row["status"] == "in_progress":
                row = board.change(channel, row, "update", "--status", "done")
            require(row["status"] == "done", "parent completion unconfirmed")
        elif item["op"] == "message":
            require(not uncertain, "message outcome unknown. Inspect chat then use recover")
            if item.get("role"):
                role = item["role"]
                text = (f"[{s['ticket']}] #{s['current']} {role} · {board.ACTIONS[role]}。"
                        f"目标为「{s['goal']}」。{s['plan']} "
                        f"请读取 {board.REPO} 的 SKILL.md 和 roles/{role}.md，"
                        f"执行 team take 并在本群交接。模式 {s['mode']}。")
                if role == "Runner" and s.get("gpu_report"):
                    text = (f"[{s['ticket']}] #{s['current']} 执行端已交付 {s['gpu_report']['ref']}。"
                            "请核对原始评分凭据后提交报告，禁止重复运行。")
                elif role == "Runner" and s["mode"] == "live" and s["gpu_owner"] == "Master":
                    text += " GPU 仅由 Master 访问。请用 team prepare 交接，勿自行提交。"
                comms.send(channel, text, s["owners"][role])
            elif item.get("notify"):
                comms.send(channel, item["text"], s["owners"][item["notify"]])
            elif item["dm"]:
                comms.send(s["contact"], f"{channel} " + item["text"])
            else:
                comms.send(channel, item["text"])
        else:
            raise ValueError("unrecognized pending operation")

    def _hold(self, phase, text, private):
        self.s["phase"] = phase
        self._gate()
        self._message(text)
        self._message(private, dm=True)
        self.j.record("hold", phase=phase)

    def _finish(self, report, receipt):
        s = self.s
        require(digest(report) == receipt["report_digest"]
                and report["run_id"] == s["ticket"]
                and report["plan_digest"] == receipt["plan_digest"]
                and report["planned"] == receipt["sessions"], "wrong diagnosis for this receipt")
        decision = decide(report, s["history"], s["rounds"])
        if decision["action"] != "repair":
            require((decision["strategy"] == "simulation") == (s["mode"] == "rehearsal"),
                    "simulation/live evidence mismatch")
        self.j.record("decision", decision=decision)
        s["decision"] = decision
        reason, plan = decision["reason"], decision["plan"]
        if decision["action"] == "continue":
            s["history"].append(decision)
            s.update(round=s["round"]+1, attempt=1, plan=plan, receipts={})
            self._message(f"{reason}。下一轮安排为{plan}")
            self._stage("Diagnosis")
        elif decision["action"] == "stop":
            s["phase"] = "stopped"
            self._gate()
            self.j.queue("close")
            self._message(f"本轮结束。{reason}。{decision['target']} 格共 {decision['families']} 个题族，"
                          f"成对通过率估计为 {decision['pair_rate']:.1%}。{plan} 未启动训练。")
        else:
            self._hold(decision["action"], f"{reason}。已暂停，等待复核。", plan)

    def _next(self, path):
        s, role = self.s, self.s["role"]
        require(board.parse(self._parent()) == s["gate"], "gate changed")
        row = board.checked(s, s["current"], role)
        brief = board.parse(row)
        board.relations(row, brief)
        receipt = brief.pop("receipt", None)
        if "request" in brief and "request" not in s["brief"]:
            require(row["status"] == "in_progress" and not receipt and
                    brief == dict(s["brief"], request=brief["request"]), "unexpected GPU request")
            validate_request(brief, brief["request"])
            board.verify_history(s["target"], row, s["owners"][role])
            s.update(brief=brief, phase="execution")
            self.j.record("requested", ref=brief["request"]["ref"])
            self._gate()
            self._message("Runner 已核对题包，等待 Master 在授权环境执行评测。")
            return
        require(brief == s["brief"], "task no longer matches dispatch")
        if row["status"] in ("todo", "in_progress"):
            return
        require(row["status"] == "done" and receipt, "done + a checked receipt required")
        board.verify_history(s["target"], row, s["owners"][role], done=True)
        board.receipt_ok(brief, receipt)
        if "stream_tasks" in receipt:
            stream.verify(brief, receipt["stream_tasks"], row["number"])
        outcome = receipt["outcome"]
        if outcome == "reported" and s["mode"] == "live" and s["gpu_owner"] == "Master":
            require(s.get("gpu_report") == {"ref": receipt["ref"], "digest": receipt["report_digest"]},
                    "missing matching execution handoff")
        if outcome == "reported" and path is None and s["mode"] == "live":
            s["awaiting_report"] = receipt["report_digest"]
            return
        s.pop("awaiting_report", None)
        s["receipts"][role] = dict(receipt, number=s["current"])
        self.j.record("receipt", role=role, number=s["current"], receipt=receipt)
        if outcome == "blocked":
            self._hold("blocked", f"{role} 遇到阻碍，已暂停。", "请核对任务及数据权限，解决后通知 Master。")
        elif outcome == "rejected":
            if s["attempt"] >= 3:
                self._hold("blocked", "连续验题未通过，暂停合成。", "请复核验题规则或调整方向。")
            else:
                s["attempt"] += 1
                s["plan"] = f"按验题单 {receipt['ref']} 修订，使用新题包并重新独立验题。"
                s["receipts"] = {"Diagnosis": s["receipts"]["Diagnosis"]}
                self._stage("Generator")
        elif outcome == "reported":
            report = read(path) if path else replay(s["ticket"], s["goal"], s.get("domain", "temporal"))
            self._finish(report, receipt)
        else:
            self._stage(board.ROLES[board.ROLES.index(role)+1])

    def update(self, action, *, diagnosis=None, goal=None, budget=None, op_id=None, result=None, ref=None):
        s = self.s
        self.check_identity()
        if action == "recover":
            self.j.resolve(op_id, result)
            return
        # A lost notification must not prevent the human from stopping an active worker.
        if (action == "pause" and s["phase"] in ("active", "execution") and s["current"]
                and s["outbox"] and all(op["op"] == "message" for op in s["outbox"])):
            for op in s["outbox"]:
                self.j.record("notification_superseded", id=op["id"], uncertain=op["issued"])
            s["outbox"].clear()
        if s["outbox"]:
            require(action == "tick", "pending operation. Inspect status and reconcile first")
            self.j.flush(self._send)
            return
        phase = s["phase"]
        if action == "tick":
            if phase == "active":
                self._next(diagnosis)
        elif action == "handoff":
            handoff(self, diagnosis, ref)
        elif action == "pause":
            require(phase in ("active", "execution"), "already held or completed")
            s["resume_phase"] = phase
            s["phase"] = "paused"
            self._gate()
            self.j.queue("message", notify=s["role"],
                         text=f"[{s['ticket']}] 暂停派发和交付。请核对外部作业，暂停不会自动取消作业。")
        elif action == "resume":
            require(phase == "paused", "only a manual pause can be resumed")
            s["phase"] = s.pop("resume_phase")
            self._gate()
            if s["phase"] == "active":
                self.j.queue("message", role=s["role"])
            else:
                self._message("恢复执行端核查。请先核对已有作业，避免重提。")
        elif action == "budget":
            require(phase == "budget" and s["reserved"] + s["receipts"]["Verifier"]["sessions"]
                    <= budget <= 100000, "expected a sufficient new total cap")
            s["budget"] = budget
            self._stage("Runner")
        elif action == "redirect":
            require(phase != "stopped", "use a new run after completion")
            retire = (dict(ticket=s["ticket"], number=s["current"], role=s["role"])
                      if s["current"] else None)
            s.update(goal=board.public(goal, 500), revision=s["revision"]+1, round=1, attempt=1,
                     plan="", receipts={}, history=[])
            s.pop("decision", None)
            s.pop("awaiting_report", None)
            self.j.record("objective", goal=s["goal"])
            self._stage("Diagnosis", retire)
            self._message("旧任务停止交付，保留历史和已预留额度。新目标为「" + s["goal"] + "」。")
        elif action == "retry":
            require(phase in ("repair", "blocked") and s["attempt"] < 3,
                    "retry requires a resolved failure within the attempt limit")
            s.update(attempt=s["attempt"]+1, receipts={}, plan="先复核上一批的阻碍，重新独立验题。")
            self._stage("Diagnosis")
        else:
            raise ValueError("unsupported transition")
        if action != "tick":
            self.j.record(action)
        self.j.flush(self._send)
