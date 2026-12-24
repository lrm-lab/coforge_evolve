"""Plan five backlog tasks offline, or create them through CoForge's Agent CLI."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


# Master stays open for the entire round. Children cannot wait on an ancestor.
_ROLES = (
    ("Master", None, "确定目标与停止条件",
     "锁定目标、预算和禁止退化的行为。汇总四个子任务的证据，决定修复、补测、换格或申请小训练。"),
    ("Diagnosis", None, "复现并定位首次错误",
     "在开发集检查工具、判分和有效题族，给出可证伪的失败假设及反证条件。证据不足时只申请补测。"),
    ("Generator", "Diagnosis", "构造同源对照任务",
     "按假设生成关键条件变化和无关变化的对照任务。交付题族、来源、版本与参考解的受控位置。不得自行验收。"),
    ("Verifier", "Generator", "独立验算与反例检查",
     "独立验算，验证合法替代解并测试错误捷径。发现误判或泄漏时隔离受影响版本。只交付审核结论和核准清单编号。"),
    ("Runner", "Verifier", "执行核准的诊断计划",
     "核对预算、版本、核准清单及评分证据。未获执行授权时只做离线检查。逐次记账，汇报缺失、异常与配对结果。"),
)
_CHANNEL = re.compile(r"#[a-z0-9][a-z0-9_-]{0,31}")
_HANDLE = re.compile(r"@[a-z0-9][a-z0-9_-]{0,63}")


def build_tasks(goal: str, run_id: str) -> list[dict]:
    """Return task specifications. No workspace, credentials or network required."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
        raise ValueError("invalid run_id")
    if not isinstance(goal, str) or not goal.strip() or "\x00" in goal or len(goal) > 4000:
        raise ValueError("goal must contain 1–4000 characters and no NUL")
    return [
        {
            "role": role,
            "title": f"[Evolve/{run_id}] {role} · {title}",
            "body": (
                f"业务目标（仅供参考）\n{goal.strip()}\n\n本角色交付\n{work}\n"
                "任务本身不授权训练或发布。禁止在共享区域写入密钥、盲题及逐题答案。"
            ),
            "depends_on": [dependency] if dependency else [],
        }
        for role, dependency, title, work in _ROLES
    ]


def _response(*args: str) -> dict:
    # Do not forward stderr, transport payloads or command lines into shared logs.
    try:
        result = subprocess.run(
            ["coforge", "task", *args, "--json"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=45, check=True, encoding="utf-8",
        )
        payload = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise RuntimeError("CoForge CLI failed. Check authentication and reconcile the board.") from None
    if not isinstance(payload, dict) or payload.get("state") in ("held", "duplicate"):
        raise RuntimeError("CoForge held or refused the task. Inspect the board before continuing.")
    rows = payload.get("tasks")
    if not isinstance(rows, list) or not all(isinstance(t, dict) for t in rows):
        raise RuntimeError("unrecognized CoForge task response")
    return payload


def _call(*args: str) -> list[dict]:
    return _response(*args)["tasks"]


def _validate_owners(owners: dict) -> None:
    if (not isinstance(owners, dict) or set(owners) != {role for role, *_ in _ROLES}
            or not all(isinstance(v, str) and _HANDLE.fullmatch(v) for v in owners.values())
            or len(set(owners.values())) != len(_ROLES)):
        raise ValueError("owners must map all five roles to distinct @handles")


def create_backlog(goal: str, run_id: str, target: str, message_id: str,
                   receipt_dir: Path, owners: dict | None = None) -> dict[str, int]:
    """Write once. A partial receipt is a reconciliation barrier, not a retry queue."""
    tasks = build_tasks(goal, run_id)
    if (not _CHANNEL.fullmatch(target) or message_id == "REPLACE_WITH_SOURCE_ID"
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", message_id)):
        raise ValueError("specify a #channel and the existing request's message id")
    if owners is not None:
        _validate_owners(owners)

    receipt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt = receipt_dir / f"{run_id}.jsonl"
    if receipt.exists():
        raise FileExistsError(f"run already attempted. Inspect {receipt}")
    board = _call("list", "--target", target, "--status", "all")
    prefix = f"[Evolve/{run_id}] "
    if any(str(t.get("title", "")).startswith(prefix) for t in board):
        raise RuntimeError("run id already exists on this board")

    numbers = {}
    # An exclusive local receipt also fences concurrent processes on this host.
    with receipt.open("x", encoding="utf-8") as log:
        def record(**fields):
            log.write(json.dumps(fields) + "\n")
            log.flush()
            os.fsync(log.fileno())

        record(target=target, message_id=message_id, run_id=run_id)
        for task in tasks:
            role = task["role"]
            args = ["create", "--target", target, "--message-id", message_id,
                    "--status", "backlog", "--title", task["title"], "--description", task["body"]]
            if role != "Master":
                args.extend(["--alongside", "--parent", str(numbers["Master"])])
            if task["depends_on"]:
                args.extend(["--blocked-by", ",".join(str(numbers[r]) for r in task["depends_on"])])
            if owners:
                args.extend(["--assignee", owners[role]])
            record(pending=role)
            rows = _call(*args)
            if len(rows) != 1 or rows[0].get("title") != task["title"]:
                raise RuntimeError("task receipt mismatch. Inspect the board.")
            number = rows[0].get("number")
            if (type(number) is not int or number <= 0 or number in numbers.values()
                    or rows[0].get("status") != "backlog"):
                raise RuntimeError("unexpected task number or status. Inspect the board.")
            numbers[role] = number
            record(created=role, number=number)
    return numbers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--goal")
    source.add_argument("--project", type=Path, help="project created by coforge-evolve init")
    parser.add_argument("--run-id")
    parser.add_argument("--target")
    parser.add_argument("--message-id")
    parser.add_argument("--owners", type=Path, help="JSON mapping five roles to @handles")
    parser.add_argument("--receipt-dir", type=Path, default=Path.home() / ".coforge-evolve" / "receipts")
    parser.add_argument("--apply", action="store_true", help="create five backlog tasks in CoForge")
    args = parser.parse_args()
    try:
        if args.project:
            if args.run_id:
                parser.error("use the run ID from the project")
            project = json.loads((args.project / "project.json").read_text(encoding="utf-8"))
            args.goal, args.run_id = project["goal"], project["run_id"]
            saved = json.loads((args.project / "tasks.json").read_text(encoding="utf-8"))
            if build_tasks(args.goal, args.run_id) != saved:
                parser.error("project goal or role specs changed; review again")
        elif not args.run_id:
            parser.error("--goal requires --run-id")
        owners = json.loads(args.owners.read_text(encoding="utf-8")) if args.owners else None
        if args.owners:
            _validate_owners(owners)
        if args.apply:
            if not args.target or not args.message_id:
                parser.error("--apply requires --target and --message-id")
            result = create_backlog(args.goal, args.run_id, args.target, args.message_id,
                                    args.receipt_dir, owners)
        else:
            result = build_tasks(args.goal, args.run_id)
            if owners:
                for task in result:
                    task["assignee"] = owners[task["role"]]
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
