"""Choose the next diagnostic step. This module never dispatches a job."""
import re

from .domains import digest, require, slug


def _counts(obj, *names):
    require(isinstance(obj, dict) and all(k in obj for k in names), "missing counts")
    values = [obj[k] for k in names]
    require(all(type(n) is int and 0 <= n <= 100_000 for n in values), "invalid counts")
    return values


def _inspect(report):
    """Check the invariants of workflow.diagnose, including omitted zero counters."""
    require(report["training_authorized"] is False, "unexpected authority")
    require(re.fullmatch("[0-9a-f]{64}", report["plan_digest"]), "missing plan digest")
    planned, valid, invalid, missing, passed = _counts(
        report, "planned", "valid", "invalid", "missing", "passed")
    require(0 < planned == valid and not (invalid or missing), "incomplete run")
    profile = [report[k] for k in ("source", "policy", "harness", "version")]
    require(all(isinstance(s, str) and s.strip() for s in profile), "missing profile")
    require(report["source"] in ("simulation", "lrm_eval", "polar")
            and report["harness"] == "pi", "unknown backend")
    cells = report["cells"]
    require(isinstance(cells, dict) and cells, "empty grid")
    total = wins = 0
    for name, counts in cells.items():
        slug(name)
        n, failures, attempts, passes, pairs, both = _counts(
            counts, "families", "failing_families", "attempts", "passes",
            "paired_attempts", "both_pass")
        ok, bad, mixed = _counts({"all_pass": 0, "all_fail": 0, "mixed": 0, **counts},
                                 "all_pass", "all_fail", "mixed")
        # A family has two tasks and four attempts per task. Retries are not families.
        require(0 < n and failures <= n and pairs == 4*n and attempts == 2*pairs
                and ok + bad + mixed == 2*n and failures <= bad + mixed <= 2*failures
                and 4*ok + mixed <= passes <= 4*ok + 3*mixed
                and 4*(n-failures) <= both <= 4*(n-failures) + 3*min(failures, mixed)
                and 2*both <= passes <= pairs+both, "inconsistent grid")
        total += attempts
        wins += passes
    require(total == planned and wins == passed, "inconsistent totals")
    target = min(sorted(cells), key=lambda k: cells[k]["both_pass"]/cells[k]["paired_attempts"])
    c = cells[target]
    failures = c["failing_families"]
    if not failures:
        expected = "CHECK_SATURATION"
    elif failures < 2:
        expected = "COLLECT_MORE_FAMILIES"
    elif not c.get("mixed"):
        expected = "REVIEW_SOLVABILITY"
    else:
        expected = "REVIEW_TRAINING_HYPOTHESIS"
    require(target == report["target"] and expected == report["decision"], "signal mismatch")
    return dict(target=target, plan_digest=report["plan_digest"],
                profile_digest=digest([profile, report.get("source_domain")]),
                families=c["families"], failing_families=failures, both_pass=c["both_pass"],
                paired_attempts=c["paired_attempts"], sessions=planned)


def decide(diagnosis: dict, history: list[dict], max_rounds: int) -> dict:
    """Take one trusted workflow report and earlier decisions, oldest first.

    A review requests human scrutiny of a hypothesis, never permission to train.
    History is scoped to one objective. Do not insert terminal decisions or retries.
    """
    require(type(max_rounds) is int and max_rounds > 0, "invalid round limit")
    require(isinstance(history, list) and len(history) < max_rounds, "invalid or exhausted history")
    for i, previous in enumerate(history, 1):
        require(isinstance(previous, dict) and previous.get("round") == i
                and previous.get("action") == "continue"
                and previous.get("training_authorized") is False, "invalid decision history")
        stalled, passed, pairs = _counts(previous, "stalled", "both_pass", "paired_attempts")
        require(stalled < i and pairs > 0 and passed <= pairs, "invalid decision counters")

    out = dict(round=len(history)+1, training_authorized=False, target=None, plan_digest=None)

    def result(action, strategy, reason, plan):
        return dict(out, action=action, strategy=strategy, reason=reason, plan=plan)

    try:
        out.update(_inspect(diagnosis))
    except (KeyError, TypeError, ValueError):
        return result("repair", "audit", "证据缺失或诊断统计不一致",
                      "核对计划、会话、评分回执和题族计数，修复后重新诊断同一轮。")

    if diagnosis["source"] == "simulation" or diagnosis["version"] == "simulated":
        return result("stop", "simulation", "模拟结果只用于检查流程",
                      "另用已核准的真实模型和开发题族采集基线。")
    if any(d.get("plan_digest") == out["plan_digest"] for d in history):
        return result("repair", "duplicate", "本计划已用于先前诊断",
                      "恢复原轮次或准备独立题族，核对计划及预算。")

    signal = diagnosis["decision"]
    if signal == "CHECK_SATURATION":
        return result("stop", "saturated", "当前筛查全部通过",
                      "保留回归题，另用新来源验证扰动和捷径，暂不扩大合成。")
    if signal == "REVIEW_TRAINING_HYPOTHESIS":
        return result("review_training", "paired_ab", "多个题族失败且有同题内成败波动",
                      "提交人工复核。独立构建等量单题 A 与成对 B，检查泄漏、难度和预算，等待授权。")
    if out["round"] == max_rounds:
        return result("stop", "limit", "已达诊断轮数上限",
                      "汇总失败题族数、尝试次数和未排除的原因，不追加作业。")

    cell = out["target"]
    # Heuristic to avoid repeated spending. Different grids are not a blind evaluation.
    stalled = 0
    if history:
        last = history[-1]
        if (last.get("profile_digest") == out["profile_digest"] and last.get("target") == cell
                and last.get("paired_attempts") == out["paired_attempts"]
                and out["both_pass"] <= last["both_pass"]):
            stalled = last["stalled"] + 1
    out["stalled"] = stalled
    if stalled >= 2:
        return result("stop", "plateau", "相同配置下同一格连续两轮整对通过率未升",
                      f"暂停扩增 {cell}，独立审查规则、工具及标签，再决定是否更换假设。")

    # Four attempts per task, two tasks per family. Never propose more than this round.
    count = min(4, out["sessions"] // 8)
    if signal == "COLLECT_MORE_FAMILIES":
        out["probe_families"] = min(2, count)
        return result("continue", "replicate", "失败只涉及一个题族",
                      f"在 {cell} 换来源复现，新增 {out['probe_families']} 个独立题族，仅改变关键事实。")
    if stalled and count >= 4:
        axis = ("日期差 2 至 7 天与 8 至 45 天" if cell == "distance"
                and diagnosis.get("source_domain") == "temporal" else "有无无关干扰项")
        out.update(probe_families=4, split_axis=axis, families_per_child=2)
        return result("continue", "split", "同一格复测未改善，尝试拆分条件",
                      f"暂将 {cell} 按{axis}分两格，各取 2 个新题族，固定其他条件，记录原格编号。")
    out["probe_families"] = min(2, count)
    return result("continue", "solvability", "最弱格同题多次尝试没有成败波动",
                  f"先独立验算 {cell} 的参考解、反例和评分器，核准后仅补 {out['probe_families']} 个新题族，降低一个难度因素。")
