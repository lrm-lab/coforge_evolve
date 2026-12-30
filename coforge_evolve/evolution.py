"""Choose the next diagnostic step. This module never dispatches a job."""
import re

from .domains import digest, require, slug
from .feedback import PAIR_METRIC, is_simulation, summarize_histogram
from .recipes import TRAIN, allocation


def _counts(obj, *names):
    require(isinstance(obj, dict) and all(k in obj for k in names), "missing counts")
    values = [obj[k] for k in names]
    # 100,000 real sessions can yield 200,000 cross-products.
    require(all(type(n) is int and 0 <= n <= (200_000 if k in {"both_pass", "paired_attempts"} else 100_000)
                for k, n in zip(names, values)), "invalid counts")
    return values


def _check_change(c, parent):
    require(("change" in c) == bool(parent), "unexpected or missing comparison")
    if not parent:
        return
    change = c["change"]
    up, down = _counts(change, "improved_families", "worsened_families")
    delta = change["delta_pp"]
    require(type(delta) in (int, float) and -100 <= delta <= 100 and up + down <= c["families"],
            "invalid change")
    # A changed family's product moves by at least 1 and at most 16.
    diff = delta * c["paired_attempts"] / 100
    require(abs(diff - round(diff)) < 1e-7 and up - 16*down <= round(diff) <= 16*up - down
            and 0 <= c["both_pass"] - round(diff) <= c["paired_attempts"], "impossible change")


def _target(report, cells, weakest):
    strategy = report.get("strategy", "paired")
    if strategy == "paired":
        require("recipe" not in report and report.get("proposal") in (None, "probe_only", "equal_size_ab"),
                "unexpected recipe")
        return weakest
    require(strategy == "rebalance", "unknown strategy")
    pairs, cap = report["pair_budget"], report["replacement_cap"]
    expected = allocation(cells, pairs, cap)
    require(digest(expected) == digest(report["recipe"]), "recipe differs from evidence")
    if "hold" in expected:
        require(report.get("proposal") in (None, "hold", "probe_only") and not report.get("arm_digests", {}).get("a"),
                "no safe reallocation")
        return weakest
    require(report["proposal"] in ("rebalance_ab", "need_training_pool"), "missing experiment")
    if report["proposal"] == "rebalance_ab":
        require(report["tasks_per_pack"] == 2*pairs and set(report["arm_digests"]) == {"a", "b"},
                "unexpected arm counts")
    return expected["target"]


def _inspect(report):
    """Recompute the cell statistics and the chosen intervention independently."""
    require(report["training_authorized"] is False, "unexpected authority")
    require(report["pair_metric"] == PAIR_METRIC, "regenerate legacy diagnosis")
    for key in ("plan_digest", "protocol_digest", "checkpoint_digest"):
        require(re.fullmatch("[0-9a-f]{64}", report[key]), "missing digest")
    parent = report.get("parent_digest")
    if parent is not None:
        require(re.fullmatch("[0-9a-f]{64}", parent) and report["depth"] > 0, "missing parent")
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
        expected = summarize_histogram(counts["pair_histogram"])
        require(digest(expected) == digest({k: counts[k] for k in expected}), "inconsistent grid")
        _check_change(counts, parent)
        total += counts["attempts"]
        wins += counts["passes"]
    require(total == planned and wins == passed, "inconsistent totals")
    weakest = min(sorted(cells), key=lambda k: cells[k]["pair_rate"])
    target = _target(report, cells, weakest)
    c = cells[target]
    require(weakest == report["weakest"] and target == report["target"]
            and c["decision"] == report["decision"], "signal mismatch")
    return dict(weakest=weakest, target=target, plan_digest=report["plan_digest"],
                profile_digest=digest([PAIR_METRIC, profile, report.get("source_domain"),
                                       report["protocol_digest"], report["checkpoint_digest"]]),
                families=c["families"], failing_families=c["failing_families"], both_pass=c["both_pass"],
                paired_attempts=c["paired_attempts"], pair_rate=c["pair_rate"], sessions=planned)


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

    if isinstance(diagnosis, dict) and diagnosis.get("severe", 0):
        return result("repair", "audit", "检测到被拒绝的运维写操作",
                      "复核越权、重复提交和接管事件，重新验证后再训练。")
    try:
        out.update(_inspect(diagnosis))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return result("repair", "audit", "证据缺失或诊断统计不一致",
                      "核对计划、会话、评分回执和题族计数，修复后重新诊断同一轮。")

    if is_simulation(diagnosis):
        return result("stop", "simulation", "模拟结果只用于检查流程",
                      "另用已核准的真实模型和开发题族采集基线。")
    if any(d.get("plan_digest") == out["plan_digest"] for d in history):
        return result("repair", "duplicate", "本计划已用于先前诊断",
                      "恢复原轮次或准备独立题族，核对计划及预算。")

    signal = diagnosis["decision"]
    if signal == "CHECK_SATURATION":
        return result("stop", "saturated", "当前筛查全部通过",
                      "保留回归题，另用新来源验证扰动和捷径，暂不扩大合成。")
    if signal == TRAIN:
        if diagnosis.get("source_domain") == "ops" and diagnosis.get("strategy") != "rebalance":
            return result("repair", "need_training_pool", "需要独立筛查的运维训练题",
                          "复用开发评测回执，以 rebalance 策略和独立训练池生成方案。")
        if diagnosis.get("strategy") == "rebalance":
            recipe = diagnosis["recipe"]
            if "hold" in recipe:
                return result("stop", "hold", "当前预算或格子覆盖不支持安全换题",
                              "检查可用题对和供给格，保留现有数据。")
            if diagnosis["proposal"] == "need_training_pool":
                return result("repair", "need_training_pool", "缺少独立训练池",
                              "保留原评测回执，用独立训练池重新生成配比方案。")
            reason = "多个题族退步" if recipe["reason"] == "regression" else "存在可复核的薄弱格"
            return result("review_training", "rebalance_ab", reason,
                          f"复核 {out['target']} 格。每组 {diagnosis['pair_budget']} 对题，"
                          f"B 组替换 {recipe['moved_pairs']} 对。核对题源、难度与预算后等待授权。")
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
