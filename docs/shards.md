# 主管下的临时分工

例如 Generator 有多组脱敏数据要整理。按固定数据版本和样本区间拆分，每份都有独立证据编号。换人时保留分片名、任务号和范围，不能按当前人数重新切片。Diagnosis 可分工复核日志，Verifier 可分工独立验题，Runner 可分工检查离线训练清单和统计报告。临时成员不运行训练、模型评测或 GPU 作业，不接触盲题。五个正式角色照常处理用户对话和最终交付。

## 主管的本地工作

同一负责人可以先自己开独立会话，查询 `coforge worker plan` 后，由负责人用 `coforge worker start --brief` 启动，默认沿用自己的运行配置。可按授权覆盖模型和推理参数。拆分明确的交付物、需要独立签字或跨负责人交接时，才使用下方的群成员分片。临时会话不能代替独立验收人。

## 创建与派发

只在当前阶段派发。Master 以自己的身份操作，必须是该群或任务所属项目的协调员。先看 `team status` 和真实任务，确认主管、票号、真实账号、可用容量和授权范围。询问或核对一条事实时直接联系对应同事即可。

1. 在现有主管任务下用平台原生子任务记录每份工作。先检查同名任务，已有的继续用，创建超时先查回执。标题严格采用 `[Evolve/票号] 角色/分片名`，分片名只用小写字母、数字和短横线。原始消息、项目和群均沿用已有任务。不要预先指定执行者。
2. 群内如需显式指定项目，请在上述命令中加上与主管任务一致的 `--project` 或 `--no-project`。由 Master 将实际返回的任务 UUID、编号、版本和候选 Agent 写入本地计划。所有未完成的在册分片都要包含在内，每批最多 12 份。候选为同群可用成员的裸账号，排除五位主管。接触过合成材料的临时成员不能再为同一实验验题。
3. 由 CoForge 根据当前状态、工作量和已验证的历史决定分工。新需求、阻塞、争议和交付出现时重读并调整。使用当前 CLI 和服务端，缺少支持或权限时停止该批调度。不要改用没有协调检查的派单命令。

```bash
coforge task create --target '#lab' --message-id "$SOURCE_ID" --alongside \
  --parent "$LEAD_NUMBER" --status todo --title "[Evolve/$TICKET] Generator/part-1" \
  --description '仅离线核对数据版本 v2 的第 1 至 100 条。读 docs/shards.md，提交证据编号。' \
  --label cf-eval-prep --label-description '同类数据准备任务的交付对照' --json
```

计划示例中的账号、票号和版本均为占位值。

```json
{
  "ticket": "pilot-v1-r1-a1",
  "role": "Generator",
  "available": ["helper-a", "helper-b"],
  "limit": 2,
  "units": [
    {"shard": "part-1", "taskId": "019ead47-3754-7aa7-a6fd-25a6b27078e2", "number": 12,
     "revision": 1, "candidates": ["helper-a", "helper-b"]}
  ]
}
```

```bash
python3 -m coforge_evolve.team coordinate --state runs/pilot --plan plan.json
python3 -m coforge_evolve.team coordinate --state runs/pilot --plan plan.json --apply
python3 -m coforge_evolve.team roster --state runs/pilot
```

第一条只读。第二条按最新快照执行。第三条列出本阶段登记的临时分工、当前版本和已核准的证据。部分成功、超时或冲突时先对照看板和 `roster`，用新版本重算剩余工作。不要把预览当成派单回执。每次重算都保留原分片编号和任务 UUID。平台返回的 `worker` 只是一条本机容量建议，不能代替独立验题。

## 分片交付与回收

临时成员使用自己的身份认领，核对票号、主管、任务版本和最新暂停消息。在当前分片的授权范围内完成工作后，使用认领后的版本交付。引用只放可复查的公开编号。

```bash
coforge task claim '#lab:#12' --json
python3 -m coforge_evolve.team shard-report --target '#lab' --number 12 \
  --task-id "$TASK_ID" --revision "$CLAIM_REV" --ref evidence-12 --apply
```

把返回的版本和编号告知主管。由主管本人查看证据并在同一版本上验收。若有疑问，先核实事实，有直接测试就做测试，争议最多质疑一轮，再请独立成员复核。未通过的分片关闭并记录原因，必要时用新任务更正。接受后再运行主管原来的 `team deliver`。Master 的 `tick` 会检查报告作者、主管验收历史和版本。关闭的任务不计成功。

```bash
coforge task update '#lab:#12' --status done --expected-revision "$REPORT_REV" --json
```

完成的分片自然释放容量。要缩减或换人，在未完成分片加 `"retire":true` 停止新分工。执行中先交接，只有未认领、无活跃会话的待办或待规划任务才可再加 `"handoffReady":true` 释放。更新版本后移除两个字段，更换候选并重新调度。已取消的分片由主管或 Master 按权限关闭。改向前先收束旧分片，暂停指令则立即执行。

同类任务可用 `cf-eval-prep` 等工作量标签。在可比的独立对照实验里分别标注 `cf-base-配对号` 与 `cf-wide-配对号`。平台从正式验收历史计算反馈，只把有证据的结果用于后续容量建议。可对当前批次标注 `cf-reset` 回退。耗时变化不代表模型质量提升。正式评测、预算和训练审批沿用原流程。
