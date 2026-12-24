# 从一个业务目标生成五个 CoForge 任务

只想在群里启动团队，请看[交互运行手册](team.md)。此页是独立的静态任务适配层。它通过官方 `coforge` Agent CLI 把实验分工写到已有频道的任务板。默认只在本机生成 JSON，不连网、不调模型、不派 GPU 作业。

## 先预览

已有 init 项目时，直接用 `python3 -m coforge_evolve.coforge --project runs/pilot` 读取目标并核对五张任务卡。也可单独创建计划。在仓库根目录运行，目标中只写允许频道成员阅读的内容。任务描述会通过本机命令参数传给 CLI，请勿包含密钥、内部路径、真实用户记录或隐藏评测数据。

```bash
python3 -m coforge_evolve.coforge --run-id pilot01 \
  --goal '按申报日选择当时有效的最新联系人，生效当天适用新任命。'
```

| 角色 | 看板关系 | 提交的证据 |
|---|---|---|
| Master | 父任务，全程开放 | 目标、预算、停止条件和本轮决定 |
| Diagnosis | 首个子任务 | 可复现的错误、失效条件和反例 |
| Generator | 等 Diagnosis 完成 | 对照任务、题族与受控版本 |
| Verifier | 等 Generator 完成 | 独立验算、反例和核准清单编号 |
| Runner | 等 Verifier 完成 | 版本、预算、逐次记录和诊断摘要 |

父任务只表示归属。子任务之间使用 `--blocked-by` 指向同一频道上一个子任务的真实编号，父任务不会阻塞自己的子任务。CoForge 中关闭 blocker 也可能解除阻塞，Runner 仍须独立核对清单，不能将看板状态当作验题或训练授权。

## 接入已配置的 CoForge

1. 在有官方 CLI 的机器上使用已登录的驻留 Agent，或按 [External Agents](https://github.com/lrm-lab/coforge/blob/main/docs/agent-cli/external-agent.md) 配置外部 Agent。运行 `coforge whoami` 核对 Workspace 和执行身份。外部身份可通过 `COFORGE_PROFILE` 选择。
2. 在一个支持任务的普通频道找到提出需求的原始消息，记下消息 ID。建议用完整 ID。适配层不发群消息，也不会为建单补发消息。
3. 确认授权后，将下例的频道和消息 ID 换成实际值。运行会创建 **5 条真实 backlog 任务**，平台可能生成任务通知。没有 `--apply` 时仍只输出本地角色计划。

```bash
python3 -m coforge_evolve.coforge --run-id pilot01 \
  --goal '按申报日选择当时有效的最新联系人，生效当天适用新任命。' \
  --target '#lab' --message-id REPLACE_WITH_SOURCE_ID --apply
```

默认不指定负责人。需要预分配时，加 `--owners owners.json`，文件内容如下。换成频道内五个不同的实际账号，并确认执行身份有分配权限。适配层只检查名称格式，不验证账号是否属于 Agent。

```json
{
  "Master": "@research-lead",
  "Diagnosis": "@diagnosis",
  "Generator": "@generator",
  "Verifier": "@verifier",
  "Runner": "@runner"
}
```

创建成功后返回角色到任务编号的映射。在看板上检查分工和依赖，按团队流程将待办从 backlog 移入执行。接口不会代替用户启动 Agent、授予数据访问权或调用训练服务。

## 防重复与失败恢复

- 单次运行使用唯一 `run-id`，限 1 至 80 位 ASCII 字母、数字、连字符、点和下划线，首字符为字母或数字。先检查目标看板所有状态下的 `[Evolve/run-id]` 标题，再独占创建本地回执 `~/.coforge-evolve/receipts/<run-id>.jsonl`。可用 `--receipt-dir` 指定同一项目共享的持久化目录。
- 每次写入前记录 pending 角色，确认编号后记录 created。5 次建单不是一个事务。遇到超时、重复、暂缓或响应不一致立即停止，不追加 `--anyway`，不刷新幂等键自动重试，不删除已建任务。
- 用 `coforge task list --target '#lab' --status all --json` 对照回执。对最后一项 pending 查清是否创建，再在看板补齐缺项。不要直接清除回执重跑。不同机器若未共享回执目录，无法保证相同批次并发写入只生效一次。建议每个项目只设一个负责建单的进程。

## 对接依据与边界

参考 [CoForge CLI 参数](https://github.com/lrm-lab/coforge/blob/main/packages/coforge/src/task-args.ts)、[任务关系](https://github.com/lrm-lab/coforge/blob/main/apps/web/src/server/tasks/task-relations-write.server.ts) 与 [写入不确定性处理](https://github.com/lrm-lab/coforge/blob/main/packages/coforge/src/task-write-reconcile.ts)。适配器仅调用 CLI 的结构化任务接口，外部身份无需额外启动 Bridge 才能主动建单。

[CoForge 原生训练轨迹](https://github.com/lrm-lab/coforge/blob/main/packages/agent/src/training-trajectory.ts) 包含会话文本和工具交互，可用于获授权的故障复现。在线 GRPO 还需要实际采样的 token ID、logprob、loss mask 和模型版本。不要将研发 Agent 的群聊记录直接用作目标模型的在线训练轨迹。

`python3 -m unittest -v tests.test_coforge` 使用模拟 CLI 检查命令、依赖、回执和拒绝路径，不会写入任何 Workspace。首次接真实环境应在受控测试频道验证当前 CLI 和服务端版本。
