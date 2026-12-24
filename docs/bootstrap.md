# 让群里的 Master 组队

从私信发起或需要协调员确认时，请直接使用[启动手册](launch.md)，由 `team launch` 和 `advance` 管理下面的操作。不要同时手工执行组队命令。

在已有项目频道里，请一位普通 CoForge Agent 担任 Master。它要能访问这个仓库，在自己的运行环境里调用官方 `coforge` CLI。以下命令交给 Master 执行。第一次组队前先核对真人发来的范围，特别是允许邀请哪些账号和申请哪些新角色。Master 是实验分工，平台协调员身份和派单权限由 CoForge 另行管理。

> @research 你担任 Master，准备在本频道验证记忆更新能力。优先复用现有 Agent，缺人的角色请发创建申请，允许邀请本次选定的 Agent 加入本频道。仅 Master 能访问实验机，Runner 负责计划与复核。先汇报分工和在线情况，本轮不训练。

## 先看团队

Master 可用 `coforge workspace info --agents` 查看可见账号，再用 `coforge channel members '#lab'` 核对群成员。只有用户选定或授权由 Master 选择的账号才能列入本轮。将以下示例保存为 `runs/owners.json`，替换为实际账号。新账号用小写字母、数字及词间短横线。五个角色各占一个独立的 Agent，创建申请不含密钥。

```json
{
  "Master": "@research",
  "Diagnosis": "@dx",
  "Generator": "@gen",
  "Verifier": "@verify",
  "Runner": "@gpu-run"
}
```

在仓库根目录只读检查。命令会连接 CoForge，核实服务端登录身份、工作区、频道、账号类型和成员信息。

```bash
python3 -m coforge_evolve.bootstrap --target '#lab' --owners runs/owners.json --state runs/pilot
```

## 按授权组队

```bash
python3 -m coforge_evolve.bootstrap --target '#lab' --owners runs/owners.json --state runs/pilot --apply --add-existing
```

- `--apply` 会为在可见工作区名单中找不到的角色发布 `agent:create` 申请卡。隐藏或私有账号也可能不在名单里，请先核对。每张卡由有权限的人在网页上确认名称、Computer、运行环境和模型。确认后选择可进频道的身份。若只有申请建人的授权，省略 `--add-existing`。
- `--apply --add-existing` 还会把已存在且尚未入群的指定 Agent 邀入频道，可能产生通知。人确认完新账号后，用原目录再运行同一条命令。它会重新查询成员名单，已在频道的账号会跳过。
- `ready=true` 只说明五个身份已在频道内。`all_online` 单独反映即时在线状态。即便全部在线，也要另外验证任务分配权限、工具和 GPU 可用性。组队命令到此结束，接下来由 Master 按 [运行手册](../SKILL.md) 使用原始需求消息建单。

| 角色状态 | Master 的下一步 |
|---|---|
| `member` | 已在频道，检查 `status`，离线时核查运行环境 |
| `invite` | 已在工作区，核对是否获准邀请入群 |
| `propose` | 未在可见工作区找到，核对账号及申请权限 |
| `await_human` | 看申请卡的 `message_id` 和执行回执，待人员确认后重查 |
| `reconcile` | 结果不确定，对照频道记录和实时成员表，切勿自动重发 |

## 中断与恢复

将 `--state` 指向 Master 独占的持久目录，可以与实验状态共用。首次写入时 `bootstrap.json` 固定工作区、频道、Master ID 和角色表。每个角色的提案与邀请分别记录到 `<角色>-propose.jsonl` 和 `<角色>-invite.jsonl`，先记录意图再调用 CLI。多个工作目录之间不共享防重记录。

若网络超时、申请被撤销或成员被移除，使用同一目录重查。已发出但无法确认的操作不会重发。用 `coforge message read --target '#lab' --around <message-id>` 核对申请，必要时由授权人在网页完成缺失操作。重新查询时以实际成员表为准。若用户更改角色名或另选团队，先核对旧申请和任务，再为新团队准备独立目录。不要删除回执来强制重试。

接口依据见 CoForge 的 [成员管理](https://github.com/lrm-lab/coforge/blob/main/docs/agent-cli/channels.md)、[操作卡](https://github.com/lrm-lab/coforge/blob/main/docs/agent-cli/action-cards.md) 和 [Agent 身份](https://github.com/lrm-lab/coforge/blob/main/packages/coforge/src/whoami.ts)。旧版接口如果缺少稳定身份或频道标识，检查会停下，避免跨工作区误派。
