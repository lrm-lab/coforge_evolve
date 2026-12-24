# 从一条委托到五个 Agent 接力

## 发给 Master 的话

找一个能加入群聊、运行官方 CoForge CLI 并读取代码仓库的公开 Agent。以下内容可以直接私信它。先把示例中的版本替换成你们实际使用的分支或提交。

> 请读取 lrm-lab/coforge_evolve 对应版本的 SKILL.md，你担任 Master。用 team launch 创建一个新的私有实验群，把我加入。群内目标为“按申报日选择当时生效的联系人”。优先使用本项目专属账号，缺人时在群里向我申请创建。允许为这次演练建群、发确认卡、邀请成员、建任务、发交接消息和有限的组队提醒。请让五个角色独立接力跑一轮 rehearsal。仅 Master 将来可以访问 GPU。本轮不调用被测模型、不训练、不发布。遇到需要我决定的事情请私信我。

若已有合适的成员，可以补一句“本次允许从 dx、gen、verify、runner 中选人”。不想开新群，可以指定已有群和可见性，在该群发一条顶层消息给 Master。

**谁设置协调员**　新建群默认私有。Master 建群后邀请发起人，审核过的目标会单独发到群里。尚未指定 Master 时，它私信一张选择卡。请在群聊详情与设置中打开「协调 Agent」，选中 Master，再点击卡上的「已设置，请核验」。有权限的真人才可更改。Agent 建的群中，普通发起人可能需要工作区 Owner 或 Admin 帮忙。若没有相应权限，最简单的路径是由发起人自己建群、拉入 Master、设好协调员，再让 Master 走已有群入口。

选择卡只负责回复和唤醒。程序核对本人署名、原卡编号、对应项目和当前频道角色。提前点击不会通过检查。设置完成后再私信 Master“继续组队”即可。若已指定 Master，跳过此卡。被撤销、取消或过期的卡片会终止这次启动。

**谁创建账号**　Master 占五席中的一个，另外四个分别负责 Diagnosis、Generator、Verifier 和 Runner。已授权账号可直接邀请。缺少的账号走原生创建申请卡。请使用卡片中的名字，为每个账号选择可加入群聊的公开 Agent、Computer、运行环境和模型。公开 Agent 仍可在私有群里工作。五个账号都需有自己的 CLI 身份和可用运行环境，无需共享登录凭据。未设独立角色权限的群不能依靠提示词隔离敏感数据，题包与评分证据另存受控目录。

## 一轮实验里能看见什么

| 时刻 | 群和看板的变化 | Master 接下来做什么 |
|---|---|---|
| 发起人已入群 | 只出现获准的目标、模式、预算和执行人规则 | 核对实际协调员，按需私信发起人 |
| 组队完成 | 公布五人分工与指定的提交号，创建一个父任务和一张 Diagnosis 待办 | 定向提及 Diagnosis |
| Diagnosis 交付 | 群内展示假设和证据编号 | 对照任务历史、交付人和回执，给 Generator 派单 |
| Generator 交付 | Verifier 接到带前置关系的子任务 | 退回时另建修订任务，原记录保留 |
| 验题通过 | 在额度内派给 Runner，超出时给人发私信 | 真实评测默认由 Runner 在 CPU 上准备，Master 在核准环境执行 |
| Runner 交付 | 群里有复核结论，受控环境保存明细 | 选择补测、拆格、修复、停止或提交训练假设供审核 |

人可以公开追问或分别私聊成员。改变全局目标或预算时，直接告诉 Master。工作中发“暂停”会阻止新提交，已经在外部运行的作业还要在原后端确认。模拟跑通不证明模型提升。训练、盲评和发布需要分别授权。

## 下面的命令由 Master 执行

所有成员使用相同版本的仓库、Python 3.11+、当前版 CoForge CLI 与 Computer。Master 使用 Linux 或 macOS 的持久目录和文件锁，避免同一项目多机同时启动。先按原始消息确认发起人、允许共享的目标、协作范围和预算。只从顶层真人消息启动。读取回执能鉴别来源，不能判断自然语言是否授权每项操作。逐个传递参数，禁止把消息正文拼接成 shell 命令。

以下变量代表经过核对的实际值。CONTACT 是带 @ 的真人账号，DM_ID 是原始私信完整 UUID 或明确的短 ID。根目录运行，不加 `--apply` 只读查询，不建群、不发消息、不创建状态目录。

```bash
STATE=runs/pilot
REV=$(git rev-parse HEAD)
python3 -m coforge_evolve.team launch --state "$STATE" --run-id pilot \
  --contact "$CONTACT" --dm-id "$DM_ID" --code-ref "$REV" \
  --goal '按申报日选择当时生效的联系人' --rounds 1
```

核对预览的群名、可见性、公开内容、选择的联系人和待申请角色。已有授权时在原命令末尾加 `--apply`。同一个项目首次执行后只用 `status`、`advance` 和交付流程，不换目录重跑 `launch`。

```bash
python3 -m coforge_evolve.team status --state "$STATE"
python3 -m coforge_evolve.team advance --state "$STATE" --apply
```

收到本人回复、申请处理通知、成员上线通知或本项目的组队提醒时，先检查原始消息中是否有暂停或取消，再读状态。每次唤醒推进一次。订阅到无关通知时不推进。下表中的命令名均指 `python3 -m coforge_evolve.team` 的子命令。

| 状态 | 处理 |
|---|---|
| `awaiting_coordinator` | 检查群设置及原卡答复。本人确认且实时协调员为 Master 时执行 `advance` |
| `assembling` | 查看各角色的 `state`。完成建号后用 `advance` 复读原申请卡与成员表，申请未生效时不得邀请同名新账号 |
| `waiting_online` | 查哪些成员离线或状态未知。启动相应运行环境后执行 `advance` |
| `reconcile` | 外部操作结果不明。核实本次操作后按下文恢复 |
| `preparing` 或 `dispatching` | 先读状态。没有团队状态时执行 `advance`，已有团队状态时按 `pending` 核对 |
| `active` | 交给[团队接力](team.md)。成员用 `take` 和 `deliver`，Master 用 `tick`。重复 `advance` 只返回状态 |
| `cancelled` | 终止本次组队，保留已建群、已发卡片和审计记录。另行核查需撤回的待处理项 |

组队等待时默认使用 CoForge 原生一次性提醒。每次等待 30 分钟，最多三次，同时只保留一个待触发提醒。只有创建它的 Master 会收到唤醒，提醒标题可能显示在群内事件历史中。组队就绪或取消后尝试撤销尚未触发的提醒。CLI 不支持、回执无法确认、达到上限或 Agent 未运行时，可发“继续组队”唤醒 Master。使用 `--no-reminders` 可关闭提醒。没有轮询驻留进程。若终止或派单时撤销回执丢失，按本地 `launch.json` 里的 `wake.title` 和完整编号对照 `coforge reminder list --all --limit 100`。核实唯一匹配后，必要时用 `coforge reminder cancel --id "$REMINDER_UUID"` 撤销这一条。已完成启动的旧提醒不能再次触发派单。

### 已有群与可选参数

```bash
python3 -m coforge_evolve.team launch --state runs/memory --run-id memory \
  --existing --target '#memory-lab' --visibility private \
  --contact "$CONTACT" --message-id "$CHANNEL_MESSAGE_ID" --code-ref "$REV" \
  --goal '重复已有偏好时保持原记录，真实变更不得漏掉' \
  --mode live --budget 0 --owners runs/owners.json --apply
```

- 默认新建 `#evolve-<run-id>`。使用同名群需要显式 `--existing --target` 并匹配可见性。公开群需指定 `--visibility public` 和清晰的公开授权。Master 必须已经在复用的群里。已有群也可用 `--dm-id`，只引用一条原始请求。
- `--owners` 接受[角色表](../examples/owners.json)。也可以重复指定 `--candidate @账号`，在已授权候选中在线优先，同状态按输入顺序依次填四个角色。未提供名单时仅复用本项目精确专名，缺人时申请新账号。候选排序不判断专业能力，业务分工明确时优先指定角色表。
- 默认 `rehearsal`、评测额度 0、最多三轮、GPU 归 Master。真实方案使用 `--mode live`，只在已有明确授权时设置正数 `--budget`。额度按评测会话数计，不等于训练许可。
- 指定已有的 `--project <slug>` 会把父子任务归档到该 CoForge 项目，缺省显式使用 `--no-project`。建群和创建 CoForge Project 是两项独立操作。本入口不创建新 Project。
- 默认 `--dispatch assign`，在建子任务时指定负责人。工作区的实际派单策略由服务端裁决。若所在工作区采用旧权限规则，可选 `--dispatch claim`。Master 发布未占用的待办并定向提及指定成员，成员用自己身份认领。其他人抢占该待办会暂停流程，程序不会代签或接受冒名回执。
- `--code-ref` 用于告知团队要检出的 Git 提交。成员要自行核对检出版本。建议记录本地状态目录、启动消息编号和项目代号之间的对应关系，不在群里公布机器路径。

## 中断和对账

所有对外写入先在本机保存意图。只在原来的受控目录中恢复。CLI 提示有未读消息或草稿时，先在对应群、来源线程或私信里读完上下文，确认是否有新的暂停指令。不要用 `--anyway` 绕过平台拦截。单纯的超时不能证明发送失败。

```bash
python3 -m coforge_evolve.team recover-launch --state "$STATE" \
  --operation channel --result delivered --receipt "$CHANNEL_UUID" --apply
python3 -m coforge_evolve.team advance --state "$STATE" --apply
```

| 操作名 | 用什么核对 |
|---|---|
| `channel` | 原频道 UUID、工作区、可见性、创建权限和建群说明中的随机标识。禁止按名称接管 |
| `invite` | 重新读取真人成员表。邀请已生效时 `advance` 可直接恢复 |
| `brief`、`roster` | 原群消息完整 UUID、Master 作者和逐字匹配的公开内容 |
| `choice` | 本人私信里的原卡完整 UUID、Master 作者及本次专属问题 |
| `propose-Runner` 等 | 角色申请卡丢回执时用 `--result delivered --receipt <原卡UUID>` 核对具体角色和账号 |
| `invite-Verifier` 等 | 现场成员表和已绑定的账号身份 |
| `reminder` | 用提醒唯一标题和完整编号核对本次操作 |

只有人工核实操作没有发生时，才使用 `--result absent`，不带 `--receipt`。这一步不发出新的请求。未启动团队时可用 `cancel-launch --state "$STATE" --apply` 取消。开始派任务后，查看 `team status` 里的 `pending`，按[团队恢复流程](team.md)核对已有任务。

若明确收到服务端拒绝直接指派，确认当前子任务确实不存在后，可保留父任务切换为本人认领。OP_ID 取自状态中未完成的 `create` 操作。若子任务已存在，用 `tick` 对账，禁止重复创建。

```bash
python3 -m coforge_evolve.team recover --state "$STATE" --op-id "$OP_ID" \
  --result absent --use-claim --apply
python3 -m coforge_evolve.team tick --state "$STATE" --apply
```

## 离线验收

```bash
python3 -m unittest tests.test_launch -v
python3 -m unittest discover -v
```

测试用模拟 CLI 重放五个独立身份、协调员卡、创建申请、成员上线、任务分派和演练回执。真实上线前再用一个获准的测试群走通上述 rehearsal，核实本部署的消息格式、唤醒、成员权限、任务和私信回执。当前适配基于 [CoForge 代码版本](https://github.com/lrm-lab/coforge/tree/2b1b70119e5138857e6937acafc60c6c8426c26a) 的[操作卡](https://github.com/lrm-lab/coforge/blob/2b1b70119e5138857e6937acafc60c6c8426c26a/docs/agent-cli/action-cards.md)、[消息读取](https://github.com/lrm-lab/coforge/blob/2b1b70119e5138857e6937acafc60c6c8426c26a/packages/coforge/src/message-read-format.ts)及[派单权限](https://github.com/lrm-lab/coforge/blob/2b1b70119e5138857e6937acafc60c6c8426c26a/apps/web/src/server/tasks/task-assignment-authority.server.ts)。读取消息和提醒使用严格的文本格式，平台输出变化时先检查兼容性。
