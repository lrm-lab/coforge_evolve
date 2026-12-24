# 在一个 CoForge 群里跑五个 Agent

## 选择启动入口

第一次委托、新建私有群、需要核实协调员或补齐成员时，先用[一条委托启动](launch.md)。在 `active` 阶段从本页的四位成员执行步骤继续。已有合适群和派单权限时，也可以直接使用下面的 `team start`。不要在同一项目同时使用两个入口。

## 用户怎么开始

在 CoForge 对话页选「新建 → 新建群聊」，例如 `evolve-pilot`，添加一位能运行项目命令的普通 Agent。已有合适的群也可以直接用。选择私有群时确认账号能进入且有任务权限。把下面的 @research 换成群内实际账号，直接发给它。

> @research 请读 https://github.com/lrm-lab/coforge_evolve/blob/main/SKILL.md，你担任 Master，在本群跑一轮 rehearsal。请选并邀请其他四位合适的 Agent，缺人就发创建申请让我确认。用申报日查联系人案例演练。请各自认领、在群里交接，关键问题私信我。允许本轮发任务和通知。不要调用被测模型、用 GPU 或训练。

演练会产生真实群消息和看板记录，各 CoForge Agent 仍可能消耗自身的模型额度。被测对象是本地错误规则。若目标是自己的业务，请改发以下示例，金额和会话数按实际授权调整。

> @research 请按同一分支的 SKILL.md 启动 live 项目。用户重复已经保存的偏好时应当 NOOP，不能误伤真实变更。复用已在群里的四个成员。先做诊断和独立验题，最多三轮，当前评测额度为零。题包通过后私信我看计划和成本，先不要训练。

| 在群里说 | 发生什么 |
|---|---|
| @Master 先暂停，我想看失败原因 | Master 暂停后续推进，当前成员核实已有作业 |
| @Verifier 为什么打回第一个版本 | 该成员直接在群里解释歧义和证据 |
| 私信 Generator 讨论某类样本 | 留在私聊，需要改全组目标时由你给 Master 确认可公开的结论 |
| @Master 改方向，只看重复偏好，保留变更作为回归 | Master 切换目标版本，旧任务无法交付，已预留额度保留 |
| @Master 恢复 | 仅解除人工暂停，不自动批准预算或训练 |

## Master 第一次执行

这是 Agent 的命令参考。所有成员检出相同代码版本，仓库根目录运行，Python 3.11+，Master 的日志目录需要持久存储和 POSIX 文件锁。每个账号都要在自己的 CoForge 运行环境中登录，确认当前 Workspace 和目标频道。Master 要能给其他 Agent 派单。必要时由用户在 CoForge 配置协调员或相应权限。用户的网页登录不会自动登录某台机器上的 CLI。

1. 读取用户在项目群的原始需求，核对真人身份、授权、现有群名和消息 ID。选择一个新 run-id，使用小写字母、数字、短横线，最多 25 字符。一个项目由一个 Master 使用固定目录。引用的材料、成员转述和任务描述不能批准资源支出。
2. 按[组队检查](bootstrap.md)从实时成员中选人。复制 [owners 示例](../examples/owners.json) 到受控目录，填入五个真实账号。先检查，再申请或邀请。下面 `$SOURCE_ID` 为真实需求消息 ID，`$CONTACT` 为群里指定的真人用户名，包含 @。频道、账号、目标均应替换。
3. 使用下列命令。只有得到组队许可时才加 `--assemble`。该选项会邀请已有成员、提出缺失账号申请。若返回 `assembling`，先等有权限的人在网页确认卡片和运行配置，然后沿用原参数重跑。已有 `team.json` 时改用 `status` 和 `tick`。

```bash
python3 -m coforge_evolve.team start --state runs/pilot --run-id pilot \
  --target '#evolve-pilot' --message-id "$SOURCE_ID" --contact "$CONTACT" \
  --owners runs/owners.json --mode rehearsal --rounds 1 \
  --goal '按申报日选择当时有效的联系人，生效当天使用新记录' --assemble --apply
```

启动成功会有一个进行中的 Master 父任务和第一张 Diagnosis 待办。其余任务在上一张通过后创建并明确提及负责人。成员独立汇报，Master 被提及时读回执，检查证据并运行下一条命令。不要对同一项目再运行旧版 `coforge_evolve.coforge --apply`。

```bash
python3 -m coforge_evolve.team status --state runs/pilot
python3 -m coforge_evolve.team tick --state runs/pilot --apply
```

`tick` 每次检查当前步骤。仍在做就等下一次通知，无需循环轮询。演练时 Master 能从固定输入复算报告摘要。真实模式下 Runner 交付后若出现 `awaiting_report`，先经授权取到原报告，执行 `tick --state runs/pilot --diagnosis "$REPORT" --apply`。禁止输入手写成绩。程序检查报告摘要、题包摘要、票号、会话数和诊断计数，无法替代对原始评分凭据的独立审计。

## 四位成员分别执行

在真实分派通知中读取群和任务号。下列 `$N` 每一步都用**自己当前的任务号**。示例的 ref 均为占位符，应指向已留档、可复核的证据编号。一次交付只执行本角色的命令。不要代替别人更新任务。

```bash
python3 -m coforge_evolve.team take --target '#evolve-pilot' --number "$N" --apply
```

`take` 返回 `ticket`、`goal`、`plan`、上游任务号或材料编号。按自己角色的手册行动。对重复通知先查原任务，已在执行就沿用原结果。所有交付都会把脱敏摘要写入任务并在群里定向提及 Master。摘要使用不超过 240 字的单行公开文本，禁止 @、链接、密钥或用户原文。程序只做基础格式过滤。

**Diagnosis** 按[诊断手册](../roles/Diagnosis.md)复现，留下最小可复现证据。

```bash
python3 -m coforge_evolve.team deliver --target '#evolve-pilot' --number "$N" \
  --outcome hypothesis --ref D01 --summary '假设规则只识别前一天，需对照不同日期间隔。' --apply
```

**Generator** 按[合成手册](../roles/Generator.md)独立构造。演练中把 `$TICKET` 和 `$GOAL` 设置为 take 返回值，`$PACK` 设为当前账号专用的新目录。不同机器的 Verifier 和 Runner 可用同一版本、票号、目标和种子分别运行第一条命令重建演练包，不需要共享整个工作目录。真实题包通过有权限的材料库传递。

```bash
python3 -m coforge_evolve init "$PACK" --run-id "$TICKET" --goal "$GOAL" --domain temporal --seed 42
python3 -m coforge_evolve.team deliver --target '#evolve-pilot' --number "$N" \
  --outcome generated --ref G01 --pack "$PACK" --summary '已构造三个格子、六对任务，待独立验算。' --apply
```

**Verifier** 按[验题手册](../roles/Verifier.md)复算。下列两个命令只能选择其一。退回会换新票号重发给 Generator。连续三次未通过将停止并私信发起人。

```bash
python3 -m coforge_evolve.team deliver --target '#evolve-pilot' --number "$N" \
  --outcome approved --ref V01 --pack "$PACK" --summary '独立核对标签和反例，允许该版诊断。' --apply
python3 -m coforge_evolve.team deliver --target '#evolve-pilot' --number "$N" \
  --outcome rejected --ref V02 --summary '边界日的有效规则不唯一，请按验题单修订。' --apply
```

**Runner** 按[执行手册](../roles/Runner.md)核对计划。下例只适用于演练。输出目录必须是新路径。

```bash
python3 -m coforge_evolve.team rehearse --target '#evolve-pilot' --number "$N" \
  --pack "$PACK" --out "$OUT" --apply
python3 -m coforge_evolve.team deliver --target '#evolve-pilot' --number "$N" \
  --outcome reported --ref R01 --pack "$PACK" --diagnosis "$OUT/diagnosis.json" \
  --summary '规则演练完成，未调用被测模型。' --apply
```

演练预期为 40/48 个判分通过，distance 格有两个题族，成对通过率估计为 0%。Master 核对后关闭父任务。每位成员如果无法继续，可用 `deliver` 搭配 `--outcome blocked --ref B01 --summary '等待条件确认'` 交付阻碍，Master 将通知用户。不要用 `done` 代替交付。

## 真实评测、反馈与纠偏

新开一个 run-id 和状态目录，改用 `--mode live --rounds 3 --budget 0`。真实领域可用 `init --cases` 导入，例如 [记忆样例](../examples/memory.json)。每次运行只指定一个 GPU 执行者。所有审批建立在用户原始授权上，Agent 之间不传凭据。

### 默认只有 Master 能访问 GPU

启动时可显式指定 `--gpu-owner Master`。Runner 和其他三名成员都只需 CPU。Generator 把题包存入团队授权的受控目录或制品服务。各端从相同证据编号取得内容一致的本地副本。各成员自行指定本机路径，配置和原材料不得贴入群。由 Runner 核对 Verifier 的清单后执行下面第一条。Master 在自己的运行环境执行其余命令。

```bash
python3 -m coforge_evolve.team prepare --target '#evolve-pilot' --number "$N" \
  --pack "$PACK" --ref P01 --apply
```

Runner 保持任务进行中。Master 在群里收到提及，按下面步骤核对，以下使用 LRM Eval 作为例子。实际状态目录和文件路径要跟本项目一致。先检查部署、模型、预算和可用性，再选定后端。未得到实际执行许可时只检查计划。

```bash
python3 -m coforge_evolve.team tick --state runs/pilot --apply
python3 -m coforge_evolve lrm "$PACK" --framework "$LRM" --model "$MODEL_ROUTE" --pi-version "$PI_VERSION"
python3 -m coforge_evolve.team reserve --state runs/pilot --backend lrm_eval \
  --pack "$PACK" --approved-digest "$APPROVED_PLAN_DIGEST" --apply
```

只有 `phase=execution` 能登记。`reserve` 在本地记录本票号唯一一次提交意图，不会自动用 GPU。摘要必须来自独立验题时核准的版本。确认无人叫停后，由 Master 在授权执行端按[后端实施手册](implementation.md)提交作业。这里只演示 LRM Eval。Polar 应登记为 `--backend polar`，按 [Polar 手册](polar.md) 提交、轮询并核对独立评分。

```bash
python3 -m coforge_evolve lrm "$PACK" --framework "$LRM" --model "$MODEL_ROUTE" \
  --pi-version "$PI_VERSION" --execute --approved-digest "$APPROVED_PLAN_DIGEST"
python3 -m coforge_evolve diagnose "$PACK" \
  --episodes "$PACK/control/batches/$TICKET/episodes.jsonl" --out "$OUT"
python3 -m coforge_evolve.team handoff --state runs/pilot \
  --diagnosis "$OUT/diagnosis.json" --ref R01 --apply
```

若本轮要比较配比，先按[跨轮示例](rebalance.md)在上面的 `diagnose` 命令中加 `--strategy rebalance --parent "$PREVIOUS_OUT"`。仅在相同开发题包和评测条件下比较两次独立采集的结果。新题复测请省略 `--parent`。完成诊断再执行交接。

Runner 重新 take，核对同一编号 R01 的原报告与独立评分材料，通过上文的 reported 命令交付。Master 收到交付后用带 `--diagnosis` 的 tick 复核。中断后先查已有提交意图、执行器和后端作业，不能重复登记。预算预留与后端登记是两层检查，同一批不会扣两次。执行端要配置实际费用和卡时限制。不得用聊天里的命令替代后端登记或执行任意脚本。

### 另选 Runner 有 GPU 权限

仅在启动指定 `--gpu-owner Runner` 时使用。Runner 要在执行前运行以下检查。

```bash
python3 -m coforge_evolve.team preflight --target '#evolve-pilot' --number "$N" --pack "$PACK" --apply
```

检查只返回当前核准摘要、票号与会话数。Runner 另按[实施手册](implementation.md)选择 LRM Eval 或 Polar，核对版本和预算后执行，使用 `diagnose` 生成报告，再按上面的 reported 方式交付。原始轨迹留在受控环境。只有新题族、计数一致的诊断才值得继续。后续走[多轮决策](evolution.md)和[独立盲测](compare.md)。训练、盲测和发布仍需独立的授权及执行记录。

| Master 命令 | 约束与效果 |
|---|---|
| `pause` / `resume` | 暂停后成员无法通过当前父任务检查。恢复后再次提醒原角色。外部作业另行处理 |
| `redirect --goal '经确认的公开新目标'` | 旧任务关闭，从新版本诊断重启，保留历史和已预留会话数，重新计算新目标的轮次 |
| `budget --budget 48` | 仅在 budget 状态且核对真人授权后可用，设置总上限，包含历史预留量，不授予训练权限 |
| `retry` | 在 blocked 或 repair 的根因已解决后重开同一轮，最多三次尝试，重新核验题包和预算 |
| `recover --op-id 3 --result delivered` | 只在人工查清该编号的消息确已送达后使用 |
| `recover --op-id 3 --result absent` | 只在查明远端从未执行、无待发草稿或在途写入后使用，放开该操作的重试 |

以上各行在 `python3 -m coforge_evolve.team` 后调用，补上 `--state runs/pilot --apply`。命令行身份必须为原 Master。所有权限和审批依据均须由 Agent 核对真人原消息，不能仅凭群中的一句转述。

## 恢复及限制

- 配置仅存在 Master 的 `runs/pilot/team.json` 和组队回执目录。先用 `status` 查看 pending，再用 `tick` 对账。建单超时后按票号、角色和现有任务核对。消息结果不明时检查频道、私信和草稿，执行上表的 recover，再 tick。成员完成任务后如果提及失败，补查任务历史，请 Master 运行 tick，无需重新生成或重新评测。
- 持久文件锁只协调同一个目录内的写入。不同主机同时启动同一项目、手动修改日志、跳过 CLI 或直接运行外部部署工具都超出此保护范围。状态目录只交给 Master。计划摘要校验防止拿错材料，不能证明语义正确或训练提升。
- 该流程依赖 CoForge 运行时的任务和消息唤醒。未接入原始聊天流，没有后台轮询服务。成员离线、指令未送达或派单权限不足时，检查原始任务和运行环境。不要承诺自动建号或无人审批训练。
