# 先验证个人经验，再训练运维模型

第一轮只验证一个问题。遇到 GPU 利用率为零，Agent 能否结合当前实验阶段、进度和心跳，区分正常等待与需要排查的停滞？开发样例也覆盖磁盘空间和补丁复核。它们是只读快照，验证结构化判断。实际清理磁盘、更新补丁、保护 checkpoint 还需要在隔离副本中做状态和副作用验证。

## 1　分工和输入

| 参与者 | 负责什么 |
|---|---|
| CoForge Master、Runner | 复用现有分工。Master 掌握执行权限，Runner 独立复核预算、计划、网关与回执 |
| Harbor、Pi、LRM Eval | Docker 内跑独立 trial，复用任务格式、判分、ATIF 和回执。每道题四次，按独立事件对统计 |
| 业务 Agent、Diagnosis | 固定权重先跑网格，在最弱格查看失败现象和授权的人类反馈，提出一条通用经验 |
| 教师、Generator、Verifier | 审核或拒绝经验，复测检查迁移和退步。通过后再设计新训练问题，程序独立验数值标签 |
| 个人记忆、训练器 | 本地按角色保存。可与 CoForge 个人记忆逐条交换。内化时可用 [Spark + TRL](spark.md) 或单机 LlamaFactory |

群里可以这样交代任务。只把角色可见的任务编号和汇总发到群里。

> @研究 请读本分支 SKILL.md 和 docs/ops.md。我授权在私人目录用给定角色的脱敏材料做离线核对。先给我来源数量、评测格子、总会话预算和风险。正式运行按授权逐阶段进行。先让业务 Agent 反思、教师纠错，独立复测通过才保存这条私人经验。未经训练授权只生成候选。

本流程可由五个 Agent 按手册接力运行，也可以单独从命令行操作。这里的组计划是 ops 独立入口，不能拿它替代 team 的工单回执。没有后台常驻服务，也不读取群聊或其他 Agent 的记忆。角色、来源、执行机和可用预算由项目负责人指定。普通用户无需分享私信、密钥和逐题答案。

将一个工作区的同一角色绑定到独立的私有目录。多轮复用同一记忆目录，每轮换 run-id、输出目录和迁移题。新建轮次只读取当时活动的个人记忆。每题仅注入同格条目的冻结文本，个人库不会挂载给沙箱。Harbor 不会自动为 Pi 保存跨题记忆。日常 CoForge 经验可通过 [单条拉取和推送](ops-memory.md) 或 [脱敏文件导入](ops-sources.md) 接入。已有活动记忆用于基线，新导入的人类纠正用于反思。

## 2　离线验证与真实服务

用 Python 3.11+ 在仓库根运行。首轮可以直接用合成包。若要用自己的目录，先按 [来源清单](ops-sources.md) 整理 dev、transfer、可选的 train、notes 和 examples。训练示范不能代替独立的可评分开发题。盲题和盲测结果另存，禁止放入该目录。本地输入不自动联网。

```bash
OWNER=ops-1
RUN=runs/ops-01
STORE=runs/private-ops
SRC=examples/ops
python3 -m coforge_evolve.ops init "$RUN" --owner "$OWNER" --run-id ops-01 \
  --sources "$SRC" --memory "$STORE"
python3 -m unittest tests.test_ops tests.test_ops_sources tests.test_ops_memory tests.test_ops_sft -v
```

配套样例有 3 格、6 对开发题、6 对迁移题和 6 对训练题。完整预算如下。中间不通过即可停止。单测使用模拟回执，不会连接任何服务。

| 组 | 对照 | 示例会话数 |
|---|---|---:|
| baseline | 旧模型、旧记忆、开发题 | 48 |
| fast | 开发题加新经验，迁移题用旧记忆和加新经验各跑一次 | 144 |
| post | 新模型在同批迁移题上，分别撤掉和附加目标经验 | 96 |

训练、复盘和网关费用另算。使用独立授权的执行机，按 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.5-4B) 启动已有的 vLLM。以下仅为单卡示例，先准备已核验的本地底座快照，给模型服务设置鉴权和受限网络。内部 IP 必须能被 Harbor 的 Docker 网络访问。首轮从 4B 开始，后续按新实验直接切换 35B-A3B。长上下文和并发按实际峰值调节。

```bash
vllm serve "$LOCAL_4B_SNAPSHOT" --served-model-name Qwen/Qwen3.5-4B \
  --host "$PRIVATE_BIND_IP" --port 8000 --max-model-len 16384 \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

在执行机配置 LRM 为 [LRM Eval](https://github.com/lrm-lab/lrm-eval/tree/db6196d897ccfe09c14cf52c94ec3ca9011f2bbd/framework) 的 framework 目录，设置实际 PI_VERSION、OPENAI_BASE_URL、OPENAI_API_KEY。BASE_SHA 由部署端核验实际服务权重后提供，64 位小写十六进制。执行机需要相应的 Docker、Pi、Harbor 依赖。公开样例使用开发容器，正式环境应在生成计划前固定已审核的镜像，使用隔离网络和只读输入，禁用生产写权限。

```bash
python3 -m coforge_evolve.ops eval "$RUN" --owner "$OWNER" --group baseline \
  --framework "$LRM" --pi-version "$PI_VERSION" --weights "$BASE_SHA" --concurrent 2
```

以上只打印计划。Master 预览并对账后，才在同一命令末尾加入 `--execute --approved-digest "$APPROVAL"`。每组分别使用本次预览的 approval。命令还会绑定网关地址摘要、执行入口、并发和题包。选择 `--gateway-capture` 时，使用 OpenEnv 的评测采集并省略互斥的 api-format，始终保持同一采集方式。该模式只用于诊断，不可直接拿这些日志做在线 GRPO。

每个阶段都记录提交意图。完成的阶段可复核并跳过，回执不全时停止，核查 control/runner.log 和上游原作业，不要删除意图重新扣费。必须从实际 LRM 执行目录读取完整 episodes、结果和 Pi ATIF 用户输入。核对文本只能证明上下文已送入，无法证明模型采纳或远端正确加载了指定权重。

## 3　先让 Agent 自己提出经验

```bash
python3 -m coforge_evolve.ops reflect "$RUN" --owner "$OWNER" --teacher "$TEACHER"
```

只处理最弱格。至少两个独立题族出错，且该格有两对以上新迁移题才进入反思。迁移集须覆盖全部开发格，防止漏掉回归。全过时停止，证据不足时补题。程序生成受控的 reflection/student.request.json。把其中的 messages 交给当前学生，回复写入独立文件。加 `--student-reply "$DRAFT"` 重跑，产生 teacher.request.json，交给独立的强模型。再加 `--teacher-reply "$REVIEW"` 重跑。角色只交接必要的脱敏信息。学生和教师回复格式分别如下。

```json
{"hypothesis":"采集器存活不能证明训练在推进","note":"检查当前阶段的进度信号。"}
```

```json
{"approve":true,"reason":"保存阶段应观察写入，训练阶段应观察步数和心跳。","note":"先确认实验阶段，再查该阶段进度和作业自身心跳。单个瞬时指标不足以确认停滞。"}
```

如工具缺失、评分错误或证据不足，教师返回 approve 为 false、原因和空 note。拒绝后本轮停止。先修工具或判分再开启新轮次。

**可选自动反思。** 在受控环境安装 openai SDK，配置 EVOLVE_STUDENT_BASE_URL、EVOLVE_STUDENT_API_KEY、EVOLVE_TEACHER_BASE_URL、EVOLVE_TEACHER_API_KEY，学生服务须与评测模型一致。确认允许两个端点接收这些材料后，reflect 追加 `--online`，无需回复文件。它最多向每个服务发起一次请求，传递最弱格统计、最多三项开发失败的题面与观测摘录、工具名称和最多八条同格反馈。原始轨迹、已有私记忆、答案和迁移题不发给教师。过滤无法保证自动脱敏，请先检查授权内容。失败意图需对账，允许以审核后的本地回复恢复。

## 4　复测，保存个人经验

```bash
python3 -m coforge_evolve.ops eval "$RUN" --owner "$OWNER" --group fast \
  --framework "$LRM" --pi-version "$PI_VERSION" --weights "$BASE_SHA" --concurrent 2
# 按本组独立 approval 执行后
python3 -m coforge_evolve.ops promote "$RUN" --owner "$OWNER"
```

开发题和新迁移题的目标格成对通过率都要提高，且两轮内其他格不得下降。先审阅本地 fast/manifest.json 中的 note，然后在 promote 命令上加 `--execute --approved-digest "$MEMORY_APPROVAL"`。Agent 可按同一授权范围执行本地准入，程序不会自动写入 CoForge 团队空间。个人记忆在本轮评测期间若被其他作业改动，写入会回滚，须以新快照复测。观察到的提高只供开发筛选，两对题不足以宣称有统计意义。

要继续积累经验，换下一批独立事件回到 init。历史记录保留在相同 STORE 和 OWNER 下。角色可主动调用 [个人记忆入口](ops-memory.md) 同步一条已审经验。只在个人库启用，不会因此获得访问其他 Agent 的权限。

## 5　合成、内化与撤提示复验

```bash
python3 -m coforge_evolve.ops distill "$RUN" --owner "$OWNER" --min-memories 1 --pairs 3 --guided
```

min-memories 按当前格已通过监督的活动经验计数。示例值 1 可验证接线，日常可调整，未达到时返回 ACCUMULATE。guided 在 synthesis/teacher.request.json 请求教师基于本次获准经验选择观测指标、设计边界，使用 `--generator-reply "$GEN"` 接续，或显式加 `--online` 让获准的教师服务生成。三对示例回复为 `{"signals":["checkpoint","watchdog","watchdog"],"bounds":[[20,20,21],[120,117,125],[60,59,61]]}`。教师只给出训练参数，程序固定观测类型与业务规则，校验上下界并计算标签。实验监控支持停滞时间和 checkpoint 写入进度，存储支持容量和 inode，补丁复核支持固定失败上限和更新前后对比。不加 guided 时按冻结种子生成。自定义格用独立训练池和审核示范，设置 `--pairs 0`。

**多轮经验一起出题。** 例如要先攒 5 条，再用其中最近的 3 条生成 12 对题，首次 distill 就使用以下命令。每轮只选本角色、同一能力格、已监督并且仍处于活动状态的经验。不传 experience-count 默认只使用本轮一条，显式设置时可选 1 至 8 条。每条至少一对题，按顺序轮流分配。不会把从 CoForge 拉取的原始笔记直接交给出题教师。使用 online 时，先确认所选经验均在教师获准接收范围内。

```bash
python3 -m coforge_evolve.ops distill "$RUN" --owner "$OWNER" --guided \
  --min-memories 5 --experience-count 3 --pairs 12
```

只导出目标格 train、examples 和新合成样本，首版训练单轮判断。它不会将 MEMORY.md、教师评论、开发失败轨迹或迁移题直接用作标签。程序不能发现所有语义近重复，Verifier 还须核查来源、标签、版权、难度与泄漏。完成独立审核后选择 [Spark 上的 TRL 训练](spark.md) 或 [单机 LlamaFactory LoRA SFT](ops-sft.md)。使用 Spark 时从 baseline 开始就用 spark snapshot 生成的权重摘要，下面的训练命令仅适用于 LlamaFactory。这是独立的 SFT 候选流程，原有 GRPO 实验仍使用各自的 A/B 准入规则。

```bash
OUT=runs/adapter-01
python3 -m coforge_evolve.ops_sft "$RUN/post/data" --model Qwen/Qwen3.5-4B \
  --revision "$HF_COMMIT" --output "$OUT" --seed 42 --steps 1
```

只预览。真实执行另行核准本次 plan_digest，先验收一步，再用新目录跑正式作业。独立加载本次候选后，确认服务端底座、适配器版本和实际生效的输出。将 ADAPTER_SHA 设为 receipt.json 的 adapter_sha256，CANDIDATE_ROUTE 设为推理端实际路由。

```bash
python3 -m coforge_evolve.ops eval "$RUN" --owner "$OWNER" --group post \
  --framework "$LRM" --pi-version "$PI_VERSION" --model "$CANDIDATE_ROUTE" \
  --weights "$ADAPTER_SHA" --training-run "$OUT" --concurrent 2
# 用本组 approval 执行评测后
python3 -m coforge_evolve.ops check "$RUN" --owner "$OWNER"
```

比较旧模型撤提示、旧模型加提示、新模型撤提示、新模型加提示四组。无论本次用了几条经验出题，四组只切换本轮新增的一条经验，其他历史经验保持不变。每条历史经验需要单独消融，不能依据一次结果批量归档。只有新模型撤掉本次经验后目标格提高且各格不低于两个加提示组，才建议进入独立盲测。此处迁移题参与了开发决策。正式认定收益还需独立题源和回归复核，参见 [盲评规则](compare.md)。不自动发布模型、扩大权限或删除经验。复验后可按 ID 归档或恢复本地经验。
