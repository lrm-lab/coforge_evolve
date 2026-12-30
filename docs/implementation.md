# CoForge Evolve 垂域后训练实施手册

**第一版目标**　让一名懂应用、会看日志的研发人员，提出一个业务目标，确认正反例，完成一次成本可控、有独立验收的模型改进实验。若证据表明不适合训练，交付停止原因和可复现的失败案例。

先用一个模型、一种 Pi 配置、一个业务能力验证。五个 Agent 可运行在 CPU 主机，默认只有 Master 持有远程 GPU 权限。Runner 准备计划并复核结果。若显式选用 `--gpu-owner Runner`，改由 Runner 提交作业。独立端保管终验，部署位置可选独立账号或服务。无需为每个角色部署一套模型。

## 1. 第一轮业务案例

业务问题是历史申报记录应找谁负责。假设更换联系人在 7 月 26 日生效，7 月 24 日和 25 日都应选旧联系人，7 月 26 日和 28 日都应选新联系人。模型还要提交对应的任命与联系人记录 ID。

| 能力条件 | 每组做什么 | 为什么值得单测 |
|---|---|---|
| effective | 申报日不变，新任命时间移到前一天或后一天 | 识别只选最新记录 |
| boundary | 保持任命不变，只把申报日从生效前一天改成当天 | 检查生效日是否算在内 |
| distance | 同一事件对比生效前两天和后两天 | 排除只记住“前一天”的捷径 |

每格两个事件，每个事件两题，每题四次，共 12 题、6 对、48 个计划会话。种子 42 的内置生成器用构造时标签和独立查询规则交叉核对。固定日期、只认前一天、永远选最新分别通过 8、10、6 道题。它们是故意写错的程序。重复执行同题衡量波动，不能增加独立事件数。

**需要人确认的内容**　同日生效、缺少记录、并列记录、业务红线与资源上限。内置样本保证存在唯一的有效记录。若真实业务允许同日多条、更正或多时区，先补规则和样例，不能套用演示标签。

## 2. 先建任务，再建可验收的环境

```bash
python3 -m coforge_evolve init runs/pilot --run-id pilot --domain temporal --seed 42 --cap 48 \
  --goal '按申报日找有效联系人，生效当天使用新记录'
python3 -m unittest discover -v
```

同目录拒绝重复创建。只给目标时输出五个待办规格，并停在领域定义阶段。要把这些职责放上真实看板，见 [CoForge 任务适配](coforge.md)。同一个项目保持相同的 run-id、目标和授权范围。看板用于协作，控制目录用于执行。角色不能靠群聊转述修改验收规则。

| 负责人 | 开工条件 | 交付与止损 |
|---|---|---|
| Master | 人确认目标、负面后果、预算 | 一轮只验证一个假设。不可核验时先补环境 |
| Diagnosis | 获得训练侧或开发侧可复现案例 | 找到第一处错误，区分模型、工具、缺信息与判分故障 |
| Generator | 有可被反例推翻的假设 | 交付关键条件变化的配对题。换无关顺序时正确答案应保持不变 |
| Verifier | 拿到完整候选题族，有独立验算依据 | 验参考解、合法替代解和投机解。共享评分器出错时隔离整批 |
| Runner | 核准版本、资源和权限 | 先 CPU 检查，再运行单一后端。记录版本、调用、花费和无效试次 |

### 接入第二个领域

看 [记忆偏好示例](../examples/memory.json)。每个 JSON 对象包含 family、cell、instruction、inputs 和 expected。family 和 cell 使用小写字母、数字与连字符。每对的指令相同，输入不同，正确输出不同。inputs 的每个键生成一个 `/app/inputs/<键>.json`。模型只提交 `/app/answer.json`。严格 JSON 比较忽略对象键顺序，保留数组顺序和数字类型。这个适配器适合有唯一结构化答案的任务，外部标签需要人工或独立程序验证。

```bash
python3 -m coforge_evolve init runs/memory --run-id memory \
  --goal '偏好没有变化时应 NOOP' --cases examples/memory.json
```

自定义配对题支持筛查、诊断和从独立训练池中配题。自动合成新题目前仅覆盖 temporal。可在题对的两行提供相同的 `tags` 对象，详见[跨轮诊断与数据配比](rebalance.md)。对报销、预约这类有副作用的动作，应替换评分器并接入可重置服务。成功要核对后台记录、对象、金额、回执与额外写入，不能仅比对回答文本。

### 数据与权限

- 训练侧按来源、业务事件和模板分组，改写与派生轨迹继承同一分组。生成器只用获授权的训练材料。不要把同一题族拆进盲测。
- 独立评测端维护固定题看趋势，用轮换题找盲点，仅向训练侧传递足够大的格子汇总和脱敏现象。用于调整方案的样本退出后续终验。
- 另行冻结新来源目标盲测和关键回归。线上原文、密钥、盲题和逐题轨迹不进看板、不进公开仓库、不进共享记忆。
- 控制目录需受信任、只读分发。Docker 构建上下文限定为单题 environment 目录，参考解只供 oracle。内置 Dockerfile 是开发示例，正式部署先把基础镜像固定到已审查的 digest，重新生成并审批计划。

## 3. 从两个诊断后端选一个

### 路径 A　现有 LRM Eval

首选现有 Harbor 路径。准备可信 [LRM Eval](https://github.com/lrm-lab/lrm-eval) checkout 和已配置的 Pi 服务。设置 LRM 为其 framework 绝对目录，MODEL_ROUTE 为实际路由，PI_VERSION 为已验证的固定版本。模型密钥通过执行机的凭据机制注入。

```bash
python3 -m coforge_evolve lrm runs/pilot --framework "$LRM" \
  --model "$MODEL_ROUTE" --pi-version "$PI_VERSION"
```

默认只打印带 `--plan` 的 argv。可在执行机用下列命令让上游再检查一次路径和任务数。

```bash
python3 "$LRM/run.py" pilot-train --config runs/pilot/control/harbor/harbor.toml \
  --all --agent pi --agent-version "$PI_VERSION" --model "$MODEL_ROUTE" \
  --api-format openai_chat_completions --attempts 4 --concurrent 1 --batch pilot --plan
```

确认计划后，由持有 GPU 权限的执行者传入审核时保存的 `plan_digest`。以下第一条会真实发起诊断。执行前锁定实例和成本上限，确认代理、工具和 Docker 环境已通过单题检查。

```bash
python3 -m coforge_evolve lrm runs/pilot --framework "$LRM" \
  --model "$MODEL_ROUTE" --pi-version "$PI_VERSION" \
  --execute --approved-digest "$APPROVED_PLAN_DIGEST"
python3 -m coforge_evolve diagnose runs/pilot \
  --episodes runs/pilot/control/batches/pilot/episodes.jsonl --out runs/review
```

导入会比对 trial、任务、版本、校验和、评分和对应 result.json。缺失或冲突不计作失败。运行期间固定模型服务的实际权重，路由名称本身无法证明权重未变。若批次中途失败，先核对意图文件和上游作业。不要删除意图文件重新扣费。

### 路径 B　NVIDIA Polar

已有 Pi 运行方式需要跨 Harness 采集时，考虑此路径。先看 [Polar 部署与恢复](polar.md)。网关代理记录模型调用，Harbor 在执行完成后对最终环境评分。一个 session 可拆成多个 trace，整次尝试只能计一次。缺少原始 token、训练掩码、完整 logprob 或实际权重证据时，禁止作为在线强化学习样本。

```bash
python3 -m coforge_evolve.polar runs/pilot --max-tasks 12 --max-sessions 48
```

上面仅预览。管理同一项目目录的两种后端共用 `control/screen.intent.json`，一次只允许一个后端和批次。小批联调请另开项目并计入总成本。多个目录之间没有共享计费系统，卡时、Token、重试和人工费用需在外层调度器限额。

请求返回后，Runner 需在 Gateway 清理前从可信 verifier 收集 `/logs/verifier/evidence.json`，从调度记录补上执行状态和版本。默认 Polar HTTP 结果没有本项目所需的完整独立回执，采集器由部署环境提供。每行一条，以下是格式示意。

```json
{"session_id":"sid","task_id":"trial01-case-...","task_sha256":"公开输入摘要","key_sha256":"评分器读取的键文件摘要","verifier_exit_code":0,"verifier_timeout":false,"policy":"实际模型版本","pi_version":"固定版本","reward":0}
```

task_sha256 需对应任务清单并核对真实运行文件，不能根据返回成绩伪造证据。harbor 评分器在奖励缺失时可能回退到 0，独立回执和各 trace 的分数要一致。缺回执、超时、空轨迹或错版本一律隔离。

```bash
python3 -m coforge_evolve diagnose runs/pilot --polar-batch trial01 \
  --receipts /trusted/receipts.jsonl --out runs/review
```

## 4. 怎样从低分走到下一轮

查看 `diagnosis.json`，先处理无效记录，再按题族等权的 `pair_rate` 定位最弱条件。独立采样下，一对题的估计值为两题各自通过率的乘积，不依赖会话编号。每个格子还需根据业务频率、失误代价和复现程度人工排序。

| 决定 | 处理 |
|---|---|
| REPAIR_EVIDENCE | 对账漏跑、无效评分与工具故障，禁止继续 |
| CHECK_SATURATION | 全部通过。补无关扰动与捷径测试，通过后转回归或换格 |
| COLLECT_MORE_FAMILIES | 失败局限于一个题族。用新来源复现 |
| REVIEW_SOLVABILITY | 最弱格没有同题内奖励差异，先检查可解性、评分、难度和教师示范 |
| REVIEW_TRAINING_HYPOTHESIS | 目标格至少两个题族出现失败且有同题混合成败。提交人工审核，不能自动认定根因 |

默认 `paired` 策略下，时点插件在证据不足或奖励无差异时只生成 probe。满足假设条件时生成两个独立数据包，A 为独立事件，B 为成对改变关键事实的新事件，均与筛查题族分开。两边题量相同但独立事件数不同，比较的是整套采样策略。另一种 [`rebalance` 策略](rebalance.md)固定两组题对总量，只改变部分整对题的分配。两包都需复核实际 Token、难度、可解性、数据泄漏与异常行为。

## 5. 训练和真实交付

训练走现有 [LRM Eval train.py](https://github.com/lrm-lab/lrm-eval/blob/main/framework/train.py) 和 [固定 TRL 配方](https://github.com/huggingface/trl/blob/b2686bf5c300756cdf878b84f83a48f794e2fb94/examples/async_grpo_harbor/async_grpo_harbor.py)，由当前策略重新采样。Polar 的筛查轨迹保留作诊断，此版没有把 Polar 直接接入 TRL 优化器。后续接线上 Polar 训练需单独实现训练桥或评估官方 Slime 示例。

1. 只允许从真实诊断产生的 A/B 候选进入训练入口。模拟诊断会被拒绝。先在独立部署端检查 A、B 对应的任务路径、镜像、权限、模型、Pi、Token 与卡时预算。
2. 本地目录使用 [OpenEnv Harbor 的数据集规格](https://github.com/openenv/OpenEnv/blob/v0.7.0/src/openenv/harbor/tasks.py)。按训练端相同的绝对路径只读挂载 `runs/review/a/control/harbor/train`，B 同理。核对服务端实际返回的 split 名与任务数。LRM Eval 的短名称仅用于 run.py，不能作为此处的目录 split。明确指定沙箱，避免误用外部服务。
3. 下列命令只打印计划。TRL_ROOT 指固定 checkout，TRAIN_MODEL 是训练底座，OPENENV_URL 与 VLLM_URL 需由执行机提供。先确认服务支持 Pi 和选定的 sandbox。

```bash
python3 -m coforge_evolve train runs/review --arm b --framework "$LRM" \
  --trl "$TRL_ROOT" --server "$OPENENV_URL" --vllm "$VLLM_URL" \
  --model "$TRAIN_MODEL" --sandbox docker --steps 1 --output runs/b-smoke
```

   运维域在预览和执行时都加 `--lora-r`，全参用 0，适配器可选 `--lora-r 16 --lora-alpha 32 --lora-target-modules all-linear`。默认 alpha 为两倍秩，目标模块为 all-linear，也可填用逗号分隔的模块名。运维训练执行前必须通过 TRL 固定版本检查。核对 binding 的 trl_revision、lora_r 和已启用的适配器参数。服务端需支持动态加载，最大秩需覆盖训练秩，最大适配器数在当前零滞后设置下至少为 2。重载后核对服务端实际策略版本。

4. 由执行端根据真实部署独立出具 JSON 登记回执。顶层字段与预览的 `binding` 逐项匹配，另加一个 `runtime` 对象。它必须包含以下四项，值均为 64 位小写十六进制 SHA-256。预览输出不能充当部署证明。

   | runtime 字段 | 执行端核实的对象 |
   |---|---|
   | `base_weights_sha256` | 实际加载的初始权重 |
   | `framework_sha256` | 固定的训练框架制品 |
   | `trl_sha256` | 实际使用的 TRL 制品 |
   | `sampling_sha256` | 实际生效的采样配置 |

   `binding` 包含 server、vllm、model、split、digest、tasks、sandbox、steps、trial_digest、arm、framework、trl、code_digest 和 argv_digest。程序会核对两组题包、本地脚本、配方与参数。缺少本地入口文件时可预览，但 `code_digest` 为空，不能执行。程序无法远程检查实际载入的权重，仍需可信执行端核实挂载、版本、预算和登记来源。

   在原命令追加 `--execute --registration /trusted/b-registration.json --approved-digest "$APPROVED_B_DIGEST"` 才会提交训练。两组使用同一个提案目录和一致的运行路径。首次执行写入 `train-contract.json`，另一组的底座、配置、采样或步数不一致时会被拒绝。两组各自核准数据摘要并选用独立的新输出目录。旧提案按[迁移步骤](rebalance.md#评测可比性与旧包迁移)重新诊断。

5. 一步只验证参数更新和下一次采样实际使用新权重。正式实验从相同 M0 分别启动 A、B，配平训练 Token、采样上限与模型选择方法，关闭跨题记忆。固定 TRL 示例内部使用种子 0，多种子正式复验需要支持显式种子的独立训练实现。任何模拟结果都不能填入盲测。
6. 封存候选，交[独立评测端](compare.md)做目标迁移、回归和严重事件检查。B 对 M0 回答模型有没有变强，B 对 A 回答定向合成是否有额外收益。模型版本回退、上线和经验晋级由负责人决定。

## 6. 持续学习与版本验收

记录每轮的目标、数据来源、策略假设、版本、消耗、结果和失败原因。MARS 仅接收复核后的脱敏经验，包含适用模型、业务条件、反例与失效条件。一次涨分停留在候选状态。更换底座或工具后重验。

| 里程碑 | 负责人能检查的交付物 |
|---|---|
| 离线预览 | 无凭据机器跑通两个 demo、配对与失效检查、五张任务卡和全部测试 |
| 联调 | 同一批已知结果在两个评分通路中一致，漏评分不会当成 0。每次换后端须另开已预算的实验 |
| 模型收益 | 目标盲测、跨业务回归、严重错误和成本记录完整，固定底座下相对常规方法的增益可复现 |
| 门槛下降 | 一位未参与开发的工程师独立接入第二个场景，记录耗时、训练专家介入次数和首次有效结果 |
| 方法进化 | 固定模型、Agent 和总预算，只切换固定或动态诊断；跨场景复验历史经验是否节约成本 |

实现参考包括 [CoForge](https://github.com/lrm-lab/coforge) 的任务协作、[FT-Dojo / FT-Agent](https://proceedings.mlr.press/v306/li26jl.html) 的早期检查与反馈迭代、[Sage Evolve](https://arxiv.org/html/2612.24800v1) 的独立动态诊断以及 [Polar](https://arxiv.org/abs/2605.24220) 的轨迹采集。以上接口与规则按本项目范围实现。上游仓库会更新，部署前锁定提交并重新进行协议测试。
