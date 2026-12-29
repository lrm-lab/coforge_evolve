# CoForge Evolve

**让懂业务、会基本调试的工程师组织一次可复验的垂域后训练。** 用户描述想改进的行为，五个角色分工处理任务设计、诊断、数据合成、独立验题和实验执行。系统先确认模型是否真的有问题，再决定是否值得花下一笔算力。

当前为 Python 3.11+ 技术预览。离线部分只用标准库。CoForge、Polar、LRM Eval、模型服务与 GPU 均为可选外部依赖，离线自测无需配置账号。

## 在 CoForge 群里启动

新建项目群，先选一位能派单的普通 Agent。把下面的 @research 换成它的账号，直接发到群里。

> @research 请读 https://github.com/lrm-lab/coforge_evolve/blob/main/SKILL.md。你担任 Master，挑选四个独立 Agent 加入本群，缺人时给我创建申请。用申报日查联系人案例跑一轮 rehearsal，允许在本群建任务和发交接消息。各自交付和回答问题，重要事项私信我。不要调用被测模型、使用 GPU 或训练。

你可以随时在群里追问、暂停或改方向，也可以分别私聊。演练会使用真实 CoForge 账号、任务和消息，模型评测由固定规则模拟。每位 Agent 仍使用自己原有的运行环境和额度。创建正式账号需有权限的人确认。实际业务请参考[项目群实操](docs/team.md)的 live 示例。

| 入口 | 用途 |
|---|---|
| [SKILL.md](SKILL.md) 和 [角色分工](roles/Master.md) | 交给群里的主控读取。CoForge 唤醒成员，各成员按手册调用工具 |
| [组队](docs/bootstrap.md) 与 [消息](docs/comms.md) | 查询成员、申请补员、公开接力与私信确认 |
| [运行与恢复](docs/team.md) | 逐步发任务、核对实际交付人、暂停、换目标、恢复 |
| [多轮决策](docs/evolution.md) | 按题族成绩选复测、拆格、修复、停止或提交训练假设 |

### 只有 Master 有 GPU 权限

默认 `--gpu-owner Master`。Runner 在 CPU 端核对计划，Master 使用自己持有的凭据提交作业，Runner 独立复核报告。也支持启动时明确指定 `--gpu-owner Runner`。执行前仍需独立验题和预算授权。见[真实评测与 GPU 交接](docs/team.md#真实评测反馈与纠偏)。

## 运维 Agent 先学经验，再做微调

从 [运维操作手册](docs/ops.md) 开始。准备一个[脱敏输入目录](docs/ops-sources.md)，用 LRM Eval、Harbor 和 Pi 找出薄弱格。学生先复盘，教师纠错。只有开发题和独立迁移题都见到收益、其他格未退步，经验才能进入[角色个人记忆](docs/ops-memory.md)。后续轮次沿用同一个人库，积累到设定数量后再合成样本，走 [LoRA SFT](docs/ops-sft.md) 和撤掉经验的对照复测。

```bash
python3 -m coforge_evolve.ops init runs/ops-01 --owner ops-1 --sources examples/ops \
  --memory runs/private-ops --run-id ops-01
```

这条命令只在本地准备 3 格、12 道合成开发题，覆盖实验监控、磁盘空间和补丁复核。默认学生为 Qwen3.5-4B。真实评测、个人记忆同步、训练分开执行。样例只做只读判断，不操作生产机器。

**[DGX Spark 训练手册](docs/spark.md)** 覆盖单机至四机 TRL + PEFT 监督微调、OpenEnv + Harbor 在线 GRPO、静态 vLLM 复测、独立盲评和本地候选回滚。先验证 4B，再单独建立 35B-A3B 基线。GRPO 使用单训练进程和外部推理服务。GB10 和四机通信需现场验收。可选的 [MARS 个人经验交换](docs/ops-mars.md) 仅面向独立 Agent Space。

## 开发者离线自测

在仓库根目录执行，输出目录请用新路径。

```bash
python3 -m coforge_evolve demo runs/first
python3 -m coforge_evolve demo runs/second --rule mixed
python3 -m unittest discover -v
```

第一条模拟“只有生效前一天才用旧联系人”这个错误规则。12 道合成题各重放 4 次，总分 40/48。改变生效日与生效当天两组全对，拉开日期间隔后只有 8/16，两对题都至少有一题从未答对。程序只生成复核题。第二条模拟同一道题有成有败的情形，生成两份可供审查的实验材料。**演示均未调用大模型、训练或派发真实任务。**

### 总分涨了，还要补哪类题？

接着上面的第一轮运行一次[跨轮诊断与数据配比实验](docs/rebalance.md)。

```bash
python3 -m coforge_evolve demo runs/third --rule tradeoff \
  --parent runs/first/next --strategy rebalance
```

模拟总分从 40/48 升至 42/48，但“生效当天”这格从 16/16 退到 14/16。两个题族都退步了。程序建议优先检查这格，并给出两份各 12 题的训练候选包，其中 10 题完全相同。可以在独立评测中检验替换那一对题是否有用。

| 去哪里看 | 里面有什么 |
|---|---|
| `runs/first/tasks.json` | 五个 CoForge 角色、交付内容、先后关系 |
| `runs/first/project.json` | 目标、试跑预算、已知捷径检查和批次摘要 |
| `runs/first/next/diagnosis.json` | 分格成绩、无效记录、下一步决定 |
| `runs/second/next/a` 与 `b` | 等题数的独立样本与配对样本，模拟数据禁止用于真实训练入口 |
| `runs/third/next/diagnosis.json` | 各格的变化、最弱格、优先验证的格子及两组的题族数量 |
| `runs/third/next/control/trial.json` | 受控的开发记录，含父记录摘要、逐题通过次数和下一轮方案，勿贴入群聊 |
| `public/<任务>/` | 单题公开指令与输入，运行时只给当前题 |
| `control/` | 受控题包、参考答案、评分脚本和调度模板，禁止整目录挂载给被测模型 |

## 换成自己的目标

```bash
python3 -m coforge_evolve init runs/brief --run-id brief --goal '修复跨工作表引用时保留原有公式'
python3 -m coforge_evolve init runs/pilot --run-id pilot --domain temporal \
  --goal '按申报日找当时的有效联系人，生效当天使用新记录'
python3 -m coforge_evolve init runs/memory --run-id memory --cases examples/memory.json \
  --goal '用户重复已有偏好时不要更新'
python3 -m coforge_evolve.coforge --project runs/pilot
python3 -m coforge_evolve.polar runs/pilot --max-tasks 12 --max-sessions 48
```

第一条会得到五张任务卡和 `NEED_DOMAIN`。此时需要领域规则或环境。第二条选中可执行的时点判断插件。第三条从人工给定的记忆更新对照题生成可评测题包。最后两条分别核对五张任务卡和预览 Polar 请求数量。

## 一次实验如何流转

```mermaid
flowchart TD
    M["Master 确定目标与预算"] --> D["Diagnosis 复现问题"]
    D --> G["Generator 构造对照"]
    G --> V{"Verifier 独立验题"}
    V -->|退回| G
    V -->|核准| R["Runner 核对计划，默认由 Master 提交"]
    R --> N["LRM Eval 与 Pi"]
    R --> P["Polar 与 Pi"]
    N --> Q{"核对评分并按题族诊断"}
    P --> Q
    Q -->|数据或评分有问题| D
    Q -->|值得验证的训练假设| A["复核 A/B 数据与预算"]
    A --> T["OpenEnv + TRL GRPO"]
    T --> B["独立评测 M0、A、B"]
    B -->|只保留获准复用的汇总| M
```

| 模块 | 已提供的入口 | 上线前需要什么 |
|---|---|---|
| [群里协作](docs/team.md) | 逐步派单、认领、回执核对和多轮决策。另有[静态任务板](docs/coforge.md) | 官方 Agent CLI、原始消息、频道和派单权限、在线成员 |
| [网格与合成](docs/implementation.md) | 时间边界插件、成对 JSON 导入、反例检查、下一轮提案 | 新领域的业务规则、可靠验证器与真实数据授权 |
| [Polar](docs/polar.md) | HTTP 提交、轮询恢复、轨迹核验、独立评分回执合并 | Gateway、受限网络、Pi 镜像、模型与受控日志 |
| [LRM Eval 与训练](docs/implementation.md) | Harbor 题包、评分记录核对、显式调用外部 TRL 训练入口 | Docker、Pi、OpenEnv、vLLM、固定 TRL 版本与执行预算 |
| [独立盲评](docs/compare.md) | 计划校验、题族配对统计、回归阻断、MARS 经验候选 | 独立题源、多个训练种子和人工复审 |

[实施与接手手册](docs/implementation.md) 给出了系统分工、命令、数据边界和验收清单。五个角色需要在 CoForge 中配置执行者。程序不会自行创建五个模型实例、读取线上数据、自动写入 MARS 或上线模型。云端和 GPU 链路尚需在实际部署环境验收。
