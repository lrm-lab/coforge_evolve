# CoForge Evolve 在 DGX Spark 上的训练与验收

先在一台机器上用 Qwen3.5-4B 跑一轮。优先验证一次真实权重更新，再确认移除提示后还能否正确判断。验证通过后以 Qwen3.5-35B-A3B 另建一轮。两种模型使用同一入口，各自保留基线、适配器和候选记录。

| 阶段 | 执行位置 | 产物与停止条件 |
|---|---|---|
| 基线、经验复测 | CPU 端 LRM Eval、Harbor、Pi，指向已部署的 vLLM | 每题 4 次。目标格在两批题中都提高且其他格无回退，才允许经验准入 |
| 合成 | 原五个角色分工，Generator 不能替代 Verifier | 先核验来源、教师审核与标签。训练入口重新生成数据，与本轮逐字节对账 |
| [监督微调](spark-sft.md) | 每台一个进程，单机或最多四机 DDP | BF16 LoRA 或实验性 NF4。无实际权重变化不生成候选 |
| [在线 GRPO](spark-grpo.md) | 一台训练，另一个专用 vLLM 实例，CPU 运行 OpenEnv 和 Docker | 可接本轮 SFT。只用新生成的训练题。没有奖励差异或训练 token 则停止 |
| 迁移复测、盲评 | 静态推理和独立评测环境 | 撤提示与加提示成对比较，盲评检查 M0、A、B 与回归面板。训练端不读盲题 |
| 选版、下一轮 | 获授权的控制端 | 本地更新候选记录或回滚。生产路由不会被自动修改 |

## 1. 准备

控制端用 Python 3.11+ 标准库，训练与 OpenEnv 用 Python 3.12。复用已经适配 GB10 的 PyTorch/CUDA 环境，按 [SFT 依赖](spark-sft.md) 与 [GRPO 依赖](spark-grpo.md) 分别检查。控制端先运行离线测试。已安装 Harbor 的独立环境还可直接验证实际任务格式。

```bash
python3 -m unittest discover -v
EVOLVE_TEST_HARBOR=1 python3 -m unittest tests.test_spark.Harbor -v
```

在每台训练机运行 `python3 -m coforge_evolve.spark_node --doctor`。它核对一个可见 GPU、BF16 矩阵运算、NCCL 可用性和训练包版本。跨机连通性还要由部署端用 NCCL 集合通信测试验证。实际吞吐以训练实测为准。

多机或远程单机采用已有的 SSH 主机配置。由 Master 使用授权的系统账号，预先核验各主机身份，配置非交互登录。主机名要能在所有节点上解析。代码、不可变模型快照、作业输出在控制端和各训练节点用相同绝对路径。输出需支持共享 POSIX 文件语义与硬链接。各端训练解释器路径一致。工作目录不必共享私有评测记录和个人记忆库。不要向沙箱开放控制端目录。先在一台 Spark 原地运行可省略 SSH。

每个节点在本地临时目录用文件锁防止同一系统用户重复占用该机。各节点使用各自的本地临时目录，同机进程使用同一目录。锁只覆盖经此入口提交的训练，推理服务及其他用户的占用由 Master 或外部调度器协调。控制端检查版本、主机重复、代码、模型和输入文件。任何一台失败会写取消记录，远端还有独立超时。网络中断后要复核实际进程与容器状态。

## 2. 先验证经验，再生成监督数据

以下为 Bash 示例。执行前替换本地路径。模型目录需要包含权重、配置、分词器和聊天模板，目录顶层所有文件都会参与摘要，读取大模型需要时间。权重目录保持只读。

```bash
umask 077
OWNER=ops-1
RUN="$PWD/runs/ops-4b-01"
STORE="$PWD/runs/private-ops"
MODEL=/models/Qwen3.5-4B
SFT=/shared/jobs/ops-4b-01-sft
python3 -m coforge_evolve.spark snapshot "$MODEL"
python3 -m coforge_evolve.ops init "$RUN" --owner "$OWNER" --run-id ops-4b-01 \
  --sources examples/ops --memory "$STORE"
```

用 snapshot 的 `weights` 作为 `BASE_SHA`。部署端核对实际服务使用该快照。继续执行[运维手册第 2 至 5 节](ops.md)的 baseline、reflect、fast、promote、distill，到 `REVIEW_SFT` 即可。初次用只读样例完成基线需 48 个会话，加复测共 192 个，训练后另需 96 个。每个阶段需要独立的预算和凭据。开发数据不足时按诊断继续收集，不能把模拟回执用于真实训练。需要跨环境同步已审核的经验时，可用[独立 MARS Agent Space](ops-mars.md)。

原工作流的五个角色和协调方式不变。Master 负责核对运行权限和派单。Diagnosis 与 Generator 分别处理失败证据和合成方案。Verifier 复核泄漏、配对及评分。Runner 审查训练与复测计划，通常由 Master 在授权的执行端提交。群里仅发脱敏汇总与证据编号。工作流按阶段显式交接，用户可以在每次花费预算前调整方向。

## 3. 训练

先在本地一台 Spark 预览。控制机远程提交时加入 `--hosts spark1 --python /opt/evolve/bin/python`。单机内存必须容纳完整底座和训练开销。

```bash
job=(python3 -m coforge_evolve.spark train "$RUN" --owner "$OWNER" --backend sft
     --model "$MODEL" --output "$SFT" --seed 42 --steps 1 --rank 8
     --cutoff 2048 --accumulate 4 --timeout 7200)
"${job[@]}"
```

检查节点、模型与数据摘要、步数、超时和实际命令。审批后把本次 `plan_digest` 作为 `APPROVED`，执行 `"${job[@]}" --execute --approved-digest "$APPROVED"`。预览不连接训练节点。摘要保证参数一致，真正的权限由 CoForge、操作系统和受控部署环境保证。不要把完整命令、私有路径或原始日志发送到公共频道。

四机预览示例保持每次更新的名义批量为 4，输出目录另选。轮次之间不要使用同一个作业目录。组网可参考 [NVIDIA 多机说明](https://developer.nvidia.com/blog/scaling-autonomous-ai-agents-and-workloads-with-nvidia-dgx-spark/)。

```bash
job=(python3 -m coforge_evolve.spark train "$RUN" --owner "$OWNER" --backend sft
     --model "$MODEL" --output /shared/jobs/ops-4b-ddp-01 --seed 42 --steps 8
     --hosts spark1,spark2,spark3,spark4 --python /opt/evolve/bin/python
     --port 29500 --rank 8 --cutoff 2048 --accumulate 1 --timeout 7200)
"${job[@]}"
```

DDP 每台都加载一个完整副本。四台不会把单机内存上限乘四。35B-A3B 先在一台测 BF16 和短上下文，再根据峰值内存与通信效率决定是否增加副本。参数 `--quantization nf4` 只用于从底座开始的 SFT，量化覆盖率受模型结构和算子支持限制。没有接入全参训练、专家分片或 veRL 运行时。

中断时核对 `rank-*.log` 和原作业。若已结束且有完整中间断点，保留原总步数、底座、代码、训练参数、输入和节点数，新建输出目录，加入 `--resume /shared/jobs/旧作业/checkpoints/checkpoint-N` 后重新预览和审批。仅加载可信执行端自己生成的断点。已完成作业不能续跑同一预算。对断点前后的消耗分别记账。

要继续强化学习，按 [GRPO 部署手册](spark-grpo.md) 创建新训练题，使用本轮同种子的 SFT 作为 `--parent`。在训练前决定将 SFT 还是最终 GRPO 候选送往本轮 post 测试。一次 post 只绑定一份权重，不能反复在迁移题上挑最佳模型。

## 4. 从撤提示复测到下一轮

```bash
CANDIDATE="$SFT"
python3 -m coforge_evolve.spark serve "$RUN" --owner "$OWNER" --training-run "$CANDIDATE"
```

此命令仅输出静态 vLLM 启动参数，默认绑定回环地址。跨机时用 `--host` 指定受控私网地址。按部署规范在隔离服务上执行返回的参数，配置网关访问控制。将返回的 `model` 和 `weights` 分别填入下列变量。评测前会查询网关的 `/v1/models`，要求适配器名称唯一且包含本次权重摘要。该检查只验证路由可见性，仍需部署端核对真实载入结果。

```bash
post=(python3 -m coforge_evolve.ops eval "$RUN" --owner "$OWNER" --group post
      --framework "$LRM" --pi-version "$PI_VERSION" --model "$CANDIDATE_ROUTE"
      --weights "$ADAPTER_SHA" --training-run "$CANDIDATE" --concurrent 2)
"${post[@]}"
# 核准本次评测返回的 approval 后执行
"${post[@]}" --execute --approved-digest "$POST_APPROVED"
python3 -m coforge_evolve.ops check "$RUN" --owner "$OWNER"
```

并发、采集方式和 Pi 版本要与基线一致。只有 `REVIEW_ON_BLIND` 才进入[独立盲评](compare.md)。保留原作业路径供复核。旧版本生成的 post 缺少 `post/training.json` 时应保留旧轮作为历史记录，按新流程另建一轮。

盲评在独立评测端完成。遵循原 M0、A、B 设计，M0 填当前学生权重摘要，A 为独立受控的常规训练对照，B 为每个种子的最终适配器 SHA-256。使用多个种子，正式结果由独立端核对实际等 token 预算、盲题来源和副作用。比较器核对端侧申报值，无法从摘要判定评测材料的真实性。下例假定种子为 42 和 43，候选目录均来自本轮冻结的训练材料，且其中之一通过了 post 复测。盲题和逐题结果留在受信评测端。

```bash
REGISTRY=/private/ops-1/registry-4b
python3 -m coforge_evolve.spark_registry promote "$REGISTRY" --owner "$OWNER" \
  --run "$RUN" --candidates "$B42" "$B43" --plan "$PLAN" --results "$RESULTS" \
  --plan-sha256 "$FROZEN_SHA256"
python3 -m coforge_evolve.spark_registry active "$REGISTRY" --owner "$OWNER"
python3 -m coforge_evolve.spark_registry rollback "$REGISTRY" --owner "$OWNER" --version 0
```

promote 和 rollback 默认为预览。分别在核准后追加 `--execute --approved-digest "$APPROVAL"`。active 仅在首次确认晋级后可读。版本 0 是初始底座。回滚通过追加新记录恢复旧选择，保留历史。候选库置于独立受限目录，每个角色、每种底座单独维护。不要删除历史适配器。

下一轮换新 run-id 和独立事件，保留已批准记忆。将当前候选以对应路由部署为学生，baseline 和 fast 指定该路由与摘要。下一轮训练增加 `--registry "$REGISTRY"`，并保持底座和 rank 不变。若切换到 35B-A3B，使用新模型目录、新候选库和新的 baseline，更新 eval 的 `--model`。可以保留同角色批准的经验，不能把 4B 的 LoRA 当成 35B 的父权重。
