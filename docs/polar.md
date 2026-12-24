# 用 Polar 跑 Pi 诊断

适用 Python 3.11+。本仓库提供有预算上限的 HTTP 客户端和独立的在线轨迹检查函数。默认只读本地模板。显式提交会消耗远端推理资源。客户端不会训练、发布模型或把分数直接写进训练集。此版本的 HTTP 流程只经过模拟测试。

## 1　先看要跑多少次

在项目根目录将 `RUN_DIR` 指向已生成的运行目录。

```bash
RUN_DIR=./runs/pilot
python -m coforge_evolve.polar "$RUN_DIR"
python -m coforge_evolve.polar "$RUN_DIR" --max-tasks 12 --max-sessions 48
python -m unittest tests.test_polar -v
```

读取 `control/polar_templates/*.json`，按文件名排序取前 N 题。默认至多 1 题、4 个会话。若模板要求的会话总数超过上限，整批拒绝，不截断题组。上限只约束当前批次，不会自动结算其他 run 的费用。前几题不一定成对，仅用于检查接线。完整对照时须按 `control/plan.json` 确认所有配对齐全。

## 2　实跑的前提

- 选择并记录 [NVIDIA Polar](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server) 的实际 commit，确认 [Rollout API](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/stable/src/polar/rollout/README.md)、[Pi 预设](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/stable/src/polar/agent/presets/pi.py) 和 [Harbor evaluator](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/stable/src/polar/trajectory/evaluator/harbor.py) 与部署一致。先确认服务端和 Gateway 能发起一个自测会话。配置目标推理服务、工具调用解析和日志权限。客户端不安装这些服务。
- 在各 Gateway 主机上，`--gateway-root` 必须指向同一份可信运行目录，目录中有 `public/<题号>/inputs` 和 `control/tests/<题号>`。核对批准的任务版本、输入文件和评分脚本后锁定目录。客户端信任本地生成的模板，不能接收外部任意模板。只把公开输入送入 `/app/inputs`，测试目录由 Harbor 在 Pi 退出后注入，`evaluator.refresh_runtime=false`。不要将控制目录挂载到被测环境中。
- 准备按 digest 固定的 Docker 镜像，包含 bash、Python、匹配的 Node 和可执行的 Pi CLI，预建可写的 `/app`。每个会话使用独立环境。模型 ID 传服务端名称，程序加上 `openai/`。版本号需另外核验，计划里的 `metadata.policy_version` 本身无法证明服务端实际使用的权重。
- **网络隔离需在主机上落实。** Polar stable 的 [运行时校验](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/stable/src/polar/runtime/factory.py) 与 [Docker 运行时](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/stable/src/polar/runtime/docker.py) 会在 `allow_internet=false` 时限制自定义网络并强制断网，Pi 将无法访问代理。模板因此默认禁止直发。管理员须预建只允许访问指定 Gateway 模型代理的专用网络，验证其他出口、宿主机管理面和测试数据都不可达。核实后才加 `--proxy-only-confirmed`，提交时会将 `allow_internet` 设为 true 以启用专用网络。该参数仅是操作者确认，客户端无法代为设置防火墙或验证隔离。不得使用默认桥接网络。控制 API 使用受保护的内网、TLS 或本地隧道，不要在 URL 中放密钥。

## 3　显式提交和恢复

下例仅跑第一题的 4 个会话。请先设定环境变量 `PI_IMAGE`（完整镜像名，带 `@sha256:` 与 64 位十六进制 digest）、`SERVED_MODEL`（不带 provider 前缀）与 `POLICY_VERSION`（不可变的权重版本）。替换路径、网络与服务地址。

```bash
python -m coforge_evolve.polar "$RUN_DIR" --execute \
  --url http://127.0.0.1:8080 --run-id pilot01 \
  --model "$SERVED_MODEL" --policy "$POLICY_VERSION" --image "$PI_IMAGE" \
  --gateway-root /srv/run --network polar-proxy --proxy-only-confirmed \
  --max-tasks 1 --max-sessions 4 --wait-seconds 600
```

串行处理各题。每题发起一次 `POST /rollout/task/submit`，服务端按 `num_samples` 扩成多个会话。用 `GET /rollout/task/{task_id}` 轮询。一个会话含多段 trace 仍计一次尝试。客户端的等待期限按题计算，退出不会取消远端任务。

```bash
python -m coforge_evolve.polar "$RUN_DIR" --poll-only \
  --url http://127.0.0.1:8080 --run-id pilot01 --max-tasks 1 --max-sessions 4
```

每个 run 使用 `control/polar/<run-id>/`，包含不可覆盖的批次清单、POST 前写入的 `*.intent.json` 和终态 `*.result.json`。需支持原子硬链接的持久化本地文件系统。账本包含敏感轨迹，禁止共享给模型或提交代码仓库。

- 超时、连接中断或 POST 回包丢失时，保留账本。相同提交命令再次执行只会查询有意向记录的任务，对从未提交的后续任务可继续提交。`--poll-only` 从不发起 POST。
- 若意向已写但服务端查不到任务，先核对服务日志和账单。此时可能从未送达，也可能已经执行。客户端不自动重发。切勿删除记录或通过改 ID 无意中重复消耗预算。
- 一个批次固定服务地址和题目选择。受管项目目录只接收一个批次，其他实验请用新的项目目录和批次 ID，冒烟与正式运行都应计入总预算。如仅有 48 次总预算，不要先单独跑 4 次再整批跑 48 次。
- 退出码 0 表示计划或请求流程结束。遇到缺项、失败会话或网络异常返回 2，并停止派发。即使终态成功，结果也只进入 `UNVERIFIED`。

## 4　独立验分和在线训练前检查

Harbor 的内置读取器可能把缺失或损坏的奖励文件降为 0。仅凭 HTTP 中的 0 无法判断业务失败。网关需要在销毁环境前由可信侧收集 `/logs/verifier/evidence.json`、原始奖励、验题状态与会话关联信息，或使用自定义 evaluator 上传等效的结构化证据。核对任务与会话 ID、计划中的 key 摘要、验题退出码、超时、奖励一致性。评分文件缺失或证据不一致均标记为无效，保留复查。默认客户端没有这个证据采集器，不自动放行任何分数。

`validate_online_trajectory` 是独立的 token 对账函数。外层要先确认同一任务、会话、策略、分词器版本以及该轨迹的有效评分。将 [Polar 轨迹](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/stable/src/polar/trajectory/builder/README.md) 与来自推理引擎的**独立证据**按相同 trace 边界组织。下例为人工构造的格式演示。

```python
from coforge_evolve.polar import validate_online_trajectory
trajectory = {"status": "COMPLETED", "traces": [{
    "prompt_ids": [9], "response_ids": [1, 2, 3],
    "loss_mask": [1, 0, 1], "response_logprobs": [-0.1, 0.0, -0.3]
}]}
evidence = {"source": "engine", "traces": [{"prompt_ids": [9], "spans": [
    {"kind": "sampled", "policy": "v1", "ids": [1], "logprobs": [-0.1]},
    {"kind": "context", "ids": [2]},
    {"kind": "sampled", "policy": "v1", "ids": [3], "logprobs": [-0.3]}
]}]}
assert validate_online_trajectory(trajectory, policy="v1", evidence=evidence) == 2
```

返回有效训练 token 数，校验失败抛出 `ValueError`。引擎适配器应将原始记录按目标模型真实采样段和其余上下文切分，不得从待检轨迹反推证据。只允许目标模型的采样段参与损失。逐段严格比对 token、策略版本与真实 logprob，拒绝全零占位的采样段。上下文的对齐占位值不参与训练。函数无法证明输入证据的来源真实性，也不会补造 logprob。缺少独立证据时只保留诊断用途。诊断批次不能直接喂给在线 GRPO，正式训练需在当前策略下重新采样并另外检查组内有效性、奖励差异与重复样本。
