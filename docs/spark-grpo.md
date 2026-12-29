# 在 Spark 上做 Harbor 在线 GRPO

这一阶段用新生成的训练题，让 Pi 在 Docker 中执行并由 Harbor 判分。OpenEnv 捕获推理引擎的 token、行为策略 logprob 和训练掩码。TRL 用同题多次尝试的相对奖励更新 LoRA。训练前后按独立协议评测，训练奖励不作为晋级依据。

## 运行边界

- 初次建议 4B、一台 Spark 做 BF16 训练、另一台单独跑 vLLM、CPU 主机跑 OpenEnv 和 Docker。其余节点可用于独立评测。当前 GRPO 只允许一个训练进程、一个 vLLM 实例、一个数据并行副本。SFT 的四机 DDP 不适用于此入口。
- 35B-A3B 仍须在训练端和推理端各装下完整底座。先重跑该底座的基线、记忆试验和数据审核，再尝试小步数。此处只训练文本注意力的 q/k/v/o 投影。没有做专家并行、专家 LoRA、量化 RL 或四机 GRPO。实际 GB10 吞吐与显存余量要在现场记录。
- 训练端和 vLLM 必须以相同绝对路径读取同一份只读模型快照。训练端写出的 `$OUT/checkpoints/.vllm_lora` 也必须在 vLLM 端按原绝对路径可读。训练端和 OpenEnv 端共享同一只读训练题目录。预先配好宿主机权限、私网 ACL 和日志保护。不要把控制目录、参考解、评测集、共享存储、凭据或 Docker socket 挂到 Pi 沙箱。
- 每个作业独占一个干净的训练用 vLLM，恢复和更换任务时重启。开发模式允许动态载入权重，不能复用线上推理服务。只允许受信任的训练和 OpenEnv 主机访问。沙箱仅需访问采集代理，使用隔离网段限制其余出口。正式实验锁定镜像与 Pi 版本，先核对 Harbor 的安装步骤及其所需软件源。
- 下述地址和路径是示例。先准备 `RUN`、`OWNER`、`MODEL`、`PACK`、`SFT` 和新的 `OUT`。各主机使用适合各自角色的独立 Python 3.12 环境。所有步骤中的 `MODEL` 均为实际模型快照的规范绝对路径。

## 1. 训练环境与预检

训练端采用支持 GB10 的 PyTorch CUDA 环境，固定实验性接口的版本。vLLM 在独立推理环境中运行。以下为安装示例，先在副本中检查解析结果及 CUDA 依赖。OpenEnv 的 wheel 缺少 `harbor_env.harness`，需同时安装同版本的源码目录。用 `.pth` 让 SSH 启动的解释器和它的子进程都能导入。

```bash
python3 -m pip install 'trl[peft,kernels]==1.21.0' 'openenv==0.15.0' \
  'transformers==5.27.1' 'peft==0.22.0' 'accelerate==1.16.0' 'datasets==5.2.0' aiohttp
git clone --depth 1 --branch v0.15.0 https://github.com/openenv/OpenEnv.git /opt/coforge/openenv-0.15.0
python3 - <<'PY'
from pathlib import Path
import sysconfig
path = Path(sysconfig.get_path("purelib")) / "coforge_openenv.pth"
path.write_text("/opt/coforge/openenv-0.15.0/envs\n")
PY
python3 -m pip check
python3 -m coforge_evolve.spark_node --doctor
EVOLVE_TEST_GRPO=1 HF_HUB_OFFLINE=1 python3 -m unittest -v tests.test_spark_grpo
```

最后一条在 CPU 上加载本地随机初始化的微型 Qwen3.5 和 MoE，构造实际 OpenEnv 会话和 TRL 训练器，核对已有适配器能否重载。vLLM 探针和 CUDA 性能计数由测试替身提供，未跑在线采样和优化器更新。

TRL 的混合注意力需要 Transformers 5.15 或更新版本和 Triton。CPU 接口测试使用 triton==3.9.0，Spark 端使用和 CUDA PyTorch 配套的 Triton 构建，先确认可以导入 triton 和 triton.language。在 GB10 上，固定版本的 TRL 还要通过 kernels 加载 FlashAttention 2 v4。先在可信环境审核并缓存与本机 PyTorch、CUDA 和 AArch64 匹配的二进制。下列第一条会在缺少缓存时尝试从 Hub 下载并执行算子，离线集群应先按部署规范导入已审核的缓存，再执行第二条。正式 worker 强制离线，启动前会检查 BF16 前向和反向。不能加载或运行时，先解决版本或编译问题。

```bash
python3 -c 'from coforge_evolve.spark_grpo import check_attention; check_attention()'
HF_HUB_OFFLINE=1 python3 -c 'from coforge_evolve.spark_grpo import check_attention; check_attention()'
```

## 2. 生成独立训练题包

在控制机使用通过记忆验证并完成 `ops distill` 的本轮目录。包中仅含重新生成的运维训练题，分组覆盖阈值两侧。种子来自本轮证据，题目、评分脚本和标签会在计划阶段重新生成并比对。定义 `PACK` 时使用绝对路径。

```bash
python3 -m coforge_evolve.spark pack "$RUN" --owner "$OWNER" --output "$PACK" --pairs 8
export SPLIT="$PACK/control/harbor/train"
```

同一题对的指令相同，但输入文件和答案不同。OpenEnv 0.15 的默认工厂按指令查找，可能把第二题映射到第一题。这里用经过核对的任务目录名在 TRL 内部调度，再通过 OpenEnv 的 `HarborSession` 显式传入索引。Pi 看到任务本身，训练收到实际捕获的 token。客户端核对任务名称、路径、指令预览和返回的任务身份。管理员还须确认服务端的挂载内容与审批的 `split_digest` 相符。

## 3. 启动专用 vLLM

推理端按上游示例选择兼容平台的 vLLM 0.30 至 0.35 版本，验证后固定具体构建。以下演示 rank 8、一个副本、最多 3 个活跃 LoRA 槽位。设置 `VLLM_IP` 为推理机的私网 IP。显存和上下文预算以实际测量为准。

```bash
VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 \
vllm serve "$MODEL" --host "$VLLM_IP" --port 8000 --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization 0.75 \
  --enable-lora --max-lora-rank 8 --max-loras 3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --logprobs-mode processed_logprobs --return-tokens-as-token-ids
```

使用能同时从训练机和 OpenEnv 服务端访问的 `VLLM=http://推理机私网地址:8000`，不加 `/v1`。训练机不需安装 vLLM。启动时通过推理端的 `/version` 和 `/server_info` 核对版本、底座路径、精度、LoRA 容量和 logprob 模式，版本记入 `rollout-runtime.json`。训练只同步 LoRA，禁用自动回退到合并权重传输。调整 rank 时增加服务端容量。不要在启动时预装旧的同名 `trl-policy-vN`。

## 4. 在 CPU 主机启动私网 OpenEnv

```bash
python3 -m pip install 'openenv[harbor]==0.15.0' 'harbor==0.25.0'
python3 -m pip check
openenv harbor info --llm-url "$VLLM" --dataset "$SPLIT"
```

先确认 Docker、Pi、任务数和可训练的 token 采集。OpenEnv 0.15 的 `--expose direct` 默认向容器通告 `127.0.0.1`，在常规 Docker bridge 中指向容器自己。下面用同一版本服务接口，显式通告容器可达的宿主机地址。先配置防火墙，仅对训练机开放 8200，采集代理会监听所有接口的 8300，限定为沙箱和本机可达。无需公网隧道。设置 `ENV_IP` 为 CPU 主机私网 IP，`CAPTURE_IP` 为隔离容器网络可达的宿主机 IP，`SPLIT` 为训练端相同绝对路径。三个变量均需导出。

```bash
MAX_CONCURRENT_ENVS=3 ENABLE_WEB_INTERFACE=false python3 - <<'PY'
import os
import uvicorn
from openenv.harbor.serving import HarborService, build_app

datasets = [os.environ["SPLIT"]]
service = HarborService(datasets=datasets, expose="direct", capture_port=8300,
                        max_output_tokens=2048)
service.start()
try:
    service.public_url = "http://" + os.environ["CAPTURE_IP"] + ":8300"
    HarborService.set_current(service)
    app = build_app(datasets=datasets)
    uvicorn.run(app, host=os.environ["ENV_IP"], port=8200)
finally:
    service.stop()
PY
```

每次会话由训练器指定推理地址及当前 LoRA 名称。服务容量至少留一个额外会话。调整 `--concurrent` 时同步更新 `MAX_CONCURRENT_ENVS`。Pi 自己决定每次模型请求，单次输出上限需在采集服务的 `max_output_tokens` 设置，并与 `--cutoff` 一致。整个会话还受 vLLM 上下文长度限制。

## 5. 预览与执行

示例在训练机本地运行。使用与 SFT 相同的底座、rank、训练种子和本轮通过验证的 SFT 目录。如果要直接从本轮原始底座训练，可省略 `--parent`。设置 `OPENENV=http://CPU主机私网地址:8200`。

```bash
job=(python3 -m coforge_evolve.spark train "$RUN" --owner "$OWNER" --backend grpo
     --model "$MODEL" --parent "$SFT" --pack "$PACK" --output "$OUT"
     --server "$OPENENV" --vllm "$VLLM" --rank 8 --generations 4
     --concurrent 2 --cutoff 2048 --steps 2 --timeout 7200)
"${job[@]}"
```

核对计划后，持有 GPU 权限的执行者将审批的摘要填入 `APPROVED`，再运行 `"${job[@]}" --execute --approved-digest "$APPROVED"`。示例单次最多请求 64 个 Harbor 会话，每个会话限制 12 次模型调用和 300 秒 Agent 执行时间。镜像准备、服务探针和沙箱清理有额外成本。超时后先核对远端容器和进程。

- 若奖励总是相同，TRL 丢弃无差异组。会话额度耗尽后停止新建沙箱，等待上游失败处理或外层超时。没有有效 token、奖励差异或有限的参数更新时不产出有效候选。优先检查题目难度、判分和采集。
- 恢复只使用同一作业的完整 `checkpoints/checkpoint-N`，包括优化器、训练状态和 `rollout_state.json`。确认旧进程已停，使用新输出目录，增加 `--resume` 指向该断点，保持原总步数不变并重新审批。新尝试单独计费，现场核对累计预算。异步采样不能保证逐 token 重现。
- 验收时核对私有日志、`metrics.json`、`receipt.json` 和加载的 LoRA 版本。用独立静态推理服务做 post-off、post-on 和盲测。检查两步之间 vLLM 是否真的用到新适配器，保留推理版本、时间和峰值内存记录。

上游依据为 [TRL 1.21 Harbor 配方](https://github.com/huggingface/trl/tree/v1.21.0/examples/async_grpo_harbor)、[异步训练器](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/async_grpo_trainer.py)、[OpenEnv 会话](https://github.com/openenv/OpenEnv/blob/v0.15.0/envs/harbor_env/harness.py) 和 [服务端](https://github.com/openenv/OpenEnv/blob/v0.15.0/src/openenv/harbor/serving.py)。升级依赖后重新验证所有接口。
