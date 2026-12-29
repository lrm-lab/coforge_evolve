# Spark 上的 TRL 监督微调

先按[运维流程](ops.md)完成真实基线、个人经验验证和 `distill`。训练入口为 `python3 -m coforge_evolve.spark train`。它会校验本轮证据、学生模型、活动记忆和训练数据，只将审核过的一问一答交给 SFT。内部模块 `spark_sft` 由调度器启动。原有 `ops_sft` 仍是独立的 LlamaFactory 后端。

## 用 CPU 先验证训练器

在独立的 Python 3.12 环境安装。下面是 CPU 复验版本，Spark 上请保留匹配 GB10、CUDA 和 NCCL 的 PyTorch 构建。训练端还需检查所有依赖的 AArch64 兼容性。

```bash
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0'
python3 -m pip install 'trl==1.21.0' 'transformers==5.27.1' 'peft==0.22.0' \
  'accelerate==1.16.0' 'datasets==5.2.0'
EVOLVE_TEST_TRL=1 python3 -m unittest tests.test_spark_sft -v

# 可选。在有 CPU NF4 支持的环境中测试量化路径。
python3 -m pip install 'bitsandbytes==0.51.0'
EVOLVE_TEST_TRL=1 EVOLVE_TEST_NF4=1 python3 -m unittest tests.test_spark_sft -v

# 可选。Linux 需支持 Gloo 本机回环通信。
EVOLVE_TEST_TRL=1 EVOLVE_TEST_DDP=1 python3 -m unittest \
  tests.test_spark_sft.SparkSftIntegration.test_ddp_moe -v
```

测试在本地生成极小的随机 Qwen3.5 Dense 和 MoE，含线性注意力和全注意力两层。使用自建分词器与模板，实际运行 TRL 优化器并校验以下结果。

- 更新两步，从第一步恢复后，最终适配器文件应与连续训练一致。
- 以已保存的 LoRA 开启新一轮时，权重继续变化。学习率设为零的负例必须被拒绝。
- 使用 NF4 时只检查量化训练和断点恢复。此路径暂不接受已晋级的父适配器。
- 两进程测试走 CPU Gloo。即使通过，四机 NCCL 仍需独立验收。

## 在实际底座上验证

在每台 Spark 上检查 `python3 -m coforge_evolve.spark_node --doctor`。模型快照需包含原始分词器和聊天模板。以下命令只读本地目录，核验实际的非思考模板、回答边界与停止标记。对 4B 和 35B-A3B 目录分别运行一次。

```bash
HF_HUB_OFFLINE=1 python3 - "$MODEL" <<'PY'
import sys
from transformers import AutoTokenizer
from coforge_evolve.spark_sft import _encode

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
messages = [{"role": "user", "content": "查看训练进度。"},
            {"role": "assistant", "content": '{"状态":"空闲"}'}]
example = _encode(tokenizer, messages, 2048)
target = [x for x in example["labels"] if x != -100]
assert tokenizer.decode(target) == messages[1]["content"] + tokenizer.eos_token
print(len(example["input_ids"]), len(target))
PY
```

SFT 加载文本模型，冻结底座，仅训练全注意力中的 q、k、v、o 投影。提示和空思考块完全屏蔽，回答与结束符计入损失。若样本超过 `--cutoff`，训练直接失败，避免截掉答案。首轮建议使用 4B、单机、BF16、短上下文和一步更新。只在单机已有足够余量后增加主机数。

多机用 DDP，每个进程持有完整底座，单机装不下时增加节点也无济于事。每台微批为 1，满批情况下每步样本数为节点数乘以 `--accumulate`。比较单机和四机时应控制有效批量，并用实际 token 计数复核数据预算。NF4 使用 bitsandbytes，仅部分线性层会量化，MoE 的堆叠专家权重可能仍占用 BF16 空间。要实测每机内存峰值和吞吐量。

## 如何核对进度

- `checkpoints/checkpoint-N` 最多保留两份，每隔总步数的四分之一向下取整保存，间隔限制为 1 至 25 步。恢复时使用同一配方、模型、数据、代码和节点数，指向受信的中断作业检查点，并选择新的输出目录。
- `metrics.json` 的 `start_step` 与 `global_step` 分别记录恢复位置和结束步数。`input_tokens` 是本次实际处理的非填充 token 数，包含提示和回答，跨进程汇总，已扣除断点前的累计值。`train_loss` 是训练器报告的本次损失。
- 生成 `adapter/` 前，训练器检查实际训练步数、损失及权重的有限性，并逐张量确认至少一个可训练 LoRA 参数相对启动时发生变化。候选是否可用仍须做撤提示对照、独立盲评与回归检查。正式切换 35B-A3B 时，重新建立该底座的基线和证据，不能直接加载 4B 适配器。
