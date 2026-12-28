# 从复测证据提交 LoRA SFT

使用 [LlamaFactory 官方训练入口](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/launcher.py) 和 [Qwen3.5 模板](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py)。用标准库检查与预览，只有明确执行时才调用外部训练器。沿用已有 Master 提交、Runner 复核的分工。盲题和原始记忆库不挂载到训练进程。

## 输入与预览

将 DATA 指向运维流程 `distill` 产出的、已复核的 `post/data` 目录，保留三份文件。

- `evidence.json` 包含所有者、目标格、真实 LRM Eval 来源、学生模型及服务权重摘要、基线、记忆、重放、迁移对照及来源摘要、训练数据和索引摘要，决策为 `REVIEW_SFT`。模拟记录不接受。
- `index.json` 按顺序记录每行样本的来源和摘要。训练前核对整个索引与逐行内容。受控目录仍需独立保管，摘要不能认证填报的来源。
- `sft.jsonl` 每行仅有 `messages`，包含一问一答两条文本，角色依次为 user 和 assistant。只对回答计算损失。仅接受最终回答文本，拒绝思考标签和聊天控制标记。这里训练的是判断和回答能力，多轮工具调用、原始 ATIF 和在线 GRPO 另走专用路径。

在作业执行环境核对底座、数据使用范围、预算和容器版本。下例假定原始学生路由为 `openai/Qwen/Qwen3.5-4B`，HF_COMMIT 由执行端提供完整的 40 位 Hub 提交号。支持 4B、9B、27B 和 35B-A3B。省略修订号仅供看配方，执行前需补齐后重新预览。

```bash
DATA=/srv/private/ops/post/data
MODEL=Qwen/Qwen3.5-4B
OUT=/srv/private/ops/run-seed42
python3 -m coforge_evolve.ops_sft "$DATA" --model "$MODEL" --revision "$HF_COMMIT" --output "$OUT" \
  --rank 8 --seed 42 --steps 1 --cutoff 2048
```

执行机需预装支持 Qwen3.5 的 LlamaFactory 经典 CLI 和匹配设备的 PyTorch、Transformers、PEFT。可参考 [NVIDIA 单机部署说明](https://build.nvidia.com/spark/llama-factory/instructions)，其中 Qwen3 示例与本配方的模型和依赖版本不同。该入口固定经典 CLI 和单设备运行。环境变量 `CUDA_VISIBLE_DEVICES` 只填一个已分配的设备编号或 GPU UUID，未设置时默认 0，空值或多设备会被拒绝。设备变动需要重新预览。

预览的 `model_matches` 比较原始学生路由去掉 `openai/` 后的名称与训练底座。若原始路由为别名、改用等效本地快照或有意跨模型训练，需核对权重、分词器及授权范围，并在预览和执行命令中都显式传入 `--allow-model-change`。同名仍需核实实际部署的权重版本。使用本地只读快照时，用 `--model /srv/models/Qwen3.5-4B --allow-model-change` 替换示例中的模型与修订号参数。预览会读取本地快照顶层文件计算摘要，大模型可能需要数分钟。

## 执行与复核

核准预览中的 `plan_digest` 后，在相同环境设置 APPROVED_DIGEST。计划绑定数据、证据、底座、输出路径、CLI 入口文件和配方。入口文件摘要不能认证其所有依赖，所有来源和运行环境仍需受控。

```bash
python3 -m coforge_evolve.ops_sft "$DATA" --model "$MODEL" --revision "$HF_COMMIT" --output "$OUT" \
  --rank 8 --seed 42 --steps 1 --cutoff 2048 \
  --execute --approved-digest "$APPROVED_DIGEST"
```

默认用 BF16、单卡微批 1、梯度累积 4、非思考模板和注意力投影 LoRA。先做一步冒烟，检查实际模板、截断位置和有效回答 Token，确认没有把工具结果或教师提示当作回答。长序列应逐档试跑，不能根据 2048 Token 的结果估算多轮峰值。正式实验使用不同训练种子和独立新目录，每次变更参数均需重新预览。

运行目录含输入副本、数据缓存、日志和 `intent.json`，均按私有资料管理。若训练失败先查作业和 `trainer.log`，保留原目录以免重复扣费。训练器正常退出且适配器配置和基本文件结构检查通过后，生成 `receipt.json` 与 `adapter/`。这只证明收到候选产物。仍需独立验证权重确有更新、推理端实际加载该适配器、撤掉目标提示后新题表现和安全回归均达标。此命令不会自动部署，也不会删除记忆。
