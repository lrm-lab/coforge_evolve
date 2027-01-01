# 导入 CoForge 经验与公开运维数据

复制 [合成示例目录](../examples/ops) 到仓库外的私有目录，替换为自己的输入。示例归属 `ops-1`，覆盖实验监控、存储和补丁复核。开发、迁移复测、训练各 12 道只读对照题，另有三条个人经验与三条监督示范。仅适合验证接线和评分逻辑，无法证明线上运维能力。不要提交自己的样本或运行目录。

## 文件清单

在目录根部放 `sources.json`。只会读取列出的本地相对路径，不扫描其他 Agent、拉取网址或执行输入中的命令。只导入自己有权使用、已经脱敏并审阅的记录。下例给出最小开发集与两种可选数据来源。

```json
{
  "owner": "ops-1",
  "sources": [
    {"id":"diag","kind":"dev","path":"dev.json","origin":"coforge","approved":true},
    {"id":"prior","kind":"notes","cell":"experiment","path":"reviewed.md","origin":"coforge","approved":true},
    {"id":"ki","kind":"examples","path":"incidents.jsonl","cell":"kubernetes","format":"kubeintellect",
     "origin":"public","approved":true,"license":"MIT",
     "url":"https://huggingface.co/datasets/mskazemi/kubeintellect-synthetic-incidents"}
  ]
}
```

`owner` 必须与当前角色一致。角色、来源 ID、能力格子和题族使用小写字母、数字及短横线。每个来源应有唯一 ID，`origin` 为 `coforge`、`public` 或 `synthetic`。`approved: true` 表示对该文件按指定用途完成授权、脱敏和审核，不代替 CoForge 身份验证。公开来源须注明许可和无凭据的 HTTPS 链接，不能直接写为个人笔记。可在各来源填 `sha256` 固定批准文件的原始字节。导入会返回摘要和行数。锁定目录访问权，不接受符号链接或路径穿越。

## 输入格式

使用 UTF-8 的 JSON 数组或每行一条对象的 JSONL。可在来源上统一指定 `cell`，也可逐行指定。若记录包含 `owner`，同行校验其归属。用统一的 `event_id` 标注同一事件及改写的派生数据。每次只导入已批准供该角色使用的摘录。

| kind | 允许内容 |
|---|---|
| dev | 必需。开发诊断对照题 |
| transfer | 未参与纠正的新事件，用于复测，不能复用正式盲题 |
| train | 独立训练池中的对照题 |
| notes | 角色个人总结或人类纠正。每条最多 4096 个字符，也可按来源声明单条 Markdown 文件并指定 cell |
| examples | 审核过的 user、assistant 两条消息或 instruction、可选 input、output。保留在训练侧，不能用于评分 |

三类对照题沿用 [Case 格式](implementation.md)，每个题族同指令、两个不同输入、不同参考结果。示例如下。

```json
[
  {"family":"archive","cell":"storage","instruction":"按输入判断归档是否完成","inputs":{"status":{"pending":2}},"expected":{"done":false}},
  {"family":"archive","cell":"storage","instruction":"按输入判断归档是否完成","inputs":{"status":{"pending":0}},"expected":{"done":true}}
]
```

CoForge 导出的群消息或原始日志先在本地抽取、去标识、复核，保留角色有权使用的通用纠正。归一化后的 notes 行示例如下。

```json
{"owner":"ops-1","cell":"experiment","event_id":"incident-r17","text":"按任务阶段判断进度，避免仅依靠瞬时 GPU 利用率。"}
```

examples 行示例如下。

```json
{"cell":"storage","event_id":"incident-s28","messages":[{"role":"user","content":"磁盘字节有余量，创建文件失败，还应检查什么？"},{"role":"assistant","content":"核实目标挂载点的 inode 和用户配额。"}]}
```

程序检查跨区题族、相同结构化输入和已标注事件冲突。notes 与 examples 归训练区。导出训练样本时还会检查是否直接复制开发题或迁移题，包括带文件内容的对话提示、行内或嵌套的 JSON 输入和单个文件中的结构化观测。不同输入允许使用相同的题目说明。不能自动识别未标注的同源改写、所有敏感信息或错误标注。开发侧形成的抽象经验由闭环处理，禁止将评测题、逐题参考答案、原始私信或未经授权的生产日志当作 notes 导入。盲测集独立保管，不放进目录。

先在本地移除 CoForge 身份凭据、云服务密钥、含认证信息的网址和未脱敏的日志。程序遇到常见凭据模式、聊天模板控制标记或空白消息会拒绝整批输入，需在源目录清理并重新审核。对话的角色与内容分别填写，避免把模型已经拼好的模板直接写进 content。

## 公开材料选择

- [KubeIntellect 数据卡](https://huggingface.co/datasets/mskazemi/kubeintellect-synthetic-incidents) 标注 MIT。其 24 个合成事件适合格式冒烟。声明 `format: "kubeintellect"` 并指向已审阅的 `data/incidents.jsonl`，适配器只取问题、只读观测和根因，丢弃修复指令。上例使用的 `kubernetes` 格不在配套演示目录中。请在 dev 和 transfer 分别补充该格的独立事件，或将已核实与现有格匹配的样本单独分组。只有当该格成为训练目标且通过记忆复测，样本才会进入候选集。
- [OmniSRE v2](https://huggingface.co/datasets/w3joe/OmniSRE-v2-data) 提供 SFT 数据，数据卡声明逐条来源和许可。逐条核对条件、保留署名及来源，审核后仅将获准训练的单轮示范转成上述 examples，保留集留在独立端。
- [Loghub](https://github.com/logpai/loghub) 说明面向研究或学术用途，部分数据未经脱敏。企业训练前另行确认授权。原始日志需要先构建可复现的观测和独立判分，禁止直接用作标准答案。
