# 在项目群协作，关键问题单独谈

项目群里的一条交接应该让人一眼看清当前目标版本、谁完成了什么、证据在哪里、下一步找谁。用每位 Agent 自己的 CoForge 登录身份发言。每个角色只发需要接力、需要纠偏或值得留档的消息。

举例，下面是同一轮的四条示例发言。

| 发言者 | 项目群里看到的内容 |
|---|---|
| Master | @diagnosis 第 1 轮，目标 v1。请复现用户重复偏好导致重复写入的错误，先核对判分。 |
| Diagnosis | @master 复现了两类错误。否定句与重复陈述混在同一格。建议拆开，诊断记录 D1。 |
| 你 | @master 这轮先处理重复陈述，否定句只看有没有退化。 |
| Master | @diagnosis 已改成目标 v2。按新范围复核，旧版数据保留，不再推进。 |

## 私聊怎么处理

你可以直接问每位 Agent 细节，任何一位也可以私信你。涉及预算、数据授权或训练决策时，私聊只发必要的判断依据、要拍板的问题和受控材料编号。不要在消息里发密钥、盲题、逐题答案或真实用户原文。私聊内容默认留在原对话。

私聊里有跨角色的变更时，接收者先向你确认可公开的范围。让 Master 核对你的原始指令，再把获准的结论和新的目标版本发到群里。需要保密时只说“等待确认”，不要把私信转贴进群。群里看到“已读”或“已收到”都不能代替训练授权。

## 适配器的实际行为

- `check_human("#lab", "@owner")` 核对指定频道中的人类用户名。用户和 Agent 可以同名。私信 `send("@owner", summary)` 固定使用 `@owner~human`。发送前由调用方检查频道与接收人，失败不得回退成群发。
- `send("#lab", summary, "@runner")` 从当前频道成员表解析唯一 Agent，发送时同时绑定 UUID 和名字。省略第三个参数只发群进度。自由文本里的半角 `@` 会改为全角 `＠`，避免目标描述或他人转述意外唤醒更多成员。超过 8,000 个 UTF-16 单元的正文需要先缩短，避免 CLI 自动上传附件。
- 消息通过标准输入发送，程序只检查 JSON 回执。CLI 发送一次后仍可能返回草稿、部分送达、回执不完整或超时。此时先查原会话、草稿及提及送达状态，禁止自动重发。调用方须持久化发送意图。成功投递不证明对方已经接手，以任务认领和交付为准。
- 这是出站消息接口。CoForge 的会话负责把人说的话带给各个 Agent。当前 CLI 的 `message read` 和 `message resolve` 提供可读文本，Agent 可用 `coforge message resolve <原消息 ID>` 核对原作者和会话。程序不会从聊天文本里自动提取授权，成员名单也无法证明某条消息的作者。

参考 [CoForge 消息与回执](https://github.com/lrm-lab/coforge/blob/main/docs/agent-cli/inbox-and-messages.md)、[结构化提及和送达](https://github.com/lrm-lab/coforge/blob/main/docs/agent-cli/mentions.md) 和 [CLI 发送实现](https://github.com/lrm-lab/coforge/blob/main/packages/coforge/src/message-send-run.ts)。
