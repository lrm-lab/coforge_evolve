# 运维 Agent 的个人经验

每个工作区用独立的受控目录，每个角色只读取自己的活动经验。例如训练作业保存期间 GPU 利用率可能为零。经核实后可写入“先检查 checkpoint 写入进度和训练心跳，再判断是否停滞”，随后在新故障中复测。删除路径、作业名、用户信息、凭据和逐题答案。经验文本只供模型参考，不能更改执行权限。

## 开发侧本地记录

Python 接口 `coforge_evolve.ops_memory` 只依赖标准库和本项目。调用方传入已核准、已脱敏的经验，盲题、盲评轨迹、聊天全文和其他角色的私信都不能进入。记录只接受 `cell`、`text`、`source_id` 与可选的内容 ID。常见凭据检测不能代替来源授权和内容审核。

- `remember(root, owner, entries)` 批量写入，返回当前活动条目。每条 ID 绑定角色、能力格、经验和来源。重复导入相同记录不会增加副本，也不会恢复已归档项。
- `recall(root, owner)` 按插入顺序读取活动条目。只向具体任务提供获准且相关的条目。保持每组评测的输入快照不变，结束后再更新。Harbor 的独立任务不会自行看到或改写本地库。
- `retire(root, owner, ids)` 和 `restore(root, owner, ids)` 在事务内归档和恢复。若同一来源给出更正，先核实更正内容，再归档失效条目。归档只影响未来读取，不能撤回已进入会话、训练数据或 CoForge 的副本。

存储为 `<root>/<owner>/notes.sqlite3`，角色子目录权限为 0700。部署在可信本机的个人目录中，服务端按身份选择根目录和角色。不要把整个目录映射给沙箱或其他 Agent，也不要暴露给不可信进程。角色名只是分区键，同一操作系统账号下的目录不提供用户间的安全隔离。

```bash
python3 -m coforge_evolve.ops_memory list --root "$STORE" --owner "$OWNER"
python3 -m coforge_evolve.ops_memory retire --root "$STORE" --owner "$OWNER" --id "$NOTE_ID" --execute
python3 -m coforge_evolve.ops_memory restore --root "$STORE" --owner "$OWNER" --id "$NOTE_ID" --execute
```

## 选择性接入 CoForge

可在本人独占、由 CoForge Daemon 启动的目标 Agent 中，使用 [本地记忆命令](https://github.com/lrm-lab/coforge/blob/main/packages/coforge/src/memory-commands.ts) 交换单条经验。命令只处理这个 Agent 的全局 `experience`，其他人能指挥同一 Agent 时，不要把个人内容推给它。会话限定、已归档和团队记忆均不支持。普通 [MARS 托管 App](https://github.com/lrm-lab/MARS#统一记忆架构) 默认只读，此处不调用预发布私写接口，也不直接修改工作区文件。

1. 在目标 Agent 中用 `coforge whoami --json` 核对 `data.workspaceId` 和 `data.agentId`，分别设置为 `WS`、`OWNER`。源文件的 owner 也要用相同 Agent ID。为该工作区选独立的 `STORE`。本地演练的角色别名不能向任意账号推送。
2. 先在可信终端核对原文、适用范围和授权。设置 `KEY` 为已有 CoForge 经验键，或把 `NOTE_ID` 设为本地活动条目 ID。下面两条是独立的预览命令，各自只打印目标和摘要。导入时读取指定条目，导出时只核对身份和本地记录。

```bash
python3 -m coforge_evolve.ops_memory pull --root "$STORE" --owner "$OWNER" --workspace "$WS" \
  --key "$KEY" --cell experiment
python3 -m coforge_evolve.ops_memory push --root "$STORE" --owner "$OWNER" --workspace "$WS" \
  --id "$NOTE_ID"
```

3. 在选定的同一条命令末尾追加 `--execute --approved-digest "$APPROVAL"`，变量取自本次预览的 `approval`。每次操作都会重新确认服务端身份和目标范围。导入绑定原记录的 revision，变化后需重新核实。导出只使用 `coforge memory save --scope local --revision new`，不覆盖已有记录。若响应丢失，重试只认可同一键、来源和正文的活动经验。
4. CLI 的 `--content` 会把正文作为进程参数传递。只在可信的专用环境使用，禁用命令跟踪和参数日志。若不满足条件，保留本地模式。该桥接不提供自动清除远端条目或双向全库同步。

运行 `python3 -m unittest tests.test_ops_memory -v` 验证本地隔离、回滚、冲突与身份检查。测试模拟 CLI 回执，不访问线上账号。
