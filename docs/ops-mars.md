# 运维角色与 MARS 单条经验交接

适用于独立的 [MARS Agent Space](https://github.com/lrm-lab/MARS/blob/6cc463c866c1031be3db807742fcc0b1c2fd2632/docs/spaces.md)。由可信执行端用 `python3 -m coforge_evolve.ops_mars` 显式推送或拉取一条记录。现有 [CoForge 本地记忆](ops-memory.md) 保持独立。托管版标准 CoForge App 只提供已授权的小组读取，无法用此接口写入个人库。

## 准备专属 Space

角色独占的受信 Linux 主机和系统账户上，由管理员从 MARS 仓库执行下面的示例。每个角色单独配置目录和凭证。若已有 Space，沿用创建时的原始回执。不要重建、编辑回执或将用户空间、小组授权当作 Agent Space。服务端校验凭证与空间权限，本地核对管理员安装的创建与授权回执。回执不具备签名，执行端及配置路径必须受信。服务只使用本机回环端口 14244，须确认由预期服务独占。

```bash
umask 077
OWNER=ops-1
WORKSPACE=lab
PROFILE="$HOME/.config/evolve/$WORKSPACE/$OWNER"
DB="$HOME/.local/share/mars-evolve"
mkdir -p "$PROFILE"
python3 -m ledger.scoped --data "$DB" create-space --workspace "$WORKSPACE" \
  --kind agent --owner "$OWNER" > "$PROFILE/space.json"
SPACE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["space"])' "$PROFILE/space.json")
python3 -m ledger.scoped --data "$DB" issue --space "$SPACE" --subject "$OWNER" \
  --role write > "$PROFILE/grant.json"
python3 -m ledger.scoped --data "$DB" serve
```

只拉取时签发 `read` 即可。配置目录权限 0700，回执文件权限 0600。授权回执包含凭证，禁止提交、转发、挂载给沙箱或交给模型进程。将服务保持在独立终端。在 Evolve 仓库的执行终端设置相同的 OWNER、WORKSPACE、PROFILE。

## 每条单独复核

```bash
STORE=runs/private-ops
python3 -m coforge_evolve.ops_memory list --root "$STORE" --owner "$OWNER"
COMMON=(--root "$STORE" --owner "$OWNER" --workspace "$WORKSPACE" --profile "$PROFILE")
python3 -m coforge_evolve.ops_mars push "${COMMON[@]}" --id "$NOTE_ID"
python3 -m coforge_evolve.ops_mars pull "${COMMON[@]}" --id "$ENTRY_ID"
```

- `push` 使用已通过复测且处于活动状态的本地经验 ID。预览不访问服务。只发送格子、文本和稳定请求 ID，相同推送重试返回同一记录。连接中断先对账，禁止更换 ID 重发。
- `pull` 使用 MARS 返回的条目 UUID。预览会读取指定条目，只接受标题为 `CoForge Evolve/<格子>` 的当前 insight，输出省略正文。执行再次读取并核对同一版本。适合在相同角色的新工作目录恢复经验。同目录同内容或旧版仍活动时应先核实，避免重复注入。
- 在个人环境核对内容、授权范围和接收方。在**相同命令**上追加 `--execute --approved-digest "$APPROVAL"`，其中 APPROVAL 为该次预览的 approval。不可共用其他条目的审批。撤销或退役不会自动移除其他副本。

拉取写入个人记忆库，下一次 `ops init` 冻结时才生效。外部条目的来源固定为 `mars/`，不能凭导入直接作为已监督经验交给合成教师。服务不接收开发事件、训练标签、私信或盲评结果。程序会拦截常见凭证和完整评测输入的 JSON 副本，仍需审核脱敏和语义泄漏。

## 本机复测

在 Evolve 仓库根目录将 MARS 指向核验过的源码目录。用上面的 MARS 提交验证过临时 Space 的授权、推送重试、拉取和撤权。测试在随机回环端口和临时数据目录中运行，不需要现有服务或凭证。

```bash
EVOLVE_TEST_MARS=1 PYTHONPATH="$MARS" python3 -m unittest tests.test_ops_mars -v
python3 -m unittest tests.test_ops_isolation -v
```
