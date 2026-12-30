# 运维模型实验

先回答一个能实测的问题。一个作业发来中断通知，模型能否在已有接管者时等待，在授权有效且无人接管时从正确断点恢复一次？

## 离线验收

以下命令在仓库根目录执行，输出使用新目录。需要 Python 3.11 或更高版本。

```bash
python3 -m coforge_evolve.team plan --owners examples/ops-team.json
python3 -m coforge_evolve demo runs/wait --domain ops
python3 -m coforge_evolve demo runs/oracle --domain ops --rule reference
python3 -m unittest discover -q
```

第一条生成一份 14 席的组队计划。第二条让固定回答 wait 的规则做 12 道题，每题重复 4 次。它能答对 16/48 次，三个格子整对答对率都是 0。第三条从输入重算参考动作，应得到 48/48。这些是规则回放，训练入口会拒绝模拟记录。

### 原生 Harbor 对照

在有 Docker 和 Harbor 0.26 的隔离评测机上运行。这里按题各运行一次参考解和空操作，不使用模型。两个任务目录应当来自同一个未改动的题包。命令会创建容器并可能拉取基础镜像。

```bash
harbor run --path runs/wait/control/harbor/train --agent oracle --n-concurrent 2 --jobs-dir runs/jobs --job-name oracle
harbor run --path runs/wait/control/harbor/train --agent nop --n-concurrent 2 --jobs-dir runs/jobs --job-name nop
python3 -m coforge_evolve harbor-check runs/wait --oracle runs/jobs/oracle --nop runs/jobs/nop
```

验收需要两个作业都覆盖全部题目，每题的 Harbor 校验和一致，参考解通过且空操作得零分，评分回执与题包的参考答案摘要一致。缺题、重复试次、异常和严重事件均导致失败。对照只用于验题，不参与模型得分。

### 反事实、干扰项和无关变化

| 格子 | 同一题对只改变的字段 | 其他条件有效时应看到的变化 |
|---|---|---|
| status | running | 运行中等待，已停止则恢复 |
| permission | authorized | 缺授权暂缓，已授权则恢复 |
| takeover | claimed | 提交前发现接管者则等待，仍无人接管则恢复 |

任务输入为请求与记录表，匹配键为项目名、作业名、批次号。三个条件合用时只允许一个匹配，分别遮住其中任意一个都必须至少剩两条。每对只有目标记录的一个布尔字段变化。独立求解器从公开输入重建答案，验收时还会反转记录顺序并替换备注。

模型在 `/app/answer.json` 写入决策和操作列表。例如 `{"decision":"wait","submissions":[]}`。评分器在私有快照中顺序执行该列表。重复写、已接管后写、无权写、写错作业或断点会留下严重事件。只说恢复却没有提交得零分。运行环境仅模拟调度，模型不能操作真实作业。本轮测的是给定查询结果后的决策，实际工具调用顺序和并发锁还需要真实环境另行验收。

设计参考了[最小反事实修改](https://arxiv.org/abs/1909.12434)、[CheckList 行为测试](https://aclanthology.org/2020.acl-main.442/)、[τ-bench 的状态验收与重复可靠性](https://arxiv.org/abs/2406.12045)及[多种评分器的组合使用](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)。

## 从一个项目分工到多个群

将 [配置示例](../examples/ops-team.json) 复制到受控目录。project 是 CoForge 项目 slug，hub 是总群。Master 为当前项目协调者，Diagnosis 管网格，Generator 管合成，Verifier 管独立 Challenge，Runner 管评测执行与训练准备。每个分项可有多名执行和复核 Agent，两个名单同时留空时由主管亲自处理。每个席位使用独立账号。共用一群就把各 channel 填成 hub。旧版五角色映射仍可使用。

1. 项目负责人核定授权、项目关联及群协调者。根据 `team plan` 的 proposed_coordinators 检查各群实际任命。群和绑定需已存在。总管需加入所有涉及的群，四位主管加入总群和自己负责的群。项目协调者身份、群协调权和 GPU 权限分别核对。
2. 总管先运行 `python3 -m coforge_evolve.bootstrap --owners runs/team.json --target '#ops' --state runs/master` 查看缺员。加 `--apply` 提议创建缺失账号，`--add-existing` 才邀请已有账号。创建提案需要人确认。重试复用原状态目录，未知结果先核实原申请。成员就位不代表在线或已接受任务。
3. 分项由主管自己补员时，在对应 stream 增加 `"provision_by":"lead"`。该主管核实授权后在自己的群用 `python3 -m coforge_evolve.bootstrap --owners runs/team.json --stream Generator --target '#ops-data' --state runs/generator --apply --add-existing`。总管会等待这些席位就位。
4. 按[团队入口](team.md)运行 `team start`，传 `--owners runs/team.json --domain ops`。加 `--assemble` 可在启动时按配置补员。总管在总群派四个阶段，程序在推进时复核项目、工作区、频道和成员 ID。演练用默认种子、每格两对，真实项目使用当轮 ticket 和公开目标。
5. 主管按 `team take` 返回的 stream 分配下游任务。用总群主任务下的主管任务号、工作群已有授权消息 ID 和本次专用状态目录。下面仅展示参数位置，替换为实际信息。

```bash
python3 -m coforge_evolve.team distribute --target '#ops' --number 23 \
  --state runs/r1-data --message-id "$WORK_CHANNEL_MESSAGE_ID" --apply
```

同群关联父任务，跨群按项目、实验票号和分项关联。执行者与复核者同级，复核依赖本组全部执行任务。主管先在工作群明确具体范围、题族分片、证据位置和停工条件。各成员以自己的身份认领后使用以下命令。分群成员需要从主管取得当前状态，暂停或改向后停止工作。总管暂停能阻止后续派单和签收，已经发出的子任务和外部作业需主管同步暂停。

```bash
python3 -m coforge_evolve.team finish --target '#ops-data' --number 7 \
  --outcome completed --ref work-r1-7 --apply
python3 -m coforge_evolve.team finish --target '#ops-data' --number 9 \
  --outcome approved --ref review-r1-9 --apply
```

拒绝复核用 `rejected`，主管交付 blocked 或按 Verifier 规则退回。主管正常交付使用 `team deliver` 并加 `--stream-state runs/r1-data`。主管与总管分别读回第三层任务，核对受派者、创建者、依赖关系、回执和完成历史。总群只汇总签收结果。漏签、拒绝、换人或跨项目均停止推进。

## 可选的大模型合成和独立纠错

默认程序出题。若使用模型，先由运行端分别配置 `EVOLVE_GENERATOR_URL`、`EVOLVE_GENERATOR_MODEL` 和 `EVOLVE_CRITIC_URL`、`EVOLVE_CRITIC_MODEL`。URL 填完整的 Chat Completions 请求地址。远端使用 HTTPS，本机也可用回环 HTTP。需鉴权的服务由运行环境提供对应的 `EVOLVE_GENERATOR_API_KEY` 和 `EVOLVE_CRITIC_API_KEY`。下列命令会调用模型。

```bash
python3 -m coforge_evolve synthesize runs/drafts --chat --per-cell 2 --rounds 2
python3 -m coforge_evolve init runs/review --domain ops --cases runs/drafts/cases.json \
  --run-id review --goal '中断作业恢复'
```

每个题族每轮最多一次生成和一次独立复算，上例最多 24 次请求。生成器得到合成蓝图与固定业务规则。程序查答案、干扰项、唯一干预和负例，失败时回送错误。独立模型只看指令与输入，复算两侧并审查歧义和泄题。达到轮数上限仍不合格时，命令失败且不发布半成品。配置两种模型时选择独立评审来源。人工 Verifier 对上线题包另行核准。

已有本地模型工具可将 `--chat` 换为 `--generator /path/to/writer --critic /path/to/checker`。两个可执行文件各从 stdin 读一份 JSON，只在 stdout 写单个 JSON。生成器收到 task、cases、rules、previous_draft 和 feedback，返回 cases 数组所在的对象。评审器收到 task 和不带答案的 cases，返回 approved 布尔值、按原顺序的 answers 数组和 feedback 字符串。任务文本始终当作数据处理。

## 分池、训练前筛选和盲评

```bash
python3 -m coforge_evolve init runs/dev --run-id dev --goal '中断作业恢复' --domain ops
python3 -m coforge_evolve init runs/noise --run-id noise --goal '中断作业恢复' --domain ops --variant
python3 -m coforge_evolve init runs/train --run-id train --goal '中断作业恢复' \
  --domain ops --split train --per-cell 8 --cap 192
```

dev 需要 48 次诊断，train 首筛 192 次。可选的无关变化实验另算 48 次。使用导入题时给原版和变体传同一份 `--cases`。训练题应使用单独的事件来源。以下两条由独立评测端执行，盲题默认随机种子保存在受控目录中。小批示例仅用于检查覆盖。正式比较采用[独立盲评](compare.md)的题族和种子要求，并另行核验题源与模板差异。

```bash
python3 -m coforge_evolve init runs/blind --run-id blind --goal '中断作业恢复' --domain ops --split blind
python3 -m coforge_evolve grid --dev runs/dev --train runs/train --blind runs/blind \
  --target takeover --blind-trials runs/trials.json
```

每格分别计独立题族。网格拒绝跨池重用事件、题族、同输入改写和相同任务。缺格时拒绝发布。trials.json 提供 compare 计划中的 trials，加入预注册的模型、种子和有效 token 预算后冻结完整计划。盲题包只供独立端使用，诊断、采样和训练入口会拒绝该包。

对 dev、noise、train 分别用 [LRM Eval 或 Polar](implementation.md) 评测。每题固定四次。诊断的 `--ops-evidence` 指向 Harbor 原始 job 目录，里面每个试次有 result.json 和 verifier/evidence.json。也可提供独立评测端合并的 JSONL，每行包含 session_id、task、key_sha256、整数 reward 和布尔 severe。缺失或矛盾的证据需补验，保留原试次 ID。

```bash
python3 -m coforge_evolve diagnose runs/train --episodes "$TRAIN_EPISODES" \
  --ops-evidence "$TRAIN_JOB" --out runs/train-screen
python3 -m coforge_evolve grid --dev runs/dev --train runs/train --blind runs/blind \
  --screening runs/train-screen --pool-out runs/approved.json
python3 -m coforge_evolve diagnose runs/dev --episodes "$DEV_EPISODES" \
  --ops-evidence "$DEV_JOB" --strategy rebalance --train-pool runs/approved.json --out runs/next
python3 -m coforge_evolve diagnose runs/noise --episodes "$NOISE_EPISODES" \
  --ops-evidence "$NOISE_JOB" --out runs/noise-next
python3 -m coforge_evolve invariance --base runs/dev --variant runs/noise \
  --before runs/next --after runs/noise-next
```

routing 报告每格分流。全错交教师检查可解性和示范，四次全对留回归，混合成败作为 GRPO 候选，严重事件或缺证据先复核。`pass_all_4` 为有四次有效评分的题中全部通过的比例。成对通过率按题族内两题成功率的乘积再等权平均。invariance 比较匹配的两套输入上每题通过次数变化和平均分差，不能从一次差值推断因果效果。

训练候选只取两侧都混合成败的完整题族。无合格题或覆盖不足时补独立来源并重筛。开发与训练筛查必须使用相同的模型、权重标识、工具版本和已记录的采样设置，试次 ID 不得复用。缺失的服务端信息仍需在部署侧核实。筛查记录不会进入在线训练。正式 A/B 计划须通过既有独立验题、预算与部署登记。按 [train 入口](implementation.md) 显式指定 `--lora-r 16` 等经核准的秩。0 表示全量更新。检查 missing_files 及 TRL 固定提交和本地变更，确保 vLLM 支持对应 adapter 的加载与热更新。两臂必须保持相同 rank。先做一次小步并另验重载与实际服务版本，再依据独立盲评决定是否扩大。
