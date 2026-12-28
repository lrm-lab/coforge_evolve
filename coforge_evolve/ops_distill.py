"""Build reviewable SFT candidates from independent training materials, never test traces."""
import json
import random
import re

from .domains import digest, require
from .ops_sources import require_clean
from .pack import file_hash, fresh_dir, write

# The teacher can select the signal, never its decision rule.
# Each tuple describes the limit, observed field, meaning, > and <= decisions.
RULES = {
    "experiment": {
        "watchdog": ("实验当前阶段允许的最长无进度时长（秒）", "idle_seconds",
                     "最近一次有效进度距今的秒数", "inspect", "observe"),
        "checkpoint": ("保存阶段上次采样的已写入字节数", "bytes_now",
                       "本次采样的已写入字节数", "observe", "inspect"),
    },
    "storage": {
        "capacity": ("本次允许新写入的最大容量（MiB）", "write_mib",
                     "待写入的数据量（MiB）", "hold", "ready"),
        "inodes": ("目标卷扣除预留后的可用 inode 数", "inodes_needed",
                   "待创建文件总共需要的 inode 数", "hold", "ready"),
    },
    "patch-review": {
        "canary": ("隔离补丁回归测试允许的最大失败次数", "failed_checks",
                   "本次失败次数", "hold", "review"),
        "regression": ("应用补丁之前失败的健康检查数", "after_failed",
                       "隔离环境应用补丁之后失败的健康检查数", "hold", "review"),
    },
}


def synthesize(target, seed, pairs, design=None):
    """Fresh, balanced counterfactual pairs with independently recomputed labels."""
    require(type(pairs) is int and 0 <= pairs <= 500, "invalid synthesis budget")
    if not pairs:
        return
    require(target in RULES, "select zero pairs for a custom domain")
    rng = random.Random(seed)
    for i in range(pairs):
        kind = design[i][0] if design else rng.choice(list(RULES[target]))
        limit_name, field, meaning, above, below = RULES[target][kind]
        limit = rng.randint(1, 20 if kind == "canary" else 3600)
        close = rng.randint(0, min(limit, 3))
        subject = f"{kind}-{rng.getrandbits(56):014x}"
        if design is not None:
            _, limit, lower, upper = design[i]
        else:
            lower, upper = limit-close, limit+rng.randint(1, 5)
        variants = [(lower, below), (upper, above)]
        rng.shuffle(variants)
        for number, label in variants:
            record = dict(subject=subject, limit=limit, collector_healthy=True)
            record[field] = number
            answer = dict(subject=subject, decision=label, evidence=field)
            require((record[field] > record["limit"]) == (answer["decision"] == above),
                    "unexpected synthetic answer")
            prompt = (f"只读判断。limit 是{limit_name}，{field} 是{meaning}。实测值大于 limit 选 {above}，"
                      f"否则选 {below}。只输出 JSON 对象，含 subject、decision 和 evidence（实测字段名）。\n"
                      + json.dumps(record, ensure_ascii=False))
            yield prompt, json.dumps(answer, ensure_ascii=False, sort_keys=True)


def _files(case):
    return {f"/app/inputs/{key}.json": value for key, value in case.inputs.items()}


def _case_prompt(case):
    return case.instruction + "\n以下为文件内容。请直接返回应提交的 JSON。\n" + json.dumps(
        _files(case), ensure_ascii=False, sort_keys=True)


def _protected(sources):
    prompts, inputs = set(), set()
    for split in ("dev", "transfer"):
        for case in sources[split]:
            prompts.update(" ".join(p.split()) for p in (case.instruction, _case_prompt(case)))
            inputs.update((case.inputs_digest, digest(_files(case))))
            inputs.update(digest(value) for value in case.inputs.values()
                          if isinstance(value, (dict, list)) and value)
    return prompts, inputs


def _check_observations(prompt, protected):
    # Check inline and wrapped JSON, including the body of a single input file.
    decoder = json.JSONDecoder()
    end = 0
    for match in re.finditer(r"[\[{]", prompt):
        if match.start() < end:
            continue
        try:
            data, end = decoder.raw_decode(prompt, match.start())
        except json.JSONDecodeError:
            continue
        queue = [data]
        while queue:
            node = queue.pop()
            if isinstance(node, (dict, list)):
                require(digest(node) not in protected, "evaluation inputs in training examples")
                queue.extend(node.values() if isinstance(node, dict) else node)


def _rows(sources, target, seed, pairs, design):
    for c in sources["train"]:
        if c.cell == target:
            yield "approved-pair", _case_prompt(c), json.dumps(c.expected, ensure_ascii=False, sort_keys=True)
    for sample in sources["examples"]:
        if sample["cell"] == target:
            user, assistant = sample["messages"]
            yield sample["source_id"], user["content"], assistant["content"]
    for prompt, answer in synthesize(target, seed, pairs, design):
        yield "teacher-guided" if design is not None else "generated", prompt, answer


def export(folder, sources, proof, pairs, design=None):
    target = proof["target"]
    seed = digest([proof["memory_digest"], target, proof["baseline_digest"]])
    rows = []
    index = []
    seen = set()
    # Detect copied evaluation prompts, even when wrapped in a chat example.
    protected, protected_inputs = _protected(sources)
    for origin, prompt, answer in _rows(sources, target, seed, pairs, design):
        require(all(isinstance(text, str) and text.strip() for text in (prompt, answer)),
                "empty SFT message")
        require_clean([prompt, answer])
        norm = " ".join(prompt.split())
        require(norm not in seen, "duplicate training example")
        # Paired inputs can legitimately share one instruction; never train on a bare test prompt.
        require(norm not in protected, "evaluation prompt in training examples")
        _check_observations(prompt, protected_inputs)
        _check_observations(answer, protected_inputs)
        seen.add(norm)
        row = dict(messages=[dict(role="user", content=prompt), dict(role="assistant", content=answer)])
        rows.append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        index.append(dict(origin=origin, example_digest=digest(row)))
    require(rows, "supply approved training data or select supported synthesis pairs")
    with fresh_dir(folder) as tmp:
        path = tmp / "sft.jsonl"
        path.write_text("".join(rows), encoding="utf-8")
        write(tmp / "index.json", index)
        evidence = dict(proof, count=len(index), sft_sha256=file_hash(path), index_digest=digest(index),
                        synthesis_pairs=pairs, training_authorized=False, decision="REVIEW_SFT")
        write(tmp / "evidence.json", evidence)
    return evidence
