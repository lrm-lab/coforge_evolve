"""One private, memory-first development round. The production and blind stores stay separate."""
import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess

from . import ops_distill, ops_grid as grid, ops_memory, ops_sft, ops_teacher
from .domains import digest, require, slug
from .ops_sources import check_notes, load_sources
from .pack import fresh_dir, persist_once, read, write
from .workflow import load_plan

_PHASES = {"baseline": ("baseline",), "fast": ("replay", "control", "transfer"),
           "post": ("post-off", "post-on")}
_BEFORE = _PHASES["baseline"] + _PHASES["fast"]


def begin(a):
    slug(a.owner)
    require(len(slug(a.run_id)) <= 38, "use a shorter run ID")
    data = load_sources(a.sources, a.owner)
    notes = ops_memory.recall(a.memory, a.owner)
    check_notes(data, notes)
    with fresh_dir(a.run) as tmp:
        key = grid.prepare(tmp / "baseline", a.run_id, "baseline", data["dev"], notes)
        write(tmp / "round.json", dict(owner=a.owner, run_id=a.run_id,
              sources=str(a.sources.resolve()), store=str(a.memory.absolute()),
              sources_digest=digest(data["sources"]), old=notes, baseline=key))
    return dict(action="BASELINE", plans={"baseline": key}, sessions=4*len(data["dev"]),
                available_training_cases=len(data["train"]), approved_examples=len(data["examples"]),
                memory_count=len(notes))


def _open(a):
    config = read(a.run / "round.json")
    require(config["owner"] == slug(a.owner), "different personal memory owner")
    data = load_sources(Path(config["sources"]), a.owner)
    require(config["sources_digest"] == digest(data["sources"]), "sources changed after freeze")
    fast = a.run / "fast/manifest.json"
    check_notes(data, config["old"] + ([read(fast)["note"]] if fast.exists() else []))
    return config, data


def _plans(root, config, group):
    if group == "baseline":
        return {"baseline": config["baseline"]}
    manifest = read(root / group / "manifest.json")
    require(manifest["round_digest"] == digest(config), "mismatched round")
    return manifest["plans"]


def evaluate(a):
    config, data = _open(a)
    training = None
    if a.group == "post":
        require(a.training_run is not None, "supply the LoRA training run for this round")
        manifest = read(a.run / "post/manifest.json")
        receipt = ops_sft.candidate(a.run/"post/data", a.training_run, manifest["data_digest"])
        training = digest(receipt)
        if "route" in receipt:
            require(a.model == "openai/" + receipt["route"]
                    and a.model != read(a.run / "post/data/evidence.json")["student"]["model"],
                    "use the unique Spark adapter route from spark serve")
        require(a.weights == receipt["adapter_sha256"], "expected the deployed adapter digest")
    else:
        require(a.training_run is None, "only post uses a training run")
    plans = _plans(a.run, config, a.group)
    require(re.fullmatch("[a-f0-9]{64}", a.weights) and a.model.strip() and
            a.pi_version not in ("", "main", "master", "latest", "stable", "simulated"),
            "pin the served weights and Pi release")
    execution = []
    for phase in _PHASES[a.group]:
        folder = grid.stage(a.run, phase)
        _verify_stage(a.run, config, data, phase)
        cmd, proof = grid.plan_run(folder, a.framework, a.model, a.pi_version, a.weights,
                                   a.concurrent, a.gateway_capture, training)
        require(plans[phase] == proof["plan_digest"], "changed task plan")
        execution.append((folder, cmd, proof))
    if a.group != "baseline":
        base = grid.report(a.run / "baseline", config["baseline"])
        contract = execution[0][2]["contract"]
        if a.group == "fast":
            require(base["contract"] == contract and
                    read(a.run / "fast/manifest.json")["baseline_digest"] == digest(base),
                    "use the same baseline contract and evidence")
        else:
            grid.check_candidate(base["contract"], contract)
    group_plan = dict(group=a.group, owner=a.owner, round_digest=digest(config),
                      sessions=sum(proof["sessions"] for _, _, proof in execution),
                      bookings=[proof for _, _, proof in execution])
    approval = digest(group_plan)
    if not a.execute:
        return dict(group_plan, mode="plan", approval=approval, commands=[cmd+["--plan"] for _, cmd, _ in execution])
    require(a.approved_digest == approval and (a.framework / "run.py").is_file(), "review group and runner")
    require(os.environ.get("OPENAI_BASE_URL") and os.environ.get("OPENAI_API_KEY"),
            "configure the approved evaluation gateway before executing")
    if training:
        if "route" in receipt and any(not (folder / "control/screen.intent.json").exists()
                                      for folder, _, _ in execution):
            grid.check_route(receipt["route"])
        path = a.run / "post/training.json"
        record = dict(path=str(a.training_run.resolve()), receipt_digest=training)
        persist_once(path, record)
        require(read(path) == record, "changed post-training candidate")
    for folder, cmd, proof in execution:
        marker = folder / "control/screen.intent.json"
        if marker.exists():
            require(read(marker) == proof, "changed job; reconcile before continuing")
            grid.report(folder, proof["plan_digest"])  # never re-spend an incomplete intent
            continue
        with marker.open("x", encoding="utf-8") as f:
            json.dump(proof, f)
        with (folder / "control/runner.log").open("xb") as output:
            status = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, check=False)
        require(status.returncode == 0, "LRM failed; reconcile the recorded intent and private runner.log")
        grid.report(folder, proof["plan_digest"])
    return dict(mode="completed", group=a.group, sessions=group_plan["sessions"])


def _verify_stage(root, cfg, data, phase):
    notes = cfg["old"]
    if phase in ("replay", "transfer", "post-on"):
        notes = notes + [read(root / "fast/manifest.json")["note"]]
    cases = data["dev" if phase in ("baseline", "replay") else "transfer"]
    grid.verify_context(grid.stage(root, phase), cases, notes)


def _failures(root, cell, cases):
    """Bound the exported context. No grader keys, raw trajectories or transfer cases."""
    folder = root / "baseline"
    spec, plan = load_plan(folder)
    batch = folder / "control/batches" / spec["run_id"]
    targets = {p["task"]: c for p, c in zip(plan, cases, strict=True) if p["cell"] == cell}
    selected = {}
    for line in (batch / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        key = raw["task_id"]
        if key not in targets or raw["reward"] or targets[key].family in selected:
            continue
        trace = (batch / raw["trajectory"]).resolve()
        require(trace.is_relative_to(batch.resolve()), "invalid trace path")
        steps = read(trace)["steps"]
        case = targets[key]
        # Never forward the appended private context, full trajectory or raw tool output.
        tools = [call.get("function_name", "") for s in steps if s.get("source") == "agent"
                 for call in s.get("tool_calls") or []]
        selected[case.family] = dict(instruction=case.instruction[:3000],
                                     observed=json.dumps(case.inputs, ensure_ascii=False)[:2000],
                                     actions=len(tools), tools=[n for n in tools[:12] if
                                         isinstance(n, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,48}", n)])
        if len(selected) == 3:
            break
    return list(selected.values())


def reflect(a):
    cfg, data = _open(a)
    _verify_stage(a.run, cfg, data, "baseline")
    base = grid.report(a.run / "baseline", cfg["baseline"])
    target = base["weakest"]
    cell = base["cells"][target]
    summary = dict(target=target, rates=grid.rates(base))
    if cell["failing_families"] < 2:
        return dict(summary, action=cell["decision"])
    require(set(base["cells"]) <= {c.cell for c in data["transfer"]},
            "include transfer coverage for every development cell")
    require(sum(c.cell == target for c in data["transfer"]) >= 4,
            "prepare at least two independent transfer families for the target")
    payload = dict(cell=target, metrics=cell, failed=_failures(a.run, target, data["dev"]),
                   feedback=[n["text"] for n in data["notes"] if n["cell"] == target][:8])
    stage = a.run / "reflection"
    stage.mkdir(exist_ok=True, mode=0o700)
    student = base["contract"]["model"].removeprefix("openai/")
    action, note = ops_teacher.reflect(stage, payload, student, a.teacher,
                                       online=a.online, student_reply=a.student_reply,
                                       teacher_reply=a.teacher_reply)
    if not note:
        return dict(summary, action=action)
    check_notes(data, [note])
    require(not any(n["cell"] == target and n["text"] == note["text"] for n in cfg["old"]),
            "duplicate active experience")
    old, new = cfg["old"], cfg["old"] + [note]
    with fresh_dir(a.run / "fast") as tmp:
        plans = {name: grid.prepare(tmp / name, cfg["run_id"], name, cases, entries) for
                 name, cases, entries in (("replay", data["dev"], new), ("control", data["transfer"], old),
                                         ("transfer", data["transfer"], new))}
        write(tmp / "manifest.json", dict(round_digest=digest(cfg), baseline_digest=digest(base),
                                          note=note, plans=plans, note_digest=digest(note)))
    return dict(summary, action=action, note_digest=digest(note), plans=plans)


def _evidence(root, cfg, data, post=False):
    fast = read(root / "fast/manifest.json")
    registry = {"baseline": cfg["baseline"], **_plans(root, cfg, "fast")}
    phases = _BEFORE
    if post:
        registry.update(_plans(root, cfg, "post"))
        phases += _PHASES["post"]
    for phase in phases:
        _verify_stage(root, cfg, data, phase)
    runs = grid.matched(root, registry, phases)
    note = fast["note"]
    require(fast["baseline_digest"] == digest(runs["baseline"]) and fast["note_digest"] == digest(note)
            and runs["baseline"]["weakest"] == note["cell"], "changed baseline or note")
    return note, runs


def promote(a):
    cfg, data = _open(a)
    entry, runs = _evidence(a.run, cfg, data)
    action = grid.advance(runs, entry["cell"])
    decision = dict(action=action, target=entry["cell"], rates={k:grid.rates(r) for k,r in runs.items()},
                    note_digest=digest(entry), runs_digest=digest(runs), round_digest=digest(cfg))
    if action != "ACCEPT_PRIVATE_MEMORY" or not a.execute:
        return dict(decision, approval=digest(decision), saved=False)
    require(a.approved_digest == digest(decision), "review exact memory and paired evidence")
    store = Path(cfg["store"])
    notes = ops_memory.remember(store, a.owner, [entry], expected=cfg["old"])
    proof = dict(decision, id=notes[-1]["id"])
    path = a.run / "promotion.json"
    persist_once(path, proof)
    require(read(path) == proof, "promotion already exists with different evidence")
    return dict(proof, saved=True)


def distill(a):
    cfg, data = _open(a)
    note, runs = _evidence(a.run, cfg, data)
    target = note["cell"]
    proof = read(a.run / "promotion.json")
    current = ops_memory.recall(Path(cfg["store"]), a.owner)
    require(proof["runs_digest"] == digest(runs) and proof["round_digest"] == digest(cfg)
            and grid.advance(runs, target) == "ACCEPT_PRIVATE_MEMORY" and proof["note_digest"] == digest(note)
            and any(n["id"] == proof["id"] and all(n[k] == v for k,v in note.items()) for n in current),
            "requires active, replay-verified personal experience")
    # Never share a CoForge import or another round's concurrent updates with the teacher.
    active_ids = {item["id"] for item in current}
    history = [item for item in cfg["old"] if item["cell"] == target and item["id"] in active_ids
               and re.fullmatch("supervised-[a-f0-9]{64}", item["source_id"])]
    n = len(history) + 1
    guided = a.guided or a.online or a.generator_reply
    require(a.min_memories >= 1 and 1 <= a.experience_count <= 8, "invalid experience budget")
    require(a.experience_count == 1 or guided, "batch synthesis requires teacher guidance")
    minimum = max(a.min_memories, a.experience_count)
    if n < minimum:
        return dict(action="ACCUMULATE", active=n, minimum=minimum)
    design = None
    selected = (history + [dict(note, id=proof["id"])])[-a.experience_count:]
    if guided:
        require(target in ops_distill.RULES, "use reviewed examples for custom domains")
        teacher = read(a.run / "reflection/teacher.request.json")["model"]
        design = ops_teacher.curriculum(a.run / "synthesis", teacher, selected,
                                        a.pairs, a.online, a.generator_reply)
        if design is None:
            return dict(action="NEED_GENERATOR")
    info = dict(schema=1, owner=a.owner, target=target, source="lrm_eval",
                active_count=n, design_digest=digest(design), memory_digest=digest(note),
                synthesis_memory_ids=[item["id"] for item in selected] if guided else [],
                owner_memory_id=proof["id"], sources_digest=cfg["sources_digest"],
                student=runs["baseline"]["contract"],
                **{name+"_digest":digest(r) for name,r in runs.items()})
    with fresh_dir(a.run / "post") as tmp:
        result = ops_distill.export(tmp / "data", data, info, a.pairs, design)
        plans = {phase: grid.prepare(tmp / phase, cfg["run_id"], phase, data["transfer"], notes)
                 for phase, notes in (("post-off", cfg["old"]), ("post-on", cfg["old"] + [note]))}
        write(tmp / "manifest.json", dict(round_digest=digest(cfg), plans=plans, data_digest=digest(result)))
    return dict(action="REVIEW_SFT", count=result["count"], data_digest=digest(result))


def check(a):
    cfg, data = _open(a)
    note, runs = _evidence(a.run, cfg, data, post=True)
    target = note["cell"]
    evidence, _ = ops_sft._review(a.run/"post/data")
    record = read(a.run / "post/training.json")
    receipt = ops_sft.candidate(a.run / "post/data", Path(record["path"]), digest(evidence))
    post = runs["post-off"]["contract"]
    require(read(a.run/"post/manifest.json")["data_digest"] == digest(evidence)
            and all(evidence[p + "_digest"] == digest(runs[p]) for p in _BEFORE)
            and post["training_digest"] == record["receipt_digest"] == digest(receipt)
            and post["weights"] == receipt["adapter_sha256"]
            and ("route" not in receipt or post["model"] == "openai/" + receipt["route"]),
            "unverified training lineage")
    rates = {k: grid.rates(runs[k]) for k in ("control", "transfer", "post-off", "post-on")}
    old, old_plus, new, new_plus = rates.values()
    improved = new[target] > old[target] and all(new[k] >= max(old_plus[k], new_plus[k]) for k in new)
    return dict(action="REVIEW_ON_BLIND" if improved else "KEEP_MEMORY", target=target,
                paired_rates=rates, memory_retired=False, release_authorized=False)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    for name, handler in (("init", begin), ("eval", evaluate), ("reflect", reflect),
                          ("promote", promote), ("distill", distill), ("check", check)):
        p = subs.add_parser(name, help=handler.__name__)
        p.set_defaults(func=handler)
        p.add_argument("run", type=Path)
        p.add_argument("--owner", required=True)
        if name in ("eval", "promote"):
            p.add_argument("--execute", action="store_true")
            p.add_argument("--approved-digest")
    p = subs.choices["init"]
    p.add_argument("--sources", required=True, type=Path)
    p.add_argument("--memory", required=True, type=Path)
    p.add_argument("--run-id", required=True)
    p = subs.choices["eval"]
    p.add_argument("--group", choices=list(_PHASES), required=True)
    p.add_argument("--framework", type=Path, required=True)
    p.add_argument("--model", default="openai/Qwen/Qwen3.5-4B")
    p.add_argument("--pi-version", required=True)
    p.add_argument("--weights", required=True, help="served weights SHA-256 (post: adapter SHA-256)")
    p.add_argument("--training-run", type=Path, help="post only: LoRA trainer output with its receipt")
    p.add_argument("--concurrent", type=int, default=1)
    p.add_argument("--gateway-capture", action="store_true")
    p = subs.choices["reflect"]
    p.add_argument("--online", action="store_true")
    p.add_argument("--student-reply", type=Path)
    p.add_argument("--teacher", required=True)
    p.add_argument("--teacher-reply", type=Path)
    p = subs.choices["distill"]
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument("--min-memories", type=int, default=1)
    p.add_argument("--experience-count", type=int, default=1,
                   help="share this many active, supervised experiences with the synthesis teacher (1-8)")
    p.add_argument("--guided", action="store_true")
    p.add_argument("--generator-reply", type=Path)
    p.add_argument("--online", action="store_true")
    a = cli.parse_args(argv)
    try:
        result = a.func(a)
        print(json.dumps(dict(result, training_authorized=False), indent=2, ensure_ascii=False))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, sqlite3.Error) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
