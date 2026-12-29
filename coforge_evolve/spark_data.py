"""Reconstruct a reviewed ops dataset and build a separate Harbor training split."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ops, ops_distill, ops_grid, ops_memory, ops_sft, ops_teacher, pack
from .domains import Case, digest, require, validate
from .pack import fresh_dir, read, tree_hash, write


def reviewed(run, owner):
    """Do not authorize a detached JSONL, even if someone recomputed all its hashes."""
    from types import SimpleNamespace

    cfg, sources = ops._open(SimpleNamespace(run=run, owner=owner))
    note, trials = ops._evidence(run, cfg, sources)
    target = note["cell"]
    promotion = read(run / "promotion.json")
    evidence, data = ops_sft._review(run / "post/data")
    require(ops_grid.advance(trials, target) == promotion["action"] == "ACCEPT_PRIVATE_MEMORY"
            and digest(cfg) == promotion["round_digest"]
            and digest(trials) == promotion["runs_digest"]
            and promotion["note_digest"] == digest(note) == evidence["memory_digest"]
            and promotion["id"] == evidence["owner_memory_id"]
            and evidence["sources_digest"] == cfg["sources_digest"]
            and evidence["owner"] == owner and evidence["target"] == target
            and trials["baseline"]["contract"] == evidence["student"]
            and all(evidence[k + "_digest"] == digest(v) for k, v in trials.items())
            and digest(evidence) == read(run / "post/manifest.json")["data_digest"],
            "unmatched ops round, model or memory evidence")
    current = {x["id"]: x for x in ops_memory.recall(Path(cfg["store"]), owner)}
    require(current.get(promotion["id"]) == dict(note, id=promotion["id"]),
            "the reviewed memory is no longer active")
    pairs = evidence["synthesis_pairs"]
    design = None
    ids = evidence["synthesis_memory_ids"]
    if ids:
        require(ids[-1] == promotion["id"] and len(set(ids)) == len(ids)
                and all(i in current and current[i]["cell"] == target
                        and current[i]["source_id"].startswith("supervised-")
                        and current[i] in cfg["old"] for i in ids[:-1]), "changed curriculum")
        folder = run / "synthesis"
        teacher = read(run / "reflection/teacher.request.json")["model"]
        require(all((folder / f"teacher.{kind}.json").is_file() for kind in ("request", "reply")),
                "missing curriculum evidence")
        design = ops_teacher.curriculum(folder, teacher, [current[i] for i in ids], pairs, False, None)
    require(digest(design) == evidence["design_digest"], "changed training design")
    with TemporaryDirectory() as tmp:
        rebuilt = ops_distill.export(Path(tmp) / "expected", sources, evidence, pairs, design)
        require(rebuilt == evidence, "training rows differ from approved sources and labels")
    return evidence, data, sources


def _render(root, evidence, sources, pairs):
    """Generate *new* training-only pairs, never replay SFT answers or evaluation traces."""
    target = evidence["target"]
    seed = digest(["ops-grpo-v1", evidence])
    cases = []
    require(type(pairs) is int and 1 <= pairs <= 500, "expected 1-500 GRPO pairs")
    _, protected = ops_distill._protected(sources)
    for prompt, answer in ops_distill.synthesize(target, seed, pairs):
        rule, snapshot = prompt.rsplit("\n", 1)
        ops_distill._check_observations(snapshot, protected)
        inputs = json.loads(snapshot)
        instruction = ("读取 /app/inputs/snapshot.json。" +
                       rule.replace("只输出 JSON 对象", "只将 JSON 对象写入 /app/answer.json"))
        require("/app/answer.json" in instruction, "missing Harbor answer contract")
        cases.append(Case(inputs["subject"], target, instruction, {"snapshot": inputs}, json.loads(answer)))
    pack.export(root, validate(cases), "ops-rl", screening=False)
    return dict(pairs=pairs, tasks=len(cases), evidence_digest=digest(evidence),
                split_digest=tree_hash(root / "control/harbor/train"))


def prepare(run, owner, output, pairs):
    evidence, _, sources = reviewed(run, owner)
    with fresh_dir(output) as tmp:
        manifest = _render(tmp, evidence, sources, pairs)
        write(tmp / "manifest.json", manifest)
    return dict(manifest, split=str((output / "control/harbor/train").resolve()))


def checked_split(root, evidence, sources):
    manifest = read(root / "manifest.json")
    split = root / "control/harbor/train"
    with TemporaryDirectory() as tmp:
        expected = _render(Path(tmp), evidence, sources, manifest["pairs"])
    require(expected == manifest and tree_hash(split) == expected["split_digest"]
            and not split.is_symlink() and all(not p.is_symlink() for p in split.rglob("*")),
            "changed Harbor tasks, tests, or training lineage")
    return split.resolve(), manifest
