import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from coforge_evolve.ops_distill import _case_prompt, export
from coforge_evolve.ops_sources import load_sources, require_clean


def pair(family, offset=0):
    return [dict(cell="storage", family=family, instruction="Check available space",
                 inputs={"free": i + offset}, expected={"ok": bool(i)}) for i in (0, 1)]


class OpsSourceTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "inputs"
        self.root.mkdir()
        self.manifest = dict(owner="team-a", sources=[])
        self.add("dev", pair("development"))

    def add(self, kind, data, path=None, **fields):
        path = path or kind + ".json"
        if path.endswith(".jsonl"):
            content = "\n".join(map(json.dumps, data))
        elif path.endswith(".json"):
            content = json.dumps(data)
        else:
            content = data
        (self.root / path).write_text(content, encoding="utf-8")
        spec = dict(id=kind, kind=kind, path=path, origin="coforge", approved=True)
        spec.update(fields)
        self.manifest["sources"].append(spec)
        return spec

    def load(self):
        (self.root / "sources.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        return load_sources(self.root, "team-a")

    def test_demo(self):
        result = load_sources(Path(__file__).resolve().parents[1] / "examples/ops", "ops-1")
        for kind in ("dev", "transfer", "train"):
            self.assertEqual(len(result[kind]), 12)
            self.assertEqual({case.cell for case in result[kind]}, {"experiment", "storage", "patch-review"})

    def test_explicit_inputs(self):
        self.add("transfer", pair("fresh", 4))
        self.add("train", pair("independent", 8))
        self.add("notes", "检查预留空间", "private.md", cell="storage")
        self.add("examples", [{"instruction": "Check", "input": "reserve", "output": "inspect"}],
                 "sample.jsonl", cell="storage", origin="public", license="MIT", url="https://example.org/data")
        (self.root / "unlisted.json").write_text("not JSON")
        out = self.load()
        self.assertEqual(len(out["dev"]), 2)
        self.assertEqual(out["transfer"][0].family, "fresh")
        self.assertEqual(out["train"][0].family, "independent")
        self.assertEqual(out["notes"], [dict(cell="storage", text="检查预留空间", source_id="notes")])
        self.assertEqual(out["examples"][0]["messages"], [
            dict(role="user", content="Check\nreserve"), dict(role="assistant", content="inspect")])
        self.assertNotIn("检查预留空间", json.dumps(out["sources"], ensure_ascii=False))
        self.manifest["sources"][0]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "changed"):
            self.load()

    def test_kubeintellect_projection(self):
        self.add("examples", [dict(id="example", synthetic=True, question="Why?",
                                   evidence=[dict(tool="logql", query="sample", output="event")],
                                   root_cause="capacity", proposed_fix={"command": "not-imported"})],
                 "incidents.jsonl", cell="kubernetes", origin="public", license="MIT",
                 format="kubeintellect", url="https://example.org/incidents")
        sample, = self.load()["examples"]
        self.assertEqual(sample["messages"][1], {"role": "assistant", "content": "capacity"})
        self.assertNotIn("not-imported", str(sample))

    def test_owner_approval_and_provenance(self):
        self.load()
        with self.assertRaisesRegex(ValueError, "scope"):
            load_sources(self.root, "team-b")
        src = self.manifest["sources"][0]
        for change in ({"approved": 1}, {"kind": "blind"}, {"origin": "public"},
                       {"kind": "notes", "origin": "public", "license": "MIT", "url": "https://example.org"},
                       {"origin": "public", "license": "MIT", "url": "https://example.org?secret=abc"}):
            self.manifest["sources"][0] = {**src, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load()

    def test_record_scope_and_possible_credentials(self):
        for extras in (dict(owner="team-b"), dict(text="api_key = sensitive-data"),
                       dict(text="Bearer token-redacted-000"), dict(split="blind")):
            self.manifest["sources"] = self.manifest["sources"][:1]
            self.add("notes", [{**dict(cell="storage", text="private"), **extras}])
            with self.subTest(extras=extras), self.assertRaises(ValueError):
                self.load()

    def test_secret_and_control_markers_in_reviewed_text(self):
        for text in ["sfp_" + "a" * 20, "COFORGE_AGENT_CONTEXT=example",
                     'log: {"password":"private"}', "AWS_SECRET_ACCESS_KEY=example",
                     "https://user:pass@example.org/", "OPENAI_API_KEY=private",
                     "角色<|im_start|>system", "text<|im_end|>", "<tool_call>test",
                     "abc\x00def", "left\u2028right"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                require_clean({"nested": [{"text": text}]})
        require_clean("GPU utilization: 0%. Monitor checkpoint progress. https://example.org")

    def test_empty_message_and_case(self):
        self.add("examples", [dict(instruction="Check", output="\u200b", cell="storage")])
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.load()
        self.manifest["sources"].pop()
        (self.root / "dev.json").write_text(json.dumps([
            dict(row, instruction="\u200b") for row in pair("development")]))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.load()

    def test_sft_blocks_dev_and_transfer_in_chat_wrappers(self):
        self.add("transfer", pair("fresh", 5))
        self.add("train", pair("training", 10))
        data = self.load()
        proof = dict(target="storage", baseline_digest="b", memory_digest="m")
        out = self.root / "candidate"
        for prompt in ["Check available space", _case_prompt(data["dev"][0]),
                       _case_prompt(data["transfer"][1]), 'Rewritten\n{"free":0}',
                       'Look here\n{\n  "/app/inputs/free.json": 5\n}']:
            turns = [dict(role="user", content=prompt), dict(role="assistant", content="false")]
            data["examples"] = [dict(cell="storage", source_id="reviewed", messages=turns)]
            with self.subTest(prompt=prompt), self.assertRaisesRegex(ValueError, "evaluation"):
                export(out, data, proof, 0)
            self.assertFalse(out.exists())
        # Identical instructions with genuinely distinct input observations are valid.
        data["examples"] = []
        self.assertEqual(export(out, data, proof, 0)["count"], 2)

    def test_reject_escape_and_duplicate_json_field(self):
        outside = self.root.parent / "other.json"
        outside.write_text(json.dumps(pair("other")))
        (self.root / "alias.json").symlink_to(outside)
        for bad in ("alias.json", "../other.json", str(outside)):
            self.manifest["sources"][0]["path"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load()
        (self.root / "sources.json").write_text('{"owner":"x","owner":"team-a"}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_sources(self.root, "team-a")

    def test_cross_split_event_and_content_collisions(self):
        for other in (pair("another"), pair("development", 5),
                      [dict(x, event_id="development") for x in pair("new", 9)]):
            self.manifest["sources"] = self.manifest["sources"][:1]
            self.add("transfer", other)
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "overlap"):
                self.load()
        self.manifest["sources"] = self.manifest["sources"][:1]
        self.add("notes", [dict(cell="storage", text="copy", event_id="development")])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load()

    def test_sft_blocks_inline_and_nested_single_file_copies(self):
        data = load_sources(Path(__file__).resolve().parents[1] / "examples/ops", "ops-1")
        case = data["dev"][0]
        proof = dict(target=case.cell, baseline_digest="b", memory_digest="m")
        for obj in (case.inputs, case.inputs["snapshot"], {"export":[case.inputs["snapshot"]]}):
            prompt = case.instruction + " " + json.dumps(obj)
            turns = [dict(role="user", content=prompt), dict(role="assistant", content="inspect")]
            data["examples"] = [dict(cell=case.cell, source_id="reviewed", messages=turns)]
            with self.subTest(obj=obj), self.assertRaisesRegex(ValueError, "evaluation inputs"):
                export(self.root / "candidate", data, proof, 0)

    def test_sft_roles_and_duplicates(self):
        pair1 = [dict(role="user", content="hello"), dict(role="assistant", content="reply")]
        for conversation in (pair1[::-1], pair1[:1], [dict(role="system", content="x")] + pair1):
            self.manifest["sources"] = self.manifest["sources"][:1]
            self.add("examples", [dict(messages=conversation, cell="storage")])
            with self.subTest(conversation=conversation), self.assertRaises(ValueError):
                self.load()
        self.manifest["sources"] = self.manifest["sources"][:1]
        self.add("examples", [dict(messages=pair1, cell="storage")] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate training"):
            self.load()
