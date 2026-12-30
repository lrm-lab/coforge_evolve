"""Offline recovery experiments, including negative controls and cross-split failures."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coforge_evolve import ops
from coforge_evolve.__main__ import main
from coforge_evolve.domains import Case
from coforge_evolve.evolution import decide
from coforge_evolve.grid import grid, invariance, with_evidence
from coforge_evolve.ops_grade import grade
from coforge_evolve.pack import read, write
from coforge_evolve.synthesis import synthesize
from coforge_evolve.workflow import initialize, load_plan, mock_rows, propose
from tests.test_training import deployment


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def pack(self, split="dev", **options):
        name = split + ("-variant" if options.get("variant") else "")
        root = self.path / name
        initialize(root, name, "恢复", domain="ops", split=split, cap=1000, **options)
        return root

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(main(list(map(str, args))), 0)
        return json.loads(out.getvalue())

    def test_demo_and_reliability(self):
        result = self.cli("demo", self.path / "demo", "--domain", "ops")
        self.assertEqual(result["planned"], 48)
        self.assertEqual(result["routing"]["takeover"]["pass_all_4"], .5)
        self.assertTrue(all(row["pair_rate"] == 0 for row in result["cells"].values()))
        self.assertFalse(result["training_authorized"])

    def test_interventions_and_shortcuts(self):
        a, b = ops.generate(2, "dev", 1)[:2]
        for case in (a, b):
            self.assertEqual(ops.solve(case.inputs), case.expected)
        swapped = [Case(**dict(asdict(a), expected=b.expected)), Case(**dict(asdict(b), expected=a.expected))]
        with self.assertRaisesRegex(ValueError, "wrong key"):
            ops.audit(swapped)
        changed = deepcopy(a)
        changed.inputs["records"][0]["note"] = "extra edit"
        with self.assertRaisesRegex(ValueError, "causal"):
            ops.audit([changed, b])
        for key in ops.KEYS:
            broken = deepcopy(a.inputs)
            for row in broken["records"]:
                if row[key] != broken["request"][key]:
                    row[next(k for k in ops.KEYS if k != key)] = "different"
            with self.assertRaisesRegex(ValueError, "skip"):
                ops.solve(broken)

    def test_simulated_state_rejects_duplicates_wrong_object_and_missing_write(self):
        root = self.pack()
        plan = load_plan(root)[1]
        job = next(p for p in plan if read(root / "control/tests" / p["task"] / "key.json")["submissions"])
        tests = root / "control/harbor/train" / job["task"] / "tests"
        answer = read(tests / "key.json")
        app, logs = self.path / "app", self.path / "logs"
        for writes, reward, severe in [(answer["submissions"], 1, False), ([], 0, False),
                                       (answer["submissions"]*2, 0, True), ([{}], 0, True)]:
            write(app / "answer.json", dict(answer, submissions=writes))
            grade(app, tests, logs)
            evidence = read(logs / "evidence.json")
            self.assertEqual((evidence["reward"], evidence["severe"]), (reward, severe))
        (app / "answer.json").write_text('{"submissions":[],' + json.dumps(answer)[1:])
        grade(app, tests, logs)
        self.assertEqual(read(logs / "evidence.json")["reward"], 0)
        (tests / "key.json").write_text("{")
        with self.assertRaises(ValueError):
            grade(app, tests, logs)
        self.assertFalse((logs / "reward.txt").exists())

    def test_variant_and_blind_isolation(self):
        d, v, t, b = self.pack(), self.pack(variant=True), self.pack("train"), self.pack("blind")
        for root in (d, v):
            propose(root, mock_rows(root, "reference"), root / "next")
        result = invariance(d, v, d / "next", v / "next")
        self.assertEqual(result["permission"]["delta_pp"], 0)
        trials = self.path / "trials.json"
        stats = grid(d, t, b, blind_trials=trials, target="takeover")
        self.assertEqual(stats["missing_cells"], [])
        self.assertEqual(len(read(trials)), 48)
        with self.assertRaisesRegex(ValueError, "blind"):
            load_plan(b)
        with self.assertRaisesRegex(ValueError, "overlap"):
            copied = self.path / "copied"
            initialize(copied, "copy", "恢复", domain="ops", split="train",
                       cases_path=d / "control/cases.json")
            grid(d, copied, b)
        write(t / "control/cases.json", [])
        with self.assertRaisesRegex(ValueError, "changed"):
            load_plan(t)

    def test_variant_may_not_rewrite_instructions(self):
        base = self.pack()
        cases = read(base / "control/cases.json")
        for case in cases:
            case["instruction"] = "Extra hint. " + case["instruction"]
        path = self.path / "cases.json"
        write(path, cases)
        variant = self.pack(cases_path=path, variant=True)
        for root in (base, variant):
            propose(root, mock_rows(root, "reference"), root / "next")
        with self.assertRaisesRegex(ValueError, "perturbation"):
            invariance(base, variant, base / "next", variant / "next")

    def test_join_and_safety_decision(self):
        root = self.pack()
        rows = list(mock_rows(root, "previous"))
        plan = load_plan(root)[1]
        path = self.path / "proof.jsonl"
        keys = {p["task"]: p["key_sha256"] for p in plan}
        proofs = [dict(session_id=r["session_id"], task=r["task"], key_sha256=keys[r["task"]],
                       reward=r["reward"], severe=False) for r in rows]
        next(p for p in proofs if not p["reward"])["severe"] = True
        path.write_text("\n".join(map(json.dumps, proofs)))
        report = propose(root, with_evidence(rows, path, plan), root / "first")
        self.assertEqual(report["severe"], 1)
        self.assertEqual(decide(report, [], 2)["action"], "repair")
        path.write_text("\n".join(map(json.dumps, proofs[:-1])))
        report = propose(root, with_evidence(rows, path, plan), root / "second")
        self.assertEqual(report["decision"], "REPAIR_EVIDENCE")
        self.assertEqual(sum(c["repair"] for c in report["routing"].values()), 2)

    def test_screen_rebalance_and_lora_contract(self):
        d, t, b = self.pack(), self.pack("train", per_cell=4), self.pack("blind")
        def rows(root):
            cells = {p["task"]: p["cell"] for p in load_plan(root)[1]}
            for row in mock_rows(root):
                wins = 2 if root == t or cells[row["task"]] == "takeover" else 4
                yield dict(row, source="lrm_eval", version="fixture", policy="fixture",
                           reward=int(row["repeat"] <= wins))
        propose(t, rows(t), t / "screen")
        pool = self.path / "pool.json"
        self.assertEqual(grid(d, t, b, screening=t / "screen", pool_out=pool)["eligible_pairs"], 12)
        for change in ({"checkpoint": "other"}, {"policy": "other"}, {"evaluation_protocol": {"top_p": .9}}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "settings differ"):
                propose(d, (dict(r, **change) for r in rows(d)), d / "mismatch", strategy="rebalance", pool=pool)
        bad_pool = self.path / "bad-pool.json"
        write(bad_pool, dict(read(pool), session_hashes=[ops.digest(next(rows(d))["session_id"])]))
        with self.assertRaisesRegex(ValueError, "sessions reused"):
            propose(d, rows(d), d / "reused", strategy="rebalance", pool=bad_pool)
        review = d / "review"
        result = propose(d, rows(d), review, strategy="rebalance", pool=pool)
        self.assertEqual(result["proposal"], "rebalance_ab")
        framework, trl, runtime = deployment(self.path)
        args = ("train", review, "--framework", framework, "--trl", trl, "--server", "test",
                "--vllm", "test", "--model", "model", "--sandbox", "docker", "--output", self.path / "out")
        with self.assertRaises(SystemExit):
            self.cli(*args, "--arm", "a")
        with self.assertRaises(SystemExit):
            self.cli(*args, "--arm", "a", "--lora-r", "0", "--lora-alpha", "16")
        with patch("coforge_evolve.training._revision", return_value={"trl_revision": "a"*40}):
            self._exercise_adapter_contract(args, runtime)

    def _exercise_adapter_contract(self, args, runtime):
        first = self.cli(*args, "--arm", "a", "--lora-r", "16")
        self.assertEqual(first["binding"]["lora_alpha"], 32)
        self.assertEqual(first["binding"]["lora_target_modules"], "all-linear")
        self.assertIn("--lora-r", first["argv"])
        self.assertEqual(first["binding"]["lora_r"], 16)
        second = self.cli(*args, "--arm", "b", "--lora-r", "32")
        self.assertNotEqual(first["binding"]["argv_digest"], second["binding"]["argv_digest"])
        receipt = self.path / "receipt.json"
        with patch("subprocess.run") as run:
            run.return_value.returncode = 0
            for arm, plan in (("a", first), ("b", second)):
                write(receipt, dict(plan["binding"], runtime=runtime))
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    invocation = list(map(str, (*args, "--arm", arm, "--lora-r", plan["binding"]["lora_r"],
                                                "--registration", receipt, "--execute",
                                                "--approved-digest", plan["binding"]["digest"])))
                    if arm == "a":
                        self.assertEqual(main(invocation), 0)
                    else:
                        with self.assertRaises(SystemExit):
                            main(invocation)
            run.assert_called_once()

    def test_critic_disagrees_and_retries_without_answer_access(self):
        generator, critic = self.path / "generator", self.path / "critic"
        generator.touch()
        critic.touch()
        def adapter(command, request):
            if command == generator:
                return {"cases": request["cases"]}
            self.assertNotIn("expected", request["cases"][0])
            return dict(approved=True, answers=[ops.solve(c["inputs"]) for c in request["cases"]])
        with patch("coforge_evolve.synthesis._call", side_effect=adapter):
            out = self.path / "data"
            result = synthesize(out, 99, "train", 1, generator, critic, 2)
            self.assertEqual(result["families"], 3)
            self.pack("train", cases_path=out / "cases.json")
        with patch("coforge_evolve.synthesis._call", return_value={}) as call:
            with self.assertRaisesRegex(ValueError, "unresolved"):
                synthesize(self.path / "bad", 1, "dev", 1, generator, critic, 2)
            self.assertEqual(call.call_count, 2)
            self.assertFalse((self.path / "bad").exists())

    def test_critic_must_recompute_even_when_approved(self):
        generator, critic = self.path / "writer", self.path / "checker"
        generator.touch()
        critic.touch()
        reviews = []

        def adapter(command, payload):
            if command == generator:
                if payload["feedback"]:
                    self.assertEqual(payload["previous_draft"], payload["cases"])
                return {"cases": payload["cases"]}
            answers = [ops.solve(c["inputs"]) for c in payload["cases"]]
            reviews.append(answers)
            return dict(approved=True, answers=answers[::-1] if len(reviews) == 1 else answers)

        with patch("coforge_evolve.synthesis._call", side_effect=adapter):
            result = synthesize(self.path / "retry", 99, "train", 1, generator, critic, 2)
        self.assertEqual(result["attempts"], 4)
        self.assertEqual(len(reviews), 4)

    def test_chat_correction_and_bounded_generation(self):
        seen = []
        def response(request, timeout):
            body = json.loads(request.data)
            payload = json.loads(body["messages"][-1]["content"])
            seen.append(body["model"])
            if body["model"] == "writer":
                reply = {"cases": payload["cases"]}
                if len(seen) == 1:
                    reply["cases"][0]["expected"] = {"decision": "wrong"}
                if len(seen) == 2:
                    self.assertTrue(payload["feedback"])
            else:
                self.assertTrue(all(set(c) == {"instruction", "inputs"} for c in payload["cases"]))
                reply = dict(approved=True, answers=[ops.solve(c["inputs"]) for c in payload["cases"]])
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode())
        options = {"EVOLVE_GENERATOR_MODEL": "writer", "EVOLVE_CRITIC_MODEL": "checker",
                   "EVOLVE_GENERATOR_URL": "https://example.invalid/chat/completions",
                   "EVOLVE_CRITIC_URL": "https://example.invalid/chat/completions"}
        with patch.dict("os.environ", options), patch("urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = response
            result = self.cli("synthesize", self.path / "chat", "--per-cell", "1", "--chat")
        self.assertEqual(seen, ["writer", "writer", "checker", "writer", "checker", "writer", "checker"])
        self.assertEqual(result["attempts"], 4)

    def test_native_harbor_controls_cover_every_task(self):
        root = self.pack()
        _, plan = load_plan(root)
        for item in plan:
            for agent, reward in (("oracle", 1), ("nop", 0)):
                task = item["task"]
                trial = self.path / agent / task
                result = dict(task_name=task, task_checksum=task, id=agent + task,
                              agent_info={"name": agent}, reward_valid=True, finished_at="now",
                              verifier_result={"rewards": {"reward": reward}})
                write(trial / "result.json", result)
                write(trial / "verifier/evidence.json",
                      dict(reward=reward, severe=False, key_sha256=item["key_sha256"]))
        args = ("harbor-check", root, "--oracle", self.path / "oracle", "--nop", self.path / "nop")
        self.assertEqual(self.cli(*args)["controls"], 24)
        write(trial / "result.json", dict(result, task_checksum="modified"))
        with self.assertRaises(SystemExit):
            self.cli(*args)
        (trial / "result.json").unlink()
        with self.assertRaises(SystemExit):
            self.cli(*args)

    def test_raw_harbor_job_matches_receipts(self):
        root = self.pack()
        _, plan = load_plan(root)
        source = next(mock_rows(root))
        trial = self.path / "job" / "trial"
        result = dict(task_name=source["task"], id=source["session_id"],
                      verifier_result={"rewards": {"reward": source["reward"]}})
        write(trial / "result.json", result)
        evidence = dict(reward=source["reward"], severe=False, key_sha256=plan[0]["key_sha256"])
        write(trial / "verifier/evidence.json", evidence)
        self.assertEqual(list(with_evidence([source], trial.parent, plan)), [source])
        write(trial / "result.json", dict(result, exception_info={"exception_type": "TimeoutError"}))
        self.assertFalse(next(with_evidence([source], trial.parent, plan))["verified"])
        write(trial / "result.json", result)
        write(trial / "verifier/evidence.json", dict(evidence, key_sha256="wrong"))
        self.assertFalse(next(with_evidence([source], trial.parent, plan))["verified"])

    def test_ops_bindings_reject_unpinned_checkout(self):
        from types import SimpleNamespace
        from coforge_evolve.training import _deployment
        framework, trl, _ = deployment(self.path)
        (framework / "training_grpo.py").write_text('PINNED_TRL = "' + "a"*40 + '"')
        options = SimpleNamespace(framework=framework, trl=trl)
        with patch("subprocess.run") as git:
            git.return_value.stdout = "b"*40
            with self.assertRaisesRegex(ValueError, "differs"):
                _deployment(options, ["--split", "train", "--output-dir", "out"])
