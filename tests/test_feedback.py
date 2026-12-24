"""Offline checks for the development loop. Never contact an execution service."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coforge_evolve.__main__ import main
from coforge_evolve.domains import temporal
from coforge_evolve.pack import read, write
from coforge_evolve.recipes import allocation
from coforge_evolve.workflow import diagnose, initialize, load_plan, mock_rows, propose


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work / "dev"
        self.spec = initialize(self.root, "base", "查历史", domain="temporal")
        self.plan = load_plan(self.root)[1]

    def cli(self, *args):
        stream = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(io.StringIO()):
            self.assertEqual(main(list(map(str, args))), 0)
        return json.loads(stream.getvalue())

    def test_repeat_order_and_task_order_cannot_choose_the_winner(self):
        rows = list(mock_rows(self.root))
        for r in rows:
            r["reward"] = int(r["repeat"] <= 2)
        first = diagnose(self.spec, self.plan, rows)
        # Arbitrary repeat indices assigned by sorting independent session IDs.
        for r in rows:
            if r["task"] in {p["task"] for p in self.plan[1::2]}:
                r["repeat"] = 5 - r["repeat"]
        second = diagnose(self.spec, self.plan[::-1], rows[::-1])
        self.assertEqual(first, second)
        for cell in first["cells"].values():
            self.assertEqual(cell["pair_rate"], 0.25)
            self.assertEqual(cell["families"], 2)
            self.assertEqual(cell["attempts"], 16)

    def test_growing_total_can_hide_a_regression_and_change_the_recipe(self):
        base = self.work / "first"
        before = self.cli("demo", base)
        after = self.cli("demo", self.work / "second", "--rule", "tradeoff",
                         "--strategy", "rebalance", "--parent", base / "next")
        self.assertEqual((before["passed"], after["passed"]), (40, 42))
        self.assertEqual(after["parent_digest"], before["trial_digest"])
        self.assertEqual((after["depth"], after["recipe"]["reason"]), (1, "regression"))
        self.assertEqual((after["weakest"], after["target"]), ("distance", "boundary"))
        self.assertEqual(after["cells"]["boundary"]["change"],
                         dict(delta_pp=-25, worsened_families=2, improved_families=0))
        self.assertEqual(after["cells"]["distance"]["change"],
                         dict(delta_pp=50, worsened_families=0, improved_families=2))
        self.assertEqual(after["recipe"]["a"], dict(boundary=2, effective=2, distance=2))
        self.assertEqual(after["recipe"]["b"], dict(boundary=3, effective=1, distance=2))
        self.assertFalse(after["training_authorized"])
        self.assertNotIn(self.plan[0]["task"], json.dumps(after))

    def test_matched_replacement_keeps_all_but_one_pair_identical(self):
        dest = self.work / "arms"
        report = propose(self.root, mock_rows(self.root, "mixed"), dest,
                         strategy="rebalance", pairs=10)
        self.assertEqual(report["recipe"]["moved_pairs"], 1)
        sets = []
        for arm in "ab":
            plan = read(dest / arm / "control/plan.json")
            self.assertEqual(len(plan), 20)
            self.assertEqual(set(Counter(p["family"] for p in plan).values()), {2})
            self.assertEqual(Counter(p["cell"] for p in plan),
                             {k: n * 2 for k, n in report["recipe"][arm].items()})
            sets.append({p["task"] for p in plan})
            self.assertTrue(sets[-1].isdisjoint(p["task"] for p in self.plan))
        self.assertEqual(len(sets[0] & sets[1]), 18)
        twin = propose(self.root, reversed(list(mock_rows(self.root, "mixed"))),
                       self.work / "twin", strategy="rebalance", pairs=10)
        self.assertEqual(report, twin)

    def test_evidence_parent_forks_and_protects_protocol(self):
        base = self.work / "base"
        old = propose(self.root, mock_rows(self.root), base)
        other = self.work / "other"
        initialize(other, "new", "查历史", domain="temporal")
        for rule in ("mixed", "reference"):
            child = propose(other, mock_rows(other, rule), self.work / rule, parent=base)
            self.assertEqual(child["parent_digest"], old["trial_digest"])
        self.assertEqual(read(base / "diagnosis.json"), old)
        changed = self.work / "changed"
        initialize(changed, "changed", "查历史", domain="temporal", seed=21)
        with self.assertRaisesRegex(ValueError, "parent"):
            propose(changed, mock_rows(changed), self.work / "mismatch", parent=base)
        record = base / "control/trial.json"
        write(record, {**read(record), "depth": 23})
        with self.assertRaisesRegex(ValueError, "changed development trial"):
            propose(self.root, mock_rows(self.root), self.work / "modified", parent=base)

    def test_no_promotion_on_missing_invalid_or_reused_evidence(self):
        dest = self.work / "partial"
        rows = list(mock_rows(self.root, "mixed"))
        partial = propose(self.root, rows[1:], dest, strategy="rebalance")
        self.assertEqual(partial["decision"], "REPAIR_EVIDENCE")
        self.assertFalse((dest / "control/trial.json").exists())
        live = self.work / "live"
        fixtures = [dict(r, source="lrm_eval") for r in rows]
        propose(self.root, fixtures, live)
        with self.assertRaisesRegex(ValueError, "reused sessions"):
            propose(self.root, fixtures, self.work / "copy", parent=live)
        with self.assertRaisesRegex(ValueError, "parent"):
            propose(self.root, rows, self.work / "sim", parent=live)
        fixtures[0]["checkpoint"] = "different"
        with self.assertRaisesRegex(ValueError, "mixed"):
            diagnose(self.spec, self.plan, fixtures)

    def test_insufficient_signal_and_budget_never_emit_ab(self):
        for rule, pairs, reason in [("previous", 6, "NO_TRAINABLE_CELL"),
                                    ("mixed", 2, "INSUFFICIENT_PAIR_BUDGET"),
                                    ("mixed", 3, "NO_SAFE_REALLOCATION")]:
            dest = self.work / str(pairs)
            r = propose(self.root, mock_rows(self.root, rule), dest, strategy="rebalance", pairs=pairs)
            self.assertEqual(r["recipe"]["hold"], reason)
            self.assertNotIn("a", r.get("arm_digests", {}))
            self.assertFalse((dest / "b").exists())

    def test_fixed_budget_and_protected_replay(self):
        report = diagnose(self.spec, self.plan, mock_rows(self.root, "mixed"))
        for size in range(4, 50):
            recipe = allocation(report["cells"], size, size)
            for key in ("a", "b"):
                self.assertEqual(sum(recipe[key].values()), size)
                self.assertGreaterEqual(min(recipe[key].values()), 1)
            self.assertEqual(recipe["b"]["distance"], size-2)
        for bad in (0, -1, 7, True):
            with self.assertRaises(ValueError):
                allocation(report["cells"], 6, bad)

    def test_private_tags_and_independent_custom_pool(self):
        screen = self.work / "screen.json"
        pair_cases = [asdict(c) for c in temporal()]
        write(screen, pair_cases)
        root = self.work / "custom"
        initialize(root, "custom", "查历史", cases_path=screen)
        rows = list(mock_rows(self.root, "mixed"))
        no_pool = propose(root, rows, self.work / "none", strategy="rebalance")
        self.assertEqual(no_pool["proposal"], "need_training_pool")
        pool = self.work / "pool.json"
        write(pool, [asdict(c) for c in temporal(99, pairs=12)])
        dest = self.work / "review"
        r = propose(root, rows, dest, strategy="rebalance", pool=pool)
        self.assertEqual(r["tasks_per_pack"], 12)
        for cell in r["cells"]:
            self.assertEqual(sum(s["families"] for s in r["slices"]
                                 if s["axis"] == "assignment-order" and s["cell"] == cell), 2)
        for path in (dest / "a/public").rglob("*"):
            if path.is_file():
                self.assertNotIn("assignment-order", path.read_text())
        for i, data in enumerate([pair_cases, [dict(c, family="new-" + c["family"]) for c in pair_cases],
                                  [asdict(c) for c in temporal(99, pairs=3)]]):
            write(pool, data)
            output = self.work / f"bad-{i}"
            with self.assertRaisesRegex(ValueError, "overlaps|independent training pairs"):
                propose(root, rows, output, strategy="rebalance", pool=pool)
            self.assertFalse(output.exists())
        pair_cases[0]["tags"] = {"axis": "other"}
        write(screen, pair_cases)
        with self.assertRaisesRegex(ValueError, "tags"):
            initialize(self.work / "bad-tags", "custom", "查历史", cases_path=screen)

    @patch("subprocess.run")
    def test_arm_training_is_bound_to_the_trial_and_same_settings(self, launch):
        launch.return_value.returncode = 0
        dest = self.work / "arms"
        # Synthetic receipt fixtures, subprocess mocked for both arms.
        from tests.test_training import deployment
        framework, trl, runtime = deployment(self.work)
        rows = [dict(r, source="polar", policy="fixture", version="pi-v1")
                for r in mock_rows(self.root, "tradeoff")]
        report = propose(self.root, rows, dest, strategy="rebalance")
        registration = self.work / "receipt.json"

        def command(arm, model="same", steps=2):
            return ["train", dest, "--arm", arm, "--framework", framework, "--trl", trl,
                    "--server", "s", "--vllm", "v", "--sandbox", "docker", "--model", model,
                    "--steps", steps, "--output", self.work / arm]

        def run(arm, **opts):
            args = command(arm, **opts)
            plan = self.cli(*args)
            write(registration, dict(plan["binding"], runtime=runtime))
            with redirect_stderr(io.StringIO()):
                return main(list(map(str, args + ["--execute", "--registration", registration,
                                                  "--approved-digest", report["arm_digests"][arm]])))

        self.assertEqual(run("a"), 0)
        for opts in (dict(model="different"), dict(steps=3)):
            with self.assertRaises(SystemExit):
                run("b", **opts)
        self.assertFalse((dest / "train-b.intent.json").exists())
        self.assertEqual(run("b"), 0)
        self.assertEqual(launch.call_count, 2)
        report["recipe"]["moved_pairs"] += 1
        write(dest / "diagnosis.json", report)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.cli(*command("a"))

    def test_simulation_cannot_be_relabelled_by_editing_the_summary(self):
        dest = self.work / "arms"
        report = propose(self.root, mock_rows(self.root, "mixed"), dest, strategy="rebalance")
        write(dest / "diagnosis.json", dict(report, source="lrm_eval"))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.cli("train", dest, "--arm", "a", "--framework", "f", "--trl", "t",
                     "--server", "s", "--vllm", "v", "--model", "m", "--sandbox", "docker",
                     "--output", self.work / "ckpt")

    def test_rebalancing_does_not_train_an_unresolved_weaker_cell(self):
        rows = list(mock_rows(self.root, "tradeoff"))
        unresolved = {p["task"] for p in self.plan if p["cell"] == "distance"}
        for r in rows:
            if r["task"] in unresolved:
                r["reward"] = 0
        r = propose(self.root, rows, self.work / "exclude", strategy="rebalance")
        self.assertEqual(r["weakest"], "distance")
        self.assertEqual(r["cells"]["distance"]["decision"], "REVIEW_SOLVABILITY")
        self.assertEqual(r["target"], "boundary")
        self.assertNotIn("distance", r["recipe"]["a"])
        self.assertNotIn("distance", r["recipe"]["b"])
