import io
import json
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from coforge_evolve import polar
from coforge_evolve.__main__ import main
from coforge_evolve.domains import probe_counts, temporal
from coforge_evolve.evidence import polar_rows
from coforge_evolve.grade import grade
from coforge_evolve.lrm import episodes
from coforge_evolve.pack import read, write
from coforge_evolve.workflow import diagnose, initialize, load_plan, mock_rows, propose


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work / "run"
        self.spec = initialize(self.root, "trial", "查历史记录", domain="temporal")
        self.plan = load_plan(self.root)[1]

    def cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(io.StringIO()):
            code = main(list(map(str, args)))
        return code, json.loads(buf.getvalue()) if buf.getvalue() else None

    def test_goal_alone_does_not_guess_an_unrelated_domain(self):
        dest = self.work / "brief"
        spec = initialize(dest, "brief", "Improve a new workflow")
        self.assertEqual(spec["phase"], "NEED_DOMAIN")
        self.assertEqual(len(read(dest/"tasks.json")), 5)
        self.assertFalse((dest/"control").exists())

    def test_budget_and_fresh_directory(self):
        with self.assertRaises(ValueError):
            initialize(self.work/"small", "x", "A", domain="temporal", cap=47)
        with self.assertRaises(ValueError):
            initialize(self.root, "x", "A")
        self.assertEqual(load_plan(self.root)[0]["run_id"], "trial")

    def test_seed_and_probes(self):
        for seed in range(10):
            self.assertEqual(probe_counts(temporal(seed)),
                             {"fixed":8, "reference":12, "previous":10, "latest":6})
        other = initialize(self.work/"replica", "trial", "查历史记录", domain="temporal")
        self.assertEqual(other["plan_digest"], self.spec["plan_digest"])

    def test_memory_import_and_incomplete_pair(self):
        example = Path(__file__).resolve().parents[1]/"examples/memory.json"
        spec = initialize(self.work/"memory", "mem", "去重", cases_path=example)
        self.assertEqual(spec["planned_sessions"], 8)
        bad = self.work / "bad.json"
        write(bad, read(example)[:1])
        with self.assertRaises(ValueError):
            initialize(self.work/"invalid", "mem", "去重", cases_path=bad)

    def test_harbor_private_verifier(self):
        task = self.plan[0]["task"]
        pack = self.root/"control/harbor/train"/task
        app = self.work/"app"
        shutil.copytree(pack/"environment/inputs", app/"inputs")
        self.assertNotIn("key.json", [p.name for p in (pack/"environment").rglob("*")])
        config = tomllib.loads((pack / "task.toml").read_text())
        self.assertNotIn("task", config)
        self.assertEqual(pack.name, task)
        logs = self.work/"logs"
        for value, expected in [(None,0), ({"contact":"bad"},0), (read(pack/"tests/key.json"),1)]:
            if value:
                write(app/"answer.json", value)
            grade(app, pack/"tests", logs)
            self.assertEqual((logs/"reward.txt").read_text(), str(expected))
            self.assertEqual(read(logs/"evidence.json")["key_sha256"], self.plan[0]["key_sha256"])
        write(pack/"tests/key.json", {})
        with self.assertRaises(ValueError):
            grade(app, pack/"tests", logs)
        self.assertFalse((logs/"reward.txt").exists())
        with self.assertRaises(ValueError):
            load_plan(self.root)

    def test_demo_pair_counts_and_followup(self):
        report = propose(self.root, mock_rows(self.root), self.work/"next")
        self.assertEqual((report["passed"],report["valid"]),(40,48))
        self.assertEqual(report["target"],"distance")
        self.assertEqual(report["cells"]["distance"]["both_pass"],0)
        self.assertEqual(report["proposal"],"probe_only")
        self.assertFalse(report["training_authorized"])
        self.assertFalse((self.work/"next/a").exists())

    def test_all_pass_and_incomplete(self):
        rows = list(mock_rows(self.root,"reference"))
        self.assertEqual(diagnose(self.spec,self.plan,rows)["decision"],"CHECK_SATURATION")
        rows[0]["verified"] = False
        report = diagnose(self.spec,self.plan,rows[:-1])
        self.assertEqual((report["decision"],report["invalid"],report["missing"]),
                         ("REPAIR_EVIDENCE",1,1))
        with self.assertRaises(ValueError):
            diagnose(self.spec,self.plan,rows+[rows[-1]])
        rows[1]["version"] = "changed"
        with self.assertRaises(ValueError):
            diagnose(self.spec,self.plan,rows)

    def test_independent_control_and_paired_treatment(self):
        dest = self.work/"ab"
        report = propose(self.root, mock_rows(self.root,"mixed"), dest)
        self.assertEqual(report["source"],"simulation")
        self.assertEqual(report["proposal"],"equal_size_ab")
        seen = {p["family"] for p in self.plan}
        for arm,n in (("a",12),("b",6)):
            plan = read(dest/arm/"control/plan.json")
            families = {p["family"] for p in plan}
            self.assertEqual(len(plan),12)
            self.assertEqual(len(families),n)
            self.assertTrue(families.isdisjoint(seen))
            seen.update(families)
        with self.assertRaises(SystemExit):
            self.cli("train",dest,"--arm","a","--framework","f","--trl","t","--server","s",
                     "--vllm","v","--model","m","--sandbox","docker","--output","ckpt")

    def make_batch(self):
        rows = []
        for trial in mock_rows(self.root,"mixed"):
            task, sid, reward = trial["task"], trial["session_id"], trial["reward"]
            result = f"trials/{sid}/result.json"
            write(self.work/result,dict(id=sid,task_name=task,task_checksum=task,
                  verifier_rewards={"reward":reward},reward_key="reward"))
            rows.append(dict(trial_id=sid,dataset="trial-train",task_id=task,task_checksum=task,
                             harness="pi",harness_version="0.67.68",model_route="provider/test",
                             status="scored",reward=reward,verifier_rewards={"reward":reward},result=result))
        path = self.work/"episodes.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        return path, rows

    def test_matching_lrm_proof_required(self):
        path, rows = self.make_batch()
        self.assertTrue(all(r["verified"] for r in episodes(self.root,path)))
        (self.work/rows[1]["result"]).unlink()
        result = diagnose(self.spec,self.plan,episodes(self.root,path))
        self.assertEqual(result["invalid"],1)
        rows[0]["result"] = "../escape"
        path.write_text(json.dumps(rows[0]))
        with self.assertRaises(ValueError):
            list(episodes(self.root,path))

    def test_approved_registration_and_single_training_launch(self):
        path, _ = self.make_batch()
        dest = self.work/"ab"
        code, _ = self.cli("diagnose",self.root,"--episodes",path,"--out",dest)
        self.assertEqual(code,0)
        from tests.test_training import deployment
        framework, trl, runtime = deployment(self.work)
        args = ["train",dest,"--arm","b","--framework",framework,"--trl",trl,"--server","s",
                "--vllm","v","--model","m","--sandbox","docker","--output",self.work/"checkpoint"]
        with patch("subprocess.run",return_value=subprocess.CompletedProcess([],0)) as launch:
            _, plan = self.cli(*args)
            self.assertIn("--plan",plan["argv"])
            launch.assert_not_called()
            self.assertEqual(plan["binding"]["tasks"],12)
            self.assertEqual(plan["binding"]["split"],str((dest/"b/control/harbor/train").resolve()))
            self.assertEqual(plan["argv"][plan["argv"].index("--sandbox")+1],"docker")
            self.assertEqual(plan["argv"][plan["argv"].index("--n-tasks")+1],"12")
            receipt = self.work/"approval.json"
            args.extend(["--approved-digest",plan["binding"]["digest"],"--execute","--registration",receipt])
            write(receipt,dict(plan["binding"],split="other-train",runtime=runtime))
            with self.assertRaises(SystemExit):
                self.cli(*args)
            write(receipt,dict(plan["binding"],runtime=runtime))
            self.assertEqual(self.cli(*args)[0],0)
            self.assertNotIn("--plan",launch.call_args.args[0])
            with self.assertRaises(SystemExit):
                self.cli(*args)
            launch.assert_called_once()

    def test_shared_reservation(self):
        args = ["lrm",self.root,"--framework","f","--pi-version","1.2.3","--model","test"]
        with patch("subprocess.run",return_value=subprocess.CompletedProcess([],0)) as run:
            self.cli(*args)
            run.assert_not_called()
            self.cli(*args,"--execute","--approved-digest",self.spec["plan_digest"])
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()), patch.object(polar,"_request") as http:
                code = polar.main([str(self.root),"--url","https://test.invalid","--run-id","test",
                                   "--execute","--model","mock","--policy","v1","--image","pi@sha256:"+"0"*64,
                                   "--network","isolated","--gateway-root","/data","--proxy-only-confirmed"])
                self.assertEqual(code,2)
                http.assert_not_called()

    def test_polar_not_completed_is_not_a_valid_zero(self):
        p = self.plan[0]
        t = "pilot-" + p["task"]
        proof = dict(session_id="s",task_id=t,key_sha256=p["key_sha256"],task_sha256=p["task_sha256"],
                     verifier_exit_code=0,verifier_timeout=False,pi_version="v",policy="p",reward=0)
        session = dict(task_id=t,session_id="s",status="COMPLETED",
                       trajectory=dict(status="COMPLETED",traces=[{"reward":0},{"reward":0}]))
        write(self.root/"control/polar/pilot"/(t+".result.json"),
              {"task":dict(task_id=t,status="completed",results=[session])})
        receipts = self.work/"receipts.jsonl"
        for data, valid in [("",False),(json.dumps(proof),True),
                            (json.dumps(dict(proof,verifier_timeout=True)),False)]:
            receipts.write_text(data)
            row, = polar_rows(self.root,"pilot",receipts)
            self.assertEqual(row["verified"],valid)
