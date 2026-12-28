"""Exercise the complete handoff with local fake LRM receipts, never a live model."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from coforge_evolve import ops, ops_grid, ops_memory, ops_sft
from coforge_evolve.domains import digest
from coforge_evolve.pack import read, write


class OpsRound(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="local-test", CUDA_VISIBLE_DEVICES="0",
                                     OPENAI_BASE_URL="http://127.0.0.1:8123/v1"))
        self.base = Path(tmp.name)
        self.sources = self.base / "sources"
        shutil.copytree(Path(__file__).resolve().parents[1]/"examples/ops", self.sources)
        self.root = self.base / "round"
        self.store = self.base / "memory"
        self.runner = self.base / "framework"
        self.runner.mkdir()
        (self.runner / "run.py").write_text("# Not executed")
        self.calls = self.enterContext(patch("coforge_evolve.ops.subprocess.run", side_effect=self.fake))
        self.initial = self.cli("init", "--sources", self.sources, "--memory", self.store, "--run-id", "cycle")
        write(self.base/"agent.json", {"note":"查看保存阶段的进度", "hypothesis":"只检查了利用率"})
        write(self.base/"teacher.json", {"approve":True, "reason":"需要独立进度信号",
                                         "note":"结合当前阶段检查心跳和进度，采集器正常不能证明作业正常。"})
        self.stop_gain = False

    def cli(self, action, *extra, owner="ops-1"):
        args = [action, str(self.root), "--owner", owner, *map(str, extra)]
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            self.assertEqual(ops.main(args), 0)
        return json.loads(out.getvalue())

    def fake(self, cmd, **kwargs):
        # Mirror LRM's public episodes.jsonl, per-trial receipt, and Pi ATIF 1.x.
        get = lambda option: cmd[cmd.index(option)+1]
        batch = Path(get("--output")) / get("--batch")
        folder = batch.parents[2]
        records = []
        for task in read(folder/"control/plan.json"):
            key = task["task"]
            prompt = (folder/"public"/key/"instruction.md").read_text()
            has_note = "结合当前阶段检查心跳和进度" in prompt
            success = task["cell"] != "experiment" or folder.name.startswith("post") or (
                has_note and not (self.stop_gain and folder.name == "transfer"))
            for i in range(task["repeats"]):
                sid = folder.name + "-" + key + "-" + str(i)
                reward = int(success)
                trial = batch / "trials" / sid
                write(trial/"result.json", dict(id=sid, task_name=key, task_checksum=key, reward_key="reward",
                      verifier_rewards={"reward":reward}, agent_info={"name":"pi","version":get("--agent-version")}))
                write(trial/"trajectory.json", {"steps":[{"source":"user","message":prompt},
                      {"source":"agent","message":"private response","tool_calls":[{"name":"read"}]}]})
                records.append(dict(dataset=cmd[2], task_id=key, task_checksum=key, trial_id=sid, runner="harbor",
                              trajectory=f"trials/{sid}/trajectory.json", result=f"trials/{sid}/result.json", status="scored",
                              model_route=get("--model"), harness="pi", harness_version=get("--agent-version"),
                              reward=reward, verifier_rewards={"reward":reward}))
        (batch/"episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
        return SimpleNamespace(returncode=0)

    def evaluate(self, group, execute=True, extra=()):
        args = ["--group",group,"--framework",self.runner,"--pi-version","1.0.1",
                "--weights",("b" if group=="post" else "a")*64, *extra]
        plan = self.cli("eval", *args)
        if execute:
            return self.cli("eval", *args, "--execute","--approved-digest",plan["approval"])
        return plan

    def learn(self):
        self.evaluate("baseline")
        opts = ["--teacher","supervisor"]
        self.assertEqual(self.cli("reflect",*opts)["action"],"NEED_STUDENT")
        self.assertEqual(self.cli("reflect",*opts,"--student-reply",self.base/"agent.json")["action"],"NEED_TEACHER")
        result = self.cli("reflect",*opts,"--teacher-reply",self.base/"teacher.json")
        self.assertEqual(result["action"], "REPLAY")
        self.assertEqual(result["target"],"experiment")
        return self.evaluate("fast")

    def test_offline_to_replay_to_sft_then_remove_target_hint(self):
        self.assertEqual(self.initial["sessions"], 48)
        self.assertEqual(self.learn()["sessions"], 144)
        self.assertFalse(ops_memory.recall(self.store,"ops-1"))
        with self.assertRaises(SystemExit):
            self.cli("distill")
        receipt = self.cli("promote")
        self.assertEqual(receipt["action"],"ACCEPT_PRIVATE_MEMORY")
        args = ["--execute","--approved-digest",receipt["approval"]]
        self.assertEqual(self.cli("promote",*args),self.cli("promote",*args))
        self.assertEqual(len(ops_memory.recall(self.store,"ops-1")),1)
        self.assertEqual(ops_memory.recall(self.store,"ops-2"),[])
        self.assertEqual(self.cli("distill","--min-memories","4")["action"],"ACCUMULATE")
        self.assertEqual(self.cli("distill","--pairs","3","--guided")["action"],"NEED_GENERATOR")
        fake = self.base / "generated.json"
        signals = ["watchdog","checkpoint","watchdog"]
        write(fake, {"signals":signals, "bounds":[[100,101,99],[90,90,91],[120,119,123]]})
        with self.assertRaises(SystemExit):
            self.cli("distill","--pairs","3","--generator-reply",fake)
        write(fake, {"signals":signals, "bounds":[[100,99,102],[90,90,91],[120,119,123]]})
        self.assertEqual(self.cli("distill","--pairs","3","--generator-reply",fake)["count"],11)
        data = self.root/"post/data"
        self.assertNotIn("采集器正常不能证明", (data/"sft.jsonl").read_text())
        self.assertEqual(sum(x["origin"]=="teacher-guided" for x in read(data/"index.json")), 6)
        answers = [json.loads(json.loads(r)["messages"][1]["content"])
                   for r in (data/"sft.jsonl").read_text().splitlines()[-6:]]
        self.assertEqual({a["decision"] for a in answers if a["evidence"] == "bytes_now"},
                         {"observe","inspect"})
        out = self.base / "trained"
        launcher = self.base / "llamafactory-cli"
        launcher.write_text("fixture")
        def train(argv, **kw):
            directory = out/"adapter"
            write(directory/"adapter_config.json", dict(peft_type="LORA", r=8))
            header = json.dumps({"lora_A":{"data_offsets":[0,2],"dtype":"F16","shape":[1]}}).encode()
            (directory/"adapter_model.safetensors").write_bytes(len(header).to_bytes(8,"little")+header+b"00")
            return SimpleNamespace(returncode=0)
        with patch("shutil.which", return_value=str(launcher)), patch("subprocess.run", side_effect=train):
            opts = [str(data),"--output",str(out),"--revision","c"*40]
            with redirect_stdout(io.StringIO()) as buf:
                ops_sft.main(opts)
            plan = json.loads(buf.getvalue())
            with redirect_stdout(io.StringIO()):
                ops_sft.main([*opts,"--execute","--approved-digest",plan["plan_digest"]])
        trained = read(out/"receipt.json")
        with self.assertRaises(SystemExit):
            self.evaluate("post",extra=["--training-run",str(out)])
        with self.assertRaises(SystemExit):
            self.evaluate("post",extra=["--training-run",str(out),"--weights",trained["adapter_sha256"],
                                        "--concurrent","4"])
        self.evaluate("post",extra=["--training-run",str(out),"--weights",trained["adapter_sha256"]])
        report = self.cli("check")
        self.assertEqual(report["action"], "REVIEW_ON_BLIND")
        self.assertFalse(report["memory_retired"])
        self.assertEqual(self.calls.call_count,6)
        (out/"adapter"/"adapter_model.safetensors").write_bytes(b"modified")
        with self.assertRaises(SystemExit):
            self.evaluate("post",False,["--training-run",str(out),"--weights",trained["adapter_sha256"]])

    def test_preview_native_and_gateway_mutually_exclusive_and_budget(self):
        native = self.evaluate("baseline", False)["commands"][0]
        capture = self.evaluate("baseline",False,["--gateway-capture","--concurrent","3"])["commands"][0]
        self.assertIn("--api-format",native)
        self.assertNotIn("--api-format",capture)
        self.assertIn("--gateway-capture",capture)
        self.assertEqual(capture[capture.index("--concurrent")+1],"3")
        self.assertIn("--plan",capture)
        self.calls.assert_not_called()
        with self.assertRaises(SystemExit):
            self.evaluate("baseline",False,["--concurrent","0"])
        with self.assertRaises(SystemExit):
            self.cli("reflect","--teacher","t",owner="other")

    def test_no_transfer_no_update_and_no_training(self):
        self.stop_gain = True
        self.learn()
        self.assertEqual(self.cli("promote")["action"],"HOLD_NO_GAIN")
        with self.assertRaises(SystemExit):
            self.cli("distill","--pairs","2")
        self.assertFalse(ops_memory.recall(self.store,"ops-1"))

    def test_regression_or_missing_transfer_coverage_blocks_admission(self):
        def scores(rate, other):
            return {"cells":{"experiment":{"pair_rate":rate,"families":2},
                             "storage":{"pair_rate":other,"families":2}}}
        runs = dict(baseline=scores(0,1), replay=scores(1,1), control=scores(0,1), transfer=scores(1,0))
        self.assertEqual(ops_grid.advance(runs,"experiment"),"HOLD_REGRESSION")
        for phase in ("control", "transfer"):
            del runs[phase]["cells"]["storage"]
        with self.assertRaisesRegex(ValueError, "coverage"):
            ops_grid.advance(runs,"experiment")

    def test_guided_batch_only_includes_approved_same_cell_experience(self):
        prior = [
            dict(cell="experiment", text="历史进度经验", source_id="supervised-"+"a"*64),
            dict(cell="storage", text="其他格", source_id="supervised-"+"b"*64),
            dict(cell="experiment", text="个人笔记", source_id="coforge/ws/manual"),
        ]
        ops_memory.remember(self.store,"ops-1",prior)
        self.root = self.base/"second"
        result = self.cli("init","--sources",self.sources,"--memory",self.store,"--run-id","second")
        self.assertEqual(result["memory_count"],3)
        # The baseline already has private context. Only the new intervention changes the score.
        self.evaluate("baseline",False)
        self.learn()
        approval = self.cli("promote")["approval"]
        self.cli("promote","--execute","--approved-digest",approval)
        common = ("--guided","--pairs","2")
        self.assertEqual(self.cli("distill",*common,"--min-memories","3")["action"],"ACCUMULATE")
        self.assertEqual(self.cli("distill",*common,"--experience-count","2")["action"],"NEED_GENERATOR")
        request = read(self.root/"synthesis/teacher.request.json")
        experiences = json.loads(request["messages"][1]["content"])["experiences"]
        self.assertEqual(experiences,["历史进度经验",read(self.base/"teacher.json")["note"]])

    def test_cannot_reuse_a_trace_or_rewrite_the_baseline(self):
        self.learn()
        file = next((self.root/"baseline/control/batches").rglob("episodes.jsonl"))
        before = file.read_bytes()
        rows = [json.loads(s) for s in before.splitlines()]
        rows[0]["trajectory"] = rows[1]["trajectory"]
        file.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "mismatched trial"):
            ops_grid.report(self.root/"baseline", self.initial["plans"]["baseline"])
        file.write_bytes(before)
        trace = file.parent / rows[1]["trajectory"]
        changed = read(trace)
        changed["steps"][1]["message"] = "edited after review"
        write(trace, changed)
        with self.assertRaises(SystemExit):
            self.cli("promote")

    def test_requires_real_prompt_and_frozen_inputs(self):
        self.learn()
        file = next((self.root/"fast/transfer/control/batches").rglob("trajectory.json"))
        write(file, {"steps":[{"source":"user","message":"no instruction"}]})
        with self.assertRaises(SystemExit):
            self.cli("promote")
        with self.assertRaises(SystemExit):
            self.evaluate("fast")
        self.assertEqual(self.calls.call_count,4)
        (self.sources/"train.json").write_text("[]")
        with self.assertRaises(SystemExit):
            self.evaluate("baseline", False)

    def test_teacher_veto_and_no_automatic_respend(self):
        self.evaluate("baseline")
        self.evaluate("baseline")
        self.calls.assert_called_once()
        with patch("coforge_evolve.ops_teacher._ask",side_effect=[
                read(self.base/"agent.json"), {"approve":False,"reason":"工具故障","note":""}]) as ask:
            for _ in range(2):
                result = self.cli("reflect","--online","--teacher","expert")
                self.assertEqual(result["action"],"HOLD_TEACHER")
            self.assertEqual(ask.call_count,2)
        self.assertFalse((self.root/"fast").exists())
        self.assertNotIn("private response",(self.root/"reflection/teacher.request.json").read_text())

    def test_cannot_swap_unverified_note_after_replay(self):
        self.learn()
        path = self.root / "fast/manifest.json"
        record = read(path)
        record["note"]["text"] = "该经验没有经过复测"
        record["note_digest"] = digest(record["note"])
        write(path, record)
        with self.assertRaises(SystemExit):
            self.cli("promote")
        self.assertEqual(ops_memory.recall(self.store, "ops-1"), [])

    def test_gateway_change_or_unexpected_revision_invalidates_approval(self):
        approval = self.evaluate("baseline",False)["approval"]
        with patch.dict(os.environ,OPENAI_BASE_URL="http://127.0.0.1:8224/v1"):
            self.assertNotEqual(approval,self.evaluate("baseline",False)["approval"])
        self.evaluate("baseline",extra=["--model","openai/Qwen/Qwen3.5-9B"])
        self.cli("reflect","--teacher","expert")
        self.assertEqual(read(self.root/"reflection/student.request.json")["model"],"Qwen/Qwen3.5-9B")
