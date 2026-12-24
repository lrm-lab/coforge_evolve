import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from coforge_evolve import coforge


class CoForgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.goal = "超时后确认是否提交，不重复写入"
        self.args = (self.goal, "round1", "#lab", "abcd1234", self.directory)
        self.tasks = coforge.build_tasks(*self.args[:2])

    @patch("coforge_evolve.coforge.subprocess.run")
    def test_default_export_offline(self, run):
        out = io.StringIO()
        with patch("sys.argv", ["cli", "--goal", self.goal, "--run-id", "round1"]), redirect_stdout(out):
            coforge.main()
        run.assert_not_called()
        self.assertEqual(json.loads(out.getvalue()), self.tasks)
        self.assertEqual([t["role"] for t in self.tasks],
                         ["Master", "Diagnosis", "Generator", "Verifier", "Runner"])
        self.assertEqual([t["depends_on"] for t in self.tasks],
                         [[], [], ["Diagnosis"], ["Generator"], ["Verifier"]])

    @patch("coforge_evolve.coforge.subprocess.run")
    def test_project_reuses_reviewed_cards(self, run):
        (self.directory/"project.json").write_text(json.dumps({"goal": self.goal, "run_id":"round1"}))
        (self.directory/"tasks.json").write_text(json.dumps(self.tasks))
        out = io.StringIO()
        with patch("sys.argv", ["cli", "--project", str(self.directory)]), redirect_stdout(out):
            coforge.main()
        self.assertEqual(json.loads(out.getvalue()), self.tasks)
        run.assert_not_called()

    @patch("coforge_evolve.coforge.subprocess.run")
    def test_backlog_graph_and_receipts(self, run):
        owners = {t["role"]: "@" + t["role"].lower() for t in self.tasks}
        returns = [[]] + [[{"number": i, "title": t["title"], "status": "backlog"}]
                          for i, t in enumerate(self.tasks, 20)]
        run.side_effect = [subprocess.CompletedProcess([], 0, json.dumps({"tasks": rows}))
                           for rows in returns]
        numbers = coforge.create_backlog(*self.args, owners)
        self.assertEqual(numbers["Runner"], 24)
        self.assertEqual(run.call_args_list[0].args[0],
                         ["coforge", "task", "list", "--target", "#lab", "--status", "all", "--json"])
        for i, call in enumerate(run.call_args_list[1:]):
            cmd, = call.args
            self.assertEqual(cmd[:3], ["coforge", "task", "create"])
            self.assertEqual(cmd[cmd.index("--message-id")+1], "abcd1234")
            self.assertEqual(cmd[cmd.index("--status")+1], "backlog")
            self.assertEqual(cmd[cmd.index("--assignee")+1], owners[self.tasks[i]["role"]])
            self.assertNotIn("--anyway", cmd)
            self.assertFalse(call.kwargs.get("shell"))
            self.assertEqual("--alongside" in cmd, i > 0)
            if i:
                self.assertEqual(cmd[cmd.index("--parent")+1], "20")
            if i > 1:
                self.assertEqual(cmd[cmd.index("--blocked-by")+1], str(19+i))
            else:
                self.assertNotIn("--blocked-by", cmd)
        with self.assertRaises(FileExistsError):
            coforge.create_backlog(*self.args)
        self.assertEqual(run.call_count, 6)
        self.assertNotIn(self.goal, (self.directory/"round1.jsonl").read_text())

    @patch("coforge_evolve.coforge.subprocess.run")
    def test_no_remote_calls_for_invalid_input(self, run):
        for goal, run_id in [("", "demo"), (self.goal, "../escape"), ("x\x00y", "demo")]:
            with self.assertRaises(ValueError):
                coforge.build_tasks(goal, run_id)
        for target, message in [("@peer", "abcd"), ("#lab", "--anyway")]:
            with self.assertRaises(ValueError):
                coforge.create_backlog(self.goal, "round1", target, message, self.directory)
        owners = {t["role"]: "@same" for t in self.tasks}
        with self.assertRaises(ValueError):
            coforge.create_backlog(*self.args, owners)
        run.assert_not_called()

    @patch("coforge_evolve.coforge.subprocess.run")
    def test_ambiguous_creation_never_retried(self, run):
        run.side_effect = [subprocess.CompletedProcess([], 0, '{"tasks":[]}'),
                           subprocess.TimeoutExpired(["coforge", "private"], 45)]
        with self.assertRaises(RuntimeError) as error:
            coforge.create_backlog(*self.args)
        self.assertNotIn("private", str(error.exception))
        with self.assertRaises(FileExistsError):
            coforge.create_backlog(*self.args)
        self.assertEqual(run.call_count, 2)

    @patch("coforge_evolve.coforge.subprocess.run")
    def test_board_duplicate_stops_before_create(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, json.dumps({"tasks": self.tasks}))
        with self.assertRaises(RuntimeError):
            coforge.create_backlog(*self.args)
        self.assertEqual(run.call_count, 1)

    @patch("coforge_evolve.coforge.subprocess.run")
    def test_refused_or_inconsistent_response_halts_children(self, run):
        for i, payload in enumerate([{"state": "held"}, {"state": "duplicate"},
                                     {"tasks": [{"title": "other", "number": 7}]}, {}]):
            run.side_effect = [subprocess.CompletedProcess([], 0, '{"tasks":[]}'),
                               subprocess.CompletedProcess([], 0, json.dumps(payload))]
            with self.assertRaises(RuntimeError):
                coforge.create_backlog(*self.args[:4], self.directory / str(i))
            self.assertEqual(run.call_count, (i+1)*2)
