"""OpenEnv contracts run offline. Optional test loads actual TRL + OpenEnv without a server."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from coforge_evolve import spark_data, spark_grpo as rl
from coforge_evolve.domains import digest
from coforge_evolve.pack import write


class SparkGrpoTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        spark_data._render(self.root, {"target": "storage"}, {"dev": [], "transfer": []}, 1)
        split = self.root / "control/harbor/train"
        self.model = self.root / "model"
        self.model.mkdir()
        self.args = (self.model, split, "http://env:8200", "http://inference:8000")
        self.cfg = rl.recipe(*self.args)
        self.server = dict(model_config=dict(model=str(self.model), dtype="torch.bfloat16",
                                            max_model_len=16384, logprobs_mode="processed_logprobs"),
                           parallel_config=dict(data_parallel_size=1), lora_config=dict(max_loras=3, max_lora_rank=8))
        self.rows = [SimpleNamespace(index=i, task_id=str(t), task_name=t.name, dataset=str(split),
                                    instruction=(t / "instruction.md").read_text().strip())
                     for i, t in enumerate(sorted(split.iterdir()))]
        self.env = Mock()
        self.env.num_tasks.return_value = 2
        self.env.get_task_range.return_value = self.rows

    def test_offline_plan_and_worker_binding(self):
        for kwargs in (dict(generations=1), dict(steps=0), dict(concurrent=0), dict(rank=True)):
            with self.assertRaises(ValueError):
                rl.recipe(*self.args, **kwargs)
        with self.assertRaises(ValueError):
            rl.recipe(*self.args[:3], "https://user:abcd@inference:8000/v1")
        binding = {"recipe": self.cfg}
        write(self.root / "recipe.json", self.cfg)
        write(self.root / "intent.json", dict(binding=binding, plan_digest=digest(binding)))
        self.assertEqual(rl._validate(self.root), self.cfg)
        write(Path(self.rows[0].task_id) / "tests/key.json", {"another": "answer"})
        with self.assertRaisesRegex(ValueError, "changed"):
            rl._validate(self.root)

    def test_reject_mismatched_catalog_and_model(self):
        rl._check_engine(self.cfg, self.server)
        for other in (dict(lora_config=None), dict(parallel_config={"data_parallel_size": 2}),
                      dict(model_config=dict(self.server["model_config"], model="other"))):
            with self.assertRaises(ValueError):
                rl._check_engine(self.cfg, {**self.server, **other})
        self.rows.reverse()
        with self.assertRaisesRegex(ValueError, "OpenEnv task"):
            rl._tasks(self.env, self.cfg)

    def test_ambiguous_pair_goes_to_both_indices_and_caps_spend(self):
        self.assertEqual(self.rows[0].instruction, self.rows[1].instruction)
        tasks = rl._tasks(self.env, self.cfg)
        cfg = dict(self.cfg, max_rollouts=2)
        factory = rl.IndexedSessions(cfg, tasks, sampling={"temperature": 1})
        factory.model = "trl-policy-v1"

        class Stub:
            def __init__(self, **options):
                self.options = options

            def fetch_training_trace(self):
                return "trace"

        modules = {"harbor_env.harness": SimpleNamespace(HarborSession=Stub),
                   "openenv.harbor.client": SimpleNamespace(HarborEnv=Mock())}
        with patch.dict(sys.modules, modules):
            for i, row in enumerate(self.rows):
                session = factory.create([{"role": "user", "content": row.task_name}])
                self.assertEqual(session.options["model"], factory.model)
                self.assertEqual(session.options["task_index"], i)
                self.assertEqual(session.options["purpose"], "train")
                self.assertEqual(session.options["instruction"], row.instruction)
                session.result = SimpleNamespace(**vars(row), harness="pi", sandbox="docker", ok=True,
                                                 trainable=True, reward=0.0, n_trainable_tokens=5)
                self.assertEqual(session.fetch_training_trace(), "trace")
                session.result.reward = None
                with self.assertRaises(ValueError):
                    session.fetch_training_trace()
            with self.assertRaisesRegex(ValueError, "budget"):
                factory.create([{"role": "user", "content": self.rows[0].task_name}])

    def test_no_candidate_for_noop_or_flat_rewards(self):
        row = {"step": 2, "batch/trained_tokens_per_step": 40, "reward_group_std": 0.5}
        state = SimpleNamespace(log_history=[row], global_step=2)
        self.assertEqual(rl._metrics("a", "b", 1, state, 0.0, 2)["start_step"], 1)
        for last, start, loss in (("a", 1, 0), ("b", 2, 0), ("b", 1, float("nan"))):
            with self.assertRaises(ValueError):
                rl._metrics("a", last, start, state, loss, 2)
        row["reward_group_std"] = 0
        with self.assertRaises(ValueError):
            rl._metrics("a", "b", 1, state, 0, 2)

    @unittest.skipUnless(os.getenv("EVOLVE_TEST_GRPO") == "1", "optional CPU API integration")
    def test_real_openenv_sessions_and_trl_construction(self):
        """No network, GPU or fake scores. Replace only the vLLM probe and CUDA throughput lookup."""
        import torch
        from harbor_env.harness import HarborSession
        from openenv.harbor.models import HarborTaskRef
        from openenv.harbor.tasks import HarborTaskProvider
        from trl.trainer.async_grpo_trainer import AsyncVLLMClient, TREE_ATTENTION
        from tests.test_spark_sft import _tiny_snapshot

        split = self.cfg["split"]
        provider = HarborTaskProvider([split])
        self.env.num_tasks.side_effect = provider.num_tasks
        self.env.get_task_range.side_effect = lambda *a: [
            HarborTaskRef.model_validate(x) for x in provider.get_task_range(*a)]
        tasks = rl._tasks(self.env, self.cfg)
        sessions = rl.IndexedSessions(self.cfg, tasks, sampling={"temperature": 1})
        for name, (index, text) in tasks.items():
            session = sessions.create([{"role": "user", "content": name}])
            try:
                self.assertIsInstance(session, HarborSession)
                self.assertEqual(session.initial_messages()[0]["content"], text)
                self.assertEqual(session._task_index, index)
            finally:
                session.close()

        self.enterContext(patch("trl.trainer.async_grpo_trainer.get_peak_flops_per_device", return_value=None))
        self.enterContext(patch.object(AsyncVLLMClient, "wait_for_server_ready"))
        self.enterContext(patch.object(AsyncVLLMClient, "get_server_info", return_value=self.server))
        for moe in (False, True):
            model = self.root / f"model-{moe}"
            _tiny_snapshot(model, moe)
            parent = None
            for stage in ("cold", "warm"):
                cfg = rl.recipe(model, *self.args[1:], adapter=parent)
                output = self.root / f"{stage}-{moe}"
                trainer, _ = rl._trainer(output, cfg, tasks, cpu=True)
                self.assertTrue(trainer._lora_sync)
                self.assertEqual(trainer.model.config._attn_implementation, TREE_ATTENTION)
                if parent:
                    self.assertEqual(rl._fingerprint(trainer.model), expected)
                else:
                    # A recognizable, non-initial adapter verifies that warm start loaded its weights.
                    with torch.no_grad():
                        for parameter in trainer.model.parameters():
                            if parameter.requires_grad:
                                parameter.fill_(0.03)
                    expected = rl._fingerprint(trainer.model)
                    parent = output / "adapter"
                    trainer.model.save_pretrained(parent, save_embedding_layers=False)
