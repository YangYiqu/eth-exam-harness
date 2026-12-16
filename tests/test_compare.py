import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from code_harness.compare import ARMS, arm_config, run
from code_harness.matrix_prepare import load, save

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "run"
        self.q = EXAMPLES / "question.graph-feedback.json"
        self.cfg = load(EXAMPLES / "config.graph.multi-agent.json")
        self.cfg["provider"]["model"] = "test"
        env = patch.dict(os.environ, {"SWISSAI_API_KEY": "fixture", "TAVILY_API_KEY": "fixture"})
        env.start()
        self.addCleanup(env.stop)

    def test_conditions_are_independent(self):
        flags = []
        for arm in ARMS:
            c = arm_config(self.cfg, arm)
            flags.append((bool(c["budgets"]["code"]), c["web"]["enabled"], c["multi_agent"]["enabled"]))
        self.assertEqual(flags, [(False, False, False), (True, False, False),
                                 (True, True, False), (True, True, True)])
        self.assertTrue(self.cfg["multi_agent"]["enabled"])

    def test_direct_exports_only_final_answers(self):
        with patch("code_harness.graph_feedback.StructuredModel.answer", return_value="Sample answer"), \
             patch("code_harness.multi_agent.consult_agents") as agents, \
             patch("code_harness.matrix.RecordedWeb") as web, \
             patch("code_harness.matrix.RecordedExecutor") as code:
            self.assertEqual(run([self.q], self.cfg, self.root, ["direct"], 1), 0)
            for tool in (web, code, agents):
                tool.assert_not_called()
        self.assertEqual(load(self.root / "exports/submission-1.json"),
                         {"answers": {"synthetic-ordering": "Sample answer"}})

    def test_failed_attempt_is_recorded_and_not_exported(self):
        with patch("code_harness.compare.work_solver", side_effect=TimeoutError()):
            self.assertEqual(run([self.q], self.cfg, self.root, ARMS, 2), 2)
        self.assertEqual(len(load(self.root / "summary.json")), 4)
        for i in range(1,5):
            self.assertEqual(load(self.root / "exports" / f"submission-{i}.json"), {"answers": {}})

    def test_dry_run_never_contacts_providers_or_writes(self):
        with patch("code_harness.compare.work_solver") as solve:
            self.assertEqual(run([self.q], self.cfg, self.root, ARMS, 1, True), 0)
            solve.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_rejects_duplicate_ids_and_image_escape(self):
        with self.assertRaises(ValueError):
            run([self.q, self.q], self.cfg, self.root, ARMS, 1, True)
        q = self.root.parent / "bad.json"
        save(q, {"id": "q", "images": ["../example.png"]})
        with self.assertRaises(ValueError):
            run([q], self.cfg, self.root, ARMS, 1, True)

    def test_rejects_grading_data_and_existing_output(self):
        with self.assertRaises(ValueError):
            run([self.q], dict(self.cfg, grader={}), self.root, ARMS, 1, True)
        self.root.mkdir()
        with self.assertRaises(FileExistsError):
            run([self.q], self.cfg, self.root, ARMS, 1)
