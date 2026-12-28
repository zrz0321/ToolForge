"""Terminal and report checks without a local Transformers or GPU installation."""

import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

from toolforge import report
from toolforge.common import write_json
from toolforge.progress import Progress
from toolforge.train import training_progress


class ProgressTests(unittest.TestCase):
    def test_training_and_validation_progress_follow_trainer_events(self):
        out = io.StringIO()
        out.isatty = lambda: True
        state = SimpleNamespace(is_world_process_zero=True, global_step=0, max_steps=2)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(TrainerCallback=object)}):
            callback = training_progress(4)
        with redirect_stderr(out), patch.dict(os.environ, {"COLUMNS": "80"}):
            callback.on_train_begin(None, state, None)
            state.global_step = 1
            logs = {"loss": 1.125, "learning_rate": 0.0001}
            callback.on_step_end(None, state, None)
            callback.on_log(None, state, None, logs=logs)
            state.global_step = 2
            callback.on_step_end(None, state, None)
            callback.on_epoch_end(None, state, None)
            for _ in range(3):
                callback.on_prediction_step(None, state, None, eval_dataloader=range(3))
            callback.on_evaluate(None, state, None, metrics={"eval_loss": 0.88})
        text = out.getvalue()
        self.assertIn("50% 1/2", text)
        self.assertIn("100% 2/2", text)
        self.assertIn("loss 1.1250 lr 0.0001", text)
        self.assertIn("Valid", text)
        self.assertIn("100% 3/3", text)
        self.assertIn("loss 0.8800", text)
        self.assertNotIn("\x1b", text)
        self.assertLessEqual(max(map(len, text.splitlines())), 79)
        self.assertEqual(logs, {"loss": 1.125, "learning_rate": 0.0001})

    def test_unlogged_steps_multiple_epochs_and_redirected_output(self):
        out = io.StringIO()
        state = SimpleNamespace(is_world_process_zero=True, global_step=0, max_steps=2)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(TrainerCallback=object)}):
            callback = training_progress(1)
        with redirect_stderr(out):
            callback.on_train_begin(None, state, None)
            for i in (1, 2):
                state.global_step = i
                callback.on_step_end(None, state, None)
                callback.on_epoch_end(None, state, None)
                callback.on_prediction_step(None, state, None)
                callback.on_evaluate(None, state, None, metrics={"eval_loss": 1 / i})
        self.assertNotIn("\r", out.getvalue())
        self.assertEqual(out.getvalue().count("100% 1/1"), 2)
        self.assertEqual(out.getvalue().count("100% 2/2"), 1)
        self.assertIn("50% 1/2", out.getvalue())

    def test_batch_rate_and_eta(self):
        out = io.StringIO()
        with redirect_stderr(out), patch("time.monotonic", side_effect=[0, 0, 10, 20]):
            progress = Progress("Eval", 100, "ex")
            progress.update(50, "split 50/75 EM 26.0%")
            progress.update(50, finished=True)
        self.assertIn("50% 50/100 5.0 ex/s ETA 00:10 split 50/75 EM 26.0%", out.getvalue())
        self.assertIn("100% 100/100", out.getvalue())

    def test_resume_eta_only_counts_new_updates(self):
        out = io.StringIO()
        with redirect_stderr(out), patch("time.monotonic", side_effect=[0, 0, 10]):
            progress = Progress("Train", 200, "step", initial=100)
            progress.update(10)
        self.assertIn("50% 100/200", out.getvalue())
        self.assertIn("55% 110/200 1.0 step/s ETA 01:30", out.getvalue())


class ReportTests(unittest.TestCase):
    def test_regenerate_training_report_from_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "My Drive"
            path = drive / "runs/smoke"
            path.mkdir(parents=True)
            history = [
                {"step": 1, "loss": 1.0, "learning_rate": 0.0002},
                {"step": 2, "loss": 0.85, "learning_rate": 0.0001},
                {"step": 2, "eval_loss": 0.9},
            ]
            write_json(path / "metrics.json", {"history": history})
            env = dict(os.environ, TOOLFORGE_RUNS=str(Path(tmp) / "local"), TOOLFORGE_DRIVE=str(drive))
            subprocess.run([sys.executable, "-B", "-m", "toolforge.report", "smoke"],
                           check=True, capture_output=True, env=env)
            html = (path / "report.html").read_text()
            charts = re.findall(r"<svg .*?</svg>", html)
            self.assertEqual(len(charts), 2)
            self.assertEqual(len(ElementTree.fromstring(charts[0]).findall("circle")), 3)
            self.assertIn("验证 · step 2 · 0.9", html)
            self.assertIn("学习率 · step 1 · 0.0002", html)
            self.assertNotIn("<script", html)

    def test_evaluation_percentages_and_escaped_labels(self):
        html = report.evaluation({
            "results": {"<test>": {"exact_match": 0.2, "format_valid": 0.9, "count": 20}},
            "delta": {"<test>": {"exact_match": -0.125}},
        })
        self.assertIn("&lt;test&gt;", html)
        for value in ("32.50%", "20.00%", "90.00%", "-12.50"):
            self.assertIn(value, html)
