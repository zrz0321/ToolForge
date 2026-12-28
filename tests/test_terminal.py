"""Exercise the terminal workflow with temporary local and Drive directories."""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from toolforge import common, experiment


class TerminalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "local"
        self.drive = self.root / "MyDrive" / "ToolForge"
        self.drive.parent.mkdir()
        paths = patch.multiple(common, RUNS=self.runs, DRIVE=self.drive)
        paths.start()
        self.addCleanup(paths.stop)

    def test_smoke_runs_three_processes_and_reports_difference(self):
        calls = []

        def stage(args, check):
            self.assertTrue(check)
            name = args[args.index("--name") + 1]
            calls.append((args[3], name, args))
            path = self.runs / name
            path.mkdir(parents=True)
            if args[3] == "toolforge.train":
                (path / "export").mkdir()
            else:
                value = 0.75 if "--baseline" in args else 0.25
                results = {"id_test_0shot": {"exact_match": value}}
                if "--baseline" not in args:
                    results["id_test_3shot"] = {"exact_match": 0.5}
                common.write_json(path / "summary.json", {
                    "results": results,
                    "delta": {"id_test_0shot": {"exact_match": value - 0.25}},
                })
            common.finish_run(path)

        output = io.StringIO()
        argv = ["experiment", "run", "--name", "demo", "--smoke", "--config", "toy.yaml",
                "--micro-batch-size", "2"]
        with patch.object(sys, "argv", argv), patch.object(experiment, "load_config", return_value={
            "inference": {"shots": [0, 3]},
            "sft": {"mode": "lora", "train_batch_size": 1, "gradient_accumulation_steps": 16},
        }), patch.object(subprocess, "run", side_effect=stage), redirect_stdout(output):
            experiment.main()
        self.assertEqual([(cmd, name) for cmd, name, _ in calls], [
            ("toolforge.evaluate", "demo-smoke-base"),
            ("toolforge.train", "demo-smoke-lora"),
            ("toolforge.evaluate", "demo-smoke-lora-eval"),
        ])
        for _, name, args in calls:
            self.assertIn("toy.yaml", args)
            self.assertTrue((self.drive / "runs" / name / "_SUCCESS").is_file())
        self.assertIn("--smoke", calls[1][2])
        train_args = calls[1][2]
        self.assertEqual(train_args[train_args.index("--micro-batch-size") + 1], "2")
        for index in (0, 2):
            args = calls[index][2]
            self.assertNotIn("--micro-batch-size", args)
            self.assertEqual(args[args.index("--limit") + 1], "2")
        self.assertIn(self.runs / "demo-smoke-base", calls[2][2])
        self.assertIn(self.runs / "demo-smoke-lora/export", calls[2][2])
        self.assertIn("+50.00", output.getvalue())
        self.assertNotIn("id_test_3shot", output.getvalue())

    def test_missing_zero_shot_baseline_stops_before_training(self):
        config = {"sft": {"mode": "lora"}, "inference": {"shots": [3]}}
        with patch.object(sys, "argv", ["experiment", "run"]), \
                patch.object(experiment, "load_config", return_value=config), \
                patch.object(subprocess, "run") as run, patch.object(sys, "stderr", io.StringIO()) as error:
            with self.assertRaises(SystemExit):
                experiment.main()
            self.assertIn("inference.shots", error.getvalue())
            run.assert_not_called()

    def test_prepared_data_and_warm_start_are_only_passed_to_training(self):
        data = self.drive / "runs" / "step4-10k"
        data.mkdir(parents=True)
        (data / "_SUCCESS").touch()
        (data / "training_manifest.json").write_text("{}")
        config = {"sft": {"mode": "lora"}, "inference": {"shots": [0]}}
        argv = ["experiment", "run", "--name", "pilot", "--train-data", data.name, "--warm-start"]
        with patch.object(sys, "argv", argv), patch.object(experiment, "load_config", return_value=config), \
                patch.object(subprocess, "run") as child, redirect_stdout(io.StringIO()), \
                patch.object(experiment, "read_json", return_value={"results": {}}):
            experiment.main()
        before, training, after = [c.args[0] for c in child.call_args_list]
        self.assertIn("--warm-start", training)
        self.assertEqual(training[training.index("--train-data") + 1], data.name)
        for cmd in (before, after):
            self.assertNotIn("--warm-start", cmd)
            self.assertNotIn("--train-data", cmd)

    def test_preflight_and_stage_failure_stop_pipeline(self):
        argv = ["experiment", "run", "--name", "demo", "--mode", "full"]
        failure = subprocess.CalledProcessError(3, "evaluate")
        config = {"sft": {}, "inference": {"shots": [0]}}
        with patch.object(sys, "argv", argv), patch.object(experiment, "load_config", return_value=config), \
                patch.object(subprocess, "run", side_effect=failure) as run:
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
                experiment.main()
            self.assertEqual(error.exception.code, 3)
            self.assertEqual(run.call_count, 1)
            self.assertNotIn("--limit", run.call_args.args[0])
            (self.drive / "runs/demo-full-eval").mkdir()
            with redirect_stdout(io.StringIO()), patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                experiment.main()
            self.assertEqual(run.call_count, 1)

    def test_retry_sync_preserves_local_export_and_never_overwrites(self):
        path = common.check_new_run("demo")
        (path / "export").mkdir(parents=True)
        (path / "export/model").write_text("weights")
        target = self.drive / "runs/demo"
        with self.assertRaises(ValueError):
            common.sync_run("demo")
        with patch("shutil.copytree", side_effect=OSError("Drive full")), redirect_stdout(io.StringIO()):
            with self.assertRaises(OSError):
                common.finish_run(path)
        self.assertFalse(target.exists())
        self.assertEqual((path / "export/model").read_text(), "weights")
        with patch.object(sys, "argv", ["experiment", "sync", "demo"]), redirect_stdout(io.StringIO()):
            experiment.main()
        self.assertEqual((target / "export/model").read_text(), "weights")
        with self.assertRaises(FileExistsError):
            common.sync_run("demo")
        with self.assertRaises(ValueError):
            common.sync_run("../demo")

    def test_unmounted_drive_is_not_created(self):
        with patch.object(common, "DRIVE", self.root / "unmounted/ToolForge"):
            with self.assertRaisesRegex(FileNotFoundError, "Mount Google Drive"):
                common.check_new_run("base")
        self.assertFalse((self.root / "unmounted").exists())
