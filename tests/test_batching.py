"""Check single-GPU batch overrides without loading any models or training packages."""

import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from toolforge import experiment
from toolforge.report import training
from toolforge.train import batch_settings, smoke_records


class BatchingTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "mode": "lora",
            "train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "group_by_length": True,
        }

    def test_full_runs_preserve_optimizer_batch_and_update_count(self):
        for size in (1, 2, 4, 8, 16):
            with self.subTest(size=size):
                plan = batch_settings(self.config, size)
                self.assertEqual(plan["train_batch_size"], size)
                self.assertEqual(plan["group_by_length"], size > 1)
                effective = size * plan["gradient_accumulation_steps"]
                self.assertEqual(effective, 16)
                self.assertEqual(2000 // effective, 125)
        self.assertEqual(batch_settings(self.config), batch_settings(self.config, 1))
        custom = dict(self.config, train_batch_size=3, gradient_accumulation_steps=8, group_by_length=False)
        self.assertEqual(batch_settings(custom, 4), {
            "train_batch_size": 4, "gradient_accumulation_steps": 6, "group_by_length": False,
        })

    def test_reject_invalid_batch_before_running_baseline(self):
        for size in (0, -1, 3, 32):
            with self.subTest(size=size), self.assertRaises(ValueError):
                batch_settings(self.config, size)
        config = {"sft": self.config, "inference": {"shots": [0, 3]}}
        with patch.object(experiment, "load_config", return_value=config), \
                patch.object(sys, "argv", ["experiment", "run", "--micro-batch-size", "3"]), \
                patch("subprocess.run") as child, redirect_stderr(io.StringIO()) as output, \
                self.assertRaises(SystemExit):
            experiment.main()
        child.assert_not_called()
        self.assertIn("must divide", output.getvalue())

    def test_smoke_covers_longest_complete_batches(self):
        records = [{"input_ids": list(range(n))} for n in [1, 7, 2, 5, 4, 8, 6, 3]]
        self.assertEqual(smoke_records(iter(records), 1), records[:4])
        self.assertEqual(batch_settings(self.config, 2, smoke=True)["gradient_accumulation_steps"], 1)
        rows = smoke_records(iter(records), 2)
        self.assertEqual([len(r["input_ids"]) for r in rows], [8, 7, 6, 5])
        with self.assertRaises(ValueError):
            smoke_records(iter(records), 8)

    def test_report_includes_throughput_and_peak_memory(self):
        html = training({
            "history": [],
            "train": {"train_samples_per_second": 8.6, "train_runtime": 232.6},
            "performance": {"gpu": "NVIDIA L4", "peak_allocated_gib": 12, "peak_reserved_gib": 14,
                            "micro_batch_size": 2, "gradient_accumulation_steps": 8,
                            "effective_batch_size": 16},
        })
        for expected in ("8.60 条/秒", "2 × 8 = 16", "12.00 GiB", "14.00 GiB", "NVIDIA L4"):
            self.assertIn(expected, html)
