"""Check single-GPU batch overrides without loading any models or training packages."""

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import MagicMock, call, patch

from toolforge import experiment
from toolforge.batch_probe import GIB, choose_batch, memory_target, probe_lora_batch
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

    def test_target_is_for_automatic_lora_only(self):
        self.assertIsNone(memory_target(self.config, "lora", None))
        self.config["lora"] = {"target_vram_gib": 20}
        self.assertEqual(memory_target(self.config, "lora", None), 20)
        self.assertIsNone(memory_target(self.config, "full", None))
        self.assertIsNone(memory_target(self.config, "lora", 1))
        self.config["lora"]["target_vram_gib"] = None
        self.assertIsNone(memory_target(self.config, "lora", None))
        for value in ("20", True, float("nan"), float("inf"), -1, 0):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "target_vram_gib"):
                self.config["lora"]["target_vram_gib"] = value
                memory_target(self.config, "lora", None)

        config = {"inference": {"shots": [0]}, "sft": self.config}
        with patch.object(experiment, "load_config", return_value=config), \
                patch.object(sys, "argv", ["experiment", "run"]), \
                patch("subprocess.run") as child, redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            experiment.main()
        child.assert_not_called()

    def test_probe_stops_near_target_and_preserves_batch(self):
        measure = MagicMock(side_effect=[14.4, 19.8])
        with redirect_stdout(io.StringIO()):
            size, trials = choose_batch(16, 2000, 20, 22.5, measure)
        self.assertEqual(measure.call_args_list, [call(1), call(2)])
        self.assertEqual(trials[-1], {"micro_batch_size": 2, "estimated_peak_gib": 19.8})
        self.assertEqual(batch_settings(self.config, size), {
            "train_batch_size": 2, "gradient_accumulation_steps": 8, "group_by_length": True,
        })

    def test_l4_allows_four_unless_over_budget_or_oom(self):
        for peak, expected in ((21.93, 4), (21.98, 2), (22.04, 2), (None, 2)):
            measure = MagicMock(side_effect=[8.36, 13.06, peak])
            with self.subTest(peak=peak), redirect_stdout(io.StringIO()):
                size, _ = choose_batch(16, 33969, 23, 22.03, measure)
                self.assertEqual(measure.call_args_list, [call(1), call(2), call(4)])
                self.assertEqual(size, expected)
                self.assertEqual(batch_settings(self.config, size)["gradient_accumulation_steps"], 16 // expected)

    def test_invalid_memory_reserve_rejected_for_auto_probe(self):
        for value in (-1, 0.5, True, "64", None):
            self.config["lora"] = {"target_vram_gib": 23, "vram_reserve_mib": value}
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "vram_reserve_mib"):
                memory_target(self.config, "lora", None)

    def test_probe_budget_and_gpu_headroom(self):
        for total, peaks, expected in (
            (22.5, [14.4, 20.5], 2),
            (22.5, [14.4, 21.5], 1),
            (22.5, [14.4, None], 1),
            (16, [10, 15], 1),
            (24, [21.5], 1),
            (24, [7, 9, 12, 20], 8),
        ):
            with self.subTest(total=total, peaks=peaks), redirect_stdout(io.StringIO()):
                size, trials = choose_batch(16, 2000, 20, total, MagicMock(side_effect=peaks), reserve_mib=1280)
                self.assertEqual(size, expected)
                self.assertEqual([t["estimated_peak_gib"] for t in trials], peaks)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "batch size 1"):
            choose_batch(16, 2000, 20, 22.5, lambda size: None)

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
        self.assertNotIn("启动探测", html)
        html = training({"history": [], "batch_probe": {"target_gib": 20, "trials": [
            {"micro_batch_size": 1, "estimated_peak_gib": 14.4},
            {"micro_batch_size": 2, "estimated_peak_gib": None},
        ]}})
        for expected in ("整卡显存目标 20 GiB", "每批 1 条，14.40 GiB", "每批 2 条，显存不足"):
            self.assertIn(expected, html)


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.model = MagicMock()
        trainable = MagicMock(requires_grad=True)
        trainable.numel.return_value = GIB // 32
        trainable.element_size.return_value = 4
        self.model.parameters.return_value = [trainable, MagicMock(requires_grad=False)]
        self.records = [
            {"input_ids": [1, 2], "completion_mask": [0, 1]},
            {"input_ids": [3, 4, 5], "completion_mask": [0, 0, 1]},
        ] * 2
        self.torch = MagicMock()
        self.cuda = self.torch.cuda
        self.cuda.current_device.return_value = 0
        self.cuda.OutOfMemoryError = type("CudaOOM", (RuntimeError,), {})
        self.cuda.mem_get_info.return_value = (10 * GIB, 24 * GIB)
        self.cuda.memory_reserved.return_value = 13 * GIB
        self.cuda.max_memory_reserved.return_value = 13 * GIB

    def probe(self, smoke=False):
        with patch.dict(sys.modules, {"torch": self.torch}), redirect_stdout(io.StringIO()):
            return probe_lora_batch(self.model, self.records, 16, 20, "bf16", smoke)

    def test_probe_accounts_for_external_memory_and_adam_and_recovers_from_oom(self):
        backward = self.model.return_value.loss.backward
        backward.side_effect = [None, self.cuda.OutOfMemoryError()]
        size, trials = self.probe()
        self.assertEqual(size, 1)
        self.assertEqual(trials, [
            {"micro_batch_size": 1, "estimated_peak_gib": 14.25},
            {"micro_batch_size": 2, "estimated_peak_gib": None},
        ])
        self.torch.random.fork_rng.assert_called_once_with(devices=[0])
        self.torch.tensor.assert_any_call([[3, 4, 5]] * 2, device=0)
        self.torch.tensor.assert_any_call([[-100, -100, 5]] * 2, device=0)
        self.assertEqual(self.model.zero_grad.call_args_list, [call(set_to_none=True)] * 2)
        self.model.gradient_checkpointing_disable.assert_called_once()
        self.assertTrue(self.cuda.empty_cache.called)

    def test_smoke_needs_two_complete_batches(self):
        size, trials = self.probe(smoke=True)
        self.assertEqual(size, 2)
        self.assertEqual([t["micro_batch_size"] for t in trials], [1, 2])

    def test_unexpected_errors_are_not_silenced(self):
        self.model.side_effect = RuntimeError("bad input")
        with self.assertRaisesRegex(RuntimeError, "bad input"):
            self.probe()
        self.model.zero_grad.assert_called_once_with(set_to_none=True)
        self.model.gradient_checkpointing_disable.assert_called_once()
