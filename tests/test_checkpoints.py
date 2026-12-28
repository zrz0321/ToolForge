"""Drive retention and recovery without Colab, PyTorch or Hugging Face."""

import io
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from toolforge import checkpoints, common


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.log = stack.enter_context(redirect_stdout(io.StringIO()))
        self.local = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(common, "DRIVE", self.local / "Drive"))
        self.spec = {"bf16": False, "training_manifest": "abc", "effective_batch": 16}
        self.source = self.local / "checkpoint"
        self.source.mkdir()
        for filename in checkpoints.FILES | {"scaler.pt", "tokenizer.json"}:
            (self.source / filename).write_bytes(b"state")
        self.save(100)

    def save(self, step):
        common.write_json(self.source / "trainer_state.json", {"global_step": step})
        checkpoints.save("run", self.source, step, self.spec, 4)

    def test_rotation_and_fallback_skip_incomplete_checkpoints(self):
        self.save(200)
        self.save(1000)
        archives = checkpoints.snapshots("run")
        self.assertEqual([step for step, _ in archives], [1000, 200])
        archives[0][1].write_bytes(b"truncated")
        path, step, micro = checkpoints.restore("run", self.local, self.spec)
        self.assertEqual((step, micro), (200, 4))
        self.assertEqual({file.name for file in path.iterdir()}, checkpoints.FILES | {"scaler.pt"})

    def test_mismatched_or_missing_run_is_rejected(self):
        for change in (dict(bf16=True), dict(training_manifest="other"), dict(effective_batch=8),
                       dict(lora={"r": 32, "target_vram_gib": 23})):
            with self.assertRaisesRegex(ValueError, "differ"):
                checkpoints.restore("run", self.local, dict(self.spec, **change))
        with self.assertRaises(FileNotFoundError):
            checkpoints.restore("missing", self.local, self.spec)
        with self.assertRaises(ValueError):
            checkpoints.restore("../run", self.local, self.spec)

    def test_failed_upload_keeps_last_two_and_does_not_abort_training(self):
        self.save(200)
        self.source.rename(self.local / "checkpoint-300")
        common.write_json(self.local / "checkpoint-300/trainer_state.json", {"global_step": 300})
        args = SimpleNamespace(output_dir=self.local)
        state = SimpleNamespace(global_step=300, max_steps=400, is_world_process_zero=True)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(TrainerCallback=object)}), \
                patch("shutil.copyfile", side_effect=OSError("Drive full")):
            checkpoints.drive_callback("run", self.spec, 4).on_save(args, state, None)
        self.assertIn("Drive full", self.log.getvalue())
        self.assertEqual([step for step, _ in checkpoints.snapshots("run")], [200, 100])
        self.assertEqual(len(list(checkpoints.directory("run").iterdir())), 2)
