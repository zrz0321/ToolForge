"""Smoke-test the CLI and on-disk contract without HF, GPU or Python packages."""

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from toolforge import common, evaluate, prepare
from toolforge.engine import Generation
from toolforge.protocol import END, response


class TestTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens):
        return [0 if char == "\0" else ord(char) for char in text.replace(END, "\0")]


class FakeEngine:
    tokenizer = TestTokenizer()
    max_input = 7680

    def __init__(self, model, settings, seed, adapter):
        self.tuned = adapter is not None

    def generate(self, prompts):
        return [Generation("<no_call/>" if self.tuned else "", "stop", 1) for _ in prompts]


class WorkflowTests(unittest.TestCase):
    def test_prepare_baseline_adapter_comparison_and_integrity(self):
        config = {
            "seed": 42, "model": {"repo": "toy"},
            "sft": {"max_length": 4096}, "wandb": {"mode": "disabled"},
            "inference": {"max_model_len": 8192, "max_new_tokens": 512,
                          "batch_size": 2, "shots": [0, 3], "splits": ["id_test", "no_call_test"]},
            "data": {"ood_tool_fraction": 0.2, "sizes": {
                "sft_train": 20, "preference_pool": 5, "validation": 3,
                "id_test": 5, "ood_test": 5, "no_call_test": 5,
            }},
        }
        rows = []
        for i in range(200):
            name = f"fn{i % 10}"
            rows.append({
                "query": f"Question {i}", "tools": [{"name": name}],
                "answers": [{"name": name, "arguments": {}}],
            })

        with ExitStack() as stack:
            home = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            (home / "uv.lock").write_text("fake lock")
            runs = home / "runs"
            data = home / "data"
            drive = home / "drive"
            stack.enter_context(patch.multiple(common, HOME=home, DATA=data, RUNS=runs, DRIVE=drive))
            stack.enter_context(patch.multiple(
                prepare, DATA=data, cached=lambda settings: (rows, {}),
                load_config=lambda path: copy.deepcopy(config),
            ))
            stack.enter_context(patch.multiple(
                evaluate, BatchEngine=FakeEngine, load_config=lambda path: copy.deepcopy(config),
            ))
            stack.enter_context(patch.dict(sys.modules, {
                "yaml": SimpleNamespace(safe_dump=lambda obj, **kwargs: json.dumps(obj)),
                "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(
                    from_pretrained=lambda *args, **kwargs: TestTokenizer(),
                )),
            }))
            stack.enter_context(redirect_stdout(io.StringIO()))
            progress = stack.enter_context(redirect_stderr(io.StringIO()))
            with patch.object(sys, "argv", ["prepare", "--offline"]):
                prepare.main()
            self.assertEqual(len(common.load_split("sft_train", config)), 20)
            with patch.object(sys, "argv", ["evaluate", "--name", "base"]):
                evaluate.main()
            export = home / "adapter"
            export.mkdir()
            (export / "adapter_config.json").write_text("{}")
            with patch.object(sys, "argv", ["evaluate", "--name", "after", "--model", str(export),
                                             "--baseline", str(runs / "base")]):
                evaluate.main()
            summary = common.read_json(runs / "after/summary.json")
            self.assertEqual(progress.getvalue().count("100% 20/20"), 2)
            self.assertIn("split 5/5 EM 100.0%", progress.getvalue())
            self.assertNotIn("\r", progress.getvalue())
            self.assertIn("+100.00", (drive / "runs/after/report.html").read_text())
            self.assertIn("id_test_0shot", (drive / "runs/base/report.html").read_text())
            self.assertEqual(summary, common.read_json(drive / "runs/after/summary.json"))
            self.assertTrue((drive / "runs/base/_SUCCESS").is_file())
            self.assertEqual(len(summary["demo_ids"]), 3)
            self.assertEqual(summary["delta"]["no_call_test_3shot"]["exact_match"], 1.0)
            self.assertEqual(summary["delta"]["id_test_0shot"]["exact_match"], 0.0)
            records = (runs / "after/id_test_3shot.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 5)
            self.assertEqual(json.loads(records[0])["reference"], response(common.load_split("id_test", config)[0]["calls"]))
            (data / "id_test.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "manifest"):
                common.load_split("id_test", config)
