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
from toolforge.protocol import END, prompt, response


class TestTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens):
        return [0 if char == "\0" else ord(char) for char in text.replace(END, "\0")]


class FakeEngine:
    tokenizer = TestTokenizer()
    max_input = 7680

    def __init__(self, model, settings, seed, adapter):
        self.tuned = adapter is not None or model != evaluate.MODEL
        self.prompts = []

    def generate(self, prompts):
        self.prompts.extend(prompts)
        return [Generation("<no_call/>" if self.tuned else "", "stop", 1) for _ in prompts]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.config = {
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

        stack = ExitStack()
        self.addCleanup(stack.close)
        home = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (home / "uv.lock").write_text("fake lock")
        runs = home / "runs"
        data = home / "data"
        drive = home / "drive"
        stack.enter_context(patch.multiple(common, HOME=home, DATA=data, RUNS=runs, DRIVE=drive))
        stack.enter_context(patch.multiple(
            prepare, DATA=data, cached=lambda settings: (rows, {}),
            load_config=lambda path: copy.deepcopy(self.config),
        ))
        stack.enter_context(patch.multiple(
            evaluate, BatchEngine=self.create_engine, load_config=lambda path: copy.deepcopy(self.config),
        ))
        stack.enter_context(patch.dict(sys.modules, {
            "yaml": SimpleNamespace(safe_dump=lambda obj, **kwargs: json.dumps(obj)),
            "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: TestTokenizer(),
            )),
        }))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.progress = stack.enter_context(redirect_stderr(io.StringIO()))
        with patch.object(sys, "argv", ["prepare", "--offline"]):
            prepare.main()
        self.home, self.runs, self.drive = home, runs, drive

    def create_engine(self, *args):
        self.engine = FakeEngine(*args)
        return self.engine

    def evaluate(self, name, *options):
        with patch.object(sys, "argv", ["evaluate", "--name", name, *map(str, options)]):
            evaluate.main()
        return common.read_json(self.runs / name / "summary.json")

    def test_prepare_baseline_adapter_comparison_and_integrity(self):
        self.assertEqual(len(common.load_split("sft_train", self.config)), 20)
        base = self.evaluate("base")
        self.assertEqual(len(base["demo_ids"]), 3)
        self.assertIn("id_test_3shot", base["results"])
        export = self.home / "adapter"
        export.mkdir()
        (export / "adapter_config.json").write_text("{}")
        with patch.object(evaluate, "load_split", wraps=common.load_split) as load:
            summary = self.evaluate("after", "--model", export, "--baseline", self.runs / "base")
        splits = self.config["inference"]["splits"]
        self.assertEqual([call.args[0] for call in load.call_args_list], splits)
        self.assertEqual(self.engine.prompts, [
            prompt(row["query"], row["tools"])
            for split in splits for row in common.load_split(split, self.config)
        ])
        self.assertEqual(self.progress.getvalue().count("100% 20/20"), 1)
        self.assertEqual(self.progress.getvalue().count("100% 10/10"), 1)
        self.assertIn("split 5/5 EM 100.0%", self.progress.getvalue())
        self.assertNotIn("\r", self.progress.getvalue())
        self.assertIn("+100.00", (self.drive / "runs/after/report.html").read_text())
        self.assertIn("id_test_3shot", (self.drive / "runs/base/report.html").read_text())
        self.assertEqual(summary, common.read_json(self.drive / "runs/after/summary.json"))
        self.assertTrue((self.drive / "runs/base/_SUCCESS").is_file())
        self.assertEqual(summary["demo_ids"], [])
        self.assertEqual(set(summary["results"]), {"id_test_0shot", "no_call_test_0shot"})
        self.assertEqual(summary["delta"].keys(), summary["results"].keys())
        self.assertEqual(summary["delta"]["no_call_test_0shot"]["exact_match"], 1.0)
        self.assertEqual(summary["delta"]["id_test_0shot"]["exact_match"], 0.0)
        self.assertFalse(list((self.runs / "after").glob("*_3shot.jsonl")))
        records = (self.runs / "after/id_test_0shot.jsonl").read_text().splitlines()
        self.assertEqual(len(records), 5)
        first = common.load_split("id_test", self.config)[0]
        self.assertEqual(json.loads(records[0])["reference"], response(first["calls"]))
        (self.home / "data/id_test.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            common.load_split("id_test", self.config)

    def test_full_export_with_legacy_config_and_baseline(self):
        tests = ["id_test", "ood_test", "no_call_test"]
        self.config["inference"]["splits"] = ["validation", *tests]
        base = self.evaluate("base", "--limit", 2)
        self.assertEqual(len(base["results"]), 6)
        self.assertEqual(len(self.engine.prompts), 12)
        # Older runs also reported validation and stored the few-shot demo IDs.
        for shots in (0, 3):
            base["results"][f"validation_{shots}shot"] = {"count": 2}
        common.write_json(self.runs / "base/summary.json", base)
        export = self.home / "full"
        export.mkdir()
        (export / "config.json").write_text("{}")
        with patch.object(evaluate, "load_split", wraps=common.load_split) as load:
            after = self.evaluate("full", "--model", export, "--baseline", self.runs / "base", "--limit", 2)
        self.assertEqual([call.args[0] for call in load.call_args_list], tests)
        self.assertEqual(len(self.engine.prompts), 6)
        self.assertEqual(after["demo_ids"], [])
        self.assertEqual(set(after["delta"]), {f"{split}_0shot" for split in tests})
        settings = common.read_json(self.runs / "full/config.yaml")["inference"]
        self.assertEqual(settings["shots"], [0])
        self.assertEqual(settings["splits"], tests)

    def test_different_demos_still_rejected_for_few_shot_comparisons(self):
        base = self.evaluate("base")
        base["demo_ids"][0] = "different"
        common.write_json(self.runs / "base/summary.json", base)
        with self.assertRaises(SystemExit):
            self.evaluate("other", "--baseline", self.runs / "base")
        self.assertIn("different demonstrations", self.progress.getvalue())

    def test_zero_shot_requires_matching_baseline_counts(self):
        self.evaluate("base", "--limit", 2)
        export = self.home / "adapter"
        export.mkdir()
        (export / "adapter_config.json").write_text("{}")
        with self.assertRaises(SystemExit):
            self.evaluate("after", "--model", export, "--baseline", self.runs / "base")
        self.assertIn("different evaluation count for id_test_0shot", self.progress.getvalue())

    def test_only_test_splits_are_eligible(self):
        for split in ("validation", "sft_train", "preference_pool"):
            self.config["inference"]["splits"] = [split]
            with self.subTest(split=split), self.assertRaises(SystemExit):
                self.evaluate(split)
            self.assertFalse((self.runs / split).exists())

    def test_mixed_no_call_groups_and_per_sample_audit(self):
        self.config["inference"]["no_call_test"] = {"direct_qa": 2}
        base = self.evaluate("base", "--split", "no_call_test")
        key = "no_call_test_0shot"
        self.assertEqual(set(base["results"]), {key, "no_call_test_3shot"})
        export = self.home / "adapter"
        export.mkdir()
        (export / "adapter_config.json").write_text("{}")

        def answer(engine, prompts):
            # Only the synthetic xLAM requests here contain the word Question.
            return [Generation("<no_call/> " if "Question " in p else "<no_call/>", "stop", 1)
                    for p in prompts]

        with patch.object(FakeEngine, "generate", answer), patch.object(evaluate, "start_wandb") as wandb:
            after = self.evaluate("after", "--split", "no_call_test", "--model", export,
                                  "--baseline", self.runs / "base")
            log = wandb.return_value.log.call_args.args[0]
            self.assertEqual(log[f"{key}/direct_qa/exact_match"], 1)
        self.assertEqual(after["no_call_test_sha256"], base["no_call_test_sha256"])
        self.assertEqual(set(after["results"]), {key})
        self.assertEqual(after["results"][key]["exact_match"], 2/5)
        self.assertEqual(after["results"][key]["no_call"], 1)
        groups = after["no_call_by_type"][key]
        self.assertEqual(groups["unavailable"]["count"], 3)
        self.assertEqual(groups["unavailable"]["exact_match"], 0)
        self.assertEqual(groups["direct_qa"]["count"], 2)
        self.assertEqual(groups["direct_qa"]["delta_exact_match"], 1)
        saved = self.drive / "runs/after"
        records = [json.loads(line) for line in (saved / f"{key}.jsonl").read_text().splitlines()]
        self.assertEqual([r["no_call_type"] for r in records[:2]], ["unavailable", "direct_qa"])
        self.assertTrue(all(r["query"] and r["candidate_tool_names"] and r["reference"] == "<no_call/>"
                            for r in records))
        self.assertIn("original_tool_names", records[0])
        self.assertNotIn("original_tool_names", records[1])
        self.assertIn("无需工具的问答", (saved / "report.html").read_text())
        smoke = self.evaluate("smoke", "--split", "no_call_test", "--limit", 2)
        for group in smoke["no_call_by_type"][key].values():
            self.assertEqual(group["count"], 1)

    def test_skip_only_noncomparable_no_call_delta(self):
        base = self.evaluate("legacy")
        base.pop("no_call_test_sha256")
        base.pop("no_call_by_type")
        common.write_json(self.runs / "legacy/summary.json", base)
        key = "no_call_test_0shot"
        legacy = self.evaluate("same", "--baseline", self.runs / "legacy")
        self.assertIn(key, legacy["delta"])
        self.config["inference"]["no_call_test"] = {"direct_qa": 2}
        after = self.evaluate("mixed", "--baseline", self.runs / "legacy")
        self.assertIn("id_test_0shot", after["delta"])
        self.assertIn(key, after["results"])
        self.assertNotIn(key, after["delta"])
        self.assertIn(key, after["skipped_deltas"])
        self.assertIn("样本不同", (self.runs / "mixed/report.html").read_text())
        # Same split size and mixture, but different actual questions.
        path = self.home / "other_questions.txt"
        path.write_text("How many wheels does a bicycle have?\nWhat does it mean to be on time?\n")
        self.config["inference"]["no_call_test"]["questions"] = str(path)
        changed = self.evaluate("changed", "--baseline", self.runs / "mixed")
        self.assertNotEqual(changed["no_call_test_sha256"], after["no_call_test_sha256"])
        self.assertNotIn(key, changed["delta"])
