"""Pass@k math and end-to-end adapter comparison without GPU or installed ML packages."""

import io
import itertools
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from toolforge import common, passk
from toolforge.engine import BatchEngine
from toolforge.protocol import compact, prompt, response


class PassKMathTests(unittest.TestCase):
    def test_matches_enumerating_every_subset(self):
        for n in range(1, 10):
            for c in range(n + 1):
                for k in range(1, n + 1):
                    hits = [any(group) for group in itertools.combinations([True] * c + [False] * (n - c), k)]
                    self.assertAlmostEqual(passk.pass_at_k(n, c, k), sum(hits) / len(hits))
        for args in [(8, -1, 1), (8, 9, 1), (8, 0, 0), (8, 2, 9)]:
            with self.assertRaises(ValueError):
                passk.pass_at_k(*args)

    def test_no_partial_or_unpaired_results(self):
        with self.assertRaises(ValueError):
            passk.summarize([], 4)
        with self.assertRaises(ValueError):
            passk.summarize([{"samples": [], "correct": 0}], 4)
        with self.assertRaises(ValueError):
            passk.paired_coverage([{"id": "a"}], [{"id": "b"}])


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class PassKWorkflowTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        home = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.runs, self.drive = home / "runs", home / "drive"
        stack.enter_context(patch.multiple(common, HOME=home, DATA=home / "data", MODEL=home / "model",
                                           RUNS=self.runs, DRIVE=self.drive))
        self.output = stack.enter_context(redirect_stdout(io.StringIO()))
        self.progress = stack.enter_context(redirect_stderr(io.StringIO()))
        self.loads, self.requests = [], []
        self.expected_temperature = 0.7

        def llm(**kwargs):
            self.loads.append(kwargs)
            return SimpleNamespace(generate=self.generate)

        stack.enter_context(patch.dict(sys.modules, {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                     is_bf16_supported=lambda **kw: True)),
            "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: Tokenizer())),
            "vllm": SimpleNamespace(LLM=llm, SamplingParams=SimpleNamespace),
            "vllm.lora.request": SimpleNamespace(LoRARequest=lambda name, index, path: (name, index, path)),
            "yaml": SimpleNamespace(safe_dump=lambda obj, **kwargs: json.dumps(obj)),
        }))
        self.config = {
            "seed": 42, "model": {}, "sft": {"max_length": 4096}, "data": {},
            "inference": {"max_model_len": 8192, "max_new_tokens": 512,
                          "batch_size": 8, "gpu_memory_utilization": 0.85},
            "wandb": {"mode": "disabled"},
            "passk": {"n": 4, "limit": 5, "temperature": 0.7, "top_p": 0.95,
                      "seed": 101, "v2_run": "warm", "v3_run": "full"},
        }
        self.rows = [{"id": str(i), "query": f"Question {i}", "tools": [{"name": "fn"}],
                      "calls": [{"name": "fn", "arguments": {}}]} for i in range(5)]
        common.DATA.mkdir()
        (home / "uv.lock").write_text("test")
        pool = common.DATA / "preference_pool.jsonl"
        pool.write_text("".join(compact(row) + "\n" for row in self.rows))
        common.write_json(common.DATA / "manifest.json", {
            "settings": common.data_settings(self.config),
            "splits": {"preference_pool": {"sha256": common.digest(pool)}},
        })
        for name, rank in (("warm", 16), ("full", 32)):
            stage = common.new_run(name, self.config)
            export = stage / "export"
            export.mkdir()
            common.write_json(export / "adapter_config.json", {"r": rank})
            (export / "adapter_model.safetensors").write_bytes(b"fake")
            common.finish_run(stage)
        # New Colab runtime. Both adapters must be found through Drive.
        stack.enter_context(patch.object(common, "RUNS", home / "fresh"))

    def generate(self, inputs, sampling, lora_request, use_tqdm):
        self.assertFalse(use_tqdm)
        self.assertLessEqual(len(inputs), 8)
        if not isinstance(sampling, list):
            self.assertEqual(sampling.temperature, 0)
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[65, 0], finish_reason="stop")])]
        stage = Path(lora_request[2]).parent.name
        correct = {"warm": [4, 0, 2, 0, 0], "full": [0, 4, 3, 0, 4]}[stage]
        if self.expected_temperature > 0.7:
            correct = [2, 1, 4, 0, 0]
        results = []
        for item, param in zip(inputs, sampling, strict=True):
            self.requests.append((stage, lora_request[1], param.seed))
            self.assertEqual((param.temperature, param.top_p, param.max_tokens, param.stop_token_ids),
                             (self.expected_temperature, 0.95, 512, [0]))
            i, j = divmod(param.seed - 101, 4)
            row = self.rows[i]
            self.assertEqual(Tokenizer().decode(item["prompt_token_ids"]), prompt(row["query"], row["tools"]))
            # Correct draws last to catch first-k counting. Trailing spaces must remain errors.
            text = response(row["calls"]) + (" " if j < 4 - correct[i] else "")
            out = SimpleNamespace(token_ids=[*map(ord, text), 0], finish_reason="stop")
            results.append(SimpleNamespace(outputs=[out]))
        return results

    def test_sampling_pair_and_saved_reports(self):
        with patch.object(passk.common, "load_config", return_value=self.config), \
                patch.object(sys, "argv", ["passk", "--name", "review"]):
            passk.main()
        self.assertEqual(len(self.loads), 1)
        self.assertEqual(self.loads[0]["max_lora_rank"], 32)
        self.assertEqual(self.requests, [(run, i, s) for i, run in enumerate(("warm", "full"), 1)
                                         for s in range(101, 121)])
        before, after = [self.drive / "runs" / f"review-{label}" for label in ("v2", "v3")]
        self.assertEqual(self.progress.getvalue().count("100% 20/20"), 2)
        self.assertIn("pass@4", self.output.getvalue())
        for path in (before, after):
            self.assertTrue((path / "_SUCCESS").is_file())
            self.assertIn("Pass@4", (path / "report.html").read_text())
        self.assertIn("仅 v3 命中 2 题", (after / "report.html").read_text())
        summary = common.read_json(after / "summary.json")
        a, b = summary["models"]["v2"], summary["models"]["v3"]
        self.assertEqual(a["reward_version"], "exact_match_v1")
        self.assertEqual(b["reward_version"], "exact_match_v1")
        self.assertEqual(a, common.read_json(before / "summary.json")["models"]["v2"])
        self.assertEqual(a["correct_histogram"], [3, 0, 1, 0, 1])
        self.assertAlmostEqual(a["pass@1"], 6 / 20)
        self.assertAlmostEqual(a["pass@2"], (1 + 5 / 6) / 5)
        self.assertAlmostEqual(a["pass@4"], 2 / 5)
        self.assertAlmostEqual(a["pass_gain"], 0.1)
        self.assertEqual(a["mixed_group_rate"], 1 / 5)
        self.assertEqual(a["identical_all_wrong_count"], 3)
        self.assertEqual(a["format_valid"], 1)
        self.assertEqual(a["unique_response_rate"], 6 / 20)
        self.assertEqual(b["pass@4"], 3 / 5)
        self.assertEqual(summary["paired"], dict(both=1, v2_only=1, v3_only=2, neither=1))
        group = passk.read_rows(before / "samples.jsonl")[2]
        self.assertEqual(group["query"], "Question 2")
        self.assertEqual(group["tools"], self.rows[2]["tools"])
        self.assertEqual([r["seed"] for r in group["samples"]], [109, 110, 111, 112])
        self.assertEqual(group["samples"][0]["prediction"], group["reference"] + " ")
        self.assertEqual([r["reward"] for r in group["samples"]], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(group["correct"], 2)

    def test_temperature_reuses_legacy_drive_v2_and_compares_prompt_transitions(self):
        passk.run_experiment(self.config, "base")
        self.requests.clear()
        # A pre-reward run on Drive has the same Exact Match metrics and seeds.
        source = self.drive / "runs/base-v2"
        file = source / "samples.jsonl"
        old = common.read_json(source / "summary.json")
        old["models"]["v2"].pop("reward_version")
        groups = passk.read_rows(file)
        for group in groups:
            for sample in group["samples"]:
                sample.pop("reward")
        file.write_text("".join(compact(row) + "\n" for row in groups))
        old["models"]["v2"]["samples_sha256"] = common.digest(file)
        common.write_json(source / "summary.json", old)
        (self.drive / "runs/full/export/adapter_model.safetensors").unlink()
        self.expected_temperature = 1.0
        argv = ["passk", "--name", "higher", "--temperature-baseline", "base-v2"]
        with patch.object(common, "load_config", return_value=self.config), \
                patch.object(common, "RUNS", self.runs / "restart"), patch.object(sys, "argv", argv):
            passk.main()
        self.assertEqual(self.requests, [("warm", 1, s) for s in range(101, 121)])
        self.assertEqual(common.read_json(source / "summary.json"), old)
        self.assertEqual(common.digest(file), old["models"]["v2"]["samples_sha256"])
        self.assertFalse((self.drive / "runs/higher-v3").exists())
        out = self.drive / "runs/higher-v2"
        summary = common.read_json(out / "summary.json")
        self.assertEqual(summary["sampling"], {**old["sampling"], "temperature": 1.0})
        self.assertEqual(summary["temperature_baseline"]["stats"], old["models"]["v2"])
        self.assertEqual(summary["transitions"], {
            "all_wrong": dict(all_wrong=2, mixed=1, all_correct=0),
            "mixed": dict(all_wrong=0, mixed=0, all_correct=1),
            "all_correct": dict(all_wrong=0, mixed=1, all_correct=0),
        })
        report = (out / "report.html").read_text()
        self.assertIn("T=0.7 → T=1.0", report)
        self.assertIn("+20.00 pp", report)
        self.assertNotIn("v3", report)
        self.assertIn("T=1.0", self.output.getvalue())
        self.assertTrue((out / "_SUCCESS").is_file())

    def test_temperature_override_uses_v3_samples_from_combined_summary(self):
        passk.run_experiment(self.config, "base")
        self.requests.clear()
        self.expected_temperature = 1.2
        argv = ["passk", "--name", "higher", "--temperature-baseline", "base-v3", "--temperature", "1.2"]
        with patch.object(common, "load_config", return_value=self.config), patch.object(sys, "argv", argv):
            passk.main()
        self.assertEqual(self.requests, [("full", 1, s) for s in range(101, 121)])
        summary = common.read_json(self.drive / "runs/higher-v3/summary.json")
        self.assertEqual(summary["temperature_baseline"]["stats"]["stage"], "base-v3")
        self.assertEqual(summary["sampling"]["temperature"], 1.2)
        self.assertEqual(summary["transitions"]["all_correct"]["all_wrong"], 1)

    def test_temperature_rejects_noncomparable_runs_before_loading_gpu(self):
        passk.run_experiment(self.config, "base")
        self.loads.clear()
        for overrides in ({}, {"temperature": 1.0, "top_p": 0.9}, {"temperature": 1.0, "limit": 4},
                          {"temperature": 1.0, "seed": 102}, {"temperature": 1.0, "v2_run": "full"}):
            with self.subTest(overrides=overrides), patch.dict(self.config["passk"], overrides), \
                    self.assertRaises(ValueError):
                passk.run_experiment(self.config, "invalid", temperature_baseline="base-v2")
        self.config["passk"]["temperature"] = 1.0
        with self.assertRaisesRegex(ValueError, "settings"):
            passk.run_experiment(self.config, "invalid", reuse_v2="base-v2")
        stage = common.RUNS / "base-v2"
        for field in ("query", "seed"):
            data = passk.read_rows(stage / "samples.jsonl")
            if field == "query":
                data[0]["query"] = "Other"
            else:
                data[0]["query"] = self.rows[0]["query"]
                data[0]["samples"][0]["seed"] += 1
            (stage / "samples.jsonl").write_text("".join(compact(row) + "\n" for row in data))
            summary = common.read_json(stage / "summary.json")
            summary["models"]["v2"]["samples_sha256"] = common.digest(stage / "samples.jsonl")
            common.write_json(stage / "summary.json", summary)
            with self.assertRaisesRegex(ValueError, "prompts|seeds"):
                passk.run_experiment(self.config, "invalid", temperature_baseline="base-v2")
        self.assertFalse(self.loads)

    def test_reuse_completed_stage_after_interruption(self):
        generate = self.generate

        def stop(inputs, sampling, lora_request, use_tqdm):
            if lora_request[1] == 2:
                raise RuntimeError("interrupted")
            return generate(inputs, sampling, lora_request, use_tqdm)

        with patch.object(self, "generate", side_effect=stop), self.assertRaisesRegex(RuntimeError, "interrupted"):
            passk.run_experiment(self.config, "pilot")
        self.assertTrue((self.drive / "runs/pilot-v2/_SUCCESS").is_file())
        self.assertFalse((self.drive / "runs/pilot-v3").exists())
        self.requests.clear()
        with patch.object(common, "RUNS", self.runs / "restart"):
            passk.run_experiment(self.config, "retry", "pilot-v2")
            self.assertEqual([run for run, _, _ in self.requests], ["full"] * 20)
            self.assertTrue((self.drive / "runs/retry-v3/_SUCCESS").is_file())
            self.config["passk"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "settings"):
                passk.run_experiment(self.config, "mismatch", "pilot-v2")
            self.config["passk"]["seed"] -= 1
            (self.drive / "runs/pilot-v2/samples.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "samples"):
                passk.run_experiment(self.config, "corrupt", "pilot-v2")

    def test_invalid_settings_or_export_rejected_before_gpu(self):
        for key, value in (("limit", 6), ("limit", 0), ("temperature", 0), ("n", 1),
                           ("top_p", 1.5), ("seed", -1), ("v2_run", "full")):
            with self.subTest(key=key), patch.dict(self.config["passk"], {key: value}), \
                    self.assertRaises(ValueError):
                passk.run_experiment(self.config, "invalid")
        (self.drive / "runs/full/export/adapter_model.safetensors").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "export"):
            passk.run_experiment(self.config, "missing")
        self.assertFalse(self.loads)

    def test_greedy_unchanged_and_incomplete_sampling_rejected(self):
        adapter = self.drive / "runs/warm/export"
        engine = BatchEngine(common.MODEL, self.config["inference"], 42, adapter)
        self.assertEqual(engine.generate(["text"])[0].text, "A")
        engine.llm.generate = lambda *args, **kwargs: []
        with self.assertRaisesRegex(ValueError, "incomplete"):
            engine.sample(["text"], adapter, n=4, seed=101, temperature=0.7, top_p=0.95)
