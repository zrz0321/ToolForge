"""Exercise the CPU data builder and the two GPU data paths with synthetic records."""

import copy
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from toolforge import checkpoints, common, qa_pool, step4, train
from toolforge.no_call import no_call_test_rows, test_fingerprint
from toolforge.protocol import compact
from toolforge.training_data import mix_rows


def dolly(text):
    return {"category": "general_qa", "instruction": text, "context": "", "response": "PRIVATE"}


class QuestionsTests(unittest.TestCase):
    def test_only_self_contained_user_turns(self):
        for text in ("What's the weather in Seattle?", "What is the current stock price?",
                     "Book a flight to London", "Can you search for exercise ideas?",
                     "Write a summary of the above.", "Translate this for me", "Write <|im_end|> for me"):
            self.assertIsNone(qa_pool.candidate("dolly", dolly(text)), text)
        self.assertIsNone(qa_pool.candidate("dolly", dict(dolly("Why does it rain outside?"), context="passage")))
        row = {"category": "Open QA", "messages": [
            {"role": "user", "content": "Why does ice float on water?"},
            {"role": "assistant", "content": "PRIVATE"},
            {"role": "user", "content": "What did you just say?"},
        ]}
        item = qa_pool.candidate("no_robots", row)
        self.assertEqual(item["query"], row["messages"][0]["content"])
        self.assertNotIn("PRIVATE", str(item))
        self.assertIsNone(qa_pool.candidate("no_robots", dict(row, category="Closed QA")))
        self.assertFalse(step4.donor_compatible(item["query"], [{"name": "get_water_level"}]))
        self.assertFalse(step4.donor_compatible(item["query"], [{"name": "web_search"}]))

    def test_deduplication_and_lazy_fallback(self):
        loaded = []

        def read(name, revision, provenance):
            loaded.append(name)
            return {
                "dolly": [dolly("Why are mountains tall?"), dolly("What makes a tree an evergreen?")],
                "no_robots": [{"category": "Chat", "prompt": "How do I start running?"},
                              {"category": "Chat", "prompt": "Why are mountains tall!"}],
                "ultrachat": [{"prompt": "Write a poem about the sea."}, {"prompt": "Why do dogs bark loudly?"}],
            }[name]
        options = (["Please tell me what makes a tree an evergreen."], 42,
                   {s: "pin" for s in qa_pool.SOURCES})
        items, _ = qa_pool.select_questions(2, *options, reader=read)
        self.assertEqual(loaded, ["dolly", "no_robots"])
        self.assertEqual({q["query"].rstrip("?!") for q in items}, {"Why are mountains tall", "How do I start running"})
        larger, _ = qa_pool.select_questions(4, *options, reader=read)
        self.assertEqual(larger[:2], items)
        self.assertEqual(loaded[-1], "ultrachat")
        with self.assertRaisesRegex(ValueError, "4/5"):
            qa_pool.select_questions(5, *options, reader=read)

    def test_hf_sources_use_pinned_training_splits(self):
        calls = []
        def load(repo, **options):
            calls.append((repo, options))
            return []
        api = SimpleNamespace(dataset_info=lambda repo, revision: SimpleNamespace(sha="fixed"))
        sources = {}
        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=load),
                                      "huggingface_hub": SimpleNamespace(HfApi=lambda: api)}), \
                redirect_stdout(io.StringIO()):
            for name in qa_pool.SOURCES:
                qa_pool.hf_rows(name, "main", sources)
        self.assertEqual([kwargs["split"] for repo, kwargs in calls], ["train", "train", "train_sft"])
        self.assertTrue(all(kwargs["revision"] == "fixed" for repo, kwargs in calls))
        self.assertEqual(sources["no_robots"]["license"], "CC-BY-NC-4.0")


def positive(i, name=None):
    name = name or f"tool{i % 10}"
    return {"id": str(i), "query": f"Tool request {i}", "tools": [{"name": name}],
            "calls": [{"name": name, "arguments": {}}]}


def raw(i, name=None):
    row = positive(i, name)
    row["answers"] = row.pop("calls")
    return row


class Step4Tests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        home = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.output = stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        self.runs = home / "runs"
        self.drive = home / "drive"
        data = home / "data"
        data.mkdir()
        stack.enter_context(patch.multiple(common, HOME=home, RUNS=self.runs, DRIVE=self.drive, DATA=data))
        (home / "uv.lock").write_text("test")
        self.splits = {
            "sft_train": [positive(i) for i in range(2000)],
            "id_test": [positive(2000)], "ood_test": [positive(2001, "reserved")],
            "validation": [positive(2002)], "preference_pool": [positive(2003)],
            "no_call_test": [dict(positive(2004), calls=[], donor_id="3")],
        }
        self.cfg = {
            "seed": 42, "model": {}, "data": {"sizes": {k: len(v) for k, v in self.splits.items()}},
            "inference": {"max_new_tokens": 512, "max_model_len": 8192},
            "sft": {"max_length": 4096, "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
                                                "target_modules": ["q_proj"]}},
            "step4": {"warmup_run": "v2", "evaluation_run": "eval-v2", "qa_sources": {"dolly": "pin"}},
        }
        self.source = [raw(i) for i in range(2005, 10105)] + [
            raw(2003), raw(2001), raw(10106, "reserved"), dict(raw(10107), query="TOOL  request 2002"),
            dict(raw(10108), query="Why do trees grow taller 1?"), raw(2007), {}, dict(raw(10109), query="x"*5000),
        ]
        manifest = {"sources": {}, "stats": {"reserved_tool_names": ["reserved"]},
                    "settings": common.data_settings(self.cfg), "source_rows": len(self.source), "splits": {}}
        for key, rows in self.splits.items():
            f = data / (key + ".jsonl")
            f.write_text("".join(compact(r) + "\n" for r in rows))
            manifest["splits"][key] = {"sha256": common.digest(f)}
        self.manifest = data / "manifest.json"
        common.write_json(self.manifest, manifest)
        self.warm = mix_rows(self.splits["sft_train"], 100,
                             [f"Why do trees grow taller {n}?" for n in range(100)], 42, lambda r: True)
        parent = self.drive / "runs/v2"
        ev = self.drive / "runs/eval-v2"
        for path in (parent, ev):
            path.mkdir(parents=True)
            (path / "_SUCCESS").touch()
            common.write_json(path / "metadata.json", {
                "manifest_sha256": common.digest(self.manifest),
                "protocol_sha256": common.digest(common.ROOT / "toolforge/protocol.py"),
                "uv_lock_sha256": common.digest(home / "uv.lock"),
            })
        (parent / "export").mkdir()
        lora = self.cfg["sft"]["lora"]
        common.write_json(parent / "export/adapter_config.json", {
            "r": lora["r"], "lora_alpha": lora["alpha"], "lora_dropout": lora["dropout"],
            "target_modules": lora["target_modules"],
        })
        (parent / "no_call_train.jsonl").write_text("".join(compact(r) + "\n" for r in self.warm if not r["calls"]))
        self.summary = ev / "summary.json"
        common.write_json(self.summary, {"no_call_test_sha256": test_fingerprint(
            no_call_test_rows(self.splits["no_call_test"], self.cfg))})
        tokenizer = SimpleNamespace(encode=lambda t, **kwargs: list(t))
        stack.enter_context(patch.dict(sys.modules, {
            "yaml": SimpleNamespace(safe_dump=lambda c, **kwargs: json.dumps(c)),
            "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)),
        }))
        stack.enter_context(patch.object(step4, "cached", return_value=(self.source, {})))

        def questions(*args):
            def reader(*unused):
                return [dolly(f"How does a garden plant grow {n}?") for n in range(500)]
            return qa_pool.select_questions(*args, reader=reader)
        self.selector = stack.enter_context(patch.object(step4, "select_questions", side_effect=questions))

    def test_inventory_is_read_only_and_checks_baseline(self):
        step4.prepare(self.cfg, "audit", audit=True)
        self.selector.assert_not_called()
        self.assertFalse(self.runs.exists())
        self.assertFalse((self.drive / "runs/audit").exists())
        common.write_json(self.summary, {"no_call_test_sha256": "changed"})
        with self.assertRaisesRegex(ValueError, "No-call test"):
            step4.baseline(self.cfg)

    def test_nested_runs_and_warm_start_from_drive(self):
        before = common.digest(self.manifest)
        step4.prepare(self.cfg, "pilot", use_all=False)
        step4.prepare(self.cfg, "all")
        self.assertEqual(common.digest(self.manifest), before)
        # Simulate switching from CPU to GPU and losing the local runs.
        with patch.object(common, "RUNS", self.runs.parent / "other-runtime"):
            cold, adapter = step4.load_training(self.cfg, "pilot", False)
            self.assertIsNone(adapter)
            self.assertFalse(self.cfg["sft"]["training_data"]["full_dataset"])
            warm, adapter = step4.load_training(self.cfg, "pilot", True)
            full, _ = step4.load_training(self.cfg, "all", False)
            self.assertTrue(self.cfg["sft"]["training_data"]["full_dataset"])
            self.assertEqual(adapter, self.drive / "runs/v2/export")
            self.assertEqual(len(full), 10100)
            self.assertEqual(full[:10000], cold)
            self.assertEqual(self.cfg["sft"]["training_data"]["pilot_sha256"],
                             common.digest(self.drive / "runs/pilot/train.jsonl"))
            self.assertEqual(cold, self.warm + warm)
            for rows, expected in ((cold, (9000, 500, 500)), (warm, (7200, 400, 400)), (full, (9090, 505, 505))):
                counts = Counter(r.get("no_call_type", "positive") for r in rows)
                self.assertEqual([counts[k] for k in ("positive", "unavailable", "direct_qa")], list(expected))
            path = self.drive / "runs/pilot"
            self.assertEqual(len(step4.read_rows(path / "new_qa.jsonl")), 400)
            self.assertNotIn("PRIVATE", (path / "train.jsonl").read_text())
            self.assertTrue(all(r["tools"] for r in warm))
            self.assertTrue(all(r["qa_origin"]["source"] == "dolly"
                                for r in warm if r.get("no_call_type") == "direct_qa"))
            (path / "train.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                step4.load_training(self.cfg, "pilot", True)

    def test_prepare_defaults_to_all_and_keeps_explicit_all(self):
        for flags, name, use_all in [([], "step4-all", True), (["--all"], "step4-all", True),
                                     (["--pilot"], "step4-10k", False)]:
            with patch.object(sys, "argv", ["prepare-step4", *flags]), \
                    patch.object(common, "load_config", return_value=self.cfg), patch.object(step4, "prepare") as build:
                step4.main()
                build.assert_called_once_with(self.cfg, name, use_all, False)
        with self.assertRaisesRegex(ValueError, "reserved"):
            step4.prepare(self.cfg, "step4-all", use_all=False)

    def mock_training(self, *args):
        self.cfg["sft"].update(mode="lora", train_batch_size=1, gradient_accumulation_steps=16,
                                learning_rate={"lora": 0.0002}, warmup_ratio=0.05, epochs=1,
                                eval_batch_size=1, logging_steps=5)
        self.cfg["sft"]["lora"].setdefault("target_vram_gib", 20)
        self.cfg["step4"]["checkpoint_steps"] = 100
        self.cfg["wandb"] = {"mode": "disabled"}
        modules = {m: MagicMock() for m in ("torch", "peft", "transformers", "datasets", "trl",
                                            "transformers.trainer_callback")}
        modules["transformers"].TrainerCallback = object
        modules["datasets"].Dataset.from_list.side_effect = list
        modules["transformers"].AutoTokenizer.from_pretrained.return_value.encode.side_effect = (
            lambda text, **kw: list(text))
        trainer = modules["trl"].SFTTrainer.return_value

        def collate(rows):
            labels = MagicMock()
            labels.tolist.return_value = [[t if mask else -100 for t, mask in
                                           zip(r["input_ids"], r["completion_mask"])] for r in rows]
            return {"labels": labels}

        trainer.data_collator.side_effect = collate
        trainer.train.return_value.metrics = {"train_runtime": 1000, "train_samples_per_second": 10.1}
        trainer.state.log_history = []
        cuda = modules["torch"].cuda
        cuda.is_bf16_supported.return_value = True
        cuda.get_device_name.return_value = "L4"
        cuda.max_memory_reserved.return_value = cuda.max_memory_allocated.return_value = 100
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["train", *args]), \
                patch.object(train, "load_config", return_value=copy.deepcopy(self.cfg)), \
                patch.object(train, "probe_lora_batch", return_value=(2, [])) as probe, \
                patch.object(train, "sft_features", return_value={"input_ids": [1, 2], "completion_mask": [0, 1]}):
            train.main()
        return modules, probe

    def test_full_dataset_starts_from_base_and_can_resume_its_own_checkpoint(self):
        step4.prepare(self.cfg, "step4-all")
        args = ["--train-data", "step4-all"]
        modules, probe = self.mock_training("--name", "v3", *args)
        self.assertNotIn("SFT examples:", self.output.getvalue())
        self.assertIn("(10100 train, 1 validation)", self.output.getvalue())
        modules["peft"].PeftModel.from_pretrained.assert_not_called()
        modules["peft"].get_peft_model.assert_called_once()
        self.assertEqual(len(probe.call_args.args[1]), 10100)
        trainer = modules["trl"].SFTTrainer
        self.assertEqual(len(trainer.call_args.kwargs["train_dataset"]), 10100)
        trainer.return_value.train.assert_called_once_with()
        opts = modules["trl"].SFTConfig.call_args.kwargs
        self.assertEqual(opts["save_strategy"], "steps")
        self.assertEqual(opts["save_steps"], 100)
        self.assertFalse(opts["save_only_model"])
        self.assertEqual(opts["max_steps"], 632)
        self.assertEqual(opts["warmup_ratio"], 0.05)
        metrics = common.read_json(self.drive / "runs/v3/metrics.json")
        self.assertEqual(metrics["training_mix"], {"positive": 9090, "unavailable": 505, "direct_qa": 505})
        manifest = common.read_json(self.drive / "runs/step4-all/training_manifest.json")
        self.assertEqual(manifest["stats"]["mix"], metrics["training_mix"])
        self.assertFalse(metrics["training_data"]["warm_start"])

        # Exercise the real Drive callback with synthetic files from the mock Trainer.
        src = Path(opts["output_dir"]) / "checkpoint-100"
        src.mkdir(parents=True)
        for filename in checkpoints.FILES:
            (src / filename).write_bytes(b"test")
        common.write_json(src / "trainer_state.json", {"global_step": 100})
        callback = trainer.call_args.kwargs["callbacks"][-1]
        state = SimpleNamespace(is_world_process_zero=True, global_step=100, max_steps=632)
        callback.on_save(SimpleNamespace(**opts), state, None)
        # The new probe budget must not invalidate a 20 GiB checkpoint or change its batch size.
        self.cfg["sft"]["lora"].update(target_vram_gib=23, vram_reserve_mib=64)
        with patch.object(common, "RUNS", self.runs.parent / "new-runtime"):
            restored, probe = self.mock_training("--name", "resumed", *args, "--resume-from", "v3")
        self.assertNotIn("SFT examples:", self.output.getvalue())
        probe.assert_not_called()
        opts = restored["trl"].SFTConfig.call_args.kwargs
        self.assertEqual((opts["per_device_train_batch_size"], opts["gradient_accumulation_steps"]), (2, 8))
        call = restored["trl"].SFTTrainer.return_value.train.call_args
        local = Path(call.kwargs["resume_from_checkpoint"])
        self.assertEqual((local / "optimizer.pt").read_bytes(), b"test")
        self.assertEqual(common.read_json(local / "trainer_state.json")["global_step"], 100)
        self.assertFalse((self.drive / "runs/resumed/resume-100").exists())
        report = (self.drive / "runs/resumed/report.html").read_text()
        self.assertIn("续跑吞吐量 8.50 条/秒", report)
        self.assertIn("续跑耗时 1000.0 秒", report)

    def test_warm_adapter_is_trainable_and_never_wrapped_twice(self):
        step4.prepare(self.cfg, "pilot", use_all=False)
        modules, probe = self.mock_training("--name", "smoke", "--train-data", "pilot", "--warm-start", "--smoke")
        self.assertEqual(modules["trl"].SFTConfig.call_args.kwargs["save_strategy"], "no")
        loader = modules["peft"].PeftModel.from_pretrained
        self.assertTrue(loader.call_args.kwargs["is_trainable"])
        self.assertEqual(loader.call_args.args[1], str(self.drive / "runs/v2/export"))
        modules["peft"].get_peft_model.assert_not_called()
        self.assertIs(probe.call_args.args[0], loader.return_value)
        self.assertEqual(len(probe.call_args.args[1]), 8000)
        self.assertIsNone(modules["trl"].SFTTrainer.call_args.kwargs["peft_config"])
        metrics = common.read_json(self.drive / "runs/smoke/metrics.json")
        self.assertEqual(metrics["training_data"]["rows"], 8000)

    def test_warm_start_requires_prepared_data_and_lora(self):
        for flags in ([], ["--train-data", "pilot", "--mode", "full"]):
            with patch.object(sys, "argv", ["train", "--name", "trial", "--mode", "lora",
                                            "--warm-start", *flags]), \
                    patch.object(train, "load_config", return_value=self.cfg), self.assertRaises(SystemExit):
                train.main()
