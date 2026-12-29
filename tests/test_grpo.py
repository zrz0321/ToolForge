"""Exercise rollout identities, exact rewards, Drive recovery and evaluation without ML dependencies."""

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

from toolforge import checkpoints, common, grpo, grpo_policy
from toolforge.grpo_policy import Draw
from toolforge.protocol import NO_CALL, compact, response


CALLS = [{"name": "weather", "arguments": {}}]
ANSWER = response(CALLS)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


class Actor:
    def __init__(self, base, initial, current, settings):
        self.version = int((current / "adapter_model.safetensors").read_text())
        assert initial.name == "export"
        assert initial.parent.name == "warm"

    def update(self, prompts, draws, rewards, probe):
        assert all(len(row) == 8 for row in rewards)
        updated = any(0 < sum(row) < len(row) for row in rewards)
        self.version += int(updated)
        return {"updated": updated, "grad_norm": float(updated), "kl": 0.0}

    def export(self, directory):
        directory.mkdir(exist_ok=True)
        (directory / "adapter_config.json").write_text("{}")
        (directory / "adapter_model.safetensors").write_text(str(self.version))

    def save_state(self, directory):
        for file in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (directory / file).write_text(str(self.version))

    def restore_state(self, directory):
        for file in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            assert int((directory / file).read_text()) == self.version


class Sampling:
    def __init__(self):
        self.calls = []
        self.interrupt = None
        self.constant = False
        self.constant_batches = 0

    def draw(self, prompts, adapter, version, seed):
        assert version == int((adapter / "adapter_model.safetensors").read_text())
        self.calls.append((prompts, seed, version))
        if version == self.interrupt:
            raise RuntimeError("GPU interrupted")
        constant = self.constant or len(self.calls) <= self.constant_batches
        groups = []
        for ids in prompts:
            definition = Tokenizer().decode(ids).split("<tools>\n")[1].splitlines()[0]
            answer = response([{"name": json.loads(definition)["name"], "arguments": {}}])
            groups.append([Draw([1, 0] if j == 0 and not constant else [2, 0],
                                answer if j == 0 and not constant else NO_CALL, "stop")
                           for j in range(8)])
        return groups


class GRPOTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        home = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.drive = home / "drive"
        self.local = home / "local"
        stack.enter_context(patch.multiple(common, HOME=home, MODEL=home / "model", DATA=home / "data",
                                           RUNS=self.local, DRIVE=self.drive))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.stderr = stack.enter_context(redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(sys, "prefix", str(home)))
        stack.enter_context(patch.dict(sys.modules, {
            "yaml": SimpleNamespace(safe_dump=lambda d, **kwargs: json.dumps(d)),
            "torch": SimpleNamespace(cuda=SimpleNamespace(
                is_available=lambda: True, is_bf16_supported=lambda **kw: True,
                reset_peak_memory_stats=lambda: None, get_device_name=lambda: "fake GPU")),
            "transformers": SimpleNamespace(set_seed=lambda seed: None, AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *a, **kw: Tokenizer())),
        }))
        self.config = {
            "seed": 42, "model": {}, "data": {"sizes": {"preference_pool": 40, "validation": 1}},
            "inference": {"max_model_len": 8192, "max_new_tokens": 512}, "sft": {"max_length": 4096},
            "step4": {"evaluation_run": "eval-v2"}, "wandb": {"mode": "disabled"},
            "grpo": {"initial_run": "warm", "qa_run": "step4-all", "seed": 42, "checkpoint_steps": 2,
                     "group_size": 8, "prompts_per_step": 8, "max_num_seqs": 4, "learning_rate": 5e-6,
                     "kl_coef": 0.01, "clip_ratio": 0.2, "max_grad_norm": 1, "gpu_memory_utilization": 0.35,
                     "temperature": 1.0, "top_p": 0.95},
        }
        (home / "uv.lock").write_text("lock")
        (home / "installed.txt").write_text("test packages")
        common.DATA.mkdir()
        self.pool = [
            {"id": str(i), "query": "prompt " + "a" * i,
             "tools": [{"name": f"tool{i}"}], "calls": [{"name": f"tool{i}", "arguments": {}}]}
            for i in range(40)
        ]
        manifest = {"settings": common.data_settings(self.config), "splits": {}}
        for split, rows in (("preference_pool", self.pool), ("validation", [{"query": "held out"}])):
            path = common.DATA / (split + ".jsonl")
            path.write_text("".join(compact(row) + "\n" for row in rows))
            manifest["splits"][split] = {"sha256": common.digest(path)}
        common.write_json(common.DATA / "manifest.json", manifest)
        for name in ("warm", "step4-all", "eval-v2"):
            path = self.drive / "runs" / name
            path.mkdir(parents=True)
            (path / "_SUCCESS").touch()
            common.write_json(path / "metadata.json", common.runtime_hashes())
        warm = self.drive / "runs/warm"
        (warm / "no_call_train.jsonl").write_text('{"query":"already used"}\n')
        (warm / "export").mkdir()
        (warm / "export/adapter_config.json").write_text("{}")
        (warm / "export/adapter_model.safetensors").write_text("0")
        common.write_json(self.drive / "runs/eval-v2/summary.json", {"results": {}})
        qa = ["held out", "already used", "prompt a", "new 1", "new 2"]
        (self.drive / "runs/step4-all/new_qa.jsonl").write_text(
            "".join(compact({"query": q}) + "\n" for q in qa))
        self.sampler = Sampling()
        stack.enter_context(patch.object(grpo, "Rollout", return_value=self.sampler))
        stack.enter_context(patch.object(grpo, "Policy", Actor))
        stack.enter_context(patch.object(grpo, "memory_stats", return_value={
            "actor_peak_allocated_gib": 5, "estimated_peak_gib": 15, "gpu_total_gib": 22,
        }))
        stack.enter_context(patch.object(common, "load_config", side_effect=lambda _: copy.deepcopy(self.config)))

    def run_cli(self, *args):
        with patch.object(sys, "argv", ["grpo", *args]):
            grpo.main()

    def test_pool_is_repeatable_and_excludes_held_out_questions(self):
        rows = grpo.training_pool(self.config, Tokenizer(), 40)
        self.assertEqual(rows, grpo.training_pool(self.config, Tokenizer(), 40))
        self.assertEqual(grpo.describe_mix(rows, log=False), {"positive": 36, "unavailable": 2, "direct_qa": 2})
        self.assertEqual({r["query"] for r in rows if r.get("no_call_type") == "direct_qa"}, {"new 1", "new 2"})
        for row in rows:
            self.assertNotIn("<tool_call>\n{\"name\":\"tool", Tokenizer().decode(row["input_ids"]))
            if row.get("no_call_type") == "unavailable":
                self.assertTrue(set(row["original_tool_names"]).isdisjoint(t["name"] for t in row["tools"]))
        with self.assertRaises(ValueError):
            grpo.training_pool(self.config, Tokenizer(), 41)

    def test_smoke_uses_longest_and_two_actual_steps(self):
        rows = grpo.training_pool(self.config, Tokenizer(), 40)
        self.run_cli("--name", "probe", "--smoke")
        path = self.drive / "runs/probe"
        self.assertTrue((path / "_SUCCESS").is_file())
        self.assertEqual(len(self.sampler.calls), 2)
        self.assertEqual(len(self.sampler.calls[0][0][0]), max(len(r["input_ids"]) for r in rows))
        self.assertEqual([v for _, _, v in self.sampler.calls], [0, 1])
        self.assertEqual((path / "export/adapter_model.safetensors").read_text(), "2")
        metrics = common.read_json(path / "metrics.json")
        self.assertEqual(metrics["processed_prompts"], 4)
        self.assertEqual(sum(metrics["training_mix"].values()), 4)
        self.assertIn("显存试跑", (path / "report.html").read_text())
        self.assertIn("100% 2/2", self.stderr.getvalue())
        self.assertFalse(checkpoints.snapshots("probe"))

    def test_constant_groups_cannot_pass_the_probe(self):
        self.sampler.constant = True
        with self.assertRaisesRegex(RuntimeError, "0 optimizer updates"):
            self.run_cli("--name", "constant", "--smoke")
        self.assertFalse((self.local / "constant/_SUCCESS").exists())
        self.assertFalse((self.drive / "runs/constant").exists())

    def test_interrupted_full_run_resumes_at_exact_batch_with_correct_weights(self):
        self.sampler.interrupt = 2
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_cli("--name", "first")
        self.assertEqual([s for s, _ in checkpoints.snapshots("first")], [2])
        third = self.sampler.calls[-1]
        self.sampler.calls.clear()
        self.sampler.interrupt = None
        with patch.object(common, "RUNS", self.local / "restart"):
            self.run_cli("--name", "resumed", "--resume-from", "first", "--max-seqs", "2")
        self.assertEqual(self.sampler.calls[0], third)
        self.assertEqual([s for _, s, _ in self.sampler.calls], [170, 234, 298])
        path = self.drive / "runs/resumed"
        self.assertEqual((path / "export/adapter_model.safetensors").read_text(), "5")
        self.assertEqual(common.read_json(path / "metrics.json")["optimizer_updates"], 5)
        self.assertEqual([s for s, _ in checkpoints.snapshots("resumed")], [4])
        records = grpo.read_rows(path / "rollouts.jsonl")
        self.assertEqual([r["step"] for r in records], [s for s in range(1, 6) for _ in range(8)])
        self.assertEqual(len({r["id"] for r in records}), 40)
        self.assertIn("在线训练", (path / "report.html").read_text())
        with self.assertRaises(SystemExit):
            self.run_cli("--name", "mismatch", "--resume-from", "first", "--group-size", "4")
        self.assertIn("differ", self.stderr.getvalue())

    def test_batches_without_signal_preserve_sampling_progress_and_warm_adapter(self):
        self.sampler.constant_batches = 2
        self.run_cli("--name", "skips")
        self.assertEqual([v for _, _, v in self.sampler.calls], [0, 0, 0, 1, 2])
        self.assertEqual([s for s, _ in checkpoints.snapshots("skips")], [4, 2])
        original = self.drive / "runs/warm/export"
        self.assertEqual({f.name for f in original.iterdir()}, {"adapter_model.safetensors", "adapter_config.json"})
        self.assertEqual((original / "adapter_model.safetensors").read_text(), "0")
        metrics = common.read_json(self.drive / "runs/skips/metrics.json")
        self.assertEqual(metrics["optimizer_updates"], 3)
        self.assertEqual([h["updated"] for h in metrics["history"]], [False, False, True, True, True])

    def test_duplicate_gradients_keep_per_question_multiplicity_and_original_tokens(self):
        a = Draw([1, 0], "x", "stop")
        b = Draw([2, 0], "x", "stop")
        c = Draw([3], "y", "length")
        inputs = grpo_policy.weighted_inputs([[7], [8]], [[a, a, c, b], [a, c, c, c]],
                                             [1, 1, -3, 1, 3, -1, -1, -1])
        self.assertEqual(list(inputs), [
            ([7], [1, 0], 1, 2), ([7], [3], -3, 1), ([7], [2, 0], 1, 1),
            ([8], [1, 0], 3, 1), ([8], [3], -1, 3),
        ])

    def test_auto_evaluation_waits_for_successful_trainer_exit(self):
        with patch.object(grpo.subprocess, "run") as launched:
            self.run_cli("--name", "stage", "--limit", "128", "--evaluate")
        train, evaluate = [call.args[0] for call in launched.call_args_list]
        self.assertNotIn("--evaluate", train)
        self.assertIn("--limit", train)
        self.assertNotIn("--limit", evaluate)
        self.assertEqual(evaluate[3], "toolforge.evaluate")
        self.assertIn(self.local / "stage/export", evaluate)
        self.assertIn(self.drive / "runs/eval-v2", evaluate)
        with patch.object(grpo.subprocess, "run", side_effect=grpo.subprocess.CalledProcessError(2, "grpo")) as fail:
            with self.assertRaises(SystemExit):
                self.run_cli("--name", "failed", "--evaluate")
            self.assertEqual(fail.call_count, 1)

    def test_invalid_options(self):
        for args in (("--smoke", "--evaluate"), ("--smoke", "--limit", "1"), ("--group-size", "1"),
                     ("--max-seqs", "0"), ("--gpu-memory-utilization", "1"), ("--eval",)):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.run_cli("--name", "invalid", *args)
        self.assertFalse(self.sampler.calls)

    def test_missing_baseline_stops_before_gpu_work(self):
        (self.drive / "runs/eval-v2/summary.json").unlink()
        with patch.object(grpo.subprocess, "run") as launched, self.assertRaises(SystemExit):
            self.run_cli("--name", "missing", "--evaluate")
        launched.assert_not_called()
        self.assertIn("Missing evaluation baseline", self.stderr.getvalue())

    def test_generation_uses_versioned_adapters_and_keeps_original_token_ids(self):
        def generate(inputs, params, lora_request, use_tqdm):
            self.assertEqual(lora_request[:2], ("grpo-3", 4))
            self.assertEqual([p.seed for p in params], [12, 13, 14, 15])
            self.assertEqual([i["prompt_token_ids"] for i in inputs], [[1], [1], [2], [2]])
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[32, 65, 0], finish_reason="stop")])
                    for _ in inputs]

        engine = SimpleNamespace(llm=SimpleNamespace(generate=generate), tokenizer=Tokenizer(),
                                 sampling=SimpleNamespace(max_tokens=512))
        with patch.object(grpo_policy, "BatchEngine", return_value=engine) as ctor, patch.dict(sys.modules, {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.lora.request": SimpleNamespace(LoRARequest=lambda *args: args),
        }):
            sampler = grpo_policy.Rollout("base", "initial", {**self.config["grpo"], "group_size": 2},
                                         self.config["inference"], 300)
            groups = sampler.draw([[1], [2]], self.local, 3, 12)
        self.assertEqual(ctor.call_args.args[1]["max_model_len"], 812)
        self.assertEqual(ctor.call_args.args[1]["batch_size"], 4)
        self.assertEqual(groups[0][1].text, " A")
        self.assertEqual(groups[1][0].tokens, [32, 65, 0])

    def test_exact_match_is_scored_per_response(self):
        def sample(text):
            return Draw([1], text, "stop")

        stream = io.StringIO()
        row = {"id": "1", "tools": [], "query": "input", "calls": CALLS}
        rewards, stats = grpo.score_groups([row], [[sample(ANSWER), sample(ANSWER + " ")]], 2, 42, 1, stream)
        self.assertEqual(rewards, [[1.0, 0.0]])
        self.assertEqual(stats["mean_reward"], 0.5)
        self.assertEqual(stats["mixed_group_rate"], 1)
        self.assertEqual(json.loads(stream.getvalue())["samples"][1]["seed"], 43)
