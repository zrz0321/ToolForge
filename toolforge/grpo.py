"""Online single-GPU GRPO from the warm-up adapter, with independent Drive checkpoints."""

import hashlib
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import checkpoints, common
from .grpo_policy import Policy, Rollout
from .no_call import held_out_questions, query_key
from .passk import verify_stage
from .progress import GIB, Progress
from .protocol import END, compact, encode, prompt, response
from .report import save_report
from .reward import REWARD_VERSION, compute_score
from .step4 import donor_compatible, read_rows
from .training_data import describe_mix, mix_rows

SMOKE_UPDATES = 2
SMOKE_BATCHES = 12


def validate(settings):
    for key in ("group_size", "prompts_per_step", "max_num_seqs", "checkpoint_steps", "seed"):
        minimum = 0 if key in ("checkpoint_steps", "seed") else 2 if key == "group_size" else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"grpo.{key} must be an integer >= {minimum}")
    for key in ("temperature", "top_p", "learning_rate", "kl_coef", "clip_ratio",
                "max_grad_norm", "gpu_memory_utilization"):
        value = settings[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (not value and key != "kl_coef"):
            raise ValueError(f"Invalid grpo.{key}")
    if settings["temperature"] < 0.01 or settings["top_p"] > 1 or settings["clip_ratio"] >= 1:
        raise ValueError("Expected temperature >= 0.01, top_p <= 1 and clip_ratio < 1")
    if settings["gpu_memory_utilization"] >= 1:
        raise ValueError("Reserve GPU memory for the actor")


def training_pool(config, tokenizer, limit):
    """Replace 5% each with unavailable and direct QA, keeping all test prompts held out."""
    opts = config["grpo"]
    pool = common.load_split("preference_pool", config)
    if not 1 <= limit <= len(pool):
        raise ValueError(f"Expected 1..{len(pool)} preference prompts")
    if not all(r["calls"] for r in pool):
        raise ValueError("Expected positive preference_pool rows")
    seed = opts["seed"]
    rng = random.Random(seed)
    rng.shuffle(pool)
    count = limit // 20
    questions = []
    if count:
        path = verify_stage(opts["qa_run"])
        excluded = {query_key(r["query"]) for name in config["data"]["sizes"]
                    for r in (pool if name == "preference_pool" else common.load_split(name, config))}
        excluded.update(map(query_key, held_out_questions(config)))
        initial = verify_stage(opts["initial_run"])
        excluded.update(query_key(r["query"]) for r in read_rows(initial / "no_call_train.jsonl"))
        candidates = read_rows(path / "new_qa.jsonl")
        rng.shuffle(candidates)
        for item in candidates:
            q = item["query"]
            if not q.strip() or query_key(q) in excluded:
                continue
            questions.append(q)
            excluded.add(query_key(q))
            if len(questions) == count:
                break
        if len(questions) != count:
            raise ValueError("Not enough distinct new QA prompts from Step 4")

    max_new = config["inference"]["max_new_tokens"]
    budget = config["inference"]["max_model_len"] - max_new

    def fits(row):
        if row["no_call_type"] == "direct_qa" and not donor_compatible(row["query"], row["tools"]):
            return False
        return len(encode(tokenizer, prompt(row["query"], row["tools"]))) <= budget

    rows = mix_rows(pool[:limit], count, questions, seed, fits, preserve_targets=False)
    rng.shuffle(rows)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate GRPO IDs")
    for row in rows:
        row["input_ids"] = encode(tokenizer, prompt(row["query"], row["tools"]))
        if len(row["input_ids"]) > budget or len(encode(tokenizer, response(row["calls"]) + END)) > max_new:
            raise ValueError(f"Prompt or answer exceeds the frozen budget for {row['id']}")
    return rows


def checkpoint_spec(settings, initial, rows):
    # Scheduling concurrency can change after a restart without changing the update batch.
    ignored = {"checkpoint_steps", "gpu_memory_utilization", "max_num_seqs"}
    return {
        "kind": "grpo-v1", "bf16": True, "reward": REWARD_VERSION,
        "settings": {k: v for k, v in settings.items() if k not in ignored},
        "row_hash": hashlib.sha256(compact(rows).encode()).hexdigest(),
        "adapter": common.digest(initial / "adapter_model.safetensors"),
        "adapter_config": common.digest(initial / "adapter_config.json"),
        **common.runtime_hashes(),
    }


def score_groups(rows, groups, n, seed, step, stream):
    rewards = []
    truncated = 0
    for i, (row, draws) in enumerate(zip(rows, groups, strict=True)):
        if len(draws) != n:
            raise ValueError("Incomplete GRPO group")
        target = response(row["calls"])
        values = [compute_score("toolforge", sample.text, target) for sample in draws]
        rewards.append(values)
        truncated += sum(sample.finish_reason == "length" for sample in draws)
        stream.write(compact({
            "step": step, "id": row["id"], "kind": row.get("no_call_type", "positive"),
            "query": row["query"], "tools": row["tools"], "reference": target,
            "samples": [{"prediction": d.text, "reward": values[j], "tokens": len(d.tokens),
                         "finish_reason": d.finish_reason, "seed": seed + i * n + j}
                        for j, d in enumerate(draws)],
        }) + "\n")
    stream.flush()
    counts = list(map(sum, rewards))
    total = len(rows) * n
    return rewards, {
        "prompts": len(rows), "mean_reward": sum(counts) / total,
        "mixed_group_rate": sum(0 < c < n for c in counts) / len(rows),
        "all_wrong_rate": counts.count(0) / len(rows), "all_correct_rate": counts.count(n) / len(rows),
        "length_limit": truncated / total,
    }


def memory_stats():
    import torch

    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    outside = max(0, total - free - torch.cuda.memory_reserved())
    return {"actor_peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "estimated_peak_gib": (outside + torch.cuda.max_memory_reserved()) / GIB,
            "gpu_total_gib": total / GIB}


def train_batches(policy, sampler, rows, current, work, path, settings, spec, history, smoke, run):
    batch_size, n = settings["prompts_per_step"], settings["group_size"]
    total = math.ceil(len(rows) / batch_size)
    updates = sum(h["updated"] for h in history)
    progress = Progress("GRPO", SMOKE_UPDATES if smoke else total, "update" if smoke else "batch",
                        initial=len(history))
    start_batch = len(history)
    actor = work / "actor"
    last_adapter_hash = spec["adapter"]
    if history:
        shutil.copyfile(current / "rollouts.jsonl", path / "rollouts.jsonl")
    with (path / "rollouts.jsonl").open("a", encoding="utf-8") as stream:
        for index in range(start_batch, total):
            started = time.monotonic()
            step = index + 1
            start = index * batch_size
            batch = rows[start:start + batch_size]
            ids = [r["input_ids"] for r in batch]
            seed = settings["seed"] + start * n
            draws = sampler.draw(ids, current, updates, seed)
            rewards, stats = score_groups(batch, draws, n, seed, step, stream)
            stats.update(policy.update(ids, draws, rewards, probe=smoke))
            if stats["updated"]:
                updates += 1
                # Export only the small actor adapter, never the backbone or frozen reference.
                current = actor
                policy.export(current)
                if smoke:
                    digest = common.digest(current / "adapter_model.safetensors")
                    if digest == last_adapter_hash:
                        raise RuntimeError("Optimizer step did not change the adapter")
                    last_adapter_hash = digest
            stats.update(memory_stats())
            stats.update(step=step, updates=updates, seconds=time.monotonic() - started)
            history.append(stats)
            if run:
                run.log({f"grpo/{k}": v for k, v in stats.items() if v is not None}, step=step)
            detail = (f"R {stats['mean_reward']:.2f} mixed {stats['mixed_group_rate']:.0%} "
                      f"upd {updates} ~{stats['estimated_peak_gib']:.1f}GiB")
            done = updates >= SMOKE_UPDATES if smoke else step == total
            interval = settings["checkpoint_steps"]
            save = not (smoke or done) and interval > 0 and step % interval == 0
            progress.update(int(stats["updated"]) if smoke else 1, detail, finished=done,
                            newline=save, force=True)
            if done:
                break
            if save:
                # Even a run of constant rewards has a sampling position. Never write into v2.
                if current != actor:
                    policy.export(actor)
                policy.save_state(actor)
                common.write_json(actor / "trainer_state.json", {"global_step": step, "history": history})
                shutil.copyfile(path / "rollouts.jsonl", actor / "rollouts.jsonl")
                try:
                    checkpoints.save(path.name, actor, step, spec, 1)
                except OSError as error:
                    print(f"WARNING: Drive checkpoint failed at batch {step}: {error}. "
                          "Continuing with previous saves intact.", flush=True)
    if not updates or (smoke and updates < SMOKE_UPDATES):
        raise RuntimeError(f"Only {updates} optimizer updates. Inspect the rewards in {path}/rollouts.jsonl")
    return updates


def train(config, args):
    settings = config["grpo"]
    if args.smoke:
        settings["prompts_per_step"] = 2
    validate(settings)
    common.check_new_run(args.name)
    if checkpoints.snapshots(args.name):
        raise ValueError("Use a new run name. Existing checkpoints can be loaded with --resume-from.")
    initial = verify_stage(settings["initial_run"]) / "export"
    if not (initial / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing warm-up LoRA export at {initial}")
    import torch
    from transformers import AutoTokenizer, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("GRPO requires a BF16 GPU such as L4 or A100")
    set_seed(settings["seed"])
    tokenizer = AutoTokenizer.from_pretrained(common.MODEL, local_files_only=True)
    limit = args.limit if args.limit is not None else config["data"]["sizes"]["preference_pool"]
    rows = training_pool(config, tokenizer, limit)
    longest = max(len(r["input_ids"]) for r in rows)
    if args.smoke:
        pos = next(i for i, row in enumerate(rows) if len(row["input_ids"]) == longest)
        rows[0], rows[pos] = rows[pos], rows[0]
        rows = rows[:SMOKE_BATCHES * settings["prompts_per_step"]]
    mix = describe_mix(rows, log=False)
    print(f"GRPO {args.name} from {settings['initial_run']} · candidate pool {compact(mix)} · "
          f"longest prompt {longest} tokens",
          flush=True)
    spec = checkpoint_spec(settings, initial, rows)
    config["grpo_run"] = {"smoke": args.smoke, "resume_from": args.resume_from,
                          "pool_size": len(rows), "longest_prompt": longest, "spec": spec}
    history = []
    path = common.new_run(args.name, config)
    shutil.copyfile(Path(sys.prefix) / "installed.txt", path / "grpo-packages.txt")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        work = Path(tmp)
        current = initial
        if args.resume_from:
            current, step, _ = checkpoints.restore(args.resume_from, work, spec)
            history = common.read_json(current / "trainer_state.json")["history"]
            if len(history) != step or step >= math.ceil(len(rows) / settings["prompts_per_step"]):
                raise ValueError("Invalid GRPO checkpoint position")
            print(f"Resume after batch {step}, original v2 remains the KL reference", flush=True)
        print("Starting vLLM before allocating the training model ...", flush=True)
        sampler = Rollout(common.MODEL, current, settings, config["inference"], longest)
        policy = Policy(common.MODEL, initial, current, settings)
        if args.resume_from:
            policy.restore_state(current)
        run = common.start_wandb(config, path, "grpo")
        try:
            torch.cuda.reset_peak_memory_stats()
            updates = train_batches(policy, sampler, rows, current, work, path, settings, spec, history, args.smoke, run)
            policy.export(path / "export")
            processed = sum(h["prompts"] for h in history)
            metrics = {
                "task": "grpo", "history": history, "optimizer_updates": updates,
                "training_mix": describe_mix(rows[:processed], log=False),
                "smoke": args.smoke, "gpu": torch.cuda.get_device_name(), "reward_version": REWARD_VERSION,
                "processed_prompts": processed, "group_size": settings["group_size"],
                "estimated_peak_gib": max(h["estimated_peak_gib"] for h in history),
                "actor_peak_allocated_gib": max(h["actor_peak_allocated_gib"] for h in history),
            }
            common.write_json(path / "metrics.json", metrics)
            save_report(path)
            print(f"GRPO finished: {updates} updates, estimated GPU peak {metrics['estimated_peak_gib']:.2f} GiB",
                  flush=True)
            if args.smoke:
                free = history[-1]["gpu_total_gib"] - metrics["estimated_peak_gib"]
                print(f"Estimated headroom: {free:.2f} GiB. "
                      + ("Try lower vLLM concurrency or a larger GPU before training." if free < 2
                         else "Monitor memory during full training."), flush=True)
        finally:
            if run:
                run.finish()
    common.finish_run(path)


def main():
    cli = common.parser(__doc__)
    cli.allow_abbrev = False
    cli.add_argument("--name", required=True, help="New training stage name")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Probe longest prompt and two real optimizer steps")
    mode.add_argument("--evaluate", action="store_true", help="After training, free the GPU and evaluate against v2")
    cli.add_argument("--limit", type=int, help="Use a smaller deterministic subset of the preference pool")
    cli.add_argument("--resume-from", help="Load the latest matching Drive checkpoint into a new stage")
    cli.add_argument("--group-size", type=int, help="Completions per prompt, default 8")
    cli.add_argument("--prompts-per-step", type=int, help="Prompts per gradient update, default 8")
    cli.add_argument("--max-seqs", type=int, help="Concurrent vLLM sequences, default 4")
    cli.add_argument("--gpu-memory-utilization", type=float, help="vLLM share of device memory")
    args = cli.parse_args()
    if args.smoke and (args.resume_from or args.limit is not None or args.prompts_per_step is not None):
        cli.error("--smoke probes the whole pool with two prompts per batch and a fresh v2 adapter")
    try:
        config = common.load_config(args.config)
        for option in ("group_size", "prompts_per_step", "max_seqs", "gpu_memory_utilization"):
            if getattr(args, option) is not None:
                config["grpo"]["max_num_seqs" if option == "max_seqs" else option] = getattr(args, option)
        if args.evaluate:
            baseline = verify_stage(config["step4"]["evaluation_run"])
            if not (baseline / "summary.json").is_file():
                raise FileNotFoundError(f"Missing evaluation baseline at {baseline}/summary.json")
            after = common.check_new_run(args.name + "-eval")
            # vLLM has a separate worker process. Exit the trainer before the evaluation engine starts.
            subprocess.run([sys.executable, "-u", "-m", "toolforge.grpo",
                            *[arg for arg in sys.argv[1:] if arg != "--evaluate"]], check=True)
            subprocess.run([
                common.HOME / ".venv/bin/python", "-u", "-m", "toolforge.evaluate",
                "--name", after.name, "--config", args.config,
                "--model", common.run_path(args.name) / "export", "--baseline", baseline,
            ], check=True)
        else:
            train(config, args)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, KeyError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
