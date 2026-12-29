"""Compare LoRA adapters or sampling temperatures on the same zero-shot preference prompts."""

import math
from collections import Counter

from . import common
from .engine import BatchEngine
from .progress import Progress
from .protocol import compact, prompt, response, score
from .report import passk_series, save_report
from .reward import REWARD_VERSION, compute_score
from .step4 import completed, read_rows


def pass_at_k(n, correct, k):
    """Probability of at least one match in a uniformly chosen subset of k draws."""
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("Expected 0 <= correct <= n and 1 <= k <= n")
    return 1 - math.comb(n - correct, k) / math.comb(n, k)


def summarize(groups, n):
    count = len(groups)
    if not count or any(len(g["samples"]) != n or not 0 <= g["correct"] <= n for g in groups):
        raise ValueError("Missing or incomplete sample groups")
    histogram = Counter(g["correct"] for g in groups)
    stats = {
        "count": count, "draws": n * count,
        "correct_histogram": [histogram[i] for i in range(n + 1)],
        "all_wrong_rate": histogram[0] / count,
        "all_correct_rate": histogram[n] / count,
        "mixed_group_rate": (count - histogram[0] - histogram[n]) / count,
        "unique_response_rate": sum(g["unique"] for g in groups) / (count * n),
        "identical_all_wrong_count": sum(g["correct"] == 0 and g["unique"] == 1 for g in groups),
    }
    for key in ("format_valid", "tool_sequence_match", "length_limit"):
        stats[key] = sum(s["metrics"][key] for g in groups for s in g["samples"]) / (count * n)
    for k in range(1, n + 1):
        stats[f"pass@{k}"] = math.fsum(
            size * pass_at_k(n, c, k) for c, size in histogram.items()
        ) / count
    stats["pass_gain"] = stats[f"pass@{n}"] - stats["pass@1"]
    return stats


def paired_coverage(v2, v3):
    """Count questions covered at least once by each adapter, paired by prompt."""
    pairs = Counter()
    for a, b in zip(v2, v3, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Different prompt IDs in paired comparison")
        pairs[bool(a["correct"]), bool(b["correct"])] += 1
    return {"both": pairs[True, True], "v2_only": pairs[True, False],
            "v3_only": pairs[False, True], "neither": pairs[False, False]}


def group_transitions(before, after, n):
    """Distinguish newly solved prompts from previously reliable prompts that became unstable."""
    states = ("all_wrong", "mixed", "all_correct")

    def state(group):
        if group["correct"] == 0:
            return "all_wrong"
        return "all_correct" if group["correct"] == n else "mixed"

    counts = {src: dict.fromkeys(states, 0) for src in states}
    for a, b in zip(before, after, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Different prompt IDs in temperature comparison")
        counts[state(a)][state(b)] += 1
    return counts


def sample_groups(engine, adapter, rows, settings, path):
    n = settings["n"]
    batch_size = max(1, settings["batch_size"] // n)
    groups = []
    hits = covered = 0
    progress = Progress("Pass@k", len(rows) * n, "gen")
    with path.open("w", encoding="utf-8") as stream:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            seed = settings["seed"] + start * n
            batches = engine.sample(
                [prompt(r["query"], r["tools"]) for r in batch], adapter,
                n=n, seed=seed, temperature=settings["temperature"], top_p=settings["top_p"],
            )
            for row, outputs in zip(batch, batches, strict=True):
                if len(outputs) != n:
                    raise ValueError(f"Expected {n} completions for {row['id']}, got {len(outputs)}")
                samples = []
                reference = response(row["calls"])
                for result in outputs:
                    metrics = score(result.text, row)
                    metrics["length_limit"] = result.finish_reason == "length"
                    reward = compute_score("preference_pool", result.text, reference)
                    if reward != float(metrics["exact_match"]):
                        raise ValueError(f"Reward and Exact Match disagree for {row['id']}")
                    samples.append({"seed": seed, "prediction": result.text, "tokens": result.tokens,
                                    "finish_reason": result.finish_reason, "metrics": metrics, "reward": reward})
                    seed += 1
                correct = sum(s["metrics"]["exact_match"] for s in samples)
                group = {
                    "id": row["id"], "query": row["query"], "tools": row["tools"],
                    "reference": reference, "correct": correct,
                    "unique": len({s["prediction"] for s in samples}), "samples": samples,
                }
                stream.write(compact(group) + "\n")
                groups.append(group)
                hits += correct
                covered += correct > 0
            stream.flush()
            seen = len(groups)
            progress.update(len(batch) * n, f"P@1 {hits / (n * seen):.1%} P@{n} {covered / seen:.1%}",
                            finished=seen == len(rows))
    return groups


def sampling_settings(config):
    opts = config["passk"]
    inference = config["inference"]
    settings = {k: opts[k] for k in ("n", "limit", "temperature", "top_p", "seed")}
    settings.update({k: inference[k] for k in ("max_new_tokens", "batch_size")})
    for key in ("n", "limit", "batch_size", "max_new_tokens"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["n"] < 2:
        raise ValueError("Pass@k sampling requires n >= 2")
    if type(opts["seed"]) is not int or opts["seed"] < 0:
        raise ValueError("Sampling seed must be a non-negative integer")
    temp, top_p = opts["temperature"], opts["top_p"]
    if type(temp) not in (float, int) or not math.isfinite(temp) or temp < 0.01:
        raise ValueError("Use a finite sampling temperature >= 0.01")
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError("Expected 0 < top_p <= 1")
    return settings


def verify_stage(name):
    path = completed(name)
    meta = common.read_json(path / "metadata.json")
    for key, value in common.runtime_hashes().items():
        if meta.get(key) != value:
            raise ValueError(f"{name} differs from this runtime: {key}")
    return path


def load_previous(name, settings, opts, rows, *, compare_temperature=False):
    path = verify_stage(name)
    old = common.read_json(path / "summary.json")
    if old.get("task") != "passk" or old["split"] != "preference_pool":
        raise ValueError(f"{name} is not a preference_pool Pass@k stage")
    # A v3 comparison summary also contains v2 stats. Its samples file belongs only to v3.
    matches = [key for key, stats in old["models"].items() if stats["stage"] == name]
    if len(matches) != 1 or matches[0] not in ("v2", "v3"):
        raise ValueError(f"Cannot identify the adapter sampled by {name}")
    label = matches[0]
    stats = old["models"][label]
    if not compare_temperature and label != "v2":
        raise ValueError("--reuse-v2 requires a v2 stage")
    temperature = old["sampling"]["temperature"]
    expected = dict(settings)
    if compare_temperature:
        if temperature == settings["temperature"]:
            raise ValueError("Choose a --temperature different from the baseline")
        expected["temperature"] = temperature
    if old["sampling"] != expected or stats["adapter_run"] != opts[f"{label}_run"]:
        raise ValueError(f"Previous {label} adapter or sampling settings differ")
    file = path / "samples.jsonl"
    if common.digest(file) != stats["samples_sha256"]:
        raise ValueError(f"Previous {label} samples differ from summary")
    groups = read_rows(file)
    for i, (group, row) in enumerate(zip(groups, rows, strict=True)):
        if (group["id"] != row["id"] or group["query"] != row["query"]
                or compact(group["tools"]) != compact(row["tools"])
                or group["reference"] != response(row["calls"])):
            raise ValueError(f"Previous {label} prompts or references differ")
        start = settings["seed"] + i * settings["n"]
        if [s["seed"] for s in group["samples"]] != list(range(start, start + settings["n"])):
            raise ValueError(f"Previous {label} draw seeds differ")
    return label, temperature, stats, groups


def show(summary):
    n = summary["sampling"]["n"]
    models = passk_series(summary)
    left, right = models
    print(f"\n{'Exact match':<24} {left:>10} {right:>10} {'Delta (pp)':>12}")
    for key in [*(f"pass@{k}" for k in range(1, n + 1)), "pass_gain", "mixed_group_rate",
                "all_correct_rate", "all_wrong_rate", "unique_response_rate",
                "format_valid", "tool_sequence_match", "length_limit"]:
        before, after = models[left][key], models[right][key]
        print(f"{key:<24} {before:>10.2%} {after:>10.2%} {100 * (after - before):>+12.2f}")
    for label, stats in models.items():
        print(f"{label}  0..{n} correct: {stats['correct_histogram']}  "
              f"identical all-wrong: {stats['identical_all_wrong_count']}")
    if "transitions" in summary:
        print(f"\n{left} → {right} (prompts)")
        print(f"{'From / To':<16}{'all_wrong':>12}{'mixed':>12}{'all_correct':>12}")
        for src, row in summary["transitions"].items():
            print(f"{src:<16}{row['all_wrong']:>12}{row['mixed']:>12}{row['all_correct']:>12}")
    else:
        print(f"Pass@{n} paired coverage: {compact(summary['paired'])}", flush=True)


def run_experiment(config, name, reuse_v2=None, temperature_baseline=None):
    opts = config["passk"]
    settings = sampling_settings(config)
    n, limit = settings["n"], settings["limit"]
    pool = common.load_split("preference_pool", config)
    if limit > len(pool):
        raise ValueError(f"Requested {limit} prompts but preference_pool only has {len(pool)}")
    rows = pool[:limit]
    if len({r["id"] for r in rows}) != limit or any(not r["calls"] for r in rows):
        raise ValueError("Expected distinct positive preference_pool records")
    summary = {"task": "passk", "split": "preference_pool", "sampling": settings, "models": {}}
    labels = ("v2", "v3")
    previous = None
    if temperature_baseline:
        label, temp, stats, previous = load_previous(
            temperature_baseline, settings, opts, rows, compare_temperature=True,
        )
        labels = (label,)
        summary["temperature_baseline"] = {"temperature": temp, "stats": stats}
        print(f"Reusing {temperature_baseline} at T={temp}. Sampling only {label} at T={settings['temperature']}.",
              flush=True)
    else:
        if opts["v2_run"] == opts["v3_run"]:
            raise ValueError("Choose two different training runs for v2 and v3")
        if reuse_v2:
            _, _, stats, previous = load_previous(reuse_v2, settings, opts, rows)
            summary["models"]["v2"] = stats
            labels = ("v3",)
            print(f"Reusing {reuse_v2} from local runs or Drive", flush=True)

    adapters = {}
    for label in labels:
        common.check_new_run(f"{name}-{label}")
        adapter = verify_stage(opts[f"{label}_run"]) / "export"
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (adapter / filename).is_file():
                raise FileNotFoundError(f"Missing LoRA export: {adapter / filename}")
        adapters[label] = adapter

    print(f"Loading vLLM for {limit} preference_pool prompts × {n} draws per model ...", flush=True)
    first, *others = adapters.values()
    engine = BatchEngine(common.MODEL, config["inference"], settings["seed"], first, extra_adapters=others)
    for label, adapter in adapters.items():
        source = opts[f"{label}_run"]
        stage = f"{name}-{label}"
        print(f"[{label}] {source} → {stage}", flush=True)
        stage_config = {**config, "sampling_run": {
            "adapter_run": source, "split": "preference_pool", "shots": 0,
            "reuse_v2": reuse_v2, "temperature_baseline": temperature_baseline,
        }}
        path = common.new_run(stage, stage_config)
        file = path / "samples.jsonl"
        groups = sample_groups(engine, adapter, rows, settings, file)
        stats = summarize(groups, n)
        summary["models"][label] = {
            "adapter_run": source, "stage": stage, "samples_sha256": common.digest(file),
            "reward_version": REWARD_VERSION, **stats,
        }
        if temperature_baseline:
            summary["transitions"] = group_transitions(previous, groups, n)
        elif label == "v2":
            previous = groups
        else:
            summary["paired"] = paired_coverage(previous, groups)
        common.write_json(path / "summary.json", summary)
        print(f"  Pass@1 {stats['pass@1']:.2%}  Pass@{n} {stats[f'pass@{n}']:.2%}  "
              f"Mixed {stats['mixed_group_rate']:.2%}", flush=True)
        save_report(path)
        # A logging failure must not strand a completed set of generations on the GPU runtime.
        try:
            run = common.start_wandb(stage_config, path, "passk")
            if run:
                run.log({k: v for k, v in stats.items() if k != "correct_histogram"})
                run.finish()
        finally:
            common.finish_run(path)
    show(summary)


def main():
    cli = common.parser(__doc__)
    cli.add_argument("--name", required=True, help="New stage prefix. Saves PREFIX-v2 and/or PREFIX-v3.")
    cli.add_argument("--limit", type=int, help="Number of prompts from the frozen preference pool")
    cli.add_argument("--n", type=int, help="Independent draws per prompt, at least 2")
    cli.add_argument("--temperature", type=float, help="Override the configured sampling temperature")
    cli.add_argument("--top-p", type=float)
    cli.add_argument("--seed", type=int, help="First sampling seed, independent of split selection")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--reuse-v2", help="Completed Pass@k v2 stage. Only sample v3.")
    mode.add_argument("--temperature-baseline", help="Saved Pass@k stage. Only sample its adapter at "
                      "comparison_temperature (default 1.0) or --temperature.")
    args = cli.parse_args()
    try:
        config = common.load_config(args.config)
        if args.temperature_baseline and args.temperature is None:
            args.temperature = config["passk"].get("comparison_temperature", 1.0)
        for key in ("limit", "n", "temperature", "top_p", "seed"):
            if getattr(args, key) is not None:
                config["passk"][key] = getattr(args, key)
        run_experiment(config, args.name, args.reuse_v2, args.temperature_baseline)
    except (OSError, ValueError, KeyError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
