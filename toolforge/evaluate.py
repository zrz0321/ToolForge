"""Evaluate test splits zero-shot by default. Only the base model supports optional few-shot runs."""

from pathlib import Path

from .common import (
    MODEL, finish_run, load_config, load_split, new_run, parser, read_json, start_wandb, write_json,
)
from .engine import BatchEngine
from .no_call import no_call_test_rows, test_fingerprint
from .progress import Progress
from .protocol import END, compact, encode, prompt, response, score
from .report import save_report


def select_demos(train, tokenizer, count, budget):
    if count == 0:
        return []
    chosen = []
    for row in train:
        sample = prompt(row["query"], row["tools"]) + response(row["calls"]) + END + "\n"
        if len(encode(tokenizer, sample)) <= budget // count:
            chosen.append(row)
            if len(chosen) == count:
                return chosen
    raise ValueError("Insufficient context for fixed demonstrations. Check shots and max_model_len.")


def evaluate_split(engine, rows, demos, batch_size, path, progress=None, by_type=None):
    totals = {}
    with path.open("w", encoding="utf-8") as stream:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            prompts = [prompt(row["query"], row["tools"], demos) for row in batch]
            for row, result in zip(batch, engine.generate(prompts), strict=True):
                metrics = score(result.text, row)
                metrics["length_limit"] = result.finish_reason == "length"
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0) + int(value)
                record = {
                    "id": row["id"], "prediction": result.text, "reference": response(row["calls"]),
                    "finish_reason": result.finish_reason, "tokens": result.tokens, "metrics": metrics,
                }
                if "no_call_type" in row:
                    kind = row["no_call_type"]
                    record.update(no_call_type=kind, query=row["query"], donor_id=row["donor_id"],
                                  candidate_tool_names=[t["name"] for t in row["tools"]])
                    if "original_tool_names" in row:
                        record["original_tool_names"] = row["original_tool_names"]
                    if by_type is not None:
                        group = by_type.setdefault(kind, {"count": 0})
                        group["count"] += 1
                        for name, value in metrics.items():
                            group[name] = group.get(name, 0) + int(value)
                stream.write(compact(record) + "\n")
            stream.flush()
            if progress is not None:
                seen = start + len(batch)
                progress.update(
                    len(batch), f"split {seen}/{len(rows)} EM {totals['exact_match'] / seen:.1%}",
                    newline=seen == len(rows), finished=progress.done + len(batch) == progress.total,
                )
    if by_type:
        for group in by_type.values():
            for name in group.keys() - {"count"}:
                group[name] /= group["count"]
    return {"count": len(rows), **{k: n / len(rows) for k, n in totals.items()}}


def main():
    cli = parser(__doc__)
    cli.add_argument("--name", required=True, help="New run directory name")
    cli.add_argument("--model", type=Path, help="Evaluate a full or adapter export zero-shot (default: base)")
    cli.add_argument("--limit", type=int, help="Smoke test: first N records per split")
    cli.add_argument("--split", choices=["id_test", "ood_test", "no_call_test"], help="Only evaluate this split")
    cli.add_argument("--baseline", type=Path, help="Evaluation directory to compare against")
    args = cli.parse_args()
    config = load_config(args.config)
    settings = config["inference"]
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    if args.model is not None:
        settings["shots"] = [0]
    shot_counts = settings["shots"]
    if not isinstance(shot_counts, list) or not shot_counts or any(type(n) is not int or n < 0 for n in shot_counts):
        cli.error("shots must be a non-empty list of non-negative integers")

    if args.split:
        settings["splits"] = [args.split]
    if not isinstance(settings["splits"], list):
        cli.error("splits must be a list of test splits")
    if "validation" in settings["splits"]:
        print("Skipping validation from the old config. It is used only during training.", flush=True)
        settings["splits"] = [split for split in settings["splits"] if split != "validation"]
    if not settings["splits"] or set(settings["splits"]) - {"id_test", "ood_test", "no_call_test"}:
        cli.error("Choose one or more test splits from id_test, ood_test, no_call_test")
    if settings["batch_size"] < 1:
        cli.error("batch_size must be positive")
    max_shots = max(shot_counts)
    train = load_split("sft_train", config) if max_shots else []
    tests = {}
    for split in settings["splits"]:
        rows = load_split(split, config)
        if split == "no_call_test":
            try:
                rows = no_call_test_rows(rows, config)
            except (OSError, ValueError) as error:
                cli.error(str(error))
        tests[split] = rows[:args.limit]

    model, adapter = MODEL, None
    if args.model:
        if (args.model / "adapter_config.json").is_file():
            adapter = args.model
        elif (args.model / "config.json").is_file():
            model = args.model
        else:
            cli.error("Expected a full model or PEFT export directory")
    config["evaluation"] = {
        "model": str(model), "adapter": str(adapter) if adapter else None,
        "limit": args.limit, "baseline": str(args.baseline) if args.baseline else None,
    }
    path = new_run(args.name, config)
    summary = {"results": {}}
    if "no_call_test" in tests:
        summary["no_call_test_sha256"] = test_fingerprint(tests["no_call_test"])
    baseline = None
    skip_comparison = set()
    if args.baseline:
        old = read_json(args.baseline / "metadata.json")
        current = read_json(path / "metadata.json")
        for key in ("manifest_sha256", "uv_lock_sha256", "protocol_sha256"):
            if old[key] != current[key]:
                cli.error(f"Baseline mismatch: {key}")
        baseline = read_json(args.baseline / "summary.json")
        for shots in shot_counts:
            for split, rows in tests.items():
                key = f"{split}_{shots}shot"
                if baseline["results"].get(key, {}).get("count") != len(rows):
                    cli.error(f"Missing or different evaluation count for {key}")
                if split == "no_call_test":
                    previous = baseline.get("no_call_test_sha256")
                    legacy = previous is None and all(r["no_call_type"] == "unavailable" for r in rows)
                    if not legacy and previous != summary["no_call_test_sha256"]:
                        print(f"{key}: different No-call samples, omitting baseline delta.", flush=True)
                        skip_comparison.add(key)
                        summary.setdefault("skipped_deltas", {})[key] = "different_no_call_samples"

    print(f"Loading vLLM for {path.name} ...", flush=True)
    engine = BatchEngine(model, settings, config["seed"], adapter)
    demos = []
    if max_shots:
        demos = select_demos(
            train, engine.tokenizer, max_shots, engine.max_input - config["sft"]["max_length"],
        )
    demo_ids = [row["id"] for row in demos]
    if baseline and max_shots and baseline["demo_ids"] != demo_ids:
        cli.error("Baseline used different demonstrations")
    summary["demo_ids"] = demo_ids
    run = start_wandb(config, path, "evaluation")
    combinations = len(tests) * len(shot_counts)
    total = sum(len(rows) for rows in tests.values()) * len(shot_counts)
    progress = None
    for shots in shot_counts:
        for split, rows in tests.items():
            key = f"{split}_{shots}shot"
            print(f"[{len(summary['results']) + 1}/{combinations}] {key} ({len(rows)} samples)", flush=True)
            if progress is None:
                progress = Progress("Eval", total, "ex")
            groups = {}
            stats = evaluate_split(
                engine, rows, demos[:shots], settings["batch_size"], path / f"{key}.jsonl", progress, groups,
            )
            compare = baseline is not None and key not in skip_comparison
            if compare:
                before = baseline["results"][key]
                summary.setdefault("delta", {})[key] = {
                    name: value - before[name] for name, value in stats.items() if name != "count"
                }
            summary["results"][key] = stats
            print(f"  Exact match {stats['exact_match']:.2%}    Format {stats['format_valid']:.2%}"
                  f"    Tool sequence {stats['tool_sequence_match']:.2%}    No-call {stats['no_call']:.2%}",
                  flush=True)
            if groups:
                summary.setdefault("no_call_by_type", {})[key] = groups
                for kind, group in groups.items():
                    old_group = baseline.get("no_call_by_type", {}).get(key, {}).get(kind) if compare else None
                    if old_group:
                        group["delta_exact_match"] = group["exact_match"] - old_group["exact_match"]
                    print(f"    {kind} ({group['count']})  Exact match {group['exact_match']:.2%}"
                          f"    No-call {group['no_call']:.2%}", flush=True)
            write_json(path / "summary.json", summary)
            if run:
                log = {f"{key}/{k}": v for k, v in stats.items()}
                for kind, group in groups.items():
                    log.update({f"{key}/{kind}/{k}": v for k, v in group.items()})
                run.log(log)
    if run:
        run.finish()
    save_report(path)
    finish_run(path)


if __name__ == "__main__":
    main()
