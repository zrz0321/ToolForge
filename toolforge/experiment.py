"""Run baseline, SFT and re-evaluation in separate GPU processes."""

import argparse
import subprocess
import sys
from datetime import datetime, timezone

from .batch_probe import memory_target
from .common import ROOT, check_new_run, load_config, read_json, sync_run
from .step4 import completed
from .train import batch_settings
from .training_data import mix_counts


def run_experiment(args):
    config = load_config(args.config)
    shots = config["inference"]["shots"]
    if not isinstance(shots, list) or 0 not in shots:
        raise ValueError("run requires 0 in inference.shots for the zero-shot SFT comparison")
    settings = config["sft"]
    if "no_call" in settings and not args.train_data:
        mix_counts(settings, config["data"]["sizes"]["sft_train"])
    mode = args.mode or settings["mode"]
    if mode not in {"lora", "full"}:
        raise ValueError("Expected lora or full")
    memory_target(settings, mode, args.micro_batch_size)
    train_options = ["--mode", mode]
    if args.warm_start and (not args.train_data or mode != "lora"):
        raise ValueError("--warm-start requires --train-data and LoRA training")
    if args.train_data:
        if not (completed(args.train_data) / "training_manifest.json").is_file():
            raise ValueError("Expected a prepared Step 4 training set")
        train_options.extend(["--train-data", args.train_data])
    if args.warm_start:
        train_options.append("--warm-start")
    if args.micro_batch_size is not None:
        # Reject an invalid batch before starting the expensive baseline.
        batch_settings(settings, args.micro_batch_size, args.smoke)
        train_options.extend(["--micro-batch-size", str(args.micro_batch_size)])
    if args.smoke:
        train_options.append("--smoke")
    group = args.name or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    if args.smoke:
        group += "-smoke"
    base = check_new_run(f"{group}-base")
    trained = check_new_run(f"{group}-{mode}")
    after = check_new_run(f"{trained.name}-eval")
    limit = ["--limit", "2"] if args.smoke else []
    stages = [
        ("evaluate", base, limit),
        ("train", trained, train_options),
        ("evaluate", after, ["--model", trained / "export", "--baseline", base, *limit]),
    ]
    for index, (module, path, options) in enumerate(stages, start=1):
        print(f"\n[{index}/3] {path.name}", flush=True)
        subprocess.run([
            sys.executable, "-u", "-m", f"toolforge.{module}",
            "--config", args.config, "--name", path.name, *options,
        ], check=True)

    before = read_json(base / "summary.json")["results"]
    summary = read_json(after / "summary.json")
    print(f"\n{'Exact match':<26} {'Base':>9} {'SFT':>9} {'Delta (pp)':>12}")
    for key, result in summary["results"].items():
        if key in summary.get("skipped_deltas", {}):
            print(f"{key:<26} {'—':>9} {result['exact_match']:>9.2%} {'—':>12}")
            continue
        delta = summary["delta"][key]["exact_match"] * 100
        print(f"{key:<26} {before[key]['exact_match']:>9.2%} {result['exact_match']:>9.2%} {delta:>+12.2f}")
        for kind, group in summary.get("no_call_by_type", {}).get(key, {}).items():
            if "delta_exact_match" in group:
                diff = group["delta_exact_match"]
                value = group["exact_match"]
                print(f"  {kind:<24} {value - diff:>9.2%} {value:>9.2%} {100 * diff:>+12.2f}")


def main():
    cli = argparse.ArgumentParser(prog="./colab/runtime.sh")
    commands = cli.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", description=__doc__)
    run.add_argument("--name", help="Experiment prefix (default: UTC timestamp)")
    run.add_argument("--mode", choices=["lora", "full"], help="Override sft.mode in YAML")
    run.add_argument("--train-data", help="Use step4-all for the full dataset (omit for Step 3)")
    run.add_argument("--warm-start", action="store_true", help="Load v2 LoRA and train only the added rows")
    run.add_argument("--micro-batch-size", type=int, help="Set a fixed training batch and bypass LoRA memory probing")
    run.add_argument("--config", default=ROOT / "configs/experiment.yaml", help="YAML configuration")
    run.add_argument("--smoke", action="store_true", help="Two rows per split, two optimizer steps")
    sync = commands.add_parser("sync", description="Retry saving a completed local stage to Drive.")
    sync.add_argument("name", help="Local stage name, e.g. warmup-lora")
    args = cli.parse_args()
    try:
        if args.action == "sync":
            sync_run(args.name)
        else:
            run_experiment(args)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (ValueError, OSError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
