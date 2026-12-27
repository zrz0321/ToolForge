"""Run baseline, warm-up SFT and re-evaluation in separate GPU processes."""

import argparse
import subprocess
import sys
from datetime import datetime, timezone

from .common import ROOT, check_new_run, load_config, read_json, sync_run


def run_experiment(args):
    mode = args.mode or load_config(args.config)["sft"]["mode"]
    if mode not in {"lora", "full"}:
        raise ValueError("Expected lora or full")
    group = args.name or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    if args.smoke:
        group += "-smoke"
    base = check_new_run(f"{group}-base")
    trained = check_new_run(f"{group}-{mode}")
    after = check_new_run(f"{trained.name}-eval")
    limit = ["--limit", "2"] if args.smoke else []
    stages = [
        ("evaluate", base, limit),
        ("train", trained, ["--mode", mode] + (["--smoke"] if args.smoke else [])),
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
        delta = summary["delta"][key]["exact_match"] * 100
        print(f"{key:<26} {before[key]['exact_match']:>9.2%} {result['exact_match']:>9.2%} {delta:>+12.2f}")


def main():
    cli = argparse.ArgumentParser(prog="./colab/runtime.sh")
    commands = cli.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", description=__doc__)
    run.add_argument("--name", help="Experiment prefix (default: UTC timestamp)")
    run.add_argument("--mode", choices=["lora", "full"], help="Override sft.mode in YAML")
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
