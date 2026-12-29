"""Shared paths and reproducibility metadata. All heavyweight imports stay on Colab."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("TOOLFORGE_HOME", "/content/toolforge-runtime"))
MODEL = HOME / "model"
DATA = HOME / "data"
RUNS = Path(os.environ.get("TOOLFORGE_RUNS", "/content/toolforge-runs"))
DRIVE = Path(os.environ.get("TOOLFORGE_DRIVE", "/content/drive/MyDrive/ToolForge"))


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    return cli


def load_config(path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def data_settings(config):
    return {
        "seed": config["seed"],
        "model": config["model"],
        "data": config["data"],
        "max_length": config["sft"]["max_length"],
        "max_model_len": config["inference"]["max_model_len"],
        "max_new_tokens": config["inference"]["max_new_tokens"],
    }


def load_split(name, config):
    manifest = read_json(DATA / "manifest.json")
    if manifest["settings"] != data_settings(config):
        raise ValueError("Data settings changed. Rebuild the splits on the CPU runtime.")
    path = DATA / f"{name}.jsonl"
    if digest(path) != manifest["splits"][name]["sha256"]:
        raise ValueError(f"{path} does not match its manifest")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def run_path(name):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Expected a single run name without directory components")
    return RUNS / name


def destination(name):
    # Never create the missing mount point on the runtime's ephemeral disk.
    if not DRIVE.parent.is_dir():
        raise FileNotFoundError(f"Mount Google Drive first. Missing {DRIVE.parent}")
    target = DRIVE / "runs" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Run already saved at {target}. Choose another name.")
    return target


def check_new_run(name):
    path = run_path(name)
    if path.exists():
        raise FileExistsError(f"Run already exists at {path}. Choose another name.")
    target = destination(name)
    # Probe write access before spending GPU time.
    with tempfile.TemporaryFile(dir=target.parent):
        pass
    return path


def sync_run(name):
    source = run_path(name)
    if not (source / "_SUCCESS").is_file():
        raise ValueError(f"No completed local run at {source}")
    target = destination(name)
    print(f"Saving {source} to Drive ...", flush=True)

    # W&B creates convenience symlinks, including links outside the run directory.
    def skip_links(directory, files):
        return [f for f in files if (Path(directory) / f).is_symlink()]

    with tempfile.TemporaryDirectory(prefix=".upload-", dir=target.parent) as staging:
        staged = Path(staging) / name
        shutil.copytree(source, staged, ignore=skip_links)
        staged.rename(target)
    print(f"Saved to {target}", flush=True)


def finish_run(path):
    (path / "_SUCCESS").touch()
    try:
        sync_run(path.name)
    except OSError:
        print(f"Local results kept at {path}. Retry with ./colab/runtime.sh sync {shlex.quote(path.name)}", flush=True)
        raise


def runtime_hashes():
    return {
        "protocol_sha256": digest(ROOT / "toolforge/protocol.py"),
        "manifest_sha256": digest(DATA / "manifest.json"),
        "uv_lock_sha256": digest(HOME / "uv.lock"),
    }


def new_run(name, config):
    import yaml

    path = check_new_run(name)
    path.mkdir(parents=True, exist_ok=False)
    (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(path / "metadata.json", {"git_commit": revision(), **runtime_hashes()})
    return path


def start_wandb(config, path, job_type):
    settings = config["wandb"]
    if settings["mode"] == "disabled":
        return None
    import wandb

    return wandb.init(
        project=settings["project"], name=path.name, job_type=job_type,
        config=config, mode=settings["mode"], dir=str(path),
    )
