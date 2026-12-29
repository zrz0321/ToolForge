"""Single-GPU LoRA checkpoints, separate from completed Drive runs."""

import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from . import common

# The frozen model and tokenizer are already in the runtime archive.
FILES = {"adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
         "scheduler.pt", "rng_state.pth", "trainer_state.json"}


def directory(name):
    return common.DRIVE / "checkpoints" / common.run_path(name).name


def snapshots(name):
    found = []
    for path in directory(name).glob("toolforge-step-*.zip"):
        match = re.fullmatch(r"toolforge-step-(\d+)\.zip", path.name)
        if match and path.is_file():
            found.append((int(match[1]), path))
    return sorted(found, reverse=True)


def training_spec(config, bf16):
    """Check the inputs that affect the optimizer, model and example order."""
    sft = config["sft"]
    return {
        "training_manifest": sft["training_data"]["manifest_sha256"],
        "seed": config["seed"], "bf16": bf16, "lora": sft["lora"],
        "epochs": sft["epochs"], "learning_rate": float(sft["learning_rate"]["lora"]),
        "warmup_ratio": sft["warmup_ratio"], "group_by_length": sft.get("group_by_length", False),
        "effective_batch": sft["train_batch_size"] * sft["gradient_accumulation_steps"],
    }


def resume_spec(spec):
    # Resume uses the saved micro-batch, even for archives created under an older probe budget.
    lora = {k: v for k, v in spec.get("lora", {}).items() if k not in {"target_vram_gib", "vram_reserve_mib"}}
    return {**spec, "lora": lora}


def files(spec):
    if spec.get("kind") == "grpo-v1":
        return FILES | {"rollouts.jsonl"}
    return FILES if spec["bf16"] else FILES | {"scaler.pt"}


def save(name, source, step, spec, micro):
    if common.read_json(source / "trainer_state.json")["global_step"] != step:
        raise ValueError(f"Unexpected Trainer step in {source}")
    folder = directory(name)
    if not common.DRIVE.parent.is_dir():
        raise FileNotFoundError(f"Google Drive is not mounted at {common.DRIVE.parent}")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"toolforge-step-{step}.zip"
    if target.exists():
        raise FileExistsError(f"Checkpoint already exists: {target}")
    # Pack locally without compression. Publish only after the single Drive copy finishes.
    with tempfile.TemporaryDirectory(dir=source.parent) as local, \
            tempfile.TemporaryDirectory(prefix=".upload-", dir=folder) as staging:
        archive = Path(local) / target.name
        with ZipFile(archive, "w") as bundle:
            for filename in sorted(files(spec)):
                bundle.write(source / filename, filename)
            bundle.writestr("toolforge.json", json.dumps({"spec": spec, "micro_batch_size": micro}))
        staged = Path(staging) / target.name
        shutil.copyfile(archive, staged)
        staged.rename(target)
    print(f"Saved step {step} to {target}", flush=True)
    for _, old in snapshots(name)[2:]:
        old.unlink()


def restore(name, local, spec):
    """Extract only known Trainer files from a trusted, matching run."""
    available = snapshots(name)
    if not available:
        raise FileNotFoundError(f"No Drive checkpoint in {directory(name)}")
    for step, archive in available:
        try:
            with ZipFile(archive) as bundle:
                meta = json.loads(bundle.read("toolforge.json"))
                if resume_spec(meta["spec"]) != resume_spec(spec):
                    raise ValueError("Checkpoint training data, precision or training settings differ")
                if json.loads(bundle.read("trainer_state.json"))["global_step"] != step:
                    raise ValueError("Unexpected checkpoint step")
                # A partial extraction cannot affect another attempt or the original files.
                with tempfile.TemporaryDirectory(dir=local) as staging:
                    for filename in sorted(files(spec)):
                        bundle.extract(filename, staging)
                    path = local / f"resume-{step}"
                    Path(staging).rename(path)
            print(f"Resuming {name} at step {step} from Drive", flush=True)
            return path, step, meta["micro_batch_size"]
        except (BadZipFile, KeyError, json.JSONDecodeError) as error:
            print(f"Skipping incomplete checkpoint {archive}: {error}", flush=True)
    raise ValueError(f"No readable checkpoint in {directory(name)}")


def drive_callback(name, spec, micro):
    from transformers import TrainerCallback

    class DriveCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            # At the final step the normal export and result sync take over.
            if state.is_world_process_zero and state.global_step < state.max_steps:
                source = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                try:
                    save(name, source, state.global_step, spec, micro)
                except OSError as error:
                    print(f"WARNING: Drive checkpoint failed at step {state.global_step}: {error}. "
                          "Continuing training with the previous saves intact.", flush=True)

    return DriveCheckpoint()
