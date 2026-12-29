"""Train from the base model with TRL's completion-only token cross-entropy."""

import heapq
from itertools import islice

from . import checkpoints
from .batch_probe import DEFAULT_RESERVE_MIB, memory_target, probe_lora_batch
from .common import (
    MODEL, check_new_run, finish_run, load_config, load_split, new_run, parser, start_wandb, write_json,
)
from .progress import Progress
from .protocol import compact, sft_features
from .report import save_report
from .step4 import load_training
from .training_data import describe_mix, training_rows


def batch_settings(settings, micro_batch_size=None, smoke=False):
    """Resolve a single-GPU batch override without changing the optimizer batch."""
    original = settings["train_batch_size"]
    accumulation = settings["gradient_accumulation_steps"]
    size = original if micro_batch_size is None else micro_batch_size
    if any(type(n) is not int or n < 1 for n in (original, accumulation, size)):
        raise ValueError("Batch size and gradient accumulation must be positive integers")
    effective = original * accumulation
    if effective % size:
        raise ValueError(f"--micro-batch-size must divide the configured effective batch ({effective})")
    return {
        "train_batch_size": size,
        "gradient_accumulation_steps": 1 if smoke else effective // size,
        "group_by_length": size > 1 and settings.get("group_by_length", False),
    }


def smoke_records(records, batch_size):
    """Exercise long padded batches when trying increased parallelism."""
    if batch_size == 1:
        return list(islice(records, 4))
    longest = heapq.nlargest(2 * batch_size, records, key=lambda r: len(r["input_ids"]))
    if len(longest) < 2 * batch_size:
        raise ValueError("The smoke test requires two complete micro-batches of training data")
    return longest


def encode_rows(rows, tokenizer, max_length, smoke=False, batch_size=1):
    encoded = (sft_features(row, tokenizer) for row in rows)
    records, selected = choose_smoke_subset(encoded, rows, batch_size) if smoke else (list(encoded), rows)
    if any(len(r["input_ids"]) > max_length for r in records):
        raise ValueError("Overlength example. Rebuild the splits with the current template.")
    return records, selected


def choose_smoke_subset(records, rows, batch_size):
    indexed = (dict(record, source_index=i) for i, record in enumerate(records))
    subset = smoke_records(indexed, batch_size)
    return subset, [rows[r.pop("source_index")] for r in subset]


def training_progress(validation_batches):
    """Keep Transformers optional for the CPU-only CLI and offline tests."""
    from transformers import TrainerCallback

    class TrainingProgress(TrainerCallback):
        train = None
        validation = None
        detail = ""

        def on_train_begin(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                self.train = Progress("Train", state.max_steps, "step", initial=state.global_step)

        def on_step_end(self, args, state, control, **kwargs):
            # Trainer's global_step counts optimizer updates, including gradient accumulation.
            if self.train and state.global_step < state.max_steps:
                self.train.update(state.global_step - self.train.done, self.detail)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if self.train and logs and "loss" in logs:
                self.detail = f"loss {logs['loss']:.4f}"
                if logs.get("learning_rate") is not None:
                    self.detail += f" lr {logs['learning_rate']:.2g}"
                if state.global_step < state.max_steps and self.train.tty:
                    self.train.update(0, self.detail, force=True)

        def on_epoch_end(self, args, state, control, **kwargs):
            if self.train:
                self.train.update(state.global_step - self.train.done, self.detail,
                                  newline=True, finished=state.global_step >= state.max_steps)

        def on_prediction_step(self, args, state, control, eval_dataloader=None, **kwargs):
            if not self.train:
                return
            if self.validation is None:
                batches = len(eval_dataloader) if eval_dataloader is not None else validation_batches
                self.validation = Progress("Valid", batches, "batch")
            self.validation.update(1)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if self.validation:
                loss = (metrics or {}).get("eval_loss")
                self.validation.finish(f"loss {loss:.4f}" if loss is not None else "")
                # Validation time would inflate the next epoch's training ETA.
                self.train.start += self.validation.last - self.validation.start
                self.validation = None

    return TrainingProgress()


def main():
    cli = parser(__doc__)
    cli.add_argument("--name", required=True)
    cli.add_argument("--mode", choices=["lora", "full"], help="Override YAML training mode")
    cli.add_argument("--train-data", help="Use step4-all for the full dataset (omit for Step 3)")
    cli.add_argument("--warm-start", action="store_true", help="Load v2 LoRA and train only the added rows")
    cli.add_argument("--resume-from", help="Resume full-dataset LoRA from a trusted Drive run name")
    cli.add_argument("--micro-batch-size", type=int, help="Set a fixed training batch and bypass LoRA memory probing")
    cli.add_argument("--smoke", action="store_true", help="Two updates without accumulation, using long samples for larger batches")
    args = cli.parse_args()
    config = load_config(args.config)
    settings = config["sft"]
    mode = settings["mode"] = args.mode or settings["mode"]
    settings["smoke"] = args.smoke
    if mode not in ("lora", "full"):
        cli.error("Expected lora or full")
    if args.warm_start and (not args.train_data or mode != "lora"):
        cli.error("--warm-start requires --train-data and LoRA training")
    if args.resume_from and (not args.train_data or mode != "lora" or args.warm_start
                             or args.smoke or args.micro_batch_size is not None):
        cli.error("--resume-from requires a full Step 4 LoRA run and restores its own batch size")
    try:
        target = memory_target(settings, mode, args.micro_batch_size)
        plan = batch_settings(settings, args.micro_batch_size, args.smoke)
        output = check_new_run(args.name)
        if args.resume_from != args.name and checkpoints.snapshots(args.name):
            cli.error(f"Drive checkpoints exist. Use --resume-from {args.name} or choose a new name")
    except (ValueError, OSError) as error:
        cli.error(str(error))

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from transformers.trainer_callback import PrinterCallback
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a GPU runtime")
    set_seed(config["seed"])
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tokenizer.padding_side = "right"

    if args.train_data:
        rows, warm_adapter = load_training(config, args.train_data, args.warm_start)
    else:
        rows, warm_adapter = training_rows(config, tokenizer), None
    full_dataset = bool(args.train_data) and settings["training_data"]["full_dataset"] and not args.smoke
    interval = config["step4"].get("checkpoint_steps", 0) if full_dataset and mode == "lora" else 0
    if type(interval) is not int or interval < 0:
        cli.error("step4.checkpoint_steps must be a non-negative integer")
    if args.resume_from and not interval:
        cli.error("--resume-from requires all Step 4 data and a positive step4.checkpoint_steps")
    resume = None
    trainer_dir = output
    if interval:
        # Keep the Trainer's local copies out of the final Drive results upload.
        trainer_dir = output.parent / ".checkpoints" / args.name
        trainer_dir.mkdir(parents=True, exist_ok=True)
        spec = checkpoints.training_spec(config, bf16)
        if args.resume_from:
            try:
                resume, step, size = checkpoints.restore(args.resume_from, trainer_dir, spec)
                plan = batch_settings(settings, size)
            except (ValueError, OSError) as error:
                cli.error(str(error))
            target = None
            settings["resumed_from"] = {"name": args.resume_from, "step": step}
    records, selected = encode_rows(rows, tokenizer, settings["max_length"],
                                    args.smoke and target is None, plan["train_batch_size"])
    del rows
    # Full SFT uses fp32 master weights with AMP. LoRA freezes the lower-precision base.
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=dtype if mode == "lora" else torch.float32,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    adapter = None
    if mode == "lora":
        lora = settings["lora"]
        if warm_adapter:
            print(f"Warm start from {warm_adapter} with a fresh optimizer and scheduler", flush=True)
            model = PeftModel.from_pretrained(model, str(warm_adapter), is_trainable=True, local_files_only=True)
        else:
            adapter = LoraConfig(
                task_type="CAUSAL_LM", r=lora["r"], lora_alpha=lora["alpha"],
                lora_dropout=lora["dropout"], target_modules=lora["target_modules"], bias="none",
            )
        if adapter is not None and (target is not None or resume):
            model = get_peft_model(model, adapter)
            adapter = None  # The trainer receives the already-wrapped model.
        if target is not None:
            effective = settings["train_batch_size"] * settings["gradient_accumulation_steps"]
            reserve = lora.get("vram_reserve_mib", DEFAULT_RESERVE_MIB)
            size, trials = probe_lora_batch(model, records, effective, target, dtype, smoke=args.smoke,
                                             reserve_mib=reserve)
            plan = batch_settings(settings, size, args.smoke)
            settings["batch_probe"] = {"target_gib": target, "reserve_mib": reserve, "trials": trials}
            if args.smoke:
                records, selected = choose_smoke_subset(records, selected, size)

    settings.update(plan)
    micro = settings["train_batch_size"]
    accumulation = settings["gradient_accumulation_steps"]
    settings["training_mix"] = describe_mix(selected, log=not full_dataset)
    if args.smoke and micro > 1:
        print(f"Smoke test: {len(records)} longest training examples, "
              f"up to {len(records[0]['input_ids'])} tokens", flush=True)
    train = Dataset.from_list(records)
    del records
    valid, _ = encode_rows(load_split("validation", config), tokenizer, settings["max_length"], args.smoke)
    validation = Dataset.from_list(valid)
    path = new_run(args.name, config)
    with (path / "no_call_train.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected:
            if "no_call_type" in row:
                stream.write(compact(row) + "\n")
    print(f"Training {mode} in {path} ({len(train)} train, {len(validation)} validation)", flush=True)
    print(f"{torch.cuda.get_device_name()}: {micro} examples x {accumulation} accumulation steps "
          f"= {micro * accumulation} examples/update, group_by_length={settings['group_by_length']}", flush=True)

    batch_size = settings["eval_batch_size"]
    callbacks = [training_progress((len(validation) + batch_size - 1) // batch_size)]
    saving = {"save_strategy": "no"}
    if interval:
        saving = dict(save_strategy="steps", save_steps=interval, save_total_limit=2, save_only_model=False)
        callbacks.append(checkpoints.drive_callback(args.name, spec, micro))
        print(f"Drive checkpoints every {interval} steps in {checkpoints.directory(args.name)}", flush=True)
    # Include the last, partial optimizer batch in the single full-data epoch.
    max_steps = 2 if args.smoke else -1
    if full_dataset and settings["epochs"] == 1:
        effective = micro * accumulation
        max_steps = (len(train) + effective - 1) // effective
    run = start_wandb(config, path, "sft")
    training_args = SFTConfig(
        output_dir=str(trainer_dir), run_name=path.name,
        seed=config["seed"], data_seed=config["seed"],
        max_length=settings["max_length"], completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True}, packing=False,
        learning_rate=float(settings["learning_rate"][mode]), warmup_ratio=settings["warmup_ratio"],
        num_train_epochs=settings["epochs"], max_steps=max_steps,
        per_device_train_batch_size=micro, group_by_length=settings["group_by_length"],
        per_device_eval_batch_size=settings["eval_batch_size"],
        gradient_accumulation_steps=accumulation,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16,
        logging_steps=1 if args.smoke else settings["logging_steps"], disable_tqdm=True,
        eval_strategy="epoch", prediction_loss_only=True, **saving,
        report_to=["wandb"] if run else [],
    )
    trainer = SFTTrainer(
        model=model, args=training_args, train_dataset=train, eval_dataset=validation,
        processing_class=tokenizer, peft_config=adapter,
        callbacks=callbacks,
    )
    # Only replace the console printer. Trainer history and W&B logging stay active.
    trainer.remove_callback(PrinterCallback)
    # Verify the installed collator honors the prefix and padding masks before training.
    sample = [train[0], train[-1]]
    labels = trainer.data_collator(sample)["labels"].tolist()
    for item, actual in zip(sample, labels, strict=True):
        expected = [t if mask else -100 for t, mask in zip(item["input_ids"], item["completion_mask"])]
        if actual != expected + [-100] * (len(actual) - len(expected)):
            raise RuntimeError("SFT labels do not match the completion mask")

    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=str(resume)) if resume else trainer.train()
    performance = {
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "micro_batch_size": micro,
        "gradient_accumulation_steps": accumulation,
        "effective_batch_size": micro * accumulation,
    }
    if target is not None:
        performance["target_vram_gib"] = target
    # Trainer times only this process but may count samples from before the restart.
    if resume and settings["epochs"] == 1 and result.metrics.get("train_runtime"):
        elapsed = result.metrics["train_runtime"]
        performance["resumed_samples_per_second"] = (len(train) - step * micro * accumulation) / elapsed
        print(f"Resumed throughput {performance['resumed_samples_per_second']:.2f} samples/s", flush=True)
    elif not resume and "train_samples_per_second" in result.metrics:
        print(f"Throughput {result.metrics['train_samples_per_second']:.2f} samples/s", flush=True)
    print(f"PyTorch peak allocated {performance['peak_allocated_gib']:.2f} GiB, "
          f"peak reserved {performance['peak_reserved_gib']:.2f} GiB", flush=True)
    trainer.model.config.use_cache = True
    export = path / "export"
    trainer.save_model(str(export))
    tokenizer.save_pretrained(export)
    metrics = {
        "train": result.metrics, "history": trainer.state.log_history, "performance": performance,
        "training_mix": settings["training_mix"],
    }
    if target is not None:
        metrics["batch_probe"] = settings["batch_probe"]
    if args.train_data:
        metrics["training_data"] = settings["training_data"]
    if resume:
        metrics["resumed_from"] = settings["resumed_from"]
    write_json(path / "metrics.json", metrics)
    if run:
        run.summary.update(performance)
        run.finish()
    print(f"{mode} export: {export}")
    save_report(path)
    finish_run(path)


if __name__ == "__main__":
    main()
