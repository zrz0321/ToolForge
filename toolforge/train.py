"""Warm-up SFT with TRL's completion-only token cross-entropy."""

from .common import MODEL, finish_run, load_config, load_split, new_run, parser, start_wandb, write_json
from .protocol import sft_features


def main():
    cli = parser(__doc__)
    cli.add_argument("--name", required=True)
    cli.add_argument("--mode", choices=["lora", "full"], help="Override YAML training mode")
    cli.add_argument("--smoke", action="store_true", help="Two optimizer steps, four validation rows")
    args = cli.parse_args()
    config = load_config(args.config)
    settings = config["sft"]
    mode = settings["mode"] = args.mode or settings["mode"]
    settings["smoke"] = args.smoke
    if mode not in ("lora", "full"):
        cli.error("Expected lora or full")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a GPU runtime")
    set_seed(config["seed"])
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tokenizer.padding_side = "right"

    def features(split):
        rows = load_split(split, config)
        if args.smoke:
            rows = rows[:4]
        records = [sft_features(row, tokenizer) for row in rows]
        if any(len(r["input_ids"]) > settings["max_length"] for r in records):
            raise ValueError("Overlength example. Rebuild the splits with the current template.")
        return Dataset.from_list(records)

    train, validation = features("sft_train"), features("validation")
    path = new_run(args.name, config)
    print(f"Training {mode} in {path} ({len(train)} train, {len(validation)} validation)", flush=True)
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
        adapter = LoraConfig(
            task_type="CAUSAL_LM", r=lora["r"], lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"], target_modules=lora["target_modules"], bias="none",
        )

    run = start_wandb(config, path, "sft")
    training_args = SFTConfig(
        output_dir=str(path), run_name=path.name,
        seed=config["seed"], data_seed=config["seed"],
        max_length=settings["max_length"], completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True}, packing=False,
        learning_rate=float(settings["learning_rate"][mode]), warmup_ratio=settings["warmup_ratio"],
        num_train_epochs=settings["epochs"], max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=settings["train_batch_size"],
        per_device_eval_batch_size=settings["eval_batch_size"],
        gradient_accumulation_steps=1 if args.smoke else settings["gradient_accumulation_steps"],
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=not bf16,
        logging_steps=1 if args.smoke else settings["logging_steps"],
        eval_strategy="epoch", prediction_loss_only=True, save_strategy="no",
        report_to=["wandb"] if run else [],
    )
    trainer = SFTTrainer(
        model=model, args=training_args, train_dataset=train, eval_dataset=validation,
        processing_class=tokenizer, peft_config=adapter,
    )
    # Verify the installed collator honors the prefix and padding masks before training.
    sample = [train[0], train[-1]]
    labels = trainer.data_collator(sample)["labels"].tolist()
    for item, actual in zip(sample, labels, strict=True):
        expected = [t if mask else -100 for t, mask in zip(item["input_ids"], item["completion_mask"])]
        if actual != expected + [-100] * (len(actual) - len(expected)):
            raise RuntimeError("SFT labels do not match the completion mask")

    result = trainer.train()
    trainer.model.config.use_cache = True
    export = path / "export"
    trainer.save_model(str(export))
    tokenizer.save_pretrained(export)
    write_json(path / "metrics.json", {"train": result.metrics, "history": trainer.state.log_history})
    if run:
        run.finish()
    print(f"{mode} export: {export}")
    finish_run(path)


if __name__ == "__main__":
    main()
