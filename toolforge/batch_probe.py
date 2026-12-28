"""Size single-GPU LoRA batches with forward/backward passes and no weight updates."""

import gc
import math


GIB = 2**30
DEFAULT_RESERVE_MIB = 64


def memory_target(settings, mode, override):
    if mode != "lora" or override is not None:
        return None
    target = settings.get("lora", {}).get("target_vram_gib")
    if target is not None and (type(target) not in (float, int) or not math.isfinite(target) or target <= 0):
        raise ValueError("sft.lora.target_vram_gib must be a positive number or null")
    reserve = settings.get("lora", {}).get("vram_reserve_mib", DEFAULT_RESERVE_MIB)
    if target is not None and (type(reserve) is not int or reserve < 0):
        raise ValueError("sft.lora.vram_reserve_mib must be a non-negative integer")
    return target


def choose_batch(effective, max_batch, target, total, measure, *, reserve_mib=DEFAULT_RESERVE_MIB):
    """Stop near the target while respecting the device's physical memory limit."""
    if max_batch < 1:
        raise ValueError("Not enough training samples for the batch probe")
    headroom_limit = total - reserve_mib / 1024
    ceiling = min(target * 1.05, headroom_limit)
    print(f"  probe ceiling {ceiling:.2f} GiB (reserve {reserve_mib} MiB)", flush=True)
    trials = []
    chosen = None
    for size in range(1, min(effective, max_batch) + 1):
        if effective % size:
            continue
        peak = measure(size)
        trials.append({"micro_batch_size": size, "estimated_peak_gib": peak})
        if peak is None:
            print(f"  batch {size}: CUDA OOM, stopping probe", flush=True)
            break
        print(f"  batch {size}: estimated peak {peak:.2f} GiB", flush=True)
        if peak > ceiling:
            if size == 1:
                print("  The smallest batch exceeds the budget. Using one example per pass.", flush=True)
                chosen = 1
            else:
                print(f"  batch {size} exceeds the probe ceiling, keeping batch {chosen}", flush=True)
            break
        chosen = size
        if peak >= 0.95 * min(target, headroom_limit):
            break
    if chosen is None:
        raise RuntimeError("The longest example does not fit on this GPU even at batch size 1.")
    return chosen, trials


def probe_lora_batch(model, records, effective, target, dtype, smoke=False, *, reserve_mib=DEFAULT_RESERVE_MIB):
    """Probe real LoRA gradients without stepping an optimizer or advancing the training RNG."""
    import torch

    if not records:
        raise ValueError("LoRA training requires at least one example")
    device = torch.cuda.current_device()
    longest = max(records, key=lambda row: len(row["input_ids"]))
    tokens = longest["input_ids"]
    labels = [t if keep else -100 for t, keep in zip(tokens, longest["completion_mask"], strict=True)]
    model.to(device)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    _, total = torch.cuda.mem_get_info(device)
    # AdamW creates two moment buffers at the first update. The probe never updates weights.
    moments = 2 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    print(f"LoRA batch probe: target {target:g} GiB, GPU {total / GIB:.2f} GiB, "
          f"longest sequence {len(tokens)} tokens", flush=True)

    def one_pass(size):
        # Ignore cached blocks from smaller trials. The model itself remains on device.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        # Padding a batch to its longest sequence costs approximately this much memory.
        inputs = torch.tensor([tokens] * size, device=device)
        targets = torch.tensor([labels] * size, device=device)
        with torch.autocast("cuda", dtype=dtype):
            outputs = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=targets)
        loss = outputs.loss
        # Approximate the FP32 outputs and shifted logits used for TRL token accuracy.
        with torch.no_grad():
            logits = outputs.logits.float()
            del outputs
            logits[..., :-1, :].contiguous().argmax(dim=-1)
            del logits
        loss.backward()
        torch.cuda.synchronize(device)
        # Include CUDA context and other allocations outside the PyTorch allocator.
        free, _ = torch.cuda.mem_get_info(device)
        external = max(0, total - free - torch.cuda.memory_reserved(device))
        return (external + torch.cuda.max_memory_reserved(device) + moments) / GIB

    def measure(size):
        try:
            return one_pass(size)
        except torch.cuda.OutOfMemoryError:
            pass
        finally:
            model.zero_grad(set_to_none=True)
        # Release the failed pass's traceback before clearing the allocator cache.
        gc.collect()
        torch.cuda.empty_cache()
        return None

    try:
        with torch.random.fork_rng(devices=[device]):
            max_batch = len(records) // 2 if smoke else len(records)
            size, trials = choose_batch(effective, max_batch, target, total / GIB, measure,
                                        reserve_mib=reserve_mib)
            print(f"LoRA batch probe selected {size} examples per pass", flush=True)
            return size, trials
    finally:
        model.gradient_checkpointing_disable()
        torch.cuda.empty_cache()
