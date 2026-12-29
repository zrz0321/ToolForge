"""Single-GPU GRPO. vLLM samples the exported actor, verl supplies the learning objective."""

from dataclasses import dataclass

from .engine import BatchEngine, decode_completion


@dataclass
class Draw:
    tokens: list
    text: str
    finish_reason: str


def advantages(rewards):
    """One outcome per draw. Expand the scalar to its actual response length during training."""
    import numpy as np
    import torch
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    values = torch.tensor(rewards, dtype=torch.float32)
    groups, n = values.shape
    if n < 2:
        raise ValueError("GRPO needs multiple draws per question")
    scores = values.reshape(-1, 1)
    adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=scores, response_mask=torch.ones_like(scores),
        index=np.repeat(np.arange(groups), n), norm_adv_by_std_in_grpo=True,
    )
    return adv.flatten().tolist()


def loss_config(clip):
    from omegaconf import OmegaConf

    return OmegaConf.create({"clip_ratio": clip, "clip_ratio_low": clip, "clip_ratio_high": clip})


def objective(logp, ref_logp, advantage, cfg, kl_coef):
    """One on-policy update per rollout, as in verl's single-minibatch, single-epoch actor."""
    import torch
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, kl_penalty

    # One optimization pass. Recompute old and new logits before the step using the
    # same full softmax. Top-p truncation applies only to vLLM generation.
    pg, _ = compute_policy_loss_vanilla(
        old_log_prob=logp.detach(), log_prob=logp,
        advantages=torch.full_like(logp, advantage), response_mask=torch.ones_like(logp),
        loss_agg_mode="seq-mean-token-mean", config=cfg,
    )
    kl = kl_penalty(logp, ref_logp, "low_var_kl").mean() if ref_logp is not None else logp.new_zeros(())
    return pg + kl_coef * kl, kl.detach()


def weighted_inputs(prompts, draws, adv):
    """With dropout off, identical responses to one prompt have identical gradients."""
    offset = 0
    for prompt, group in zip(prompts, draws, strict=True):
        counts = {}
        for sample in group:
            key = (tuple(sample.tokens), adv[offset])
            counts[key] = counts.get(key, 0) + 1
            offset += 1
        for (tokens, advantage), count in counts.items():
            yield prompt, list(tokens), advantage, count
    if offset != len(adv):
        raise ValueError("GRPO response and advantage counts differ")


def token_logprobs(model, prompt_ids, output_ids, temperature):
    """Only compute vocabulary logits for positions predicting the response, including EOS."""
    import torch

    if not prompt_ids or not output_ids:
        raise ValueError("Empty prompt or response tokens")
    ids = torch.tensor([prompt_ids + output_ids], dtype=torch.long, device=model.device)
    n = len(output_ids)
    logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=n).logits
    if logits.shape[1] != n:
        raise ValueError("Expected Qwen3 to honor logits_to_keep")
    targets = ids[:, -n:]
    return -torch.nn.functional.cross_entropy(
        logits[0].float() / temperature, targets[0], reduction="none",
    ).unsqueeze(0)


class Rollout:
    """Keep one vLLM worker alive. Each updated adapter has a new cache identity."""

    def __init__(self, model, adapter, settings, inference, longest):
        self.settings = settings
        opts = dict(inference, batch_size=settings["max_num_seqs"],
                    gpu_memory_utilization=settings["gpu_memory_utilization"],
                    max_model_len=longest + inference["max_new_tokens"])
        self.engine = BatchEngine(model, opts, settings["seed"], adapter)

    def draw(self, prompts, adapter, version, seed):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        n = self.settings["group_size"]
        inputs = [{"prompt_token_ids": list(ids)} for ids in prompts for _ in range(n)]
        params = [
            SamplingParams(seed=seed + j, temperature=self.settings["temperature"],
                           top_p=self.settings["top_p"], max_tokens=self.engine.sampling.max_tokens,
                           stop_token_ids=[self.engine.tokenizer.eos_token_id])
            for j in range(len(inputs))
        ]
        request = LoRARequest(f"grpo-{version}", version + 1, str(adapter.resolve()))
        outputs = self.engine.llm.generate(inputs, params, lora_request=request, use_tqdm=False)
        if len(outputs) != len(inputs):
            raise ValueError("Missing vLLM completions")
        draws = []
        for item in outputs:
            out, = item.outputs
            ids = list(out.token_ids)
            if not ids or out.finish_reason not in ("stop", "length"):
                raise ValueError(f"Incomplete vLLM output: {out.finish_reason}")
            draws.append(Draw(ids, decode_completion(self.engine.tokenizer, ids), out.finish_reason))
        return [draws[i:i+n] for i in range(0, len(draws), n)]


class Policy:
    def __init__(self, base, initial, current, settings, *, device="cuda"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        self.settings = settings
        self.cfg = loss_config(settings["clip_ratio"])
        backbone = AutoModelForCausalLM.from_pretrained(
            str(base), local_files_only=True, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        )
        self.model = PeftModel.from_pretrained(backbone, str(current), is_trainable=True, local_files_only=True)
        if settings["kl_coef"]:
            self.model.load_adapter(str(initial), adapter_name="reference", is_trainable=False,
                                    local_files_only=True)
        self.model.set_adapter("default")
        self.model.to(device)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # vLLM has no training dropout. Keep the teacher-forced policy deterministic as well.
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        trainable = {key: p for key, p in self.model.named_parameters() if p.requires_grad}
        if not trainable or any("lora_" not in k or ".default." not in k for k in trainable):
            raise ValueError("Only actor LoRA weights may be trainable")
        self.params = list(trainable.values())
        self.optimizer = torch.optim.AdamW(self.params, lr=settings["learning_rate"], weight_decay=0)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)

    def update(self, prompts, draws, rewards, *, probe=False):
        import torch

        adv = advantages(rewards)
        # No policy gradient for a constant group. Keep its KL term in a mixed batch.
        if not any(adv) and not probe:
            return {"updated": False, "grad_norm": 0.0, "kl": None}
        inputs = list(weighted_inputs(prompts, draws, adv))
        temperature = self.settings["temperature"]
        beta = self.settings["kl_coef"]
        refs = [None] * len(inputs)
        self.optimizer.zero_grad(set_to_none=True)
        if beta:
            with torch.no_grad():
                self.model.set_adapter("reference")
                self.model.eval()
                refs = [token_logprobs(self.model, p, y, temperature) for p, y, _, _ in inputs]
                self.model.set_adapter("default")
        self.model.train()
        total_kl = 0.0
        for (p, y, a, count), ref in zip(inputs, refs, strict=True):
            if not beta and not a and not probe:
                continue
            logp = token_logprobs(self.model, p, y, temperature)
            loss, kl = objective(logp, ref, a, self.cfg, beta)
            (loss * (count / len(adv))).backward()
            total_kl += kl.item() * count
            del logp, loss
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.settings["max_grad_norm"],
                                              error_if_nonfinite=True).item()
        updated = bool(any(adv) and norm > 0)
        if updated:
            self.optimizer.step()
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return {"updated": updated, "grad_norm": norm, "kl": total_kl / len(adv)}

    def export(self, directory):
        self.model.save_pretrained(str(directory), selected_adapters=["default"],
                                   safe_serialization=True, save_embedding_layers=False)
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (directory / filename).is_file():
                raise FileNotFoundError(directory / filename)

    def save_state(self, directory):
        import torch

        torch.save(self.optimizer.state_dict(), directory / "optimizer.pt")
        torch.save(self.scheduler.state_dict(), directory / "scheduler.pt")
        rng = {"cpu": torch.get_rng_state()}
        if self.model.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state()
        torch.save(rng, directory / "rng_state.pth")

    def restore_state(self, directory):
        import torch

        def load(filename):
            return torch.load(directory / filename, map_location="cpu", weights_only=True)

        self.optimizer.load_state_dict(load("optimizer.pt"))
        self.scheduler.load_state_dict(load("scheduler.pt"))
        rng = load("rng_state.pth")
        torch.set_rng_state(rng["cpu"])
        if self.model.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"])


def check_algorithms():
    """Run in the Colab overlay before loading a checkpoint or reserving GPU memory."""
    import tempfile
    from pathlib import Path

    import torch
    import verl
    import vllm
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    result = advantages([[0, 1], [1, 1]])
    if not (result[0] < 0 < result[1] and result[2:] == [0, 0]):
        raise RuntimeError("Unexpected verl group normalization")
    x = torch.tensor([[-0.5, -0.4]], requires_grad=True)
    loss, kl = objective(x, x.detach(), result[1], loss_config(0.2), 0.01)
    loss.backward()
    if not torch.all(x.grad < 0) or kl.item() != 0:
        raise RuntimeError("Unexpected verl policy gradient")
    # Exercise the real Qwen3, PEFT and verl APIs on a tiny random CPU model, offline.
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        base, initial, export = (Path(tmp) / name for name in ("base", "initial", "export"))
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        ))
        model.save_pretrained(base)
        adapter = LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"])
        get_peft_model(model, adapter).save_pretrained(initial, save_embedding_layers=False)
        settings = dict(clip_ratio=0.2, kl_coef=0.01, learning_rate=0.001, max_grad_norm=1, temperature=1.0)
        policy = Policy(base, initial, initial, settings, device="cpu")
        frozen = {name: p.detach().clone() for name, p in policy.model.named_parameters()
                  if ".reference." in name}
        draws = [[Draw([3, 4], "a", "stop"), Draw([5], "b", "stop")]]
        stats = policy.update([[1, 2]], draws, [[1, 0]])
        if not stats["updated"] or not frozen or abs(stats["kl"]) > 1e-6:
            raise RuntimeError(f"Unexpected first Qwen3 LoRA update: {stats}")
        for name, p in policy.model.named_parameters():
            if name in frozen and (p.requires_grad or not torch.equal(p, frozen[name])):
                raise RuntimeError("The KL reference adapter changed")
        policy.export(export)
        policy.save_state(export)
        restored = Policy(base, initial, export, settings, device="cpu")
        restored.restore_state(export)
        if any(not torch.equal(a, b) for a, b in zip(policy.params, restored.params, strict=True)):
            raise RuntimeError("Reloaded LoRA weights differ")
        # A resumed optimizer must produce the same second step, including its Adam moments.
        for actor in (policy, restored):
            actor.update([[1, 2]], draws, [[0, 1]])
        if any(not torch.equal(a, b) for a, b in zip(policy.params, restored.params, strict=True)):
            raise RuntimeError("Resumed optimizer update differs")
    print(f"Checked GRPO gradients: verl {verl.__version__}, vLLM {vllm.__version__}, torch {torch.__version__}")


if __name__ == "__main__":
    check_algorithms()
