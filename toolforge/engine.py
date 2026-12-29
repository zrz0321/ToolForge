"""Single-GPU batched vLLM inference for a local HF model or PEFT adapter."""

from dataclasses import dataclass

from .common import read_json
from .protocol import encode


@dataclass
class Generation:
    text: str
    finish_reason: str
    tokens: int


def decode_completion(tokenizer, ids):
    # Only the terminal protocol token is outside the answer. Keep all whitespace.
    if ids and ids[-1] == tokenizer.eos_token_id:
        ids = ids[:-1]
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


class BatchEngine:
    def __init__(self, model, settings, seed, adapter=None, *, extra_adapters=()):
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.max_input = settings["max_model_len"] - settings["max_new_tokens"]
        self.adapters = {}
        options = {}
        if adapter is not None:
            paths = (adapter, *extra_adapters)
            rank = max(read_json(path / "adapter_config.json")["r"] for path in paths)
            options = {"enable_lora": True, "max_lora_rank": max(16, rank)}
            # vLLM caches LoRA weights by ID. Only one adapter is active per batch.
            self.adapters = {
                path: LoRARequest(f"toolforge-{i}", i, str(path.resolve()))
                for i, path in enumerate(paths, 1)
            }
        self.adapter = self.adapters.get(adapter)

        if not torch.cuda.is_available():
            raise RuntimeError("vLLM inference requires a GPU runtime")
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        self.llm = LLM(
            model=str(model), dtype="bfloat16" if bf16 else "float16",
            max_model_len=settings["max_model_len"], max_num_seqs=settings["batch_size"],
            gpu_memory_utilization=settings["gpu_memory_utilization"],
            generation_config="vllm", seed=seed, enforce_eager=True, **options,
        )
        self.sampling = SamplingParams(
            temperature=0, max_tokens=settings["max_new_tokens"],
            stop_token_ids=[self.tokenizer.eos_token_id],
        )

    def _inputs(self, prompts):
        inputs = []
        for text in prompts:
            ids = encode(self.tokenizer, text)
            if len(ids) > self.max_input:
                raise ValueError(f"Prompt of {len(ids)} tokens exceeds budget {self.max_input}")
            inputs.append({"prompt_token_ids": ids})
        return inputs

    def _generate(self, inputs, sampling, adapter):
        outputs = self.llm.generate(inputs, sampling, lora_request=adapter, use_tqdm=False)
        if len(outputs) != len(inputs):
            raise ValueError("vLLM returned an incomplete batch")
        results = []
        for item in outputs:
            candidate, = item.outputs
            results.append(Generation(
                decode_completion(self.tokenizer, candidate.token_ids),
                candidate.finish_reason, len(candidate.token_ids),
            ))
        return results

    def generate(self, prompts):
        return self._generate(self._inputs(prompts), self.sampling, self.adapter)

    def sample(self, prompts, adapter, *, n, seed, temperature, top_p):
        """Draw n completions per prompt, with explicit, distinct seeds in request order."""
        from vllm import SamplingParams

        inputs = [dict(item) for item in self._inputs(prompts) for _ in range(n)]
        params = [
            SamplingParams(
                seed=seed + i, temperature=temperature, top_p=top_p,
                max_tokens=self.sampling.max_tokens, stop_token_ids=[self.tokenizer.eos_token_id],
            )
            for i in range(len(inputs))
        ]
        results = self._generate(inputs, params, self.adapters[adapter])
        return [results[i:i + n] for i in range(0, len(results), n)]
