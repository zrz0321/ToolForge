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
    def __init__(self, model, settings, seed, adapter=None):
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.max_input = settings["max_model_len"] - settings["max_new_tokens"]
        self.adapter = None
        options = {}
        if adapter is not None:
            rank = read_json(adapter / "adapter_config.json")["r"]
            options = {"enable_lora": True, "max_lora_rank": max(16, rank)}
            self.adapter = LoRARequest("toolforge", 1, str(adapter.resolve()))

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

    def generate(self, prompts):
        inputs = []
        for text in prompts:
            ids = encode(self.tokenizer, text)
            if len(ids) > self.max_input:
                raise ValueError(f"Prompt of {len(ids)} tokens exceeds budget {self.max_input}")
            inputs.append({"prompt_token_ids": ids})
        outputs = self.llm.generate(
            inputs, self.sampling, lora_request=self.adapter, use_tqdm=False,
        )
        results = []
        for item in outputs:
            candidate = item.outputs[0]
            results.append(Generation(
                decode_completion(self.tokenizer, candidate.token_ids),
                candidate.finish_reason, len(candidate.token_ids),
            ))
        return results
