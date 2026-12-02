"""Optional vLLM-backed text generation for Hugging Face checkpoints and PEFT LoRA adapters.

vLLM serves a LoRA adapter natively (no merge): the engine loads the base model once and every
generation request carries a `LoRARequest`. Project model variants and adapters vLLM cannot
apply (DoRA, trained embeddings/head) are rejected with an explanation instead of silently
giving the base model's outputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# max_lora_rank values vLLM accepts; the engine allocates LoRA buffers for this rank.
LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
INSTALL_HINT = "Install the optional vLLM dependency with `uv sync --extra vllm`"


@dataclass
class VLLMModel:
    """A vLLM engine plus the LoRA adapter (if any) applied to every request."""
    llm: object
    lora_request: object | None = None


def engine_options(args) -> dict:
    """vLLM engine arguments given on the command line (None means vLLM's default)."""
    options = {"gpu_memory_utilization": getattr(args, "gpu_memory_utilization", None),
               "max_model_len": getattr(args, "max_model_len", None)}
    return {key: value for key, value in options.items() if value is not None}


def adapter_base(adapter: str) -> str | None:
    config = Path(adapter) / "adapter_config.json"
    return json.loads(config.read_text())["base_model_name_or_path"] if config.exists() else None


def resolve_adapter(path: str, adapter: str | None) -> tuple[str, str | None]:
    """`path` may itself be an adapter directory; returns (base model, adapter or None)."""
    if adapter is None and adapter_base(path):
        return adapter_base(path), path
    return path, adapter


def adapter_rank(adapter: str) -> int:
    """Check vLLM can apply this adapter and return its LoRA rank (the largest over modules)."""
    from finetune.variants import read_spec_file

    config_path = Path(adapter) / "adapter_config.json"
    if not config_path.exists():
        raise ValueError(f"{adapter!r} is not a PEFT adapter directory (no adapter_config.json)")
    if read_spec_file(adapter):
        raise ValueError("The vLLM inference backend does not currently support project model variants")
    config = json.loads(config_path.read_text())
    if config.get("use_dora"):
        raise ValueError("vLLM cannot apply DoRA adapters; evaluate this adapter with the transformers backend")
    if config.get("modules_to_save"):
        raise ValueError("vLLM cannot apply adapters that also train full modules "
                         f"({config['modules_to_save']}); evaluate with the transformers backend")
    ranks = [config["r"], *config.get("rank_pattern", {}).values()]
    return max(ranks)


def lora_rank_limit(rank: int) -> int:
    for limit in LORA_RANKS:
        if rank <= limit:
            return limit
    raise ValueError(f"LoRA rank {rank} is larger than vLLM's maximum of {LORA_RANKS[-1]}")


def load_model(path: str, revision: str | None = None, dtype: str = "bfloat16",
               tensor_parallel_size: int = 1, adapter: str | None = None,
               gpu_memory_utilization: float | None = None, max_model_len: int | None = None) -> VLLMModel:
    """Load a standard checkpoint (optionally with a LoRA adapter) with vLLM."""
    if path.startswith("tiny:"):
        raise ValueError("The vLLM inference backend does not support tiny test models")
    rank_limit = lora_rank_limit(adapter_rank(adapter)) if adapter is not None else None  # fail before loading anything

    try:
        from vllm import LLM
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc

    from finetune.models.registry import read_config_json
    from finetune.variants import SPEC_KEY

    config = read_config_json(path, revision)
    if SPEC_KEY in config or (Path(path) / "variant.json").exists():
        raise ValueError("The vLLM inference backend does not currently support project model variants")

    kwargs = {
        "model": path,
        "tokenizer": path,
        "dtype": dtype,
        "trust_remote_code": False,
        "tensor_parallel_size": tensor_parallel_size,
    }
    if revision is not None:
        kwargs["revision"] = revision
        kwargs["tokenizer_revision"] = revision
    if gpu_memory_utilization is not None:
        kwargs["gpu_memory_utilization"] = gpu_memory_utilization
    if max_model_len is not None:
        kwargs["max_model_len"] = max_model_len

    lora_request = None
    if adapter is not None:
        try:
            from vllm.lora.request import LoRARequest
        except ImportError as exc:
            raise ImportError(INSTALL_HINT) from exc
        kwargs.update(enable_lora=True, max_lora_rank=rank_limit)
        lora_request = LoRARequest(Path(adapter).name or "adapter", 1, str(adapter))
    return VLLMModel(LLM(**kwargs), lora_request)


def generate(model, prompts: list[list[int]], max_new_tokens: int, temperature: float, top_p: float,
             num_samples: int) -> list[str | list[str]]:
    """Generate text from tokenized prompts (lists of token ids) with vLLM.

    Prompts are passed as token ids so vLLM does not add special tokens (e.g. a second BOS)
    on top of the chat template.
    """
    if num_samples > 1 and temperature <= 0:
        raise ValueError("num_samples > 1 needs temperature > 0 (greedy decoding gives identical samples)")
    try:
        from vllm import SamplingParams
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc

    sampling_params = SamplingParams(
        max_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p if temperature > 0 else 1.0,
        n=num_samples,
    )
    llm = getattr(model, "llm", model)
    extra = {"lora_request": model.lora_request} if getattr(model, "lora_request", None) is not None else {}
    outputs = llm.generate([{"prompt_token_ids": ids} for ids in prompts], sampling_params=sampling_params,
                           use_tqdm=False, **extra)
    results = []
    for request in outputs:
        completions = [completion.text for completion in request.outputs]
        if len(completions) != num_samples:
            raise RuntimeError(f"vLLM returned {len(completions)} samples; expected {num_samples}")
        results.append(completions[0] if num_samples == 1 else completions)
    return results
