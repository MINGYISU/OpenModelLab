"""Standard benchmarks through lm-evaluation-harness, using our vendored model instance.

Install with `pip install -e '.[eval]'`. Passing an instantiated model to HFLM keeps
the vendored classes in charge (lm-eval never calls AutoModel).
"""

from __future__ import annotations


def run_benchmarks(model, tokenizer, tasks: list[str], batch_size: int = 8, limit: int | None = None,
                   apply_chat_template: bool = False) -> dict:
    try:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
    except ImportError as error:
        raise ImportError("Install lm-eval: pip install -e '.[eval]'") from error
    tokenizer.padding_side = "left"
    wrapped = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    results = simple_evaluate(model=wrapped, tasks=tasks, limit=limit, apply_chat_template=apply_chat_template)
    return {task: metrics for task, metrics in results["results"].items()}


def vllm_model_args(path: str, revision: str | None = None, adapter: str | None = None, dtype: str = "bfloat16",
                    tensor_parallel_size: int = 1, engine_options: dict | None = None) -> dict:
    """Arguments for lm-eval's built-in `vllm` model, which owns its engine (lm-eval never sees our
    already-loaded model). A LoRA adapter is applied natively via `lora_local_path`."""
    from finetune.eval.vllm_inference import adapter_rank, lora_rank_limit

    args = {"pretrained": path, "dtype": dtype, "tensor_parallel_size": tensor_parallel_size,
            "trust_remote_code": False, "batch_size": "auto", **(engine_options or {})}
    if revision is not None:
        args["revision"] = revision
    if adapter is not None:
        args["lora_local_path"] = str(adapter)
        args["max_lora_rank"] = lora_rank_limit(adapter_rank(adapter))
    return args


def run_benchmarks_vllm(path: str, tasks: list[str], limit: int | None = None, apply_chat_template: bool = False,
                        **model_options) -> dict:
    """Same benchmarks as `run_benchmarks`, with generation done by vLLM through lm-eval."""
    try:
        from lm_eval import simple_evaluate
    except ImportError as error:
        raise ImportError("Install lm-eval next to vLLM: uv sync --extra vllm --extra eval") from error
    results = simple_evaluate(model="vllm", model_args=vllm_model_args(path, **model_options), tasks=tasks,
                              limit=limit, apply_chat_template=apply_chat_template)
    return {task: metrics for task, metrics in results["results"].items()}
