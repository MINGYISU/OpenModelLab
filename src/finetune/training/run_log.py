"""`run.json`: the one-file record of a training run (what was run, on what, how fast, how it went).

Written next to the weights at the end of a run. `finetune mm-report` joins it with the evaluation
results to build the ablation table, so every table row can be traced back to its exact config.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import sys
from pathlib import Path

import torch

SCHEMA = 1


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def peak_memory_gb() -> float | None:
    """Peak allocated GPU memory (GB) over all visible devices of this process."""
    if not torch.cuda.is_available():
        return None
    return max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024 ** 3


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def effective_batch_size(train_cfg, world_size: int) -> int:
    return train_cfg.per_device_batch_size * train_cfg.grad_accum * world_size


def resolved_warmup_steps(train_cfg, max_steps: int) -> int:
    return train_cfg.warmup_steps if train_cfg.warmup_steps > 0 else round(train_cfg.warmup_ratio * max_steps)


def _curve(log_history: list[dict], key: str) -> list[dict]:
    return [{"step": e["step"], key: e[key]} for e in log_history if key in e]


def build_run_record(config, trainer, wall_time_s: float, trainable: int, total: int, extra: dict | None = None) -> dict:
    from finetune import utils

    state = trainer.state
    world = utils.world_size()
    steps = int(state.global_step)
    batch = effective_batch_size(config.train, world)
    train_losses = _curve(state.log_history, "loss")
    eval_losses = _curve(state.log_history, "eval_loss")
    return {
        "schema": SCHEMA,
        "name": config.run.name,
        "seed": config.run.seed,
        "git_sha": utils.git_sha(),
        "config": config.to_dict(),
        "versions": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": package_version("transformers"), "peft": package_version("peft"),
            "flash_attn": package_version("flash-attn"),
        },
        "hardware": {
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "world_size": world,
        },
        "resolved": {
            "effective_batch_size": batch, "max_steps": int(state.max_steps), "steps_run": steps,
            "warmup_steps": resolved_warmup_steps(config.train, int(state.max_steps)),
            "trainable_params": trainable, "total_params": total,
        },
        "train": {
            "wall_time_s": round(wall_time_s, 2),
            "steps_per_s": steps / wall_time_s if wall_time_s else None,
            "samples_per_s": steps * batch / wall_time_s if wall_time_s else None,  # includes in-training eval time
            "peak_memory_gb": peak_memory_gb(),
            "final_loss": train_losses[-1]["loss"] if train_losses else None,
            "final_eval_loss": eval_losses[-1]["eval_loss"] if eval_losses else None,
            **(extra or {}),
        },
        "loss_curve": train_losses,
        "eval_loss_curve": eval_losses,
    }


def write_run_record(output_dir: str | Path, record: dict) -> Path:
    path = Path(output_dir) / "run.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path


def read_run_record(directory: str | Path) -> dict | None:
    """`run.json` of a run directory (or of the run an intermediate checkpoint-N belongs to)."""
    directory = Path(directory)
    for candidate in (directory, directory.parent if directory.name.startswith("checkpoint-") else None):
        if candidate is not None and (candidate / "run.json").is_file():
            return json.loads((candidate / "run.json").read_text(encoding="utf-8"))
    return None
