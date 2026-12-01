"""Image-text embedding training: symmetric InfoNCE between image and caption embeddings.

Both sides are encoded by the same Qwen3-VL backbone (`Qwen3VLModel`, no LM head): an image
(with a short prompt) and a caption (with a short prompt) each become one vector by pooling the
final hidden states (last token = appended EOS, or mean). With normalised vectors u_i (image) and
v_i (caption) and temperature T:

    L = 1/2 * [ CE(u v^T / T, diag) + CE(v u^T / T, diag) ]       (image->text and text->image)

Every other item in the (cross-device) batch is a negative; the data pipeline guarantees one row
per image so there are no duplicate-image false negatives. Reuses pooling, InfoNCE, RNG replay,
LoRA, optimiser and logging code from the text embedding stage.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path

import torch

from finetune import utils
from finetune.data.image_text import ImageTextCollator, ImageTextDataset, load_image_text_source
from finetune.training.common import ResearchTrainer, finish, setup_model, training_arguments
from finetune.training.embedding import RandContext, contrastive_loss, pool
from finetune.training.lora import count_parameters
from finetune.training.run_log import build_run_record, reset_peak_memory, write_run_record

import torch.nn.functional as F

LOG_TEMPERATURE = "mm_log_temperature"
MIN_TEMPERATURE = 0.01

MERGER_MODULES = r"visual\.(?:merger|deepstack_merger_list\.\d+)\.linear_fc[12]"
VISION_MODULES = r"visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])"
LANGUAGE_MODULES = r"language_model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)"


# ---- which parameters train -------------------------------------------------------------------

def lora_target_regex(mm_cfg) -> str:
    """PEFT regex over module names: language-model linears always; vision-tower linears unless
    `freeze_vision`; merger linears unless `freeze_merger`."""
    parts = [LANGUAGE_MODULES]
    if not mm_cfg.freeze_vision:
        parts.append(VISION_MODULES)
    if not mm_cfg.freeze_merger:
        parts.append(MERGER_MODULES)
    return r"(?:.*\.)?(?:" + "|".join(parts) + ")"


def apply_freezing(model, mm_cfg) -> None:
    """Full fine-tuning: freeze the vision tower and/or the mergers by name (LoRA uses the regex above)."""
    for name, param in model.named_parameters():
        if not name.startswith("visual."):
            continue
        is_merger = name.startswith(("visual.merger.", "visual.deepstack_merger_list."))
        if (is_merger and mm_cfg.freeze_merger) or (not is_merger and mm_cfg.freeze_vision):
            param.requires_grad_(False)


def add_learnable_temperature(model, temperature: float) -> None:
    """Store log(T) on the model (fp32) so the optimiser trains it with everything else."""
    model.register_parameter(LOG_TEMPERATURE, torch.nn.Parameter(torch.tensor(math.log(temperature), dtype=torch.float32)))


def current_temperature(model, mm_cfg):
    """Fixed float, or exp(log T) clamped to [MIN_TEMPERATURE, 1] when learnable."""
    param = getattr(model, LOG_TEMPERATURE, None)
    if param is None:
        return mm_cfg.temperature
    return param.clamp(min=math.log(MIN_TEMPERATURE), max=0.0).exp()


# ---- encoding ---------------------------------------------------------------------------------

def image_chunk(batch: dict, start: int, end: int) -> dict:
    """Images [start:end] of a collated batch; pixel_values holds all patches of all images, concatenated."""
    grid = batch["image_grid_thw"]
    offsets = torch.cat([grid.new_zeros(1), grid.prod(-1).cumsum(0)])
    return {
        "input_ids": batch["image_input_ids"][start:end],
        "attention_mask": batch["image_attention_mask"][start:end],
        "mm_token_type_ids": batch["image_mm_token_type_ids"][start:end],
        "image_grid_thw": grid[start:end],
        "pixel_values": batch["pixel_values"][int(offsets[start]):int(offsets[end])],
    }


def text_chunk(batch: dict, start: int, end: int) -> dict:
    return {"input_ids": batch["text_input_ids"][start:end], "attention_mask": batch["text_attention_mask"][start:end]}


def encode_chunk(model, chunk: dict, mm_cfg) -> torch.Tensor:
    hidden = model(**chunk).last_hidden_state
    reps = pool(hidden, chunk["attention_mask"], mm_cfg.pooling).float()
    return F.normalize(reps, dim=-1) if mm_cfg.normalize else reps


def encode_image(model, batch: dict, mm_cfg) -> torch.Tensor:
    return encode_chunk(model, image_chunk(batch, 0, batch["image_input_ids"].shape[0]), mm_cfg)


def encode_text(model, batch: dict, mm_cfg) -> torch.Tensor:
    return encode_chunk(model, text_chunk(batch, 0, batch["text_input_ids"].shape[0]), mm_cfg)


def mm_loss(image_reps, text_reps, temperature, mm_cfg) -> torch.Tensor:
    """Symmetric InfoNCE (image->text, text->image), or image->text only when `symmetric_loss` is off."""
    gather = mm_cfg.gather_across_devices
    image_to_text = contrastive_loss(image_reps, text_reps, temperature, gather)
    if not mm_cfg.symmetric_loss:
        return image_to_text
    return (image_to_text + contrastive_loss(text_reps, image_reps, temperature, gather)) / 2


def mm_gradcache_step(model, inputs, mm_cfg, temperature: float, *, no_sync=None, backward=None, encoder=None):
    """GradCache for the two-sided loss: same gradients as the full batch, one chunk of activations.

    1) encode every chunk without grad; 2) backprop the full-batch loss to the cached vectors;
    3) re-encode each chunk with grad (replaying RNG) and backprop `sum(rep * cached_grad)`.
    """
    encoder = encoder or model
    backward = backward or (lambda tensor: tensor.backward())
    size, chunk = inputs["text_input_ids"].shape[0], mm_cfg.chunk_size
    slicers = {"image": image_chunk, "text": text_chunk}
    starts = list(range(0, size, chunk))
    reps, states = {}, {}
    with torch.no_grad():
        for name, slicer in slicers.items():
            states[name], parts = [], []
            for start in starts:
                states[name].append(RandContext())
                parts.append(encode_chunk(encoder, slicer(inputs, start, min(start + chunk, size)), mm_cfg))
            reps[name] = torch.cat(parts).requires_grad_(True)
    loss = mm_loss(reps["image"], reps["text"], temperature, mm_cfg)
    loss.backward()  # gradients w.r.t. the cached vectors only
    jobs = [(name, start, state) for name, slicer in slicers.items() for start, state in zip(starts, states[name])]
    for index, (name, start, state) in enumerate(jobs):
        end = min(start + chunk, size)
        context = no_sync(model) if (no_sync is not None and index < len(jobs) - 1) else contextlib.nullcontext()
        with context, state.replay():
            vectors = encode_chunk(model, slicers[name](inputs, start, end), mm_cfg)
            backward((vectors * reps[name].grad[start:end]).sum())
    return loss.detach()


# ---- trainer ----------------------------------------------------------------------------------

class MMEmbeddingTrainer(ResearchTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def _temperature(self, model):
        return current_temperature(self.accelerator.unwrap_model(model), self.research_config.mm_embed)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        cfg = self.research_config.mm_embed
        images = encode_image(model, inputs, cfg)
        texts = encode_text(model, inputs, cfg)
        loss = mm_loss(images, texts, self._temperature(model), cfg)
        return (loss, {}) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        cfg = self.research_config.mm_embed
        if not cfg.gradcache:
            return super().training_step(model, inputs, num_items_in_batch)
        model.train()
        inputs = self._prepare_inputs(inputs)
        scale = 1.0 / self.current_gradient_accumulation_steps
        with self.compute_loss_context_manager():
            loss = mm_gradcache_step(
                model, inputs, cfg, cfg.temperature,
                no_sync=self.accelerator.no_sync if self.accelerator.num_processes > 1 else None,
                backward=lambda tensor: self.accelerator.backward(tensor * scale),
                encoder=self.accelerator.unwrap_model(model),
            )
        return loss * scale

    def log(self, logs, *args, **kwargs):
        if self.research_config.mm_embed.learnable_temperature and "loss" in logs:
            logs["temperature"] = float(self._temperature(self.model))
        super().log(logs, *args, **kwargs)


# ---- entry point ------------------------------------------------------------------------------

def load_processor(model_cfg):
    from transformers import AutoProcessor

    path = model_cfg.tokenizer or model_cfg.path
    if path.startswith("tiny:"):
        raise ValueError("Tiny test models have no processor; set model.tokenizer to a Qwen-VL checkpoint")
    return AutoProcessor.from_pretrained(path, revision=model_cfg.revision)


def validate(config) -> None:
    cfg = config.mm_embed
    if cfg.pooling not in {"last", "mean", "cls"}:
        raise ValueError(f"mm_embed.pooling must be last, mean or cls, got {cfg.pooling!r}")
    if config.train.deepspeed and cfg.gradcache:
        raise ValueError("GradCache's chunked backward is supported with DDP/FSDP, not DeepSpeed")
    if cfg.learnable_temperature and cfg.gradcache:
        raise ValueError("learnable_temperature is not supported together with gradcache")
    if config.lora.enabled and config.lora.impl != "peft":
        raise ValueError("mm_embed supports lora.impl: peft only (it targets modules by name)")
    if not config.data.train:
        raise ValueError("data.train is required")


def run(config) -> dict:
    validate(config)
    utils.prepare_output_dir(config.run.output_dir, config.run.overwrite, bool(config.train.resume_from))
    utils.set_seed(config.run.seed)
    cfg, data = config.mm_embed, config.data
    processor = load_processor(config.model)
    collator = ImageTextCollator(processor, image_prompt=cfg.image_prompt, text_prompt=cfg.text_prompt,
                                 min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels, max_text_length=cfg.max_text_length)
    train_dataset = ImageTextDataset(load_image_text_source(data.train, "train"), train=True,
                                     seed=config.run.seed, max_samples=data.max_samples)
    eval_dataset = None
    if data.eval:  # in-batch InfoNCE loss on held-out pairs; retrieval recall comes from the eval stage
        eval_dataset = ImageTextDataset(load_image_text_source(data.eval, "validation"), train=True,
                                        seed=config.run.seed, max_samples=data.max_eval_samples)
    if config.lora.enabled and config.lora.target_modules == "all-linear":
        config.lora.target_modules = lora_target_regex(cfg)  # resolved value ends up in resolved_config.json
    model = setup_model(config, causal_lm=False, task_type="FEATURE_EXTRACTION")
    if not config.lora.enabled:
        apply_freezing(model, cfg)
    if cfg.learnable_temperature:
        add_learnable_temperature(model, cfg.temperature)
    trainer = MMEmbeddingTrainer(
        model=model,
        args=training_arguments(config, eval_dataset is not None, prediction_loss_only=True,
                                label_names=["image_input_ids"],
                                include_num_input_tokens_seen=False),
        train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=collator,
        processing_class=processor, research_config=config,
    )
    reset_peak_memory()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=config.train.resume_from)
    wall_time = time.perf_counter() - started
    finish(trainer, config, model, processor, result, eval_dataset)
    if utils.is_main():
        final_temperature = float(current_temperature(trainer.accelerator.unwrap_model(trainer.model), cfg))
        trainable, total = count_parameters(trainer.model)
        write_run_record(config.run.output_dir, build_run_record(
            config, trainer, wall_time, trainable, total, extra={"temperature": final_temperature}))
        Path(config.run.output_dir, "mm_embedding_config.json").write_text(json.dumps({
            "pooling": cfg.pooling, "normalize": cfg.normalize, "temperature": final_temperature,
            "image_prompt": cfg.image_prompt, "text_prompt": cfg.text_prompt, "min_pixels": cfg.min_pixels,
            "max_pixels": cfg.max_pixels, "max_text_length": cfg.max_text_length,
        }, indent=2))
    return result.metrics
