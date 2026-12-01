"""Image-text retrieval evaluation (Flickr8k-style: N images, 5 captions each).

  i2t R@K : fraction of images whose BEST-ranked own caption is in the top K captions
  t2i R@K : fraction of captions whose image is in the top K images
  rsum    : sum of the six recalls (percent, so at most 600)

All recalls are reported in percent. Zero-shot evaluation (a model with no adapter) uses the
same code with the default pooling/prompts, giving the baseline row of the results table.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from finetune.config import MMEmbedConfig
from finetune.data.image_text import ImageTextCollator, _captions, _load_image, load_image_text_source
from finetune.training.mm_embedding import encode_chunk, image_chunk, text_chunk

KS = (1, 5, 10)


def mm_settings(path: str | None, **overrides) -> dict:
    """Pooling, prompts and pixel bounds: the trained run's mm_embedding_config.json, else defaults."""
    defaults = MMEmbedConfig()
    settings = {k: getattr(defaults, k) for k in ("pooling", "normalize", "image_prompt", "text_prompt",
                                                  "min_pixels", "max_pixels", "max_text_length")}
    config = Path(path) / "mm_embedding_config.json" if path else None
    if config is not None and config.is_file():
        settings.update(json.loads(config.read_text()))
    settings.update({k: v for k, v in overrides.items() if v is not None})
    return settings


def parse_data_spec(text: str):
    """`synthetic`, `hf:<dataset>[:<split>]` (split defaults to test) or a JSONL path."""
    if text.startswith("hf:"):
        _, name, *split = text.split(":")
        return {"hf": name, "split": split[0] if split else "test"}
    return text


def similarity_metrics(sim: torch.Tensor, caption_image: torch.Tensor) -> dict:
    """`sim` is [images, captions]; `caption_image[j]` is the image index of caption j."""
    n_images, n_captions = sim.shape
    owner = torch.zeros_like(sim, dtype=torch.bool)
    owner[caption_image, torch.arange(n_captions)] = True
    # i2t: rank of the best-scoring own caption = 1 + number of foreign captions scoring higher than it
    best_own = sim.masked_fill(~owner, float("-inf")).max(dim=1, keepdim=True).values
    i2t_rank = ((sim > best_own) & ~owner).sum(1) + 1
    # t2i: rank of the caption's image among all images
    own_score = sim[caption_image, torch.arange(n_captions)]
    t2i_rank = (sim > own_score[None, :]).sum(0) + 1
    metrics = {}
    for name, ranks in (("i2t", i2t_rank), ("t2i", t2i_rank)):
        for k in KS:
            metrics[f"{name}_r{k}"] = 100.0 * float((ranks <= k).float().mean())
    metrics["rsum"] = sum(metrics[f"{n}_r{k}"] for n in ("i2t", "t2i") for k in KS)
    metrics.update(n_images=n_images, n_captions=n_captions)
    return metrics


class _ImageBatches(torch.utils.data.Dataset):
    """Pre-processed image batches, so DataLoader workers can run the (CPU-heavy) processor in parallel."""

    def __init__(self, collator, images, batch_size):
        self.collator, self.images, self.batch_size = collator, images, batch_size

    def __len__(self):
        return -(-len(self.images) // self.batch_size)

    def __getitem__(self, index):
        return self.collator.encode_images(self.images[index * self.batch_size:(index + 1) * self.batch_size])


@torch.no_grad()
def embed_images(model, collator, images, settings, batch_size=64, num_workers=0) -> torch.Tensor:
    cfg = MMEmbedConfig(pooling=settings["pooling"], normalize=settings["normalize"])
    device = next(model.parameters()).device
    loader = torch.utils.data.DataLoader(_ImageBatches(collator, images, batch_size), batch_size=None,
                                         shuffle=False, num_workers=num_workers)  # order is preserved
    out = []
    for batch in loader:
        chunk = {k: v.to(device) for k, v in batch.items()}
        out.append(encode_chunk(model, chunk, cfg).cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_captions(model, collator, texts, settings, batch_size=256) -> torch.Tensor:
    cfg = MMEmbedConfig(pooling=settings["pooling"], normalize=settings["normalize"])
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(texts), batch_size):
        batch = collator.encode_texts(texts[start:start + batch_size])
        out.append(encode_chunk(model, {k: v.to(device) for k, v in batch.items()}, cfg).cpu())
    return torch.cat(out)


def evaluate_retrieval(model, processor, source, settings: dict, max_samples: int | None = None,
                       batch_size: int = 64, num_workers: int = 0) -> dict:
    """`source`: indexable rows with `image` and caption columns (see data/image_text.py)."""
    model.eval()
    collator = ImageTextCollator(processor, image_prompt=settings["image_prompt"], text_prompt=settings["text_prompt"],
                                 min_pixels=settings["min_pixels"], max_pixels=settings["max_pixels"],
                                 max_text_length=settings["max_text_length"])
    n = len(source) if max_samples is None else min(max_samples, len(source))
    images, captions, owner = [], [], []
    for index in range(n):
        row = source[index]
        images.append(_load_image(row["image"]))
        for caption in _captions(row):
            captions.append(caption)
            owner.append(index)
    image_reps = embed_images(model, collator, images, settings, batch_size, num_workers)
    caption_reps = embed_captions(model, collator, captions, settings, batch_size * 4)
    sim = image_reps.float() @ caption_reps.float().T
    return similarity_metrics(sim, torch.tensor(owner))


def run(args) -> tuple[dict, dict]:
    """CLI entry (`finetune eval mm_retrieval`): returns (metrics, settings)."""
    from transformers import AutoProcessor

    from finetune.eval.generation import load_for_inference

    model, _ = load_for_inference(args.model, args.revision, args.adapter, args.dtype, causal_lm=False, merge=True)
    args.num_parameters = sum(p.numel() for p in model.parameters())
    processor = AutoProcessor.from_pretrained(args.adapter or args.model)
    settings = mm_settings(args.adapter or args.model, pooling=args.mm_pooling,
                           min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    source = load_image_text_source(parse_data_spec(args.data or "hf:jxie/flickr8k:test"))
    metrics = evaluate_retrieval(model, processor, source, settings, args.max_samples, args.batch_size,
                                 args.workers)
    return metrics, {**settings, "data": args.data or "hf:jxie/flickr8k:test", "zero_shot": args.adapter is None}
