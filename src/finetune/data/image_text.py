"""Image-text data for multimodal embedding training (image <-> caption InfoNCE).

Sources (`data.train` / `data.eval`):
  * {"hf": "jxie/flickr8k", "split": "train"}: columns `image` plus `caption_0..caption_N`
    (or a `captions` list, or a single `caption`/`text` column).
  * a JSONL path with {"image": "<path>", "captions": [...]} (or "caption"/"text").
  * "synthetic": tiny generated colour-square dataset for smoke tests (no downloads).
  * "ascii": generated images of shapes drawn with `*`, `#`, `@`, ... characters, captioned by shape and symbol.

The training dataset has **one row per image** and picks one of its captions at random on every
access, so a batch can never contain the same image twice (duplicates would be false negatives).
Evaluation rows keep all captions of an image.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

CAPTION_COLUMNS = ("captions", "caption", "text")
SYNTHETIC_COLORS = {
    "red": (220, 30, 30), "green": (30, 180, 60), "blue": (40, 60, 220), "yellow": (240, 220, 40),
    "purple": (150, 50, 190), "orange": (250, 140, 20), "white": (245, 245, 245), "black": (15, 15, 15),
}
SYNTHETIC_TEMPLATES = ("a {} square", "a plain {} image", "an image that is all {}", "solid {} colour",
                       "the whole picture is {}")


def make_synthetic_records(n: int = 32, size: int = 64, seed: int = 0) -> list[dict]:
    """`n` images, each a noisy single-colour square, with 5 captions naming the colour."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    names = sorted(SYNTHETIC_COLORS)
    records = []
    for i in range(n):
        name = names[i % len(names)]
        base = np.array(SYNTHETIC_COLORS[name], dtype=np.float32)
        pixels = np.clip(base + rng.normal(0, 12, (size, size, 3)), 0, 255).astype("uint8")
        records.append({"image": Image.fromarray(pixels),
                        "captions": [t.format(name) for t in SYNTHETIC_TEMPLATES], "id": f"synthetic-{i}"})
    return records


ASCII_CHARS = {"*": "asterisk", "#": "hash", "@": "at-sign", "+": "plus", "X": "letter X", "O": "letter O"}
ASCII_SHAPES = {
    "filled box": lambda r, c, n: True,
    "hollow frame": lambda r, c, n: r in (0, n - 1) or c in (0, n - 1),
    "diagonal line": lambda r, c, n: r == c,
    "anti-diagonal line": lambda r, c, n: r + c == n - 1,
    "cross": lambda r, c, n: r == n // 2 or c == n // 2,
    "horizontal bar": lambda r, c, n: r == n // 2,
    "vertical bar": lambda r, c, n: c == n // 2,
    "checkerboard": lambda r, c, n: (r + c) % 2 == 0,
    "triangle": lambda r, c, n: c <= r,
}
ASCII_TEMPLATES = ("a {shape} made of {char} characters", "{char} characters drawn as a {shape}",
                   "ascii art of a {shape} using the {char} symbol", "a {shape} of {char}",
                   "text picture: {shape} built from {char}")


def render_ascii(shape: str, char: str, grid: int = 8, cell: int = 16):
    """Draw `shape` on a grid x grid character grid (black glyphs on white) and return a PIL image."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=cell)
    except TypeError:  # old Pillow without a sized default font
        font = ImageFont.load_default()
    image = Image.new("RGB", (grid * cell, grid * cell), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    on = ASCII_SHAPES[shape]
    for r in range(grid):
        for c in range(grid):
            if on(r, c, grid):
                draw.text((c * cell + cell // 8, r * cell), char, fill=(0, 0, 0), font=font)
    return image


def make_ascii_records(n: int = 54, grid: int = 8, cell: int = 16) -> list[dict]:
    """`n` pixel-art images of ASCII shapes (`*`, `#`, ...). Each (shape, char) pair is unique for the
    first len(shapes)*len(chars) images; beyond that the grid grows by 2 so images stay distinct."""
    combos = [(s, ch) for s in ASCII_SHAPES for ch in ASCII_CHARS]
    records = []
    for i in range(n):
        shape, ch = combos[i % len(combos)]
        g = grid + 2 * (i // len(combos))
        records.append({
            "image": render_ascii(shape, ch, g, cell),
            "captions": [t.format(shape=shape, char=ASCII_CHARS[ch]) for t in ASCII_TEMPLATES],
            "id": f"ascii-{i}"})
    return records


def _captions(row: dict) -> list[str]:
    numbered = sorted((k for k in row if k.startswith("caption_") and row[k]), key=lambda k: int(k.split("_")[1]))
    if numbered:
        return [str(row[k]).strip() for k in numbered]
    for key in CAPTION_COLUMNS:
        value = row.get(key)
        if value:
            return [str(v).strip() for v in value] if isinstance(value, (list, tuple)) else [str(value).strip()]
    raise ValueError(f"Row has no captions; expected caption_0.., captions, caption or text. Keys: {sorted(row)}")


def load_image_text_source(spec, split: str | None = None):
    """Return an indexable sequence of rows with an `image` entry (PIL image or file path)."""
    if spec == "synthetic":
        return make_synthetic_records()
    if spec == "ascii":
        return make_ascii_records()
    if isinstance(spec, dict) and "hf" in spec:
        from datasets import load_dataset

        return load_dataset(spec["hf"], spec.get("config"), split=spec.get("split", split or "train"))
    if isinstance(spec, (str, Path)):
        return [json.loads(line) for line in Path(spec).read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError(f"Unsupported image-text data spec: {spec!r}")


def _load_image(value):
    from PIL import Image

    if isinstance(value, (str, Path)):
        value = Image.open(value)
    return value.convert("RGB")


class ImageTextDataset:
    """One item per image. `train=True` -> {"image", "text"} with a random caption; else all captions."""

    def __init__(self, source, *, train: bool = True, seed: int = 0, max_samples: int | None = None):
        self.source, self.train = source, train
        self.size = len(source) if max_samples is None else min(max_samples, len(source))
        self.rng = random.Random(seed)
        if train and isinstance(source, list):  # distinct images keep in-batch negatives clean
            paths = [r["image"] for r in (source[i] for i in range(self.size)) if isinstance(r["image"], (str, Path))]
            if len(set(map(str, paths))) != len(paths):
                raise ValueError("Duplicate image paths in training data; merge captions into one row per image")

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict:
        row = self.source[index]
        captions = _captions(row)
        image = _load_image(row["image"])
        if self.train:
            return {"image": image, "text": self.rng.choice(captions)}
        return {"image": image, "captions": captions}


class ImageTextCollator:
    """Tokenises both sides of a batch with the Qwen-VL processor (right padding, EOS appended).

    Output keys: image_input_ids, image_attention_mask, image_mm_token_type_ids, pixel_values,
    image_grid_thw, text_input_ids, text_attention_mask. `encode_images` / `encode_texts` are also
    used on their own by evaluation.
    """

    def __init__(self, processor, *, image_prompt: str = "\nSummarize the above image in one word:",
                 text_prompt: str = "{text}\nSummarize the above sentence in one word:",
                 min_pixels: int = 65536, max_pixels: int = 262144, max_text_length: int = 77):
        self.processor, self.tokenizer = processor, processor.tokenizer
        self.tokenizer.padding_side = "right"  # pool(..., "last") reads position length - 1
        if "{text}" not in text_prompt:
            raise ValueError("text_prompt must contain the {text} placeholder")
        self.image_prompt, self.text_prompt = image_prompt, text_prompt
        self.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
        self.max_text_length = max_text_length
        self.image_marker = f"<|vision_start|>{processor.image_token}<|vision_end|>"

    def encode_images(self, images) -> dict:
        eos = self.tokenizer.eos_token or ""
        texts = [self.image_marker + self.image_prompt + eos] * len(images)
        out = self.processor(text=texts, images=list(images), padding=True, return_tensors="pt",
                             images_kwargs={"size": self.size})
        return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"],
                "mm_token_type_ids": out["mm_token_type_ids"], "pixel_values": out["pixel_values"],
                "image_grid_thw": out["image_grid_thw"]}

    def encode_texts(self, texts) -> dict:
        eos = self.tokenizer.eos_token or ""
        # Truncate the caption itself so the prompt suffix and EOS always survive.
        clipped = [self.tokenizer.decode(self.tokenizer(t, add_special_tokens=False,
                                                        truncation=True, max_length=self.max_text_length)["input_ids"])
                   for t in texts]
        out = self.tokenizer([self.text_prompt.format(text=t) + eos for t in clipped], padding=True,
                             add_special_tokens=False, return_tensors="pt")
        return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"]}

    def __call__(self, features) -> dict:
        images = self.encode_images([f["image"] for f in features])
        texts = self.encode_texts([f["text"] for f in features])
        return {**{f"image_{k}" if k not in ("pixel_values", "image_grid_thw") else k: v for k, v in images.items()},
                **{f"text_{k}": v for k, v in texts.items()}}
