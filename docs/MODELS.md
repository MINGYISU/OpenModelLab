# Models in house

Source is vendored in `src/finetune/models/<family>/` (copied from `transformers==5.23.0`, see
[VENDORED.md](../src/finetune/models/VENDORED.md)). Don't edit these; they are the baselines.
To change an architecture, write a [variant](USING_THE_CODE.md#variants-your-own-architecture).

**Keeping this list current:** adding a family means adding it to `FAMILY_CLASSES` and
`TINY_CONFIGS` in `registry.py` and to the table below. `tests/test_docs.py` fails if the table
and the registry disagree.

## List

| Family | Kind | Example checkpoints |
| --- | --- | --- |
| `qwen2` | text LM | Qwen2.5 (`Qwen/Qwen2.5-0.5B-Instruct`), DeepSeek-R1-Distill-Qwen |
| `qwen3` | text LM | `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-8B` |
| `llama` | text LM | Llama 3.x, `HuggingFaceTB/SmolLM2-360M` |
| `deepseek_v2` | text LM, MoE | `deepseek-ai/DeepSeek-V2-Lite` |
| `deepseek_v3` | text LM, MoE | DeepSeek-V3 / R1, Kimi-K2, Moonlight-16B-A3B |
| `glm4` | text LM | GLM-4-0414, GLM-Z1 |
| `glm4_moe` | text LM, MoE | GLM-4.5 / 4.5-Air / 4.6 |
| `gpt_oss` | text LM, MoE | `openai/gpt-oss-20b` |
| `gemma3_text` | text LM | Gemma 3 text models (gemma-3-1b) |
| `qwen3_moe` | text LM, MoE | Qwen3-30B-A3B |
| `mixtral` | text LM, MoE | `mistralai/Mixtral-8x7B-v0.1` |
| `olmo3` | text LM | `allenai/Olmo-3-7B-Instruct` |
| `olmoe` | text LM, MoE | `allenai/OLMoE-1B-7B-0924` |
| `qwen3_next` | text LM, MoE, linear attention | `Qwen/Qwen3-Next-80B-A3B-Instruct` |
| `qwen2_5_vl` | image/video + text -> text | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `qwen3_vl` | image/video + text -> text | `Qwen/Qwen3-VL-2B-Instruct` |
| `janus` | image + text -> text (and image tokens) | `deepseek-community/Janus-Pro-1B` |
| `siglip2` | image/text dual encoder | `google/siglip2-base-patch16-224` |

Notes: `gpt_oss` has no SDPA kernel, so `sdpa` falls back to `eager`. `qwen3_next` is slow
without `flash-linear-attention`. `gemma3_text` is text-only (the multimodal Gemma 3 is not registered).

## Build any model

`build_model` picks the family from the checkpoint's `config.json`. `tiny:<family>` builds a
small random model with no download, which works for every family in the table (good for tests
and architecture work on CPU).

```python
from finetune.config import ModelConfig
from finetune.models import build_model

model = build_model(ModelConfig(path="Qwen/Qwen2.5-0.5B-Instruct"))              # pretrained
model = build_model(ModelConfig(path="Qwen/Qwen2.5-0.5B-Instruct", init="scratch"))  # same arch, random weights
model = build_model(ModelConfig(path="tiny:qwen2", dtype="float32"))             # tiny random
base  = build_model(ModelConfig(path="tiny:qwen2", dtype="float32"), causal_lm=False)  # no LM head
```

To use a class directly:

```python
from finetune.models import get_family, tiny_config

fam = get_family("qwen3")                      # .config_class, .base_model_class, .causal_lm_class
model = fam.causal_lm_class(tiny_config("qwen3", num_hidden_layers=4))   # override any config field
```

## Call each model

### Text LMs

Same call for `qwen2`, `qwen3`, `llama`, `deepseek_v2`, `deepseek_v3`, `glm4`, `glm4_moe`, `gpt_oss`,
`gemma3_text`, `qwen3_moe`, `mixtral`, `olmo3`, `olmoe`, `qwen3_next`. Change only `path`.

```python
import torch
from finetune.config import ModelConfig
from finetune.models import build_model

model = build_model(ModelConfig(path="tiny:deepseek_v3", dtype="float32"))   # or any family above
ids = torch.randint(0, 256, (1, 8))
logits = model(input_ids=ids).logits                       # [1, 8, vocab]
loss = model(input_ids=ids, labels=ids).loss
```

Generate text with a real checkpoint:

```python
from finetune.eval.generation import load_for_inference, generate

model, tokenizer = load_for_inference("Qwen/Qwen3-1.7B")
print(generate(model, tokenizer, ["What is LoRA?"], max_new_tokens=64))
```

### Qwen2.5-VL / Qwen3-VL

Images go in as `pixel_values` + `image_grid_thw`; the prompt holds one `<image>` token per merged
patch (tiny config below: 16 patches -> 4 tokens). In real use, get all of these from the
`transformers` processor.

```python
text = torch.randint(0, 256, (1, 6))
ids = torch.cat([text[:, :2], torch.tensor([[302] + [300] * 4 + [303]]), text[:, 2:]], dim=1)
inputs = dict(input_ids=ids, pixel_values=torch.randn(16, 3 * 2 * 4 * 4), image_grid_thw=torch.tensor([[1, 4, 4]]))

qwen25 = build_model(ModelConfig(path="tiny:qwen2_5_vl", dtype="float32"))
logits = qwen25(**inputs).logits

qwen3 = build_model(ModelConfig(path="tiny:qwen3_vl", dtype="float32"))
logits = qwen3(**inputs, mm_token_type_ids=(ids == 300).long()).logits   # Qwen3-VL also needs this
```

For an embedding model, build it with `causal_lm=False` and see
[Image-text embedding](USING_THE_CODE.md#image-text-embedding).

### Janus

```python
janus = build_model(ModelConfig(path="tiny:janus", dtype="float32"))
ids = torch.cat([text[:, :2], torch.full((1, 16), 300), text[:, 2:]], dim=1)   # 16 image tokens
logits = janus(input_ids=ids, pixel_values=torch.randn(1, 3, 16, 16)).logits
```

### SigLIP2

No LM head, so `causal_lm=False` is required.

```python
siglip = build_model(ModelConfig(path="tiny:siglip2", dtype="float32"), causal_lm=False)
out = siglip(
    input_ids=text.repeat(2, 1),
    pixel_values=torch.randn(2, 16, 3 * 4 * 4),
    pixel_attention_mask=torch.ones(2, 16, dtype=torch.long),
    spatial_shapes=torch.tensor([[4, 4], [4, 4]]),
)
out.image_embeds, out.text_embeds                          # [2, dim] each
```
