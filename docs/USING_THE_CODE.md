# Using the code

How to call each module from Python. For the command line see the [running guide](RUNNING.md); for the
model list see [MODELS.md](MODELS.md).

Snippets assume `import torch` and tiny random models (`tiny:qwen2`), so they run on CPU with no downloads.
Swap in a real checkpoint path when you want real results.

```python
import torch
from finetune.config import ModelConfig
from finetune.models import build_model

def tiny(**kw):
    return build_model(ModelConfig(path="tiny:qwen2", dtype="float32", **kw))

ids = torch.randint(0, 256, (2, 8))
```

## Config

Every training stage takes one `ExperimentConfig`, loaded from YAML. `base:` inherits another file,
and overrides use dotted keys.

```python
from finetune.config import load_config

cfg = load_config("configs/smoke/sft.yaml", ["train.lr=1e-4", "lora.enabled=false"])
cfg.train.lr, cfg.model.path
```

## Run a training stage

Each stage has a `run(config)` function. Same thing `finetune train` calls.

| `train.stage` | Module |
| --- | --- |
| `pretrain`, `sft` | `finetune.training.causal_lm` |
| `dpo` | `finetune.training.dpo` |
| `grpo` | `finetune.training.grpo` |
| `grpo_vllm` | `finetune.training.grpo_vllm` |
| `embed` | `finetune.training.embedding` |
| `mm_embed` | `finetune.training.mm_embedding` |

```python
from finetune.training import dpo

cfg = load_config("configs/smoke/dpo.yaml", ["run.overwrite=true", "run.report_to=none"])
metrics = dpo.run(cfg)       # saves the model to cfg.run.output_dir
```

The rest of this page uses the building blocks of each stage directly, which is what you want
when you are changing something.

## LoRA

LoRA freezes a weight `W` and learns a small update `B·A`, so only a few parameters train.
`apply_lora` wraps the model; `impl: peft` uses the PEFT library, `impl: scratch` uses our own
`LoRALinear` (about 40 lines, in `training/lora.py`).

```python
from finetune.config import LoraConfig
from finetune.training.lora import apply_lora, count_parameters, lora_disabled

model = apply_lora(tiny(), LoraConfig(enabled=True, impl="scratch", r=8, alpha=16))
count_parameters(model)                  # (trainable, total)

with lora_disabled(model):               # the frozen base model, e.g. as a reference policy
    ref_logits = model(ids).logits
```

Set `use_dora=True` or `use_rslora=True` in `LoraConfig` for DoRA / rsLoRA (`impl="peft"`).
`merge_for_save(model, out_dir)` folds scratch LoRA into the weights before saving.

## Optimizer and LR schedule

Weight decay skips biases, norms and embeddings. Schedules: `constant`, `linear`, `cosine`, `wsd`.

```python
from finetune.config import TrainConfig
from finetune.training.optim import build_optimizer, build_scheduler

tc = TrainConfig(lr=1e-4, weight_decay=0.1, scheduler="wsd", warmup_steps=10)
model = tiny()
opt = build_optimizer(model, tc)
sched = build_scheduler(opt, tc, total_steps=100)

model(ids, labels=ids).loss.backward()
opt.step(); sched.step()
```

## SFT / pre-training

Next-token loss on text (`pretrain`) or chat messages (`sft`). `data.loss_on: assistant` trains on
the reply only. `train.backend: loop` swaps `transformers.Trainer` for a raw PyTorch loop
(`training/loop.py`).

```python
from finetune.data.io import load_records
from finetune.data.sft import build_sft_dataset
from finetune.data.tokenizer import load_tokenizer
from finetune.data.collators import CausalLMCollator

cfg = load_config("configs/smoke/sft.yaml")
tok = load_tokenizer(cfg.model)
records = load_records("examples/sft_train.jsonl")      # {"messages": [{"role":..., "content":...}, ...]}
dataset = build_sft_dataset(records, tok, cfg.data)     # input_ids, attention_mask, labels
batch = CausalLMCollator(tok.pad_token_id)(dataset[:2])
loss = tiny()(**batch).loss
```

## DPO

DPO trains on (prompt, chosen, rejected) so the model prefers `chosen` more than a frozen reference
does. Variants: `sigmoid` (DPO), `ipo`, `simpo`. Reference log-probs are computed once up front, so
no second model sits in memory.

```python
from finetune.training.dpo import sequence_logps, dpo_loss

model = tiny()
labels = ids.clone(); labels[:, :3] = -100                 # -100 = prompt, not scored
logps, lengths = sequence_logps(model(ids).logits, labels)     # one number per sequence
chosen, rejected = logps[:1], logps[1:]
ref_chosen, ref_rejected = chosen.detach() - 1, rejected.detach()    # from the reference model

loss, margin = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1, loss_type="sigmoid")
```

## GRPO

GRPO is RL without a value model. For each prompt, sample a group of completions, score them with
a programmatic reward, and use `(reward - group mean) / group std` as the advantage. The loss is
PPO-clipped with a KL penalty to the reference (the LoRA-disabled base, so LoRA is required when `beta > 0`).

Rewards live in `training/rewards.py`: `correctness`, `format`, `length`, `countdown`.
Add yours to the `REWARDS` dict (signature `fn(completion, answer) -> float`).

```python
from finetune.training.rewards import REWARDS, total_reward
from finetune.training.grpo import group_advantages, grpo_token_loss, token_logps

REWARDS["short"] = lambda completion, answer: float(len(completion) < 100)    # your own reward

total_reward("<think>..</think><answer>42</answer>", "42", ["correctness", "format"])   # (2.0, {...})

rewards = torch.tensor([1., 0., 0., 1.])                       # 4 completions of one prompt
adv = group_advantages(rewards, group_size=4)

model = tiny()
logps = token_logps(model, ids, torch.ones_like(ids), prompt_length=4)   # [2, 4] log-prob per completion token
loss, stats = grpo_token_loss(
    logps, logps.detach(), None,                               # new, old, reference (None = no KL)
    advantages=torch.tensor([1., -1.]), mask=torch.ones_like(logps),
    clip_eps=0.2, beta=0.0,
)
```

`grpo.run(cfg)` is the full loop (rollout, reward, update). `grpo_vllm.run(cfg)` is the same
with rollouts from a vLLM server (`scripts/vllm_server.sh`); the policy's LoRA is pushed to the
server after each step. Set `vllm.url` in the config.

## Embedding (text)

Train a model so a query lands near its positive passage. Loss is InfoNCE: every other passage in
the batch is a negative, so bigger batches help. **GradCache** gets big batches without the memory:
it encodes in chunks and still returns the exact full-batch gradient.

```python
from finetune.config import EmbedConfig
from finetune.training.embedding import encode, contrastive_loss, gradcache_step

enc = build_model(ModelConfig(path="tiny:qwen2", dtype="float32"), causal_lm=False)   # no LM head
mask = torch.ones_like(ids)

q = encode(enc, ids, mask, pooling="last")                      # unit-length vectors [2, hidden]
p = encode(enc, ids.flip(0), mask, pooling="last")
loss = contrastive_loss(q, p, temperature=0.02)

# same loss and gradients, one chunk of activations at a time; calls backward for you
inputs = dict(query_input_ids=ids, query_attention_mask=mask,
              passage_input_ids=ids.flip(0), passage_attention_mask=mask)
gradcache_step(enc, inputs, EmbedConfig(chunk_size=1, pooling="last", gather_across_ranks=False))
```

Evaluate retrieval (`recall@k`, `mrr`, `ndcg@10`) on `{"query", "positive"}` JSONL:

```python
from finetune.eval.embeddings import retrieval_metrics

retrieval_metrics(records, enc, tokenizer, pooling="last")
```

## Image-text embedding

Same idea for images and captions: a Qwen3-VL backbone encodes both, and a symmetric InfoNCE pulls
matching pairs together. The collator turns `{"image", "text"}` rows into a batch; the vision tower
is frozen by default (`mm_embed.freeze_vision`). Project code is in [projects/mm_embed](../projects/mm_embed/README.md).

```python
from transformers import AutoProcessor
from finetune.config import MMEmbedConfig
from finetune.data.image_text import ImageTextCollator, make_synthetic_records
from finetune.training.mm_embedding import encode_image, encode_text, mm_loss

processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
model = build_model(ModelConfig(path="Qwen/Qwen3-VL-2B-Instruct"), causal_lm=False)
cfg = MMEmbedConfig(gather_across_devices=False)            # True when training on several GPUs

rows = make_synthetic_records(4)                             # or a Flickr8k row: image + captions
batch = ImageTextCollator(processor)([{"image": r["image"], "text": r["captions"][0]} for r in rows])

img, txt = encode_image(model, batch, cfg), encode_text(model, batch, cfg)   # [4, hidden] each
loss = mm_loss(img, txt, temperature=0.02, mm_cfg=cfg)
```

Retrieval eval on a dataset (`i2t_r1`, `t2i_r5`, `rsum`, ...):

```python
from finetune.eval.image_text_retrieval import evaluate_retrieval, mm_settings
from finetune.data.image_text import load_image_text_source

source = load_image_text_source({"hf": "jxie/flickr8k", "split": "test"})
evaluate_retrieval(model, processor, source, mm_settings(None), max_samples=100)
```

## Variants: your own architecture

A variant is a small file that edits a freshly built reference model in place: add, remove or
replace parts. The reference source stays untouched, so it stays a valid baseline. Copy
`src/finetune/variants/_template.py`, then:

```python
# src/finetune/variants/my_model.py
from finetune.variants import layers

NAME, TITLE, FAMILIES = "my_model", "My-Model", ("qwen2", "qwen3", "llama")
ARGS = {"scale": 0.5}                                   # knobs for ablations

def modify(model, args):
    for layer in layers(model):
        layer.mlp.down_proj.weight.data *= args["scale"]
```

```python
model = tiny(variant="my_model", variant_args={"scale": 0.1})
model.config.finetune_variant            # saved with checkpoints, so they reload with no flags
```

Examples in the repo: `layerscale` (add a gain), `no_glu` (replace the MLP), `drop_layers` (remove
layers). List them with `finetune variants`.

## Generation

```python
from finetune.eval.generation import load_for_inference, generate

model, tokenizer = load_for_inference("Qwen/Qwen2.5-0.5B-Instruct")                 # or a run dir / LoRA adapter dir
generate(model, tokenizer, ["What is 2+2?"], max_new_tokens=32, temperature=0.7, num_samples=2)

# fast path: vLLM (install with `uv sync --extra vllm`), also serves LoRA adapters
model, tokenizer = load_for_inference("outputs/my_run", backend="vllm")
generate(model, tokenizer, ["What is 2+2?"], backend="vllm")
```

## Eval and metrics

```python
from finetune.eval.metrics import compute_metrics

compute_metrics(["Paris"], ["paris"], ["exact_match", "f1"])["scores"]
```

Metrics: `exact_match`, `contains`, `f1`, `rouge_l`, `bleu`, `numeric_match`, `choice`, `length`.
Add your own with `@register_metric("name")` in `eval/metrics.py`.

| What | Where |
| --- | --- |
| Perplexity | `eval.perplexity.perplexity(model, tokenizer, texts)` |
| Reasoning (pass@k, trace stats) | `eval.reasoning.score(prompts, answers, completions)` |
| lm-eval benchmarks | `eval.benchmarks.run_benchmarks(model, tokenizer, ["gsm8k"])` (vLLM: `run_benchmarks_vllm`) |
| Result tables | `eval.report.build_report(records)` after `eval.results.write_result(...)` |

## Behavior analysis

How did training change the model? All take a base and a tuned model.

```python
from finetune.data.tokenizer import tiny_tokenizer
from finetune.eval.behavior.weight_diff import weight_diff
from finetune.eval.behavior.kl_drift import kl_drift
from finetune.eval.behavior.representation import cka_by_layer
from finetune.eval.behavior.logit_lens import logit_lens

base, tuned, tok = tiny(), tiny(), tiny_tokenizer()
weight_diff(base, tuned)["rel_change_by_layer"]                       # how far each layer moved
kl_drift(base, tuned, tok, ["hello world"])["highest_kl_tokens"]      # which tokens changed most
cka_by_layer(base, tuned, tok, ["hello world"])                       # representation similarity
logit_lens(base, tok, [{"prompt": "2+2=", "answer": "4"}], chat=False)    # where the answer appears by depth
```

For MoE models, `eval.behavior.moe_router.router_shift(base, tuned, tok, texts)` compares expert usage
(DeepSeek-V2/V3 routers).

## Synthetic data

Sample completions, score them with the GRPO rewards, keep the good ones. Modes: `sft`
(rejection sampling), `preference` (best vs worst, for DPO), `mine` (prompts of medium difficulty).

```python
from finetune.data.synth import load_problems, synthesize

problems = load_problems([{"prompt": "What is 2+2?", "answer": "4"}])
completions = [["<answer>4</answer>", "<answer>5</answer>"]]       # from generate(..., num_samples=2)
rows, summary = synthesize("preference", problems, completions, rewards=["correctness"])
```

## Add a dataset

Write a recipe with a `convert(row)` function; see [ADDING_A_DATASET.md](ADDING_A_DATASET.md).

```python
from finetune.data.recipes import available_recipes, get_recipe

list(available_recipes())          # ['alpaca', 'hh_rlhf']
recipe = get_recipe("alpaca")      # recipe.convert(row) -> one training record
```
