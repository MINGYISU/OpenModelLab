# OpenModelLab

OpenModelLab is a research codebase for **pre-training, continued pre-training, embedding training,
and post-training (SFT, DPO, GRPO)** of open LLMs (Qwen2/2.5, Qwen3,
DeepSeek-R1-Distill, DeepSeek-V2/V3, and Llama-style models). It also includes tools to
measure **how each training stage changes a model's behavior**.

The research roadmap and experiment matrix are in [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md);
learning notes live in [docs/notes/](docs/notes/).

**Using the code from Python?** [docs/USING_THE_CODE.md](docs/USING_THE_CODE.md) shows how to call
each module (LoRA, DPO, GRPO, embeddings, variants, eval) in a few lines;
[docs/MODELS.md](docs/MODELS.md) lists the vendored models and how to call each one.

**Doing architecture research?** Read [docs/RESEARCH_WORKFLOW.md](docs/RESEARCH_WORKFLOW.md): write
your model as a named *variant* of a reference model (add/remove/replace components without
touching the reference source), list references and variants × datasets × seeds in a *study*
YAML, and `finetune study` trains, evaluates, and writes paper-ready tables (markdown, CSV, LaTeX)
with seed spread and significance tests.

**Just want to fine-tune on your own data?** Read [docs/ADDING_A_DATASET.md](docs/ADDING_A_DATASET.md):
write a small recipe for the dataset, run `finetune prepare <name>`, copy
`configs/templates/sft_my_dataset.yaml`, and train.

Design:

- **Vendored model source**: `src/finetune/models/<family>/modeling_*.py` are copied
  from the pinned `transformers` release and are what actually runs. There is no `AutoModel*`
  and no `trust_remote_code`. Tests check that the logits match upstream exactly. See
  [VENDORED.md](src/finetune/models/VENDORED.md). These are the untouched *reference* models.
- **Your models are variants**: `src/finetune/variants/<name>.py` edits a built reference model
  (`model.variant: <name>`, `model.variant_args: {...}` for ablations). Checkpoints record the
  variant and reload without extra flags.
- **Still built on the ecosystem**: `transformers` (`PreTrainedModel`, tokenizers,
  `Trainer`, generation), `peft`, `accelerate`, `datasets`, DeepSpeed.
- **Everything explicit**: the optimizer parameter groups, LR schedules, a
  from-scratch LoRA, a raw PyTorch DDP training loop, the DPO/GRPO losses, and
  GradCache are all small, readable modules with tests.
- **Config-driven and reproducible**: YAML configs with inheritance; every run writes
  `resolved_config.json` and `experiment.json` (git SHA, library versions, GPUs,
  dataset hashes, resolved model revision).

## Setup

With [uv](https://docs.astral.sh/uv/), install the core training dependencies and activate
the project environment:

```bash
uv sync --extra ml                 # torch, transformers, peft, accelerate, datasets
source .venv/bin/activate
python -m unittest discover -s tests   # CPU-only, offline (~30 s)
```

GitHub Actions runs this suite on pushes and pull requests that change Python source or tests,
YAML configs, example datasets, scripts, dependency files, `.python-version`, or the
[test workflow](.github/workflows/tests.yml). Documentation-only and other unrelated updates
do not trigger it. CI uses the locked `ml` dependencies and runs tests on CPU with Hugging Face
network access disabled.

FlashAttention-2 is optional and requires a compatible CUDA/PyTorch toolchain and GPU. Install
the core dependencies first, then build/install the backend without build isolation so it can use
the installed PyTorch:

```bash
uv sync --extra ml
uv pip install --no-build-isolation '.[flash]'
```

Optional dependency groups can be included as needed:

```bash
uv sync --extra ml --extra rl --extra dist --extra eval
# Add --extra quant for bitsandbytes
# vLLM uses incompatible PyTorch/Transformers pins; install it in a separate environment:
UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync --extra vllm
UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --extra vllm finetune generate \
  --inference-backend vllm --tensor-parallel-size 2 \
  --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Explain LoRA."
```

Alternatively, use Conda and pip:

```bash
conda create -n finetune python=3.12 -y && conda activate finetune
pip install -e '.[ml]'            # torch, transformers, peft, accelerate, datasets
pip install -e '.[rl,dist,eval]'  # optional: trl, deepspeed, lm-eval + mteb
python -m unittest discover -s tests
```

## Layout

```text
src/finetune/
  models/        vendored qwen2, qwen3, llama, deepseek_v2/v3 (+Kimi-K2), glm4, glm4_moe, qwen2_5_vl, siglip2, janus, gpt_oss, gemma3 (text), qwen3_moe, mixtral, olmo3, qwen3_next + registry (build without AutoModel)
  variants/      your architectures as edits of a reference: layerscale, no_glu, drop_layers, _template
  data/          JSONL/HF loading, chat-template SFT masks, packing, preference, RL, contrastive, collators
  data/recipes/  one module per dataset: preprocessing + METRICS (finetune prepare / eval task)
  training/      causal_lm (pretrain/SFT), dpo, grpo, embedding (GradCache), loop (raw DDP loop),
                 optim (param groups, warmup/cosine/WSD), lora (PEFT + from-scratch), rewards
  eval/          generation, tasks + metrics (EM/F1/ROUGE-L/BLEU/..., bootstrap CIs), results + report,
                 perplexity, reasoning (pass@k, think-trace stats), retrieval, lm-eval
  eval/behavior/ weight_diff, kl_drift, logit_lens, representation (CKA), moe_router
  study.py       models x datasets x seeds: train -> eval -> report
configs/         base.yaml, smoke/ (tiny runs), experiments/ (E1-E9 and more), dist/ (DDP, FSDP2, ZeRO-2/3),
                 studies/ (study YAMLs), templates/
scripts/         train.sh (single node), train_multinode.{sh,sbatch}, vendor_models.py
examples/        tiny datasets for every format
```

## Running

Every stage uses the same command; `train.stage` in the config picks the pipeline.

```bash
# Smoke test any stage on a tiny random model + byte tokenizer (no downloads):
finetune train configs/smoke/sft.yaml          # also: pretrain, dpo, grpo, embed

# Real experiments: one GPU, or all visible GPUs via torchrun (DDP by default):
scripts/train.sh configs/experiments/e1_sft_lora_qwen2.5_1.5b.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train.sh configs/experiments/e1_sft_full_qwen2.5_1.5b.yaml  # FSDP2

# Override anything from the command line; print the resolved config without training:
finetune train configs/experiments/e4_dpo_qwen2.5_0.5b_ultrafeedback.yaml --set dpo.beta=0.3 --dry-run

# Enable FlashAttention-2 for a run (install the optional `flash` extra first):
finetune train configs/experiments/e1_sft_lora_qwen2.5_1.5b.yaml --set model.attn_implementation=flash_attention_2

# Multi-node (SLURM, or MASTER_ADDR/NNODES/NODE_RANK without SLURM):
sbatch --nodes 2 scripts/train_multinode.sbatch configs/experiments/e6_cpt_qwen2.5_1.5b_math_replay.yaml
```

A single process (`finetune train` without torchrun) uses one GPU. Use
`scripts/train.sh` / `torchrun` for multi-GPU; otherwise `Trainer` would fall back to
legacy `nn.DataParallel`.

| Stage | Pipeline | Notes |
| --- | --- | --- |
| `pretrain` | `training/causal_lm.py` | packing, streaming HF datasets, replay mixing; `model.init: scratch` for random init |
| `sft` | `training/causal_lm.py` | native chat templates; `data.loss_on: all \| assistant` |
| `dpo` | `training/dpo.py` | sigmoid / IPO / SimPO; reference log-probs precomputed from the initial policy |
| `grpo` | `training/grpo.py` | explicit rollout → reward → group advantage → clipped objective + k3 KL loop |
| `embed` | `training/embedding.py` | InfoNCE, mean/last/cls pooling, GradCache, cross-GPU negatives |

Backends: `train.backend: trainer` (transformers `Trainer`, which supports DDP, FSDP2,
and DeepSpeed ZeRO-2/3) or `loop` (our raw PyTorch DDP loop for pretrain/SFT, with
exact resume). GRPO always uses its own DDP loop. Distributed fragments compose via
`base: [../base.yaml, ../dist/fsdp2.yaml]`.

### Data formats (JSONL or `{hf: name, config:, split:, streaming:}`)

| Format | Record |
| --- | --- |
| pretrain | `{"text": "..."}` |
| SFT | `{"messages": [{"role": "system"\|"user"\|"assistant", "content": "..."}]}` (ends with assistant) |
| preference | `{"prompt": str or messages, "chosen": str or messages, "rejected": ...}` (UltraFeedback works as-is) |
| RL | `{"prompt"\|"question": "...", "answer": "..."}` (GSM8K `####` handled) or Countdown `{"target", "nums"}` |
| contrastive | `{"query": "...", "positive"\|"answer": "...", "negatives": [...]}` |

Overlength SFT/preference examples are rejected rather than silently truncated.
Exact train/eval overlap is rejected; semantic duplicates still need curation.

## Evaluating and analyzing behavior change

```bash
# Score a model on a dataset with the dataset's own metrics (from its recipe); --results stores a
# record for reports. `finetune score` computes the same metrics for any predictions JSONL.
finetune eval task --recipe alpaca --model outputs/e1/full --label "Qwen2.5-1.5B + SFT" --results results/e1
finetune score preds.jsonl --metrics exact_match,f1,rouge_l
finetune report results/e1 --baseline "Qwen2.5-1.5B + SFT" --percent --out results/e1   # report.md, results.csv, table.tex
finetune study configs/studies/smoke.yaml       # a whole study (models x datasets x seeds) on CPU

finetune generate --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Explain LoRA."
finetune generate --model outputs/e1/lora-r8 --prompt "Explain LoRA."      # PEFT dir: base read automatically
finetune generate --inference-backend vllm --tensor-parallel-size 2 \
    --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Explain LoRA."
finetune eval ppl --model outputs/e6/replay0.05 --data heldout.jsonl
finetune eval reasoning --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --data gsm8k_test.jsonl \
    --samples 8 --temperature 0.6 --max-new-tokens 4096 --output samples.jsonl   # pass@k, think length, "wait" counts
finetune eval task --inference-backend vllm --recipe alpaca --model Qwen/Qwen2.5-0.5B-Instruct
finetune eval task --inference-backend vllm --recipe alpaca --model outputs/e1/lora-r8      # LoRA adapter served natively
finetune eval benchmarks --inference-backend vllm --model outputs/e1/lora-r8 --tasks gsm8k  # lm-eval's vLLM model
finetune eval reasoning --model Qwen/Qwen3-1.7B --data gsm8k_test.jsonl --template-kwargs '{"enable_thinking": false}'
finetune eval retrieval --model outputs/embed/nq --data heldout_pairs.jsonl
finetune eval benchmarks --model outputs/e1/full --tasks gsm8k,mmlu         # lm-eval with the vendored model

finetune analyze weights    --base Qwen/Qwen2.5-1.5B --tuned outputs/e1/full   # per-layer/module |dW|, effective rank
finetune analyze kl         --base ... --tuned ... --data texts.jsonl           # token-level KL; most boosted/suppressed tokens
finetune analyze logit-lens --base ... --tuned ... --data prompt_answer.jsonl   # layer where the answer emerges
finetune analyze cka        --base ... --tuned ... --data texts.jsonl           # representation similarity per layer
finetune analyze router     --base ... --tuned ... --data texts.jsonl           # MoE expert-usage shift
```

Use `--output result.json` for the full tables (per parameter or per expert).

### vLLM

vLLM is optional and used for **generation** (it has no backward pass). Transformers remains the
default. vLLM's pins conflict with the `ml` extra, so it lives in its own environment (see
Install). What it covers:

- **Inference, evaluation:** `--inference-backend vllm` for `generate`, `eval task`, `eval reasoning`
  (pass@k) and `eval benchmarks` (lm-eval's built-in vLLM model; install `--extra vllm --extra eval`).
  PEFT LoRA adapters are served natively, without merging: pass the adapter directory as `--model`
  or `--adapter`. DoRA adapters, adapters that also train full modules, project model variants and
  tiny test models are rejected with an explanation. Tune memory with `--gpu-memory-utilization` and
  `--max-model-len`.
- **Data generation:** `finetune synth` samples completions and scores them with the RL rewards.
  `sft` keeps rewarded completions (rejection sampling / distillation; `--max-per-prompt`), `preference`
  writes best-vs-worst pairs for DPO, and `mine` keeps prompts whose pass rate is neither ~0 nor ~1,
  which are the only prompts GRPO learns from. Completions without an `<answer>`/`\boxed{}` are not
  used as chosen/SFT targets (see `--allow-unmarked-answers`). `--samples-output` keeps every
  completion and reward for re-selecting later.

  `--data` is a local JSONL of RL records (`prompt` or `question`, plus `answer`; GSM8K's `#### 42`
  answers work; or Countdown `target`/`nums`).

  ```bash
  finetune synth sft --inference-backend vllm --model Qwen/Qwen2.5-1.5B-Instruct --data prompts.jsonl \
      --num-samples 8 --output data/gsm8k_rft.jsonl      # then: finetune train with data.train=data/gsm8k_rft.jsonl
  finetune synth mine --inference-backend vllm --model outputs/e4/grpo --data prompts.jsonl \
      --num-samples 16 --output data/gsm8k_hard.jsonl     # RL records with a pass_rate field
  ```
- **RL rollouts:** `train.stage: grpo_vllm` ([training/grpo_vllm.py](src/finetune/training/grpo_vllm.py)) is GRPO with
  rollouts sampled by a vLLM *server*; the HF-only `grpo` stage is unchanged. After every update the
  trainer writes the LoRA adapter and has the server load it, so samples stay on-policy; log-probs
  for the loss are still computed by the trainer. Start the server in the vLLM environment on GPUs
  the trainer does not use, then train:

  ```bash
  UV_PROJECT_ENVIRONMENT=.venv-vllm CUDA_VISIBLE_DEVICES=6,7 TP=2 MAX_LORA_RANK=32 \
      scripts/vllm_server.sh Qwen/Qwen2.5-0.5B-Instruct
  CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train.sh configs/experiments/e4_grpo_vllm_qwen2.5_0.5b_gsm8k.yaml
  ```
  Needs `lora.impl: peft` (no DoRA), `MAX_LORA_RANK >= lora.r`, and a server that can read
  `vllm.sync_dir` (default `<output_dir>/vllm_sync`).

## Licensing

The original OpenModelLab project code is licensed under Apache-2.0 (see
[LICENSE](LICENSE)). Vendored third-party source retains its upstream copyright
and license notices. Model checkpoints, tokenizers, datasets, and other third-party
materials have their own terms; this repository's license does not change or grant
rights under those separate licenses. Check the applicable terms before using or
redistributing them.

## Reproducibility and responsible use

Pin `model.revision` to a commit SHA for published results, keep data under the
gitignored `data/` folder, and record `pip freeze`. Seeds do not guarantee bitwise
determinism across GPUs or kernels. Check each model's and dataset's license
(Llama is gated; Qwen and DeepSeek have their own licenses) and remove personal or
secret data before training.
