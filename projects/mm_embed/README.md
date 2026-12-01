# mm_embed: image-text embeddings with Qwen3-VL-2B

Train a small multimodal embedding model with symmetric InfoNCE on Flickr8k, ablate one factor at a
time, and report everything in one table. Core code lives in `src/finetune/` (stage `mm_embed`,
`eval mm_retrieval`, `mm-report`); this folder only holds the experiment itself.

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3-VL-2B-Instruct` (vendored `qwen3_vl`), LoRA r16/α32 on the language layers, vision tower frozen |
| Data | `jxie/flickr8k`, Karpathy split: 6000 train / 1000 val / 1000 test images, 5 captions each |
| Sampling | one row per image; a random caption each time, so a batch never contains the same image twice |
| Loss | symmetric InfoNCE (image→text + text→image)/2, in-batch negatives, T = 0.02 |
| Embedding | last (EOS) token of a short prompt, L2-normalised. Image: ≤256 visual tokens (`max_pixels` 262144) |
| Budget | 400 steps × batch 64 = 25.6k pairs (about 4.3 passes over the train images) |
| Eval | i2t / t2i Recall@1/5/10 and RSUM on the **test** split (1000 images, 5000 captions); percent |

## Run it

```bash
projects/mm_embed/run.sh smoke       # 1 GPU, ~few minutes: checks train -> eval -> report end to end
projects/mm_embed/run.sh zeroshot    # untrained baseline row
projects/mm_embed/run.sh base        # base config, seeds 42 and 43
projects/mm_embed/run.sh ablations   # everything else, one job per GPU
projects/mm_embed/run.sh report      # rebuild the tables
GPUS=0,1,2,3 projects/mm_embed/run.sh all --dry-run    # preview commands for a subset of GPUs
```

Finished jobs are skipped, so reruns resume. Logs: `outputs/runs/<run>_seed<k>/job.log` plus the
trainer's TensorBoard files (`tensorboard --logdir projects/mm_embed/outputs/runs`).
Note: the GPUs on this machine are shared, and only ~20 GB per GPU was free when this was set up.

## Status (2026-12-01, paused)

Done: zero-shot baseline and the base config with 2 seeds. The ablations were started and then
**stopped unfinished** (8 jobs were 5–60% through when we paused; nothing is saved from them because
checkpoints are disabled, so they restart from scratch). To continue: `GPUS=0,1,2,3,4,5,6,7 projects/mm_embed/run.sh ablations`.

| Run | i2t R@1 | i2t R@5 | i2t R@10 | t2i R@1 | t2i R@5 | t2i R@10 | RSUM (max 600) |
|---|---|---|---|---|---|---|---|
| zero-shot | 0.1 | 0.6 | 1.2 | 0.1 | 0.5 | 1.0 | 3.5 |
| base (seeds 42, 43) | 89.2 ± 1.0 | 98.9 ± 0.1 | 99.9 ± 0.1 | 79.2 ± 0.1 | 95.6 ± 0.3 | 98.3 ± 0.2 | 561.0 ± 0.3 |

Full table with the config columns: `results/mm_report.md`. Base run: 11.3 GB peak GPU memory, 63–84 min
for 400 steps.

What we learned for the next session:

- **Time is the constraint.** GPUs are shared with another user (about 28 GB and 100% utilization on each),
  so a 400-step run takes about 1–1.5 h. The 12 single-seed ablations need roughly 2.5–3 h on 8 GPUs.
- `bs_256` and `bs_1024` (GradCache) are the slowest, about 2 h each, since GradCache encodes every sample
  twice. If time is short, run them last or with fewer steps.
- The base RSUM is already 561 of 600, and seed noise is about ±0.3, so only ablation gaps above a few
  RSUM points mean anything. Ablations use a single seed.
- Retrieval eval now preprocesses images in DataLoader workers (`--workers`, default 8), which should take
  far less than the ~6–10 minutes of the first version.
- Not done: the flash-attention ablation (flash-attn needs a CUDA 13 toolkit that this machine lacks).

## Ablations (`configs/ablations/`, each inherits `configs/base.yaml`)

| Factor | Runs | Notes |
|---|---|---|
| Pooling | `pool_mean` | last-token (base) vs mean |
| Batch size | `bs_32`, `bs_256`, `bs_1024` | the **number of training pairs is held at 25.6k** (steps = 25600 / batch), so large batches take few steps; 256 and 1024 use GradCache |
| LoRA | `lora_r8`, `lora_r64`, `vision_lora` | rank; adapting the vision tower as well |
| Warmup | `warmup_0`, `warmup_10` | base is 5% |
| Temperature | `temp_0.01`, `temp_0.05`, `temp_learnable` | base is fixed 0.02 |
| Attention | `attn_flash` | sdpa vs FlashAttention-2, speed and memory. **Skipped: flash-attn is not installed** (no CUDA 13 toolkit on this box) |

The base run uses 2 seeds (42, 43) to measure seed noise (RSUM ±0.3); each ablation uses 1 seed (42) to save time, so only differences well above that noise are meaningful. Plus the zero-shot baseline (`study.yaml`). Run names get `_seed<k>` appended; the
report merges seeds into mean ± std.

## Outputs

- `results/mm_report.md`, `results/mm_runs.csv`, `results/mm_table.tex`: the table (config columns, six recalls, RSUM, ΔRSUM vs base, peak memory, samples/s)
- `results/raw/`: one evaluation record per run
- `outputs/` (gitignored): adapters, `run.json` (resolved config, git SHA, versions, GPU, loss curves, throughput, peak memory) and logs per run

## Caveats

- Recall is measured once at the end of each run on the test split; the validation split is used only for the in-training InfoNCE loss.
- Peak memory and samples/s are measured on a shared, busy GPU, so treat throughput as indicative.
- Fixing the pair budget makes the batch-size ablation a fixed-compute comparison, not fixed-steps.
