#!/usr/bin/env bash
# Start the vLLM server that produces rollouts for `train.stage: grpo_vllm`.
# Run it in the vLLM environment, on GPUs the trainer does not use, then start training elsewhere:
#   UV_PROJECT_ENVIRONMENT=.venv-vllm CUDA_VISIBLE_DEVICES=6,7 TP=2 MAX_LORA_RANK=32 \
#       scripts/vllm_server.sh Qwen/Qwen2.5-0.5B-Instruct
#   CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train.sh configs/experiments/e4_grpo_vllm_qwen2.5_0.5b_gsm8k.yaml
# MAX_LORA_RANK must be at least lora.r of the training config (and one of 1, 8, 16, 32, 64, 128, 256, 320, 512).
# The server must see the trainer's vllm.sync_dir (same machine, or a shared filesystem).
set -euo pipefail
MODEL=${1:?usage: scripts/vllm_server.sh <base model> [extra vllm serve args]}
shift
# Lets the trainer load a fresh LoRA adapter after every optimizer step.
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
if [[ -n "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
  RUN=(uv run --extra vllm vllm)
else
  RUN=(vllm)
fi
exec "${RUN[@]}" serve "$MODEL" \
  --enable-lora --max-lora-rank "${MAX_LORA_RANK:-32}" --max-loras "${MAX_LORAS:-2}" \
  --tensor-parallel-size "${TP:-1}" --port "${PORT:-8000}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.85}" "$@"
