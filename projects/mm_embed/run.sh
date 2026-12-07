#!/usr/bin/env bash
# Run stages of the mm_embed experiment from anywhere:  projects/mm_embed/run.sh <stage> [extra run_study.py args]
#
#   smoke      pipeline check on 1 GPU (real model, synthetic images, 6 steps): train -> eval -> report
#   smoke_ascii  same pipeline on generated ASCII-art images (loss should drop well below chance)
#   zeroshot   evaluate the untrained Qwen3-VL-2B on the Flickr8k test split (baseline row)
#   base       train + eval the base config for each seed
#   ablations  every other run in study.yaml (one job per GPU)
#   report     rebuild results/mm_report.md, mm_runs.csv, mm_table.tex from results/raw
#   all        zeroshot, base and ablations in one go
#
# GPUs:  GPUS=0,1,2,3 projects/mm_embed/run.sh ablations     (default: 0-7; SMOKE_GPU=0 for the smoke test)
# Preview any stage without running it by appending --dry-run.
set -euo pipefail
cd "$(dirname "$0")/../.."
STUDY=projects/mm_embed/study.yaml
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
PY=${PYTHON:-python}
if command -v uv >/dev/null 2>&1 && [[ -z "${PYTHON:-}" ]]; then PY="uv run python"; fi
stage=${1:-}; shift || true

case "$stage" in
  smoke)
    out=projects/mm_embed/outputs/smoke
    rm -rf "$out"
    export CUDA_VISIBLE_DEVICES=${SMOKE_GPU:-0}
    $PY -m finetune.cli train projects/mm_embed/configs/smoke.yaml
    $PY -m finetune.cli eval mm_retrieval --model Qwen/Qwen3-VL-2B-Instruct --adapter "$out/run" \
        --data synthetic --batch-size 16 --results "$out/results" --label smoke_seed0
    $PY -m finetune.cli mm-report "$out/results" --out "$out/report"
    test -f "$out/run/run.json" && echo "smoke OK: $out/report/mm_report.md" ;;
  smoke_ascii)
    out=projects/mm_embed/outputs/smoke_ascii
    rm -rf "$out"
    export CUDA_VISIBLE_DEVICES=${SMOKE_GPU:-0}
    $PY -m finetune.cli train projects/mm_embed/configs/smoke_ascii.yaml
    $PY -m finetune.cli eval mm_retrieval --model Qwen/Qwen3-VL-2B-Instruct --adapter "$out/run" \
        --data ascii --batch-size 16 --results "$out/results" --label smoke_ascii_seed0
    $PY -m finetune.cli mm-report "$out/results" --out "$out/report"
    test -f "$out/run/run.json" && echo "smoke_ascii OK: $out/report/mm_report.md" ;;
  zeroshot)  $PY projects/mm_embed/run_study.py $STUDY --gpus "$GPUS" --only zero-shot "$@" ;;
  base)      $PY projects/mm_embed/run_study.py $STUDY --gpus "$GPUS" --only base "$@" ;;
  ablations) $PY projects/mm_embed/run_study.py $STUDY --gpus "$GPUS" --exclude base,zero-shot "$@" ;;
  report)    $PY projects/mm_embed/run_study.py $STUDY --report-only "$@" ;;
  all)       $PY projects/mm_embed/run_study.py $STUDY --gpus "$GPUS" "$@" ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
