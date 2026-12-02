# OpenModelLab

OpenModelLab is a toolkit for studying open AI models. Train a model, change its
architecture, and compare the results. See how each change affects what the
model learns and how it behaves.

Model source code lives in the repo, so you can read and modify it. Training,
evaluation, and reports share one workflow, built on PyTorch and Hugging Face.

## What you can do

- Train from scratch or fine-tune an existing model, with full weights or LoRA.
- Teach models with examples (SFT), preferred answers (DPO), or rewards (GRPO).
- Train text and image-text embeddings for search and matching.
- Test architecture changes against the original model.
- Compare scores and internal model behavior before and after training.

Experiments use YAML settings. Each run saves its settings and version details;
a study runs several models, datasets, and seeds and builds comparison tables.

## Quick start

Install with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra ml
source .venv/bin/activate

# Try a tiny training run on CPU; no model downloads needed.
finetune train configs/smoke/sft.yaml

# Run the tests.
python -m unittest discover -s tests
```

For a real model, choose a config from `configs/experiments/`. For example,
this fine-tunes Qwen2.5-1.5B with LoRA and needs a GPU:

```bash
scripts/train.sh configs/experiments/e1_sft_lora_qwen2.5_1.5b.yaml
```

See the [running guide](docs/RUNNING.md) for more commands, multi-GPU training,
optional dependencies, and vLLM setup.

## Find your way around

- [Use your own data](docs/ADDING_A_DATASET.md)
- [Design and compare experiments](docs/RESEARCH_WORKFLOW.md)
- [Call modules from Python](docs/USING_THE_CODE.md)
- [Supported models](docs/MODELS.md)
- [Research plan](docs/RESEARCH_PLAN.md) and [learning notes](docs/notes/README.md)
- [Image-text matching experiment](projects/mm_embed/README.md)

The main code is in `src/finetune/`: `models/` holds the model source,
`variants/` holds architecture changes, and `data/`, `training/`, and `eval/`
handle the experiment workflow. Settings live in `configs/`, small sample
datasets in `examples/`, and individual experiments in `projects/`.

## License

Project code is licensed under [Apache-2.0](LICENSE). Included third-party code,
model weights, and datasets retain their own licenses.
