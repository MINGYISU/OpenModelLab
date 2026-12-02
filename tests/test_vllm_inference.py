import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from finetune.eval.generation import generate, load_for_inference
from finetune.eval import run_eval
from finetune.cli import _single_process_gpu
from finetune.eval.vllm_inference import generate as vllm_generate, load_model as load_vllm_model


class FakeTokenizer:
    chat_template = "template"
    calls = []

    def apply_chat_template(self, messages, **kwargs):
        return "<bos>" + messages[-1]["content"] + " formatted"

    def __call__(self, texts, add_special_tokens=True):
        self.calls.append(add_special_tokens)
        return {"input_ids": [[len(t)] + [ord(c) for c in t[5:8]] for t in texts]}


class VllmInferenceTest(unittest.TestCase):
    def test_generation_preserves_sampling_groups_and_greedy_settings(self):
        requests = []

        class FakeSamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeModel:
            def generate(self, prompts, sampling_params, use_tqdm):
                requests.append((prompts, sampling_params.kwargs, use_tqdm))
                return [types.SimpleNamespace(outputs=[
                    types.SimpleNamespace(text=f"{label}-a"),
                    types.SimpleNamespace(text=f"{label}-b"),
                ]) for label in ("first", "second")[:len(prompts)]]

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.SamplingParams = FakeSamplingParams
        with patch.dict(sys.modules, {"vllm": fake_vllm}):
            output = generate(
                FakeModel(),
                tokenizer=FakeTokenizer(),
                prompts=["one", "two"],
                max_new_tokens=12,
                temperature=0.7,
                num_samples=2,
                batch_size=1,
                backend="vllm",
            )

        self.assertEqual(output, [["first-a", "first-b"], ["second-a", "second-b"]])
        # One vLLM call for all prompts (batch_size ignored), as token ids without extra special tokens.
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0], [{"prompt_token_ids": [18, 111, 110, 101]}, {"prompt_token_ids": [18, 116, 119, 111]}])
        self.assertEqual(FakeTokenizer.calls, [False])
        self.assertEqual(requests[0][1], {
            "max_tokens": 12, "temperature": 0.7, "top_p": 1.0, "n": 2,
        })
        self.assertFalse(requests[0][2])

    def test_vllm_rejects_greedy_multi_sample(self):
        with self.assertRaisesRegex(ValueError, "needs temperature > 0"):
            vllm_generate(None, [[1]], 4, 0.0, 1.0, 2)

    def test_vllm_rejects_unusable_adapters_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "adapter_config.json").write_text(json.dumps({"r": 8, "use_dora": True}))
            with self.assertRaisesRegex(ValueError, "DoRA"):
                load_for_inference("base-model", adapter=tmp, backend="vllm")
        with self.assertRaisesRegex(ValueError, "supports text generation only"):
            load_for_inference("base-model", causal_lm=False, backend="vllm")

    def test_vllm_rejects_project_variants(self):
        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = lambda **kwargs: self.fail("variant checkpoint must not load")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({
                "model_type": "qwen2", "finetune_variant": {},
            }))
            with patch.dict(sys.modules, {"vllm": fake_vllm}):
                with self.assertRaisesRegex(ValueError, "does not currently support project model variants"):
                    load_vllm_model(tmp)

    def test_vllm_load_forwards_revision_and_tensor_parallel_size(self):
        class FakeLLM:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = FakeLLM
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            with patch.dict(sys.modules, {"vllm": fake_vllm}):
                model = load_vllm_model(tmp, revision="rev", dtype="float16", tensor_parallel_size=2)

        kwargs = model.llm.kwargs
        self.assertEqual(kwargs["revision"], "rev")
        self.assertEqual(kwargs["tokenizer_revision"], "rev")
        self.assertEqual(kwargs["dtype"], "float16")
        self.assertEqual(kwargs["tensor_parallel_size"], 2)
        self.assertFalse(kwargs["trust_remote_code"])
        self.assertIsNone(model.lora_request)

    def test_vllm_preserves_visible_gpus(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=True):
            _single_process_gpu(preserve_visible_gpus=True)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_vllm_is_restricted_to_generation_evaluations(self):
        with self.assertRaisesRegex(ValueError, "task, reasoning and benchmarks"):
            run_eval(types.SimpleNamespace(task="ppl", inference_backend="vllm"))


if __name__ == "__main__":
    unittest.main()
