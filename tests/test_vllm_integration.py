"""vLLM integration without vLLM: adapter serving, lm-eval routing, synthetic data, and the
server-based GRPO pipeline (against a fake OpenAI-compatible server)."""

import json
import os
import re
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from finetune.cli import build_parser
from finetune.config import load_config
from finetune.data.synth import (Problem, has_explicit_answer, load_problems, select_hard, select_preference,
                                 select_sft, synthesize)
from finetune.data.tokenizer import tiny_tokenizer
from finetune.eval import run_eval
from finetune.eval.benchmarks import run_benchmarks_vllm, vllm_model_args
from finetune.eval.generation import generate, load_for_inference
from finetune.eval.vllm_inference import (adapter_rank, engine_options, load_model, lora_rank_limit,
                                          resolve_adapter)
from finetune.training import grpo_vllm
from finetune.training.grpo_vllm import Completion, VLLMClient, VLLMServerError, assemble_batch, parse_completions

ROOT = Path(__file__).resolve().parents[1]


def write_adapter(directory, **overrides):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = {"base_model_name_or_path": "base-model", "r": 16, "lora_alpha": 32, **overrides}
    (directory / "adapter_config.json").write_text(json.dumps(config))
    return str(directory)


def fake_vllm_modules(created):
    class FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.requests = []
            created.append(self)

        def generate(self, prompts, sampling_params, use_tqdm, **extra):
            self.requests.append(extra)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="out")]) for _ in prompts]

    class FakeLoRARequest:
        def __init__(self, name, lora_id, path):
            self.name, self.lora_id, self.path = name, lora_id, path

    vllm = types.ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = lambda **kwargs: types.SimpleNamespace(**kwargs)
    lora = types.ModuleType("vllm.lora")
    request = types.ModuleType("vllm.lora.request")
    request.LoRARequest = FakeLoRARequest
    return {"vllm": vllm, "vllm.lora": lora, "vllm.lora.request": request}


class AdapterServingTest(unittest.TestCase):
    def test_adapter_is_served_natively_with_a_rank_limit(self):
        created = []
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            (base / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            adapter = write_adapter(Path(tmp) / "run1", r=12, rank_pattern={"q_proj": 24})
            with patch.dict(sys.modules, fake_vllm_modules(created)):
                model = load_model(str(base), adapter=adapter, gpu_memory_utilization=0.4, max_model_len=2048)
                self.assertEqual(model.lora_request.path, adapter)
                self.assertEqual(created[0].kwargs["enable_lora"], True)
                self.assertEqual(created[0].kwargs["max_lora_rank"], 32)  # largest rank 24 -> vLLM's next size
                self.assertEqual(created[0].kwargs["gpu_memory_utilization"], 0.4)
                self.assertEqual(created[0].kwargs["max_model_len"], 2048)

                from finetune.eval.vllm_inference import generate as vllm_generate

                self.assertEqual(vllm_generate(model, [[1, 2]], 4, 0.0, 1.0, 1), ["out"])
                self.assertIs(created[0].requests[0]["lora_request"], model.lora_request)

    def test_no_adapter_means_no_lora_engine_and_no_request(self):
        created = []
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            with patch.dict(sys.modules, fake_vllm_modules(created)):
                model = load_model(tmp)
                from finetune.eval.vllm_inference import generate as vllm_generate

                vllm_generate(model, [[1]], 4, 0.0, 1.0, 1)
        self.assertNotIn("enable_lora", created[0].kwargs)
        self.assertEqual(created[0].requests, [{}])

    def test_adapter_directory_as_model_is_resolved_and_tokenizer_comes_from_it(self):
        created = []
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            adapter = write_adapter(Path(tmp) / "run", base_model_name_or_path=tmp)
            self.assertEqual(resolve_adapter(adapter, None), (tmp, adapter))
            self.assertEqual(resolve_adapter("base", "adir"), ("base", "adir"))
            seen = {}

            def fake_tokenizer(model_cfg, padding_side):
                seen["path"] = model_cfg.path
                return "tokenizer"

            with patch.dict(sys.modules, fake_vllm_modules(created)), \
                    patch("finetune.eval.generation.load_tokenizer", fake_tokenizer):
                model, tokenizer = load_for_inference(adapter, backend="vllm")
        self.assertEqual(seen["path"], adapter)
        self.assertEqual(created[0].kwargs["model"], tmp)
        self.assertEqual(model.lora_request.path, adapter)

    def test_unsupported_adapters_are_rejected_with_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "DoRA"):
                adapter_rank(write_adapter(Path(tmp) / "a", use_dora=True))
            with self.assertRaisesRegex(ValueError, "train full modules"):
                adapter_rank(write_adapter(Path(tmp) / "b", modules_to_save=["lm_head"]))
            variant = write_adapter(Path(tmp) / "c")
            from finetune.variants import SPEC_FILE

            (Path(variant) / SPEC_FILE).write_text(json.dumps({"name": "x", "args": {}}))
            with self.assertRaisesRegex(ValueError, "project model variants"):
                adapter_rank(variant)
            with self.assertRaisesRegex(ValueError, "not a PEFT adapter"):
                adapter_rank(str(Path(tmp) / "missing"))
        with self.assertRaisesRegex(ValueError, "larger than"):
            lora_rank_limit(1024)
        self.assertEqual([lora_rank_limit(r) for r in (1, 2, 16, 17, 512)], [1, 8, 16, 32, 512])

    def test_engine_options_skip_unset_values(self):
        args = types.SimpleNamespace(gpu_memory_utilization=None, max_model_len=4096)
        self.assertEqual(engine_options(args), {"max_model_len": 4096})
        self.assertEqual(engine_options(types.SimpleNamespace()), {})


class BenchmarkRoutingTest(unittest.TestCase):
    def fake_lm_eval(self, calls):
        module = types.ModuleType("lm_eval")

        def simple_evaluate(**kwargs):
            calls.append(kwargs)
            return {"results": {"gsm8k": {"exact_match": 0.5}}}

        module.simple_evaluate = simple_evaluate
        return module

    def test_model_args_carry_adapter_revision_and_engine_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = write_adapter(Path(tmp) / "run", r=8)
            args = vllm_model_args("base", revision="r1", adapter=adapter, dtype="float16", tensor_parallel_size=2,
                                   engine_options={"max_model_len": 1024})
        self.assertEqual(args["pretrained"], "base")
        self.assertEqual(args["revision"], "r1")
        self.assertEqual(args["lora_local_path"], adapter)
        self.assertEqual(args["max_lora_rank"], 8)
        self.assertEqual((args["tensor_parallel_size"], args["max_model_len"], args["dtype"]), (2, 1024, "float16"))
        self.assertNotIn("lora_local_path", vllm_model_args("base"))

    def test_eval_benchmarks_with_vllm_uses_lm_evals_vllm_model_not_hflm(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            adapter = write_adapter(Path(tmp) / "run")
            args = types.SimpleNamespace(
                task="benchmarks", inference_backend="vllm", dataset=None, data=None, results=None, model=adapter,
                adapter=None, revision=None, dtype="bfloat16", tensor_parallel_size=1, tasks="gsm8k,arc_easy",
                max_samples=7, max_new_tokens=None, temperature=None, gpu_memory_utilization=0.5, max_model_len=None)
            with patch.dict(sys.modules, {"lm_eval": self.fake_lm_eval(calls)}), \
                    patch("finetune.eval._load", side_effect=AssertionError("must not load a second engine")):
                result = run_eval(args)
        self.assertEqual(result, {"gsm8k": {"exact_match": 0.5}})
        self.assertEqual(calls[0]["model"], "vllm")
        self.assertEqual(calls[0]["tasks"], ["gsm8k", "arc_easy"])
        self.assertEqual(calls[0]["limit"], 7)
        self.assertEqual(calls[0]["model_args"]["pretrained"], "base-model")
        self.assertEqual(calls[0]["model_args"]["gpu_memory_utilization"], 0.5)
        self.assertTrue(calls[0]["model_args"]["lora_local_path"].endswith("run"))

    def test_missing_lm_eval_explains_the_install(self):
        with patch.dict(sys.modules, {"lm_eval": None}):
            with self.assertRaisesRegex(ImportError, "--extra eval"):
                run_benchmarks_vllm("base", ["gsm8k"])

    def test_other_tasks_still_reject_vllm(self):
        with self.assertRaisesRegex(ValueError, "task, reasoning and benchmarks"):
            run_eval(types.SimpleNamespace(task="retrieval", inference_backend="vllm"))


class SynthTest(unittest.TestCase):
    problem = Problem("What is 2 + 3?", "5", {"prompt": "What is 2 + 3?", "answer": "5"})
    good = "think</think><answer>5</answer>"

    def test_load_problems_handles_rl_and_countdown_records(self):
        problems = load_problems([{"question": "q", "answer": "#### 1,042"}, {"target": 6, "nums": [1, 2, 3]}])
        self.assertEqual(problems[0].answer, "1042")
        self.assertEqual(json.loads(problems[1].answer), {"target": 6, "nums": [1, 2, 3]})
        self.assertIn("[1, 2, 3]", problems[1].prompt)
        with self.assertRaisesRegex(ValueError, "Record 1"):
            load_problems([{"prompt": "no answer"}])

    def test_explicit_answer_detection(self):
        self.assertTrue(has_explicit_answer("<answer>5</answer>") and has_explicit_answer(r"\boxed{5}"))
        self.assertFalse(has_explicit_answer("so it is 5"))

    def test_sft_keeps_distinct_passing_completions_best_first(self):
        samples = [self.good, "wrong </think><answer>6</answer>", self.good, "a bit longer " + self.good, "it is 5"]
        scores = [1.0, 0.0, 1.0, 1.0, 1.0]  # the last "passes" only through the last-number fallback
        rows = select_sft(self.problem, samples, scores, system="sys", max_per_prompt=3)
        texts = [r["messages"][-1]["content"] for r in rows]
        self.assertEqual(texts, [self.good, "a bit longer " + self.good])  # shortest first, duplicates and unmarked dropped
        self.assertEqual([m["role"] for m in rows[0]["messages"]], ["system", "user", "assistant"])
        self.assertEqual(len(select_sft(self.problem, samples, scores, None, require_answer=False, max_per_prompt=9)), 3)
        self.assertEqual(select_sft(self.problem, samples, [0.0] * 5, None), [])

    def test_preference_pairs_best_against_worst_and_skips_ties(self):
        samples = ["no idea", self.good, "also wrong"]
        pair = select_preference(self.problem, samples, [0.0, 1.0, 0.0], system=None)
        self.assertEqual(pair["chosen"], self.good)
        self.assertIn(pair["rejected"], {"no idea", "also wrong"})
        self.assertEqual(pair["prompt"], [{"role": "user", "content": "What is 2 + 3?"}])
        self.assertIsNone(select_preference(self.problem, [self.good, self.good], [1.0, 1.0], None))
        self.assertIsNone(select_preference(self.problem, samples, [0.0, 0.0, 0.0], None))
        # An unmarked completion can be rejected but never chosen.
        self.assertIsNone(select_preference(self.problem, ["it is 5", "no idea"], [1.0, 0.0], None))

    def test_mining_keeps_only_intermediate_pass_rates(self):
        scores = [1.0, 0.0, 0.0, 0.0]
        row = select_hard(self.problem, scores)
        self.assertEqual((row["pass_rate"], row["num_samples"], row["answer"]), (0.25, 4, "5"))
        self.assertIsNone(select_hard(self.problem, [0.0] * 4))
        self.assertIsNone(select_hard(self.problem, [1.0] * 4))

    def test_synthesize_summary_and_mode_validation(self):
        problems = [self.problem, Problem("What is 1 + 1?", "2", {"prompt": "What is 1 + 1?", "answer": "2"})]
        completions = [[self.good, "no"], ["no", "no"]]
        rows, summary = synthesize("sft", problems, completions, ["correctness"])
        self.assertEqual(len(rows), 1)
        self.assertEqual((summary["prompts"], summary["prompts_with_a_solution"], summary["mean_pass_rate"]), (2, 1, 0.25))
        with self.assertRaisesRegex(ValueError, "Unknown synth mode"):
            synthesize("other", problems, completions, ["correctness"])

    def test_cli_writes_the_selected_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, output, samples = Path(tmp) / "in.jsonl", Path(tmp) / "out.jsonl", Path(tmp) / "all.jsonl"
            data.write_text(json.dumps({"prompt": "What is 2 + 3?", "answer": "5"}) + "\n")
            args = build_parser().parse_args(["synth", "preference", "--model", "m", "--data", str(data),
                                              "--output", str(output), "--samples-output", str(samples),
                                              "--num-samples", "2", "--inference-backend", "vllm"])
            seen = {}

            def fake_generate(model, tokenizer, prompts, *rest, **kwargs):
                seen.update(prompts=prompts, backend=kwargs["backend"], system=kwargs["system"])
                return [[self.good, "no idea"]]

            with patch("finetune.eval.generation.load_for_inference", lambda *a, **k: (None, None)), \
                    patch("finetune.eval.generation.generate", fake_generate):
                from finetune.data.synth import run_synth

                summary = run_synth(args)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            dump = json.loads(samples.read_text())
        self.assertEqual(summary["rows"], 1)
        self.assertEqual((rows[0]["chosen"], rows[0]["rejected"]), (self.good, "no idea"))
        self.assertEqual(dump["scores"], [1.0, 0.0])
        self.assertEqual((seen["prompts"], seen["backend"]), (["What is 2 + 3?"], "vllm"))
        self.assertIn("<answer>", seen["system"])  # default system prompt asks for the tagged format
        with self.assertRaisesRegex(ValueError, "at least 2|>= 2"):
            from finetune.data.synth import run_synth

            run_synth(build_parser().parse_args(["synth", "preference", "--model", "m", "--data", str(data),
                                                 "--output", str(output), "--num-samples", "1"]))


class FakeVLLMServer:
    """Just enough of vLLM's OpenAI server: /health, LoRA load/unload, and /v1/completions."""

    def __init__(self):
        self.tokenizer = tiny_tokenizer()
        self.loaded, self.unloaded, self.completions = [], [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._reply({})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/load_lora_adapter":
                    path = Path(payload["lora_path"])
                    outer.loaded.append((payload["lora_name"], path.name,
                                         (path / "adapter_config.json").exists()
                                         and (path / "adapter_model.safetensors").exists()))
                    self._reply({})
                elif self.path == "/v1/unload_lora_adapter":
                    outer.unloaded.append(payload["lora_name"])
                    self._reply({})
                else:
                    outer.completions.append(payload)
                    self._reply({"choices": outer.complete(payload)})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def complete(self, payload):
        prompt = self.tokenizer.decode(payload["prompt"])
        a, op, b = re.search(r"What is (\d+) ([-*+]) (\d+)\?", prompt).groups()
        answer = {"*": int(a) * int(b), "+": int(a) + int(b), "-": int(a) - int(b)}[op]
        choices = []
        for index in range(payload["n"]):
            if index % 2 == 0:  # solved; stopped by EOS, which this fake (like some servers) leaves out of token_ids
                ids = self.tokenizer(f"</think><answer>{answer}</answer>", add_special_tokens=False)["input_ids"]
                choices.append({"index": index, "token_ids": ids, "text": "", "finish_reason": "stop"})
            else:  # rambles until the token limit
                ids = self.tokenizer("x" * payload["max_tokens"], add_special_tokens=False)["input_ids"]
                choices.append({"index": index, "token_ids": ids, "text": "", "finish_reason": "length"})
        return choices

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class CompletionParsingTest(unittest.TestCase):
    def test_eos_is_added_when_the_server_leaves_it_out_and_text_is_a_fallback(self):
        tokenizer = tiny_tokenizer()
        eos_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        ids = tokenizer("hi", add_special_tokens=False)["input_ids"]
        parsed = parse_completions([
            {"token_ids": ids, "finish_reason": "stop"},
            {"token_ids": ids + [tokenizer.eos_token_id], "finish_reason": "stop"},
            {"token_ids": ids, "finish_reason": "length"},
            {"text": "hi", "finish_reason": "length"},
            {"token_ids": [], "finish_reason": "stop"},
        ], tokenizer, eos_ids)
        eos = tokenizer.eos_token_id
        self.assertEqual([c.token_ids for c in parsed],
                         [ids + [eos], ids + [eos], ids, ids, [eos]])

    def test_batch_assembly_masks_by_true_length_and_repeats_prompts(self):
        import torch

        prompt_ids = torch.tensor([[0, 5, 6], [7, 8, 9]])
        prompt_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
        groups = [[Completion([1, 2, 3]), Completion([4])], [Completion([2]), Completion([3, 3])]]
        sequences, attention, mask = assemble_batch(prompt_ids, prompt_mask, groups, pad_id=99)
        self.assertEqual(sequences.tolist(), [[0, 5, 6, 1, 2, 3], [0, 5, 6, 4, 99, 99],
                                              [7, 8, 9, 2, 99, 99], [7, 8, 9, 3, 3, 99]])
        self.assertEqual(mask.tolist(), [[1, 1, 1], [1, 0, 0], [1, 0, 0], [1, 1, 0]])
        self.assertEqual(attention.tolist()[1], [0, 1, 1, 1, 0, 0])


class GRPOVLLMTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeVLLMServer()
        self.addCleanup(self.server.close)

    def config(self, output, *overrides):
        return load_config(ROOT / "configs/smoke/grpo_vllm.yaml", [
            f"run.output_dir={output}", f"vllm.url={self.server.url}", "grpo.max_new_tokens=40",
            f"data.train={ROOT / 'examples/rl_train.jsonl'}", f"data.eval={ROOT / 'examples/rl_eval.jsonl'}",
            "train.precision=fp32", *overrides])

    def test_two_steps_sync_the_adapter_each_step_and_train_on_the_returned_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            metrics = grpo_vllm.run(self.config(output))
            log = [json.loads(line) for line in (output / "log.jsonl").read_text().splitlines()]
            self.assertTrue((output / "adapter_model.safetensors").exists())
            self.assertEqual(list((output / "vllm_sync").iterdir()), [])  # server's copies cleaned up

        self.assertEqual(metrics["steps"], 2)
        self.assertFalse(metrics["nan_loss"])
        # Half of each group solved the task (correctness 1; the tiny tokenizer's special </think> is stripped
        # on decoding, so the format reward stays 0), half hit the length limit.
        self.assertAlmostEqual(log[0]["reward"], 0.5)
        self.assertAlmostEqual(log[0]["reward/correctness"], 0.5)
        self.assertAlmostEqual(log[0]["truncated_frac"], 0.5)
        self.assertTrue(all(record["grad_norm"] > 0 for record in log))
        # The adapter was on disk when the server was told to load it; one fresh name per step.
        self.assertEqual(self.server.loaded, [("policy-1", "policy-1", True), ("policy-2", "policy-2", True)])
        self.assertEqual(self.server.unloaded, ["policy-1", "policy-2"])
        # 2 prompts per step, each rolled out under that step's adapter, as token ids, 4 samples each.
        self.assertEqual([p["model"] for p in self.server.completions], ["policy-1"] * 2 + ["policy-2"] * 2)
        for payload in self.server.completions:
            self.assertTrue(all(isinstance(i, int) for i in payload["prompt"]))
            self.assertEqual((payload["n"], payload["max_tokens"], payload["return_token_ids"]), (4, 40, True))

    def test_requires_peft_lora(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "lora.impl=peft"):
                grpo_vllm.run(self.config(Path(tmp) / "a", "lora.impl=scratch"))
            with self.assertRaisesRegex(ValueError, "lora.impl=peft"):
                grpo_vllm.run(self.config(Path(tmp) / "b", "lora.enabled=false"))
            with self.assertRaisesRegex(ValueError, "DoRA"):
                grpo_vllm.run(self.config(Path(tmp) / "c", "lora.use_dora=true"))

    def test_unreachable_server_fails_with_a_clear_message(self):
        client = VLLMClient("http://127.0.0.1:1", timeout=1)
        with self.assertRaisesRegex(VLLMServerError, "not ready after 0s"):
            client.wait_until_ready(0)


if __name__ == "__main__":
    unittest.main()
