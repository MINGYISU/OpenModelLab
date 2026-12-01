import copy
import json
import math
import os
import re
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from finetune.config import ModelConfig, MMEmbedConfig, from_dict
from finetune.data.image_text import ImageTextCollator, ImageTextDataset, make_synthetic_records
from finetune.models import TINY_CONFIGS, build_model
from finetune.training import mm_embedding as mm

MODEL = "Qwen/Qwen3-VL-2B-Instruct"


def tiny_overrides() -> dict:
    """Tiny random Qwen3-VL whose vocab/token ids/patch size match the real Qwen3-VL processor."""
    cfg = copy.deepcopy(TINY_CONFIGS["qwen3_vl"])
    cfg["text_config"]["vocab_size"] = 151936
    cfg["vision_config"]["patch_size"] = 16
    cfg.update(image_token_id=151655, video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653)
    return cfg


def tiny_model_cfg(**kw) -> ModelConfig:
    return ModelConfig(path="tiny:qwen3_vl", tokenizer=MODEL, dtype="float32", config_overrides=tiny_overrides(), **kw)


class PoolingTest(unittest.TestCase):
    def setUp(self):
        # hidden[b, t] = b * 100 + t, so each pooled vector identifies exactly which positions were used
        self.hidden = (torch.arange(2)[:, None] * 100 + torch.arange(5)[None, :]).float()[..., None].repeat(1, 1, 3)

    def test_last_and_mean_with_right_padding(self):
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
        last = mm.pool(self.hidden, mask, "last")
        self.assertEqual(last[:, 0].tolist(), [2.0, 104.0])  # position length-1: the appended EOS
        mean = mm.pool(self.hidden, mask, "mean")
        self.assertEqual(mean[:, 0].tolist(), [1.0, 102.0])  # padding positions are ignored
        self.assertEqual(mm.pool(self.hidden, mask, "cls")[:, 0].tolist(), [0.0, 100.0])
        with self.assertRaises(ValueError):
            mm.pool(self.hidden, mask, "max")

    def test_last_pooling_needs_right_padding_and_the_collator_enforces_it(self):
        from transformers import AutoProcessor

        left = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        wrong = mm.pool(self.hidden, left, "last")
        self.assertEqual(wrong[0, 0].item(), 2.0)  # left padding: position length-1 is NOT the last token (4)
        processor = AutoProcessor.from_pretrained(MODEL)
        processor.tokenizer.padding_side = "left"
        collator = ImageTextCollator(processor, min_pixels=1024, max_pixels=4096)
        self.assertEqual(processor.tokenizer.padding_side, "right")
        batch = collator.encode_texts(["a", "a much longer caption than the first one"])
        mask = batch["attention_mask"]
        self.assertEqual(mask[0].tolist(), [1] * int(mask[0].sum()) + [0] * int(mask.shape[1] - mask[0].sum()))
        last = batch["input_ids"][torch.arange(2), mask.sum(1) - 1]
        self.assertTrue(torch.all(last == processor.tokenizer.eos_token_id))


class LossAndTargetsTest(unittest.TestCase):
    def test_symmetric_infonce_matches_hand_computation(self):
        image = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
        text = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        cfg = MMEmbedConfig(gather_across_devices=False)
        scores = image @ text.T / 0.1
        expected_i2t = -torch.log_softmax(scores, 1).diag().mean()
        expected_t2i = -torch.log_softmax(scores.T, 1).diag().mean()
        got = mm.mm_loss(image, text, 0.1, cfg)
        torch.testing.assert_close(got, (expected_i2t + expected_t2i) / 2)
        cfg.symmetric_loss = False
        torch.testing.assert_close(mm.mm_loss(image, text, 0.1, cfg), expected_i2t)
        self.assertNotAlmostEqual(float(expected_i2t), float(expected_t2i))

    def test_lora_regex_respects_freeze_flags(self):
        model = build_model(tiny_model_cfg(), causal_lm=False)
        names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]

        def matched(**kw):
            regex = re.compile(mm.lora_target_regex(MMEmbedConfig(**kw)))
            return {n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("visual") else "")
                    for n in names if regex.fullmatch(n)}

        self.assertEqual(matched(freeze_vision=True, freeze_merger=True), {"language_model"})
        self.assertEqual(matched(freeze_vision=True, freeze_merger=False), {"language_model", "visual.merger", "visual.deepstack_merger_list"})
        self.assertIn("visual.blocks", matched(freeze_vision=False, freeze_merger=True))
        self.assertNotIn("visual.merger", matched(freeze_vision=False, freeze_merger=True))

    def test_full_finetune_freezing(self):
        model = build_model(tiny_model_cfg(), causal_lm=False)
        mm.apply_freezing(model, MMEmbedConfig(freeze_vision=True, freeze_merger=False))
        state = {n: p.requires_grad for n, p in model.named_parameters()}
        self.assertFalse(any(v for n, v in state.items() if n.startswith("visual.blocks")))
        self.assertTrue(all(v for n, v in state.items() if n.startswith("visual.merger")))
        self.assertTrue(all(v for n, v in state.items() if n.startswith("language_model")))

    def test_learnable_temperature_is_clamped(self):
        model = torch.nn.Linear(1, 1)
        cfg = MMEmbedConfig(temperature=0.05, learnable_temperature=True)
        self.assertEqual(mm.current_temperature(model, cfg), cfg.temperature)  # parameter not added yet
        mm.add_learnable_temperature(model, 0.05)
        self.assertAlmostEqual(float(mm.current_temperature(model, cfg)), 0.05, places=5)
        with torch.no_grad():
            getattr(model, mm.LOG_TEMPERATURE).fill_(-20.0)
        self.assertAlmostEqual(float(mm.current_temperature(model, cfg)), mm.MIN_TEMPERATURE, places=6)


class TinyModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor

        cls.processor = AutoProcessor.from_pretrained(MODEL)
        cls.collator = ImageTextCollator(cls.processor, min_pixels=1024, max_pixels=4096)
        dataset = ImageTextDataset(make_synthetic_records(8, size=48), train=True, seed=0)
        cls.batch = cls.collator([dataset[i] for i in range(8)])

    def setUp(self):
        torch.manual_seed(0)
        self.model = build_model(tiny_model_cfg(), causal_lm=False).float()
        self.cfg = MMEmbedConfig(gather_across_devices=False, chunk_size=3, temperature=0.1)

    def test_image_chunk_slices_pixels_by_grid(self):
        grid = self.batch["image_grid_thw"]
        per_image = grid.prod(-1)
        chunk = mm.image_chunk(self.batch, 2, 5)
        self.assertEqual(chunk["pixel_values"].shape[0], int(per_image[2:5].sum()))
        self.assertEqual(chunk["input_ids"].shape[0], 3)

    def test_chunked_encoding_matches_full_batch(self):
        self.model.eval()
        with torch.no_grad():
            full = mm.encode_image(self.model, self.batch, self.cfg)
            parts = torch.cat([mm.encode_chunk(self.model, mm.image_chunk(self.batch, s, min(s + 3, 8)), self.cfg)
                               for s in range(0, 8, 3)])
            text = mm.encode_text(self.model, self.batch, self.cfg)
        torch.testing.assert_close(full, parts, atol=1e-5, rtol=1e-4)
        self.assertEqual(text.shape, (8, 64))
        torch.testing.assert_close(full.norm(dim=-1), torch.ones(8), atol=1e-4, rtol=0)

    def test_gradcache_gradients_match_full_batch(self):
        self.model.eval()  # no dropout, so both passes are deterministic
        params = [p for p in self.model.parameters() if p.requires_grad]
        loss = mm.mm_loss(mm.encode_image(self.model, self.batch, self.cfg),
                          mm.encode_text(self.model, self.batch, self.cfg), 0.1, self.cfg)
        loss.backward()
        expected = [p.grad.clone() for p in params]
        self.model.zero_grad()
        cached = mm.mm_gradcache_step(self.model, self.batch, self.cfg, 0.1)
        torch.testing.assert_close(cached, loss.detach(), atol=1e-5, rtol=1e-4)
        checked = 0
        for got, want in zip(params, expected):
            if got.grad is None:
                self.assertTrue(want.abs().max() < 1e-8)
                continue
            torch.testing.assert_close(got.grad, want, atol=1e-5, rtol=1e-3)
            checked += int(want.abs().max() > 0)
        self.assertGreater(checked, 10)


class EndToEndTest(unittest.TestCase):
    def config(self, tmp, **extra):
        raw = {
            "run": {"name": "t", "output_dir": tmp, "overwrite": True, "report_to": "none", "seed": 0},
            "model": {"path": "tiny:qwen3_vl", "tokenizer": MODEL, "dtype": "float32",
                      "config_overrides": tiny_overrides()},
            "data": {"train": "synthetic", "eval": "synthetic", "max_samples": 8, "max_eval_samples": 4},
            "lora": {"enabled": True, "r": 4, "alpha": 8},
            "train": {"stage": "mm_embed", "max_steps": 2, "per_device_batch_size": 4, "lr": 1e-3,
                      "logging_steps": 1, "save_steps": 0},
            "mm_embed": {"min_pixels": 1024, "max_pixels": 4096, "temperature": 0.1, "gather_across_devices": False},
        }
        for section, values in extra.items():
            raw[section] = {**raw.get(section, {}), **values}
        return from_dict(raw)

    def run_stage(self, **extra):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(tmp, **extra)
            metrics = mm.run(config)
            files = {p.name for p in Path(tmp).iterdir()}
            saved = (Path(tmp) / "mm_embedding_config.json").read_text()
            self.run_json = json.loads((Path(tmp) / "run.json").read_text())
        return config, metrics, files, saved

    def test_lora_training_runs_and_saves(self):
        config, metrics, files, saved = self.run_stage()
        self.assertTrue(math.isfinite(metrics["train_loss"]))
        self.assertIn("mm_embedding_config.json", files)
        self.assertIn("experiment.json", files)
        self.assertIn("visual", config.lora.target_modules)  # regex resolved from the freeze flags
        self.assertIn('"pooling": "last"', saved)
        run = self.run_json
        self.assertEqual(run["resolved"]["effective_batch_size"], 4)
        self.assertEqual(run["resolved"]["steps_run"], 2)
        self.assertEqual(len(run["loss_curve"]), 2)
        self.assertGreater(run["train"]["samples_per_s"], 0)
        self.assertEqual(run["config"]["lora"]["r"], 4)
        self.assertEqual(run["versions"]["torch"], torch.__version__)
        self.assertIn("flash_attn", run["versions"])

    def test_gradcache_mean_pooling_and_full_finetune(self):
        _, metrics, *_ = self.run_stage(lora={"enabled": False}, mm_embed={"gradcache": True, "chunk_size": 2,
                                                                         "pooling": "mean", "freeze_vision": False})
        self.assertTrue(math.isfinite(metrics["train_loss"]))

    def test_learnable_temperature_is_saved(self):
        _, metrics, _, saved = self.run_stage(mm_embed={"learnable_temperature": True, "temperature": 0.1})
        self.assertTrue(math.isfinite(metrics["train_loss"]))
        self.assertIn('"temperature"', saved)

    def test_train_eval_report_chain(self):
        """train -> run.json -> retrieval result record -> ablation table, with the real file layout."""
        from transformers import AutoProcessor

        from finetune.eval.image_text_retrieval import evaluate_retrieval, mm_settings
        from finetune.eval.mm_report import build_mm_report
        from finetune.eval.results import load_results, write_result

        with tempfile.TemporaryDirectory() as tmp:
            run_dir, results = Path(tmp) / "run", Path(tmp) / "results"
            config = self.config(str(run_dir), run={"name": "chain_seed7", "seed": 7, "output_dir": str(run_dir),
                                                    "overwrite": True, "report_to": "none"},
                                 data={"eval": None}, mm_embed={"pooling": "mean"})
            mm.run(config)
            run = json.loads((run_dir / "run.json").read_text())
            self.assertEqual(run["config"]["mm_embed"]["pooling"], "mean")
            torch.manual_seed(0)
            model = build_model(tiny_model_cfg(), causal_lm=False).float()
            settings = mm_settings(str(run_dir), min_pixels=1024, max_pixels=4096)
            self.assertEqual(settings["pooling"], "mean")  # read back from mm_embedding_config.json
            metrics = evaluate_retrieval(model, AutoProcessor.from_pretrained(MODEL),
                                         make_synthetic_records(4, size=48), settings, batch_size=2)
            info = {"variant": None, "seed": 7, "run_name": "chain_seed7", "trained": True, "num_parameters": 1}
            write_result(results, label="chain_seed7", dataset="synthetic", task="mm_retrieval", seed=7,
                         result=metrics, model=str(run_dir), info=info)
            report = build_mm_report(load_results(results))
            row = next(l for l in report["markdown"].splitlines() if l.startswith("| chain "))
            self.assertIn("| mean |", row)  # pooling column comes from the run's own run.json
            self.assertIn("r4/α8", row)
            self.assertIn("| 7 |", row)

    def test_invalid_combinations_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "learnable_temperature"):
                mm.validate(self.config(tmp, mm_embed={"learnable_temperature": True, "gradcache": True}))
            with self.assertRaisesRegex(ValueError, "pooling"):
                mm.validate(self.config(tmp, mm_embed={"pooling": "max"}))


if __name__ == "__main__":
    unittest.main()
