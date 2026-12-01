import os
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from finetune.data.image_text import make_synthetic_records
from finetune.eval.image_text_retrieval import (evaluate_retrieval, mm_settings, parse_data_spec,
                                                similarity_metrics)


class SimilarityMetricsTest(unittest.TestCase):
    def test_hand_built_matrix(self):
        # 3 images, 4 captions; captions 0,1 belong to image 0, caption 2 to image 1, caption 3 to image 2
        sim = torch.tensor([[0.9, 0.1, 0.5, 0.2],
                            [0.2, 0.3, 0.8, 0.1],
                            [0.6, 0.1, 0.4, 0.3]])
        m = similarity_metrics(sim, torch.tensor([0, 0, 1, 2]))
        # i2t: images 0 and 1 rank their best caption first; image 2 ranks it 3rd (0.6 and 0.4 beat 0.3)
        self.assertAlmostEqual(m["i2t_r1"], 200 / 3, places=4)
        self.assertAlmostEqual(m["i2t_r5"], 100.0)
        # t2i: caption 1 (image 0) is ranked 2nd (image 1 scores 0.3 > 0.1); the other three are 1st
        self.assertAlmostEqual(m["t2i_r1"], 75.0)
        self.assertAlmostEqual(m["t2i_r5"], 100.0)
        self.assertAlmostEqual(m["rsum"], 200 / 3 + 100 + 100 + 75 + 100 + 100, places=4)
        self.assertEqual((m["n_images"], m["n_captions"]), (3, 4))

    def test_k_boundaries_and_perfect_scores(self):
        eye = torch.eye(12)
        m = similarity_metrics(eye, torch.arange(12))
        self.assertAlmostEqual(m["rsum"], 600.0)
        reverse = -torch.eye(12) + 1e-3 * torch.arange(12.0)  # own pair always scores lowest in its row/column
        m = similarity_metrics(reverse, torch.arange(12))
        self.assertLess(m["i2t_r1"], 100)

    def test_settings_and_data_spec(self):
        self.assertEqual(mm_settings(None)["pooling"], "last")
        self.assertEqual(mm_settings(None, pooling="mean", max_pixels=None)["pooling"], "mean")
        self.assertEqual(mm_settings(None, max_pixels=None)["max_pixels"], 262144)
        self.assertEqual(parse_data_spec("hf:jxie/flickr8k"), {"hf": "jxie/flickr8k", "split": "test"})
        self.assertEqual(parse_data_spec("hf:a/b:validation")["split"], "validation")
        self.assertEqual(parse_data_spec("x.jsonl"), "x.jsonl")


class EvaluateRetrievalTest(unittest.TestCase):
    def test_tiny_model_end_to_end(self):
        from transformers import AutoProcessor

        from finetune.models import build_model
        from tests.test_mm_embedding import MODEL, tiny_model_cfg

        torch.manual_seed(0)
        model = build_model(tiny_model_cfg(), causal_lm=False).float()
        settings = mm_settings(None, min_pixels=1024, max_pixels=4096)
        m = evaluate_retrieval(model, AutoProcessor.from_pretrained(MODEL), make_synthetic_records(6, size=48),
                               settings, batch_size=3)
        self.assertEqual((m["n_images"], m["n_captions"]), (6, 30))
        # DataLoader workers must give identical embeddings in identical order
        again = evaluate_retrieval(model, AutoProcessor.from_pretrained(MODEL), make_synthetic_records(6, size=48),
                                   settings, batch_size=3, num_workers=2)
        self.assertEqual(m, again)
        self.assertTrue(0 <= m["i2t_r1"] <= m["i2t_r5"] <= m["i2t_r10"] <= 100)
        self.assertTrue(0 <= m["t2i_r1"] <= m["t2i_r10"] <= 100)


if __name__ == "__main__":
    unittest.main()
