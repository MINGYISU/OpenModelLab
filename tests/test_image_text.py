import os
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from PIL import Image

from finetune.data.image_text import (ImageTextCollator, ImageTextDataset, load_image_text_source, make_ascii_records,
                                        make_synthetic_records)

MODEL = "Qwen/Qwen3-VL-2B-Instruct"


def processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(MODEL)


class ImageTextDataTest(unittest.TestCase):
    def test_train_rows_are_one_per_image_with_a_known_caption(self):
        records = make_synthetic_records(16)
        dataset = ImageTextDataset(records, train=True, seed=1)
        self.assertEqual(len(dataset), 16)
        seen = set()
        for i in range(16):
            item = dataset[i]
            self.assertIn(item["text"], records[i]["captions"])
            seen.add(item["text"])
        self.assertGreater(len(seen), 8)  # captions vary across rows/colours

    def test_shuffled_epoch_visits_each_image_once_so_batches_have_no_duplicates(self):
        from torch.utils.data import DataLoader

        records = make_synthetic_records(16, size=24)  # 8 colours, so captions repeat but pixels are distinct noise
        dataset = ImageTextDataset(records, train=True, seed=3)
        for index in range(16):  # index i is always image i
            self.assertEqual(dataset[index]["image"].tobytes(), records[index]["image"].convert("RGB").tobytes())
        loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=lambda rows: [r["image"].tobytes() for r in rows])
        seen = [image for batch in loader for image in batch]
        self.assertEqual(len(seen), 16)
        self.assertEqual(len(set(seen)), 16)  # every image exactly once per epoch, none repeated within a batch

    def test_eval_rows_keep_all_captions_and_max_samples(self):
        dataset = ImageTextDataset(make_synthetic_records(16), train=False, max_samples=5)
        self.assertEqual(len(dataset), 5)
        self.assertEqual(len(dataset[0]["captions"]), 5)

    def test_duplicate_image_paths_are_rejected_for_training(self):
        rows = [{"image": "a.jpg", "captions": ["x"]}, {"image": "a.jpg", "captions": ["y"]}]
        with self.assertRaisesRegex(ValueError, "Duplicate image paths"):
            ImageTextDataset(rows, train=True)

    def test_caption_column_layouts(self):
        from finetune.data.image_text import _captions

        self.assertEqual(_captions({"caption_1": "b", "caption_0": "a"}), ["a", "b"])
        self.assertEqual(_captions({"captions": ["a", "b"]}), ["a", "b"])
        self.assertEqual(_captions({"text": "a"}), ["a"])
        with self.assertRaises(ValueError):
            _captions({"image": 1})


class AsciiRecordsTest(unittest.TestCase):
    def test_images_are_distinct_and_captioned(self):
        records = make_ascii_records(60)
        self.assertEqual(len(records), 60)
        keys = {r["image"].tobytes() + bytes(r["image"].size) for r in records}
        self.assertEqual(len(keys), 60)
        self.assertTrue(all(len(r["captions"]) == 5 for r in records))
        self.assertTrue(any(np.array(r["image"]).min() == 0 for r in records))  # glyph pixels were drawn

    def test_loader_and_dataset(self):
        rows = load_image_text_source("ascii")
        item = ImageTextDataset(rows, train=True)[0]
        self.assertIn("image", item)
        self.assertIsInstance(item["text"], str)


class ImageTextCollatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = processor()

    def test_batch_shapes_masks_and_eos(self):
        collator = ImageTextCollator(self.processor, min_pixels=4096, max_pixels=65536)
        dataset = ImageTextDataset(make_synthetic_records(4), train=True)
        batch = collator([dataset[i] for i in range(4)])
        tok = self.processor.tokenizer
        for side in ("image", "text"):
            ids, mask = batch[f"{side}_input_ids"], batch[f"{side}_attention_mask"]
            self.assertEqual(ids.shape, mask.shape)
            last = mask.sum(1) - 1  # right padding: last real token is the appended EOS
            self.assertTrue(torch.all(ids[torch.arange(4), last] == tok.eos_token_id))
        n_tokens = (batch["image_input_ids"] == self.processor.image_token_id).sum(1)
        self.assertTrue(torch.equal(batch["image_mm_token_type_ids"].sum(1), n_tokens))
        merged = (batch["image_grid_thw"].prod(-1) // 4)
        self.assertTrue(torch.equal(merged, n_tokens))

    def test_max_pixels_caps_visual_tokens(self):
        collator = ImageTextCollator(self.processor, min_pixels=4096, max_pixels=256 * 32 * 32)
        big = Image.fromarray((np.random.rand(1200, 900, 3) * 255).astype("uint8"))
        out = collator.encode_images([big])
        tokens = int((out["input_ids"] == self.processor.image_token_id).sum())
        self.assertLessEqual(tokens, 256)
        self.assertGreater(tokens, 128)

    def test_long_captions_keep_prompt_suffix(self):
        collator = ImageTextCollator(self.processor, max_text_length=8)
        out = collator.encode_texts(["word " * 100, "short"])
        decoded = self.processor.tokenizer.decode(out["input_ids"][0], skip_special_tokens=False)
        self.assertIn("Summarize the above sentence", decoded)
        self.assertLess(out["input_ids"].shape[1], 40)

    def test_text_prompt_needs_placeholder(self):
        with self.assertRaises(ValueError):
            ImageTextCollator(self.processor, text_prompt="no placeholder")


if __name__ == "__main__":
    unittest.main()
