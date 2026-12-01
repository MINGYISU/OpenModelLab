import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from finetune.config import from_dict
from finetune.eval.mm_report import build_mm_report, describe, write_mm_report
from finetune.eval.results import load_results, write_result
from finetune.training.run_log import read_run_record, resolved_warmup_steps


def fake_run(directory: Path, name: str, seed: int, mem=20.0, speed=50.0, **mm):
    config = from_dict({
        "run": {"name": name, "seed": seed}, "model": {"path": "Qwen/Qwen3-VL-2B-Instruct"},
        "lora": {"enabled": True, "r": 16, "alpha": 32},
        "train": {"stage": "mm_embed", "lr": 1e-4, "warmup_ratio": 0.05, "max_steps": 1000, "per_device_batch_size": 64},
        "mm_embed": mm,
    })
    directory.mkdir(parents=True)
    record = {"name": name, "seed": seed, "git_sha": "abc", "config": config.to_dict(),
              "resolved": {"effective_batch_size": 64, "max_steps": 1000, "warmup_steps": 50},
              "train": {"peak_memory_gb": mem, "samples_per_s": speed, "wall_time_s": 100.0, "final_loss": 0.5}}
    (directory / "run.json").write_text(json.dumps(record))


def store(results, directory: Path, label: str, seed, rsum: float, i2t_r1: float):
    scores = {"i2t_r1": i2t_r1, "i2t_r5": 80.0, "i2t_r10": 90.0, "t2i_r1": 40.0, "t2i_r5": 70.0,
              "t2i_r10": 85.0, "rsum": rsum, "n_images": 1000}
    info = {"variant": None, "seed": seed, "run_name": label, "trained": True, "num_parameters": 1}
    write_result(results, label=label, dataset="jxie_flickr8k-test", task="mm_retrieval", seed=seed,
                 result=scores, model=str(directory), info=info)


class MMReportTest(unittest.TestCase):
    def test_table_groups_seeds_and_marks_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, results = Path(tmp), Path(tmp) / "results"
            for seed, rsum, r1 in ((1, 400.0, 50.0), (2, 410.0, 52.0)):
                fake_run(root / f"base_seed{seed}", f"base_seed{seed}", seed)
                store(results, root / f"base_seed{seed}", f"base_seed{seed}", seed, rsum, r1)
            fake_run(root / "mean_seed1", "mean_seed1", 1, pooling="mean", mem=18.0)
            store(results, root / "mean_seed1", "mean_seed1", 1, 380.0, 45.0)
            # zero-shot baseline: no run.json
            store(results, root / "none", "zero-shot", None, 3.5, 0.1)
            report = write_mm_report(results, root / "out", base="base", title="T")
            md = report["markdown"]
            self.assertEqual(len([l for l in md.splitlines() if l.startswith("| base ")]), 1)  # seeds merged
            base_line = next(l for l in md.splitlines() if l.startswith("| base "))
            self.assertIn("1,2", base_line)
            self.assertIn("± ", base_line)
            self.assertIn("**405.0 ± 7.1**", base_line)  # mean/std of rsum, best in column
            mean_line = next(l for l in md.splitlines() if l.startswith("| mean "))
            self.assertIn("-25.0", mean_line)  # ΔRSUM vs base
            self.assertIn("| mean |", mean_line)  # pooling column
            zero = next(l for l in md.splitlines() if l.startswith("| zero-shot "))
            self.assertIn("| - |", zero)
            self.assertTrue((root / "out" / "mm_runs.csv").read_text().count("\n") == 5)  # header + 4 runs
            self.assertIn(r"\toprule", report["latex"])
            self.assertEqual(len(load_results(results)), 4)

    def test_describe_variants(self):
        row = describe({"config": from_dict({"mm_embed": {"learnable_temperature": True, "gradcache": True,
                                                          "freeze_vision": False},
                                             "train": {"warmup_steps": 20}, "lora": {"enabled": False},
                                             "model": {"attn_implementation": "flash_attention_2"}}).to_dict(),
                        "resolved": {"effective_batch_size": 256, "max_steps": 500, "warmup_steps": 20}})
        self.assertEqual((row["lora"], row["vision"], row["gradcache"], row["warmup"]), ("full", "trained", "yes", "20 steps"))
        self.assertIn("learn", row["temp"])
        self.assertEqual(row["attn"], "flash_attention_2")
        self.assertEqual(describe(None)["batch"], "-")

    def test_missing_results_and_unknown_base(self):
        with self.assertRaises(ValueError):
            build_mm_report([])
        with tempfile.TemporaryDirectory() as tmp:
            store(Path(tmp) / "r", Path(tmp) / "x", "a", 1, 1.0, 1.0)
            with self.assertRaisesRegex(ValueError, "--base"):
                build_mm_report(load_results(Path(tmp) / "r"), base="nope")

    def test_run_record_helpers(self):
        from finetune.config import TrainConfig

        self.assertEqual(resolved_warmup_steps(TrainConfig(warmup_ratio=0.05), 1000), 50)
        self.assertEqual(resolved_warmup_steps(TrainConfig(warmup_steps=7), 1000), 7)
        with tempfile.TemporaryDirectory() as tmp:
            fake_run(Path(tmp) / "run", "r", 1)
            self.assertEqual(read_run_record(Path(tmp) / "run")["seed"], 1)
            (Path(tmp) / "run" / "checkpoint-5").mkdir()
            self.assertEqual(read_run_record(Path(tmp) / "run" / "checkpoint-5")["name"], "r")
            self.assertIsNone(read_run_record(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
