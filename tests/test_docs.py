import os
import re
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from finetune.models import FAMILY_CLASSES, TINY_CONFIGS

MODELS_DOC = Path(__file__).resolve().parents[1] / "docs" / "MODELS.md"


class ModelsDocTest(unittest.TestCase):
    def test_models_table_matches_the_registry(self):
        listed = set(re.findall(r"^\| `(\w+)` \|", MODELS_DOC.read_text(), flags=re.M))
        self.assertEqual(listed, set(FAMILY_CLASSES), "docs/MODELS.md and registry.FAMILY_CLASSES disagree")

    def test_every_family_has_a_tiny_config(self):
        self.assertEqual(set(TINY_CONFIGS), set(FAMILY_CLASSES))


if __name__ == "__main__":
    unittest.main()
