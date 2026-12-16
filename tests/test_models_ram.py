"""The Model page's RAM figures are measured ones only; a model with no measurement shows no figure."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

SPEC = importlib.util.spec_from_file_location("th_models_tool", ROOT / "AGENT_UI" / "tools" / "models.py")
models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(models)


class RamTableTests(unittest.TestCase):
    def test_every_figure_belongs_to_a_listed_model(self) -> None:
        self.assertLessEqual(set(models.RAM_GB), set(config.MODEL_CHOICES))
        self.assertLessEqual(set(models.RAM_NOTES), set(models.RAM_GB))
        for repo, gib in models.RAM_GB.items():
            self.assertGreater(gib, 1.0, repo)

    def test_the_27b_figure_is_the_measured_one(self) -> None:
        self.assertAlmostEqual(models.RAM_GB["mlx-community/Qwen3.8-27B-4bit"], 31.8, delta=0.1)

    def test_a_model_without_a_measurement_shows_no_figure(self) -> None:
        unmeasured = [m for m in models.models() if m["id"] not in models.RAM_GB]
        for model in unmeasured:
            self.assertIsNone(model["ram_gb"], model["id"])
            self.assertEqual(model["ram_note"], "", model["id"])


if __name__ == "__main__":
    unittest.main()
