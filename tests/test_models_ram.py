"""Every model the Model page lists has a MEASURED RAM figure (none shows "not measured"): the 35B AR figure was measured 2026-11-22."""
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
    def test_every_listed_model_has_a_measured_figure(self) -> None:
        self.assertEqual(set(models.RAM_GB), set(config.MODEL_CHOICES))
        for repo, gib in models.RAM_GB.items():
            self.assertGreater(gib, 1.0, repo)

    def test_the_35b_ar_figure_is_the_measured_one_with_its_note(self) -> None:
        repo = "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit"
        self.assertAlmostEqual(models.RAM_GB[repo], 23.0, delta=0.5)      # 22.95 GiB peak at 4.7k tokens, measured
        self.assertGreater(models.RAM_GB[repo], models.RAM_GB["Qwen/Qwen3-14B-MLX-4bit"])
        self.assertIn("AR", models.RAM_NOTES[repo])
        self.assertIn("4.7k", models.RAM_NOTES[repo])


if __name__ == "__main__":
    unittest.main()
