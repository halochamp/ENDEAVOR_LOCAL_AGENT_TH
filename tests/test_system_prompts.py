"""Per-model system prompts (system/<model>.py).

LLM-free: reads model_slots.json and the prompt files; no model server, no network.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import react  # noqa: E402
import system  # noqa: E402


class SystemPromptsTest(unittest.TestCase):
    def test_every_registry_model_has_its_own_prompt_file(self) -> None:
        registry = json.loads((ROOT / "model_slots.json").read_text(encoding="utf-8"))
        models = {slot["target"]["repo_id"] for slot in registry["slots"]}
        missing = sorted(m for m in models if m not in system.MODEL_PROMPT_MODULES)
        self.assertEqual(missing, [], "add system/<model>.py and a MODEL_PROMPT_MODULES entry")
        for model in models:
            text = system.system_prompt_for(model)
            self.assertIsInstance(text, str)
            self.assertTrue(text.startswith("You are Endeavor"), model)
            self.assertIn("Reply to the user in Thai", text, model)

    def test_files_are_separate_modules(self) -> None:
        names = set(system.MODEL_PROMPT_MODULES.values())
        self.assertEqual(len(names), len(system.MODEL_PROMPT_MODULES))
        for name in names:
            self.assertTrue((ROOT / "system" / f"{name}.py").is_file(), name)

    def test_default_module_is_the_default_slots_model(self) -> None:
        registry = json.loads((ROOT / "model_slots.json").read_text(encoding="utf-8"))
        default = next(s for s in registry["slots"] if s["slot_id"] == registry["default_slot_id"])
        self.assertEqual(system.module_name_for(default["target"]["repo_id"]), system.DEFAULT_MODULE)

    def test_unknown_model_falls_back_to_default(self) -> None:
        self.assertEqual(system.module_name_for("someone/unknown-model"), system.DEFAULT_MODULE)
        self.assertEqual(system.module_name_for(None), system.DEFAULT_MODULE)
        self.assertIs(react.SYSTEM, system.system_prompt_for(None))

    def test_active_model_prompt_is_selected_at_build_time(self) -> None:
        model = "mlx-community/Qwen3.5-2B-OptiQ-4bit"
        module = sys.modules.get("system.qwen35_2b") or __import__("system.qwen35_2b", fromlist=["SYSTEM"])
        marker = module.SYSTEM + "\n[2B-ONLY MARKER]"
        with patch.object(module, "SYSTEM", marker), patch.object(config, "get_model", lambda: model):
            self.assertTrue(react._active_system_template().endswith("[2B-ONLY MARKER]"))
        with patch.object(config, "get_model", lambda: "mlx-community/Qwen3.5-9B-4bit"):
            self.assertNotIn("[2B-ONLY MARKER]", react._active_system_template())

    def test_explicit_react_system_override_still_wins(self) -> None:
        with patch.object(react, "SYSTEM", "OVERRIDE"):
            self.assertEqual(react._active_system_template(), "OVERRIDE")

    def test_reload_prompts_picks_up_an_on_disk_edit(self) -> None:
        """Isolated copy: an edit is invisible after import (the bug) and visible after reload_prompts()."""
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / "system", Path(tmp) / "system", ignore=shutil.ignore_patterns("__pycache__"))
            code = textwrap.dedent("""
                import sys; sys.path.insert(0, ".")
                import system
                M = "mlx-community/Qwen3.5-2B-OptiQ-4bit"
                system.system_prompt_for(M)
                f = "system/qwen35_2b.py"; text = open(f, encoding="utf-8").read()
                open(f, "w", encoding="utf-8").write(text.replace("You are Endeavor", "You are Endeavor [EDITED]", 1))
                stale = "[EDITED]" in system.system_prompt_for(M)
                reloaded = system.reload_prompts()
                fresh = "[EDITED]" in system.system_prompt_for(M)
                info = system.prompt_info_for(M)
                print(stale, fresh, reloaded, info["file"], len(info["sha12"]))
            """)
            out = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp, capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout.split(), ["False", "True", "['qwen35_2b']", "system/qwen35_2b.py", "12"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
