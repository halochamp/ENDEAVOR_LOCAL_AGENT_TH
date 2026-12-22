"""Reasoning levels by name (Qwen4): what the menus offer, what a request carries, what the server lets through."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import config
from llm import build_llm
from scripts import reasoning_levels_patch as patch
import ui_cli

QWEN4, OTHER = "qwen4-35b-vlm-stream", "qwen36-heretic-35b-ar"


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        names = ("_current_model", "_current_slot_id", "_current_standalone_model", "_current_standalone_slot_id",
                 "_current_thinking_budget", "_current_server_mode", "_current_server_port", "MLX_BASE_URL")
        for name in names:
            patcher = mock.patch.object(config, name, getattr(config, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        for name, value in (("_RUNTIME_SETTINGS_PATH", os.path.join(tmp.name, "runtime_settings.json")),
                            ("_MLX_BASE_URL_OVERRIDE", ""), ("_LOCKED_MODEL", "")):
            patcher = mock.patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def choose(self, slot_id: str, budget: int) -> dict:
        return config.set_runtime_settings(model=slot_id, thinking_budget=budget, server_mode="standalone")

    def test_qwen4_offers_three_named_levels_and_sends_the_name(self) -> None:
        for budget, label, effort in ((256, "Low", "low"), (1024, "High", "high"), (2048, "xhigh", "xhigh")):
            settings = self.choose(QWEN4, budget)
            self.assertEqual([(o["label"], o.get("named")) for o in settings["thinking_options"]],
                             [("Low", True), ("High", True), ("xhigh", True)])
            self.assertEqual(config.get_thinking_text(), label)
            self.assertEqual(ui_cli._thinking_text(settings), label)
            body = build_llm().extra_body
            self.assertEqual((body["reasoning_effort"], body["thinking_budget"]), (effort, budget))

    def test_a_budget_without_a_level_moves_up_and_max_becomes_xhigh(self) -> None:
        for asked, stored in ((512, 1024), (4096, 2048)):
            self.assertEqual(self.choose(QWEN4, asked)["thinking_budget"], stored)
            self.assertEqual(config.get_persisted_runtime_settings()["thinking_budget"], stored)

    def test_other_models_keep_the_token_budgets_and_get_no_level(self) -> None:
        settings = self.choose(OTHER, 512)
        self.assertEqual(len(settings["thinking_options"]), 5)
        self.assertEqual(config.get_thinking_text(), "Medium · 512")
        self.assertEqual(ui_cli._thinking_text(settings), "Medium · 512")
        self.assertNotIn("reasoning_effort", build_llm().extra_body)

    def test_helpers_keep_the_agents_level_and_no_think_sends_none(self) -> None:
        self.choose(QWEN4, 2048)
        self.assertEqual(build_llm(thinking_budget_override=128).extra_body["reasoning_effort"], "xhigh")
        self.assertNotIn("reasoning_effort", build_llm(extra_body={"enable_thinking": False}).extra_body)


class ServerTests(unittest.TestCase):
    LEVELS = ("low", "high", "xhigh")

    def run_one(self, enable: bool, effort):
        return patch.normalize(SimpleNamespace(enable_thinking=enable, reasoning_effort=effort), self.LEVELS).reasoning_effort

    def test_unknown_levels_move_to_a_known_one(self) -> None:
        for asked, sent in (("medium", "high"), ("max", "xhigh"), ("minimal", "low"), ("HIGH", "high"), ("odd", "xhigh")):
            self.assertEqual(self.run_one(True, asked), sent, asked)

    def test_no_level_stays_the_templates_default_and_off_has_none(self) -> None:
        self.assertIsNone(self.run_one(True, None))
        self.assertIsNone(self.run_one(False, "high"))


if __name__ == "__main__":
    unittest.main()
