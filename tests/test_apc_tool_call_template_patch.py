from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import model_slots
from scripts import apc_tool_call_template_patch as patcher


_QWEN35_TEMPLATE = patcher._POSITION_UPSTREAM_TAG + "\n" + patcher._QWEN35_TOOL_PREDICATE
_QWEN3_TEMPLATE = "\n".join((
    patcher._POSITION_UPSTREAM_TAG,
    patcher._QWEN3_TOOL_TAG,
    patcher._QWEN3_NESTED_UPSTREAM_TAG,
))
_HERETIC_TEMPLATE = (
    patcher._HERETIC_UPSTREAM_CONDITION + "\n" + patcher._QWEN36_GENERATION_PROMPT_ANCHOR
)
_NATIVE_TEMPLATE = patcher._NATIVE_STABLE_CONDITION + "\n" + patcher._QWEN35_TOOL_PREDICATE
_QWEN4_TEMPLATE = "\n".join((
    patcher._QWEN4_PRESERVE_DEFAULT,
    "'reasoning_content' in message",
    patcher._QWEN4_LAST_USER_RULE,
))


class APCTemplatePatchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._count = 0

    def _snapshot(self, template: str) -> Path:
        self._count += 1
        root = Path(self._tmp.name) / f"snap{self._count}"
        root.mkdir()
        (root / "chat_template.jinja").write_text(template, encoding="utf-8")
        return root

    def _fake_prompt_utils(self, get_chat_template):
        mlx = types.ModuleType("mlx_vlm")
        prompt_utils = types.ModuleType("mlx_vlm.prompt_utils")
        prompt_utils.get_chat_template = get_chat_template
        mlx.prompt_utils = prompt_utils
        return mlx, prompt_utils

    def _exercise(self, policy, template, **call_kwargs):
        captured = {}

        def original(processor, messages, add_generation_prompt, tokenize=False, **kwargs):
            captured.update(kwargs)
            return "rendered"

        mlx, prompt_utils = self._fake_prompt_utils(original)
        processor = types.SimpleNamespace(chat_template=template)
        with patch.dict(sys.modules, {"mlx_vlm": mlx, "mlx_vlm.prompt_utils": prompt_utils}):
            self.assertTrue(patcher.apply_policy(policy, self._snapshot(template)))
            self.assertEqual(prompt_utils.get_chat_template(processor, [], True, **call_kwargs), "rendered")
        return captured

    def test_every_slot_policy_is_supported(self):
        for slot in model_slots.current_registry().slots:
            policy = slot.runtime.get("apc_template_policy")
            if policy:
                with self.subTest(slot=slot.slot_id):
                    self.assertIn(policy, patcher.SUPPORTED_TEMPLATE_POLICIES)

    def test_qwen35_policy_patches_outer_position_guard(self):
        rendered = self._exercise("qwen35_tool_call", _QWEN35_TEMPLATE)["chat_template"]
        self.assertIn(patcher._POSITION_PATCHED_TAG, rendered)
        self.assertNotIn(patcher._POSITION_UPSTREAM_TAG + "\n", rendered)
        self.assertIn(patcher._QWEN35_TOOL_PREDICATE, rendered)

    def test_qwen3_policy_patches_outer_and_nested_reasoning_guards(self):
        rendered = self._exercise("qwen3_tool_call", _QWEN3_TEMPLATE)["chat_template"]
        self.assertIn(patcher._POSITION_PATCHED_TAG, rendered)
        self.assertIn(patcher._QWEN3_NESTED_PATCHED_TAG, rendered)

    def test_heretic_policy_admits_tool_calls_and_adds_late_tool_choice(self):
        rendered = self._exercise("qwen36_heretic_tool_call", _HERETIC_TEMPLATE)["chat_template"]
        self.assertIn(patcher._HERETIC_PATCHED_CONDITION, rendered)
        self.assertIn(patcher._QWEN36_REQUIRED_TOOL_CHOICE_MARKER, rendered)
        self.assertEqual(patcher.patch_qwen36_heretic_template_text(rendered), rendered)

    def test_native_and_qwen4_policies_lock_preserve_thinking(self):
        for policy, template in (("native_preserve", _NATIVE_TEMPLATE), ("qwen4_native", _QWEN4_TEMPLATE)):
            with self.subTest(policy=policy):
                captured = self._exercise(policy, template)
                self.assertTrue(captured["preserve_thinking"])
                self.assertNotIn("chat_template", captured)

    def test_already_patched_is_idempotent(self):
        mlx, prompt_utils = self._fake_prompt_utils(lambda *a, **k: "ok")
        snapshot = self._snapshot(_QWEN35_TEMPLATE)
        with patch.dict(sys.modules, {"mlx_vlm": mlx, "mlx_vlm.prompt_utils": prompt_utils}):
            self.assertTrue(patcher.apply_policy("qwen35_tool_call", snapshot))
            first = prompt_utils.get_chat_template
            self.assertTrue(patcher.apply_policy("qwen35_tool_call", snapshot))
            self.assertIs(prompt_utils.get_chat_template, first)

    def test_drifted_pinned_template_fails_closed_at_launch(self):
        mlx, prompt_utils = self._fake_prompt_utils(lambda *a, **k: "never")
        cases = {
            "qwen35_tool_call": patcher._QWEN35_TOOL_PREDICATE,
            "qwen3_tool_call": patcher._QWEN3_TOOL_TAG,
            "qwen36_heretic_tool_call": patcher._HERETIC_UPSTREAM_CONDITION,
            "native_preserve": patcher._QWEN35_TOOL_PREDICATE,
            "qwen4_native": "plain template",
        }
        with patch.dict(sys.modules, {"mlx_vlm": mlx, "mlx_vlm.prompt_utils": prompt_utils}):
            for policy, template in cases.items():
                with self.subTest(policy=policy):
                    self.assertFalse(patcher.apply_policy(policy, self._snapshot(template)))

    def test_missing_snapshot_or_unknown_policy_fails_closed(self):
        mlx, prompt_utils = self._fake_prompt_utils(lambda *a, **k: "never")
        with patch.dict(sys.modules, {"mlx_vlm": mlx, "mlx_vlm.prompt_utils": prompt_utils}):
            self.assertFalse(patcher.apply_policy("qwen35_tool_call", None))
            self.assertFalse(patcher.apply_policy("qwen36_tool_call", self._snapshot(_QWEN35_TEMPLATE)))

    def test_explicit_custom_template_is_not_rewritten(self):
        captured = self._exercise("qwen35_tool_call", _QWEN35_TEMPLATE, chat_template="custom")
        self.assertEqual(captured["chat_template"], "custom")

    def test_tokenizer_config_template_is_read_when_no_jinja_file(self):
        root = Path(self._tmp.name) / "tokcfg"
        root.mkdir()
        (root / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": _QWEN35_TEMPLATE}), encoding="utf-8")
        self.assertEqual(patcher._read_snapshot_template(root), _QWEN35_TEMPLATE)


if __name__ == "__main__":
    unittest.main()
