"""Agent TH's model slots: the same models as model_registry.json, AR plus SSD Stream variants.

Isolated: reads the two JSON files and builds a fake Hugging Face cache in a temp dir; no network, no model server.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import model_slots

ROOT = Path(__file__).resolve().parents[1]


class ModelSlotsTest(unittest.TestCase):
    def test_registry_loads_with_its_slots(self) -> None:
        reg = model_slots.load_registry()
        self.assertEqual(reg.default_slot_id, "qwen35-9b-uncensored-ar")
        self.assertEqual(
            [s.slot_id for s in reg.slots],
            [
                "qwen35-9b-uncensored-ar", "qwen36-heretic-35b-ar", "qwen36-heretic-35b-stream",
                "qwen4-35b-vlm-ar", "qwen4-35b-vlm-stream",
            ],
        )
        for slot in reg.slots:
            self.assertTrue(slot.selectable, slot.slot_id)
            self.assertNotIn("flash-next", slot.model.lower(), slot.slot_id)

    def test_every_model_has_an_ar_slot_and_ar_is_preferred(self) -> None:
        reg = model_slots.load_registry()
        for model in {s.model for s in reg.slots}:
            slot = model_slots.get_slot_for_model(model)
            self.assertFalse(slot.expert_streaming, model)

    def _load_with(self, slot_id: str, key: str, value):
        payload = json.loads((ROOT / "model_slots.json").read_text(encoding="utf-8"))
        next(s for s in payload["slots"] if s["slot_id"] == slot_id)["runtime"][key] = value
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_slots.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            return model_slots.load_registry(path)

    def test_keys_of_the_other_agent_are_refused(self) -> None:
        for key, value in (("expert_prefetch", 2), ("apc_pin_base_prefix", True), ("apc_base_prefix_share", "x"),
                           ("base_prefix_max_seconds", 5)):
            with self.subTest(key=key), self.assertRaisesRegex(model_slots.ModelSlotError, "not supported by Agent TH"):
                self._load_with("qwen4-35b-vlm-stream", key, value)

    def test_speed_and_level_keys_are_checked(self) -> None:
        stream, ram = "qwen4-35b-vlm-stream", "qwen4-35b-vlm-ar"
        for slot_id, key, value in (
            (stream, "expert_gpu_resolve", 1), (ram, "expert_gpu_resolve", True),
            (stream, "expert_prefill_reuse", "yes"), (ram, "expert_prefill_reuse", True),
            (ram, "apc_base_prefix_disk", 1),
            (ram, "reasoning_efforts", ["low", "high"]), (ram, "reasoning_efforts", ["off"]),
            (ram, "reasoning_efforts", ["off", "high", "low"]), (ram, "reasoning_efforts", ["off", "extreme"]),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(model_slots.ModelSlotError, key):
                self._load_with(slot_id, key, value)
        self._load_with(stream, "expert_gpu_resolve", False)

    def test_which_slots_use_the_speed_and_level_keys(self) -> None:
        slots = {s.slot_id: s for s in model_slots.load_registry().slots}
        having = lambda key: sorted(i for i, s in slots.items() if s.runtime.get(key))
        streams = sorted(i for i, s in slots.items() if s.expert_streaming)
        self.assertEqual((having("expert_gpu_resolve"), having("expert_prefill_reuse")), (streams, streams))
        self.assertEqual(having("reasoning_efforts"), ["qwen4-35b-vlm-ar", "qwen4-35b-vlm-stream"])
        self.assertEqual(sorted(set(slots) - set(having("apc_base_prefix_disk"))), ["qwen35-9b-uncensored-ar"])

    def test_slots_match_model_registry(self) -> None:
        slot_models = {s.model: s for s in model_slots.load_registry().slots}
        registry = json.loads((ROOT / "model_registry.json").read_text(encoding="utf-8"))
        registry_models = {m["repo_id"]: m for m in registry["models"]}
        self.assertEqual(set(slot_models), set(registry_models))
        self.assertEqual(model_slots.load_registry().get(model_slots.load_registry().default_slot_id).model, registry["default_model"])
        for repo in slot_models:
            # The AR slot follows the registry contract.
            slot = model_slots.get_slot_for_model(repo)
            apc = registry_models[repo]["native_apc"]
            self.assertEqual(slot.runtime["apc_template_policy"], apc["template_policy"], repo)
            self.assertEqual(slot.runtime["apc_exact_cache_entries"], apc["exact_cache_entries"], repo)

    def test_every_revision_is_a_full_commit_hash(self) -> None:
        for slot in model_slots.load_registry().slots:
            self.assertRegex(slot.target.revision, r"^[0-9a-f]{40}$", slot.slot_id)

    def test_preflight_refuses_a_target_that_is_not_downloaded(self) -> None:
        slot = model_slots.load_registry().get("qwen35-9b-uncensored-ar")
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(model_slots.ModelSlotError):
                model_slots.preflight_slot(slot, cache_root=cache)


if __name__ == "__main__":
    unittest.main()
