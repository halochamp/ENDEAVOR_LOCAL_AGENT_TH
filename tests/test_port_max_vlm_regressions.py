"""Regression tests for live bugs found during port-max-vlm-features verification."""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import apc_extra_hash_patch, vlm_slot_launch


class PortMaxVlmRegressionTests(unittest.TestCase):
    def test_apc_extra_hash_patch_forwards_defer_on_pressure_kwarg(self):
        """mlx-vlm 0.8.4 calls _apc_pick_for(sequence, defer_on_pressure=True)."""
        seen: list[tuple[object, dict]] = []

        class FakeBatchGenerator:
            def _apc_extra_hash(self, prompt_kwargs):
                return ("hash", prompt_kwargs)

            def _apc_pick_for(self, sequence, defer_on_pressure=False):
                seen.append((sequence, {"defer_on_pressure": defer_on_pressure}))
                return "picked"

            def _build_apc_meta_for_cold(self, input_ids_list, prompt_kwargs_list):
                return [None]

            def _build_mixed_prompt_batch(self, sequences):
                return None

        fake_ar = types.ModuleType("mlx_vlm.generate.ar")
        fake_ar.BatchGenerator = FakeBatchGenerator
        fake_gen = types.ModuleType("mlx_vlm.generate")
        fake_gen.ar = fake_ar
        fake_vlm = types.ModuleType("mlx_vlm")
        fake_vlm.generate = fake_gen

        with patch.dict(
            sys.modules,
            {"mlx_vlm": fake_vlm, "mlx_vlm.generate": fake_gen, "mlx_vlm.generate.ar": fake_ar},
        ):
            self.assertTrue(apc_extra_hash_patch.apply())

        bg = FakeBatchGenerator()
        res = bg._apc_pick_for((1, 2, 3, {"_apc_tenant": "main"}), defer_on_pressure=True)
        self.assertEqual(res, "picked")
        self.assertEqual(seen[-1][1], {"defer_on_pressure": True})

        bg_res = bg._apc_pick_for((1, 2, 3, {"_apc_tenant": "endeavor-th-background"}), defer_on_pressure=True)
        self.assertIsNone(bg_res)

    def test_vlm_slot_launch_updates_sys_argv_in_place(self):
        """run_mlx_server_owned passes a copy of sys.argv; launch() must sync sys.argv for mlx_vlm.server.main."""
        src = Path(vlm_slot_launch.__file__).read_text(encoding="utf-8")
        self.assertIn("sys.argv[:] = argv", src)


if __name__ == "__main__":
    unittest.main()
