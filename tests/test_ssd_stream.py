"""SSD Stream engine (scripts/qwen4_expert_stream.py, scripts/expert_prefill.py) on a tiny synthetic MoE model.

Every path must return what the same experts held in RAM return: CPU lookup, GPU lookup, prompt chunks with and without
reuse, idle shrink, failed reads. No model download; needs a Metal GPU.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
except ImportError as exc:
    raise unittest.SkipTest(f"needs mlx ({exc})")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import qwen4_expert_stream as qes  # noqa: E402

LAYERS, EXPERTS, K = 3, 16, 4


def _write_synthetic_moe_snapshot(dirpath: Path, *, num_layers: int = 2, experts: int = 16,
                                  hidden: int = 64, inter: int = 64, group_size: int = 64, bits: int = 4) -> dict:
    """Create a synthetic quantized SwitchGLU safetensors checkpoint and return reference tensors."""
    rng = np.random.default_rng(42)
    tensors: dict[str, mx.array] = {}
    ref: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]] = {}
    for layer in range(num_layers):
        ref[layer] = {}
        for proj, (out_d, in_d) in (("gate_proj", (inter, hidden)), ("up_proj", (inter, hidden)), ("down_proj", (hidden, inter))):
            w_f = mx.array(rng.normal(0.0, 0.05, size=(experts, out_d, in_d)).astype(np.float32)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w_f, group_size=group_size, bits=bits)
            prefix = f"model.layers.{layer}.mlp.switch_mlp.{proj}"
            tensors[f"{prefix}.weight"] = wq
            tensors[f"{prefix}.scales"] = sc
            tensors[f"{prefix}.biases"] = bi
            ref[layer][proj] = (wq, sc, bi)
    mx.save_safetensors(str(dirpath / "model-00001-of-00001.safetensors"), tensors)
    (dirpath / "config.json").write_text(json.dumps({
        "quantization": {"group_size": group_size, "bits": bits, "mode": "affine"}
    }), encoding="utf-8")
    return ref


class _DummySwitch(nn.Module):
    def __init__(self, ref_layer: dict):
        super().__init__()
        self.activation = lambda u, g: nn.silu(g) * u
        self.dummy_w = ref_layer["gate_proj"][0]  # stands in for lazy full-expert tensor


class _DummyMLP(nn.Module):
    def __init__(self, ref_layer: dict, top_k: int = 4):
        super().__init__()
        self.top_k = top_k
        self.switch_mlp = _DummySwitch(ref_layer)


class _DummyLayer(nn.Module):
    def __init__(self, ref_layer: dict):
        super().__init__()
        self.mlp = _DummyMLP(ref_layer)


class _DummyModel(nn.Module):
    def __init__(self, ref: dict):
        super().__init__()
        self.layers = [_DummyLayer(ref[i]) for i in range(len(ref))]


class _WrapperModel(nn.Module):
    def __init__(self, ref: dict):
        super().__init__()
        self.model = _DummyModel(ref)


def _reference_switch(x: mx.array, indices: mx.array, ref_layer: dict) -> mx.array:
    def qmm(h, tup):
        return mx.gather_qmm(h, tup[0], tup[1], tup[2], rhs_indices=indices, transpose=True,
                             sorted_indices=False, group_size=64, bits=4, mode="affine")
    x_exp = mx.expand_dims(x, (-2, -3))
    u = qmm(x_exp, ref_layer["up_proj"])
    g = qmm(x_exp, ref_layer["gate_proj"])
    return qmm(nn.silu(g) * u, ref_layer["down_proj"]).squeeze(-2)


class ExpertStreamTests(unittest.TestCase):
    def test_streaming_matches_reference_for_decode_direct_and_whole_stack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=2, experts=16, hidden=64, inter=64)
            model = _WrapperModel(ref)
            before_params = len(tree_flatten(model.parameters()))
            self.assertGreater(before_params, 0)

            handle = qes.install_expert_streaming(model, snap, slots=8, use_native=True)
            try:
                # Expert parameters are removed from model.parameters() so eval_resident skips them
                self.assertEqual(len(tree_flatten(model.parameters())), 0)

                # 1) Decode path (B=1, T=1) — run twice to verify LRU cache hits + exact output
                x1 = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                idx1 = mx.array([[[0, 3, 7, 12]]], dtype=mx.uint32)
                for layer_id in range(2):
                    expected = _reference_switch(x1, idx1, ref[layer_id])
                    got1 = model.model.layers[layer_id].mlp.switch_mlp(x1, idx1)
                    got2 = model.model.layers[layer_id].mlp.switch_mlp(x1, idx1)
                    mx.eval(expected, got1, got2)
                    self.assertTrue(bool(mx.array_equal(expected, got1)))
                    self.assertTrue(bool(mx.array_equal(expected, got2)))
                st = handle.stats()
                self.assertGreaterEqual(st["hits"], 8)
                self.assertEqual(st["misses"], 8)

                # 2) Direct small multi-token path (B=1, T=4 -> 16 indices < 64)
                x4 = mx.random.normal((1, 4, 64), dtype=mx.bfloat16)
                idx4 = mx.array([[[0, 1, 2, 3], [4, 5, 6, 7], [1, 3, 5, 7], [8, 9, 10, 11]]], dtype=mx.uint32)
                expected4 = _reference_switch(x4, idx4, ref[0])
                got4 = model.model.layers[0].mlp.switch_mlp(x4, idx4)
                mx.eval(expected4, got4)
                self.assertTrue(bool(mx.allclose(expected4, got4, atol=1e-3, rtol=1e-3)))

                # 3) Whole-stack prefill path (B=1, T=20 -> 80 indices >= 64, 80//16 = 5 >= 4)
                x20 = mx.random.normal((1, 20, 64), dtype=mx.bfloat16)
                idx20 = mx.array([[[(t * 4 + k) % 16 for k in range(4)] for t in range(20)]], dtype=mx.uint32)
                for layer_id in range(2):
                    expected20 = _reference_switch(x20, idx20, ref[layer_id])
                    got20 = model.model.layers[layer_id].mlp.switch_mlp(x20, idx20)
                    mx.eval(expected20, got20)
                    self.assertTrue(bool(mx.allclose(expected20, got20, atol=1e-2, rtol=1e-2)))
            finally:
                handle.close()

    def _failing_fill_once(self):
        """Patch RowReader._fill so the first SSD read fails (an I/O error mid-load), later reads succeed."""
        from unittest import mock
        real = qes.RowReader._fill
        state = {"failed": False}

        def fill(fd, view, offset):
            if not state["failed"]:
                state["failed"] = True
                raise IOError("injected short read")
            return real(fd, view, offset)

        return mock.patch.object(qes.RowReader, "_fill", staticmethod(fill))

    def test_decode_pool_recovers_after_a_failed_expert_load(self) -> None:
        """A failed pread must not leave the expert mapped to a half-filled slot (silent wrong output later)."""
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=1, experts=16, hidden=64, inter=64)
            model = _WrapperModel(ref)
            handle = qes.install_expert_streaming(model, snap, slots=8, use_native=False)
            try:
                x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                idx = mx.array([[[0, 3, 7, 12]]], dtype=mx.uint32)
                switch = model.model.layers[0].mlp.switch_mlp
                with self._failing_fill_once():
                    with self.assertRaises(IOError):
                        mx.eval(switch(x, idx))
                expected = _reference_switch(x, idx, ref[0])
                got = switch(x, idx)
                mx.eval(expected, got)
                self.assertTrue(bool(mx.array_equal(expected, got)), "retry after a failed load returned stale expert data")
            finally:
                handle.close()

    def test_whole_stack_recovers_after_a_failed_stack_load(self) -> None:
        """A failed whole-stack prefill read must be re-read next time, not reused as if complete."""
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=1, experts=16, hidden=64, inter=64)
            model = _WrapperModel(ref)
            handle = qes.install_expert_streaming(model, snap, slots=8, use_native=False)
            try:
                x = mx.random.normal((1, 20, 64), dtype=mx.bfloat16)
                idx = mx.array([[[(t * 4 + k) % 16 for k in range(4)] for t in range(20)]], dtype=mx.uint32)
                switch = model.model.layers[0].mlp.switch_mlp
                with self._failing_fill_once():
                    with self.assertRaises(IOError):
                        mx.eval(switch(x, idx))
                expected = _reference_switch(x, idx, ref[0])
                got = switch(x, idx)
                mx.eval(expected, got)
                self.assertTrue(bool(mx.allclose(expected, got, atol=1e-2, rtol=1e-2)), "stale whole-stack buffer reused")
            finally:
                handle.close()

    def test_batched_decode_uses_the_pool_and_matches_reference(self) -> None:
        """Two sequences decoding together (B=2, T=1, continuous batching) must hit the LRU pool, not re-read
        every expert from SSD each token: 40 -> 6-11 tok/s when two requests overlapped)."""
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=1, experts=16, hidden=64, inter=64)
            model = _WrapperModel(ref)
            handle = qes.install_expert_streaming(model, snap, slots=8, use_native=False)
            try:
                switch = model.model.layers[0].mlp.switch_mlp
                x = mx.random.normal((2, 1, 64), dtype=mx.bfloat16)
                idx = mx.array([[[0, 3, 7, 12]], [[3, 5, 7, 9]]], dtype=mx.uint32)  # 6 unique <= 8 slots
                expected = _reference_switch(x, idx, ref[0])
                for _ in range(2):
                    got = switch(x, idx)
                    mx.eval(expected, got)
                    self.assertTrue(bool(mx.array_equal(expected, got)))
                st = handle.stats()
                self.assertEqual(st["misses"], 6, "each unique expert is read once")
                self.assertGreaterEqual(st["hits"], 8, "the second step is served from the pool")
                # more unique experts than slots: falls back to the direct read, still exact
                wide = mx.array([[[0, 1, 2, 3]], [[4, 5, 6, 7]], [[8, 9, 10, 11]]], dtype=mx.uint32)
                x3 = mx.random.normal((3, 1, 64), dtype=mx.bfloat16)
                exp3, got3 = _reference_switch(x3, wide, ref[0]), switch(x3, wide)
                mx.eval(exp3, got3)
                self.assertTrue(bool(mx.allclose(exp3, got3, atol=1e-3, rtol=1e-3)))
            finally:
                handle.close()

    def _idle_cycle(self, use_native: bool) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=2, experts=16, hidden=64, inter=64)
            model = _WrapperModel(ref)
            handle = qes.install_expert_streaming(model, snap, slots=8, use_native=use_native, idle_slots=4, idle_s=3600)
            state = handle.state
            try:
                x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                old_idx = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
                new_idx = mx.array([[[8, 9, 10, 11]]], dtype=mx.uint32)
                for cycle in range(10):  # more cycles than the native group table could take if a resize added groups
                    for layer_id in range(2):
                        sw = model.model.layers[layer_id].mlp.switch_mlp
                        for idx in (old_idx, new_idx):  # new_idx is the most recently used set
                            exp, got = _reference_switch(x, idx, ref[layer_id]), sw(x, idx)
                            mx.eval(exp, got)
                            self.assertTrue(bool(mx.array_equal(exp, got)), f"cycle {cycle} before idle")
                    self.assertFalse(state.shrink_if_idle(now=state.last_used + 10), "not idle yet")
                    self.assertEqual(state.current_slots, 8)
                    self.assertTrue(state.shrink_if_idle(now=state.last_used + 3601))
                    self.assertEqual(state.current_slots, 4)
                    self.assertEqual([sorted(p.where) for p in state.pools], [[8, 9, 10, 11]] * 2, "keeps the newest")
                    misses = state.misses
                    for layer_id in range(2):  # first call after idle grows back to 8 and the kept experts still hit
                        sw = model.model.layers[layer_id].mlp.switch_mlp
                        exp, got = _reference_switch(x, new_idx, ref[layer_id]), sw(x, new_idx)
                        mx.eval(exp, got)
                        self.assertTrue(bool(mx.array_equal(exp, got)), f"cycle {cycle} after wake")
                        self.assertEqual(state.current_slots, 8)
                    self.assertEqual(state.misses, misses, "kept experts survive the shrink and the grow")
                self.assertEqual(state.resizes, 20)
                if use_native:
                    self.assertTrue(all(p.loader is not None for p in state.pools), "native loader kept after resizes")
            finally:
                handle.close()

    def test_idle_shrink_and_wake_keep_outputs_exact_python_reader(self) -> None:
        self._idle_cycle(use_native=False)

    def test_idle_shrink_and_wake_keep_outputs_exact_native_reader(self) -> None:
        self._idle_cycle(use_native=True)

    def test_slot_profile_sizes_pools_per_layer_and_keeps_outputs_exact(self) -> None:
        """Plan Phase 1.3: per-layer pool sizes at the same total RAM; idle shrink scales them proportionally."""
        for use_native in (False, True):
            with self.subTest(native=use_native), tempfile.TemporaryDirectory() as tmp:
                snap = Path(tmp)
                ref = _write_synthetic_moe_snapshot(snap, num_layers=2, experts=16, hidden=64, inter=64)
                model = _WrapperModel(ref)
                handle = qes.install_expert_streaming(model, snap, slots=99, use_native=use_native, idle_slots=4,
                                                      idle_s=3600, slot_profile=[12, 4])
                state = handle.state
                try:
                    self.assertEqual([p.slots for p in state.pools], [12, 4])
                    self.assertEqual((state.active_slots, state.current_slots), (8, 8), "level = rounded mean, not the argument")
                    x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                    for layer_id in range(2):
                        sw = model.model.layers[layer_id].mlp.switch_mlp
                        for idx in ([0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 2, 3]):
                            ix = mx.array([[idx]], dtype=mx.uint32)
                            exp, got = _reference_switch(x, ix, ref[layer_id]), sw(x, ix)
                            mx.eval(exp, got)
                            self.assertTrue(bool(mx.array_equal(exp, got)))
                    self.assertTrue(state.shrink_if_idle(now=state.last_used + 3601))
                    self.assertEqual(state.current_slots, 4)
                    self.assertEqual([p.slots for p in state.pools], [6, 4], "proportional, never below top_k")
                    ix = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
                    sw = model.model.layers[0].mlp.switch_mlp
                    exp, got = _reference_switch(x, ix, ref[0]), sw(x, ix)
                    mx.eval(exp, got)
                    self.assertTrue(bool(mx.array_equal(exp, got)))
                    self.assertEqual((state.current_slots, [p.slots for p in state.pools]), (8, [12, 4]), "wake restores the profile")
                finally:
                    handle.close()

    def test_prefill_shrink_after_long_prompt_and_grow_back_on_decode(self) -> None:
        """Plan Phase 2: a long uninterrupted prompt drops the pools; the first decode step restores them; outputs exact."""
        for use_native in (False, True):
            with self.subTest(native=use_native), tempfile.TemporaryDirectory() as tmp:
                snap = Path(tmp)
                ref = _write_synthetic_moe_snapshot(snap, num_layers=2, experts=16, hidden=64, inter=64)
                model = _WrapperModel(ref)
                handle = qes.install_expert_streaming(model, snap, slots=8, use_native=use_native, prefill_slots=4,
                                                      prefill_min_tokens=1024)
                state = handle.state
                try:
                    sw = [model.model.layers[i].mlp.switch_mlp for i in range(2)]
                    ix = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
                    x1 = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                    for i in range(2):
                        mx.eval(sw[i](x1, ix))
                    self.assertEqual(state.current_slots, 8)
                    xs = mx.random.normal((1, 400, 64), dtype=mx.bfloat16)
                    ixs = mx.random.randint(0, 16, (1, 400, 4)).astype(mx.uint32)
                    for chunk in range(2):        # 800 tokens: below the 1024 threshold, nothing shrinks
                        for i in range(2):
                            mx.eval(sw[i](xs, ixs))
                    self.assertEqual(state.current_slots, 8)
                    for i in range(2):            # 1200 tokens: shrinks
                        mx.eval(sw[i](xs, ixs))
                    self.assertEqual((state.current_slots, [p.slots for p in state.pools]), (4, [4, 4]))
                    for i in range(2):            # still the same prompt: stays shrunk
                        mx.eval(sw[i](xs, ixs))
                    self.assertEqual(state.current_slots, 4)
                    exp, got = _reference_switch(x1, ix, ref[0]), sw[0](x1, ix)   # first decode step: grows back, exact
                    mx.eval(exp, got)
                    self.assertTrue(bool(mx.array_equal(exp, got)))
                    self.assertEqual((state.current_slots, [p.slots for p in state.pools]), (8, [8, 8]))
                    for i in range(2):            # a new short prompt starts counting from zero again
                        mx.eval(sw[i](xs, ixs))
                    self.assertEqual(state.current_slots, 8)
                finally:
                    handle.close()

    def test_prefill_slots_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=2, experts=16, hidden=64, inter=64)
            for bad in (3, 9):
                with self.subTest(prefill=bad), self.assertRaises(ValueError):
                    qes.install_expert_streaming(_WrapperModel(ref), snap, slots=8, use_native=False, prefill_slots=bad)

    def test_slot_profile_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=2, experts=16, hidden=64, inter=64)
            for bad in ([8], [8, 8, 8], [8, 3], [8, 8.0]):
                with self.subTest(profile=bad), self.assertRaises(ValueError):
                    qes.install_expert_streaming(_WrapperModel(ref), snap, slots=8, use_native=False, slot_profile=bad)


class _Env:
    """Install a synthetic 2-layer model with the GPU path on (experts=16, top_k=4, hidden=64)."""

    def __init__(self, slots: int = 8, layers: int = 2, native: bool = True, gpu: bool = True):
        self.tmp = tempfile.TemporaryDirectory()
        self.snap = Path(self.tmp.name)
        self.ref = _write_synthetic_moe_snapshot(self.snap, num_layers=layers, experts=16, hidden=64, inter=64)
        self.model = _WrapperModel(self.ref)
        self.handle = qes.install_expert_streaming(self.model, self.snap, slots=slots, use_native=native, gpu_resolve=gpu)
        self.state = self.handle.state

    def switch(self, layer: int):
        return self.model.model.layers[layer].mlp.switch_mlp

    def close(self) -> None:
        self.handle.close()
        self.tmp.cleanup()


def _idx(*experts: int) -> mx.array:
    return mx.array([[list(experts)]], dtype=mx.uint32)


class GpuResolveTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env_keep = os.environ.pop("ENDEAVOR_EXPERT_GPU_RESOLVE", None)

    def tearDown(self) -> None:
        if self._env_keep is not None:
            os.environ["ENDEAVOR_EXPERT_GPU_RESOLVE"] = self._env_keep

    def test_decode_matches_reference_with_misses_hits_and_evictions(self) -> None:
        env = _Env(slots=8)
        try:
            self.assertIsNotNone(env.state.gpu, "the GPU path must come up on this machine")
            rng = np.random.default_rng(7)
            for step in range(60):
                layer = step % 2
                picks = [int(v) for v in rng.choice(16, size=4, replace=False)]
                x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                idx = _idx(*picks)
                expected = _reference_switch(x, idx, env.ref[layer])
                got = env.switch(layer)(x, idx)
                mx.eval(expected, got)
                self.assertTrue(bool(mx.array_equal(expected, got)), f"step {step} picks {picks}")
            st = env.handle.stats()
            self.assertGreater(st["gpu_resolve"]["requests"], 50, "decode must have gone through the GPU path")
            self.assertGreater(st["gpu_resolve"]["waits"], 0, "some steps had misses the GPU waited for")
            self.assertEqual(st["gpu_resolve"]["errors"], 0)
            self.assertEqual(st["gpu_resolve"]["timeouts"], 0)
            self.assertEqual(st["gpu_resolve"]["mismatches"], 0)
            self.assertGreater(st["hits"], 0)
        finally:
            env.close()

    def test_a_token_of_many_layers_in_one_graph(self) -> None:
        """Layers are queued without evaluating in between (what the model does); one eval at the end."""
        env = _Env(slots=8, layers=2)
        try:
            x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            for token in range(20):
                picks = [[(token * 3 + k) % 16 for k in range(4)], [(token * 5 + 2 * k) % 16 for k in range(4)]]
                h, e = x, x
                for layer in range(2):
                    idx = _idx(*picks[layer])
                    h = env.switch(layer)(h, idx)
                    e = _reference_switch(e, idx, env.ref[layer])
                mx.eval(h, e)
                self.assertTrue(bool(mx.array_equal(h, e)), f"token {token}")
            self.assertEqual(env.handle.stats()["gpu_resolve"]["errors"], 0)
        finally:
            env.close()

    def test_ram_pressure_halves_the_pools_and_lets_go_again(self) -> None:
        env = _Env(slots=8)
        try:
            x, idx = mx.random.normal((1, 1, 64), dtype=mx.bfloat16), _idx(1, 5, 9, 13)
            for pressure, slots in ((False, 8), (True, 4), (False, 8)):
                env.state.pressure, env.state.pressure_slots = pressure, 4
                for layer in range(2):
                    expected, got = _reference_switch(x, idx, env.ref[layer]), env.switch(layer)(x, idx)
                    mx.eval(expected, got)
                    self.assertTrue(bool(mx.array_equal(expected, got)))
                self.assertEqual([pool.slots for pool in env.state.pools], [slots, slots])
        finally:
            env.close()

    def test_flag_off_and_env_override(self) -> None:
        env = _Env(gpu=False)
        try:
            self.assertIsNone(env.state.gpu)
            self.assertIsNone(env.handle.stats()["gpu_resolve"])
            self.assertIsNone(env.state.pools[0].slot_map)
        finally:
            env.close()
        os.environ["ENDEAVOR_EXPERT_GPU_RESOLVE"] = "0"
        env = _Env(gpu=True)
        try:
            self.assertIsNone(env.state.gpu, "ENDEAVOR_EXPERT_GPU_RESOLVE=0 wins over the slot flag")
        finally:
            env.close()
        os.environ["ENDEAVOR_EXPERT_GPU_RESOLVE"] = "1"
        env = _Env(gpu=False)
        try:
            self.assertIsNotNone(env.state.gpu, "ENDEAVOR_EXPERT_GPU_RESOLVE=1 wins over the slot flag")
        finally:
            env.close()

    def test_batch_prefill_and_wrong_width_keep_the_cpu_path_and_stay_exact(self) -> None:
        env = _Env(slots=8, layers=1)
        try:
            gpu = env.state.gpu
            sw = env.switch(0)
            before = gpu.requests
            # B=2 decode
            x2 = mx.random.normal((2, 1, 64), dtype=mx.bfloat16)
            i2 = mx.array([[[0, 3, 7, 12]], [[3, 5, 7, 9]]], dtype=mx.uint32)
            e2, g2 = _reference_switch(x2, i2, env.ref[0]), sw(x2, i2)
            # B=1, T=4 (direct multi-token)
            x4 = mx.random.normal((1, 4, 64), dtype=mx.bfloat16)
            i4 = mx.array([[[0, 1, 2, 3], [4, 5, 6, 7], [1, 3, 5, 7], [8, 9, 10, 11]]], dtype=mx.uint32)
            e4, g4 = _reference_switch(x4, i4, env.ref[0]), sw(x4, i4)
            # long prefill (whole stack)
            x20 = mx.random.normal((1, 20, 64), dtype=mx.bfloat16)
            i20 = mx.array([[[(t * 4 + k) % 16 for k in range(4)] for t in range(20)]], dtype=mx.uint32)
            e20, g20 = _reference_switch(x20, i20, env.ref[0]), sw(x20, i20)
            mx.eval(e2, g2, e4, g4, e20, g20)
            self.assertTrue(bool(mx.allclose(e2, g2, atol=1e-3, rtol=1e-3)))
            self.assertTrue(bool(mx.allclose(e4, g4, atol=1e-3, rtol=1e-3)))
            self.assertTrue(bool(mx.allclose(e20, g20, atol=1e-2, rtol=1e-2)))
            self.assertEqual(gpu.requests, before, "none of these shapes may use the GPU path")
        finally:
            env.close()

    def test_paths_alternate_and_slot_map_always_equals_the_pool(self) -> None:
        env = _Env(slots=8, layers=1)
        try:
            sw, pool = env.switch(0), env.state.pools[0]

            def consistent() -> None:
                want = np.full(pool.slot_view.shape, -1, dtype=np.int32)
                for expert, slot in pool.where.items():
                    want[expert] = slot
                self.assertTrue(np.array_equal(pool.slot_view, want), "slot_map drifted from the pool")

            x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            xb = mx.random.normal((2, 1, 64), dtype=mx.bfloat16)
            for step in range(24):
                if step % 3 == 2:   # CPU path (B=2)
                    idx = mx.array([[[step % 16, (step + 1) % 16, (step + 5) % 16, (step + 9) % 16]],
                                    [[(step + 2) % 16, (step + 3) % 16, (step + 7) % 16, (step + 11) % 16]]], dtype=mx.uint32)
                    exp, got = _reference_switch(xb, idx, env.ref[0]), sw(xb, idx)
                else:               # GPU path
                    idx = _idx(*[(step * 2 + k * 3) % 16 for k in range(4)])
                    exp, got = _reference_switch(x, idx, env.ref[0]), sw(x, idx)
                mx.eval(exp, got)
                self.assertTrue(bool(mx.allclose(exp, got, atol=1e-3, rtol=1e-3)), f"step {step}")
                consistent()
            pool.forget([e for e in list(pool.where)[:2]])
            consistent()
            pool.empty()
            consistent()
        finally:
            env.close()

    def test_idle_shrink_and_wake_with_the_gpu_path(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        try:
            snap = Path(tmp.name)
            ref = _write_synthetic_moe_snapshot(snap, num_layers=2, experts=16, hidden=64, inter=64)
            model = _WrapperModel(ref)
            handle = qes.install_expert_streaming(model, snap, slots=8, idle_slots=4, idle_s=3600, gpu_resolve=True)
            state = handle.state
            try:
                x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
                old_idx, new_idx = _idx(0, 1, 2, 3), _idx(8, 9, 10, 11)
                for cycle in range(6):
                    for layer in range(2):
                        sw = model.model.layers[layer].mlp.switch_mlp
                        for idx in (old_idx, new_idx):
                            exp, got = _reference_switch(x, idx, ref[layer]), sw(x, idx)
                            mx.eval(exp, got)
                            self.assertTrue(bool(mx.array_equal(exp, got)), f"cycle {cycle} before idle")
                    self.assertTrue(state.shrink_if_idle(now=state.last_used + 3601))
                    self.assertEqual(state.current_slots, 4)
                    for layer in range(2):
                        pool = state.pools[layer]
                        for expert in range(16):
                            want = pool.where.get(expert, -1)
                            self.assertEqual(int(pool.slot_view[expert]), want, "slot_map after shrink")
                    for layer in range(2):
                        sw = model.model.layers[layer].mlp.switch_mlp
                        exp, got = _reference_switch(x, new_idx, ref[layer]), sw(x, new_idx)
                        mx.eval(exp, got)
                        self.assertTrue(bool(mx.array_equal(exp, got)), f"cycle {cycle} after wake")
                        self.assertEqual(state.current_slots, 8)
                self.assertEqual(handle.stats()["gpu_resolve"]["errors"], 0)
            finally:
                handle.close()
        finally:
            tmp.cleanup()

    def test_an_io_error_is_raised_to_the_caller_and_the_pool_recovers(self) -> None:
        env = _Env(slots=8, layers=1)
        try:
            sw = env.switch(0)
            x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            real = qes.RowReader._fill
            state = {"failed": False}

            def fill(fd, view, offset):
                if not state["failed"]:
                    state["failed"] = True
                    raise IOError("injected short read")
                return real(fd, view, offset)

            idx = _idx(1, 2, 3, 4)
            with mock.patch.object(qes.RowReader, "_fill", staticmethod(fill)):
                # use the python reader path too, so the injected failure surfaces whichever loader is active
                env.state.pools[0].loader = None
                out = sw(x, idx)
                mx.eval(out)                # the kernel was released by the abort: its token is lost, no hang
                with self.assertRaises(RuntimeError) as ctx:
                    sw(x, idx)              # the failure is reported by the next call
                self.assertIn("GPU resolve", str(ctx.exception))
                self.assertIn("injected short read", str(ctx.exception))
            # the half-read experts are not in the pool; the next token is exact again
            for _ in range(2):
                exp, got = _reference_switch(x, idx, env.ref[0]), sw(x, idx)
                mx.eval(exp, got)
                self.assertTrue(bool(mx.array_equal(exp, got)))
            self.assertGreaterEqual(env.handle.stats()["gpu_resolve"]["errors"], 1)
        finally:
            env.close()

    def test_oracle_can_fail_a_wrong_slot_map_changes_the_output(self) -> None:
        """Negative control: the exactness checks above must be able to fail. Point one expert at another expert's slot."""
        env = _Env(slots=8, layers=1)
        try:
            sw, pool = env.switch(0), env.state.pools[0]
            x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            idx = _idx(1, 2, 3, 4)
            mx.eval(sw(x, idx))                       # experts 1..4 are in the pool now (all hits next time)
            exp = _reference_switch(x, idx, env.ref[0])
            good = sw(x, idx)
            mx.eval(exp, good)
            self.assertTrue(bool(mx.array_equal(exp, good)))
            pool.slot_view[1] = pool.slot_view[2]     # the fault
            bad = sw(x, idx)
            mx.eval(bad)
            self.assertFalse(bool(mx.array_equal(exp, bad)), "a corrupted slot map must change the output")
        finally:
            env.close()

    def test_a_silent_worker_times_out_loudly_and_the_path_recovers(self) -> None:
        os.environ["ENDEAVOR_EXPERT_GPU_SPIN"] = "3000"        # ~1-2 ms of spinning, then the kernel gives up
        env = _Env(slots=8, layers=1)
        try:
            gpu, sw = env.state.gpu, env.switch(0)
            self.assertEqual(gpu.spin, 3000)
            x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            idx = _idx(5, 6, 7, 8)
            with mock.patch.object(qes._GpuResolve, "_handle", lambda self, seq: None):   # the host never answers
                mx.eval(sw(x, idx))                            # must return (no hang): the kernel timed out
                with self.assertRaises(RuntimeError) as ctx:
                    sw(x, idx)                                 # reported by the next call
                self.assertIn("gave up waiting", str(ctx.exception))
            self.assertGreaterEqual(gpu.timeouts, 1)
            os.environ.pop("ENDEAVOR_EXPERT_GPU_SPIN")
            gpu.spin = qes._gpu_spin_bound()
            gpu._consts["spin"] = mx.array([gpu.spin], dtype=mx.uint32)
            for _ in range(3):                                 # the worker answers again: exact output
                exp, got = _reference_switch(x, idx, env.ref[0]), sw(x, idx)
                mx.eval(exp, got)
                self.assertTrue(bool(mx.array_equal(exp, got)))
        finally:
            os.environ.pop("ENDEAVOR_EXPERT_GPU_SPIN", None)
            env.close()

    def test_close_restores_the_interpreter_switch_interval(self) -> None:
        before = sys.getswitchinterval()
        env = _Env(slots=8, layers=1)
        try:
            sw = env.switch(0)
            x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            mx.eval(sw(x, _idx(1, 2, 3, 4)))                   # starts the worker
            self.assertLessEqual(sys.getswitchinterval(), 2e-4 + 1e-9)
        finally:
            env.close()
        self.assertAlmostEqual(sys.getswitchinterval(), before, places=9)

    def _check_pool_invariant(self, env) -> None:
        for pool in env.state.pools:
            with pool.lock:
                expect = np.full(len(pool.slot_view), -1, dtype=np.int32)
                for expert, slot in pool.where.items():
                    expect[expert] = slot
                self.assertTrue(bool((pool.slot_view == expect).all()), "slot_map must equal where (pending stays invisible)")
                self.assertEqual(len(set(pool.where.values()) | set(pool.pending.values())) + len(pool.free),
                                 pool.slots, "every slot is resident, pending or free exactly once")

    def test_a_read_ahead_expert_is_invisible_until_published_then_exact(self) -> None:
        env = _Env(slots=8, layers=1)
        try:
            pool = env.state.pools[0]
            self.assertEqual(pool.prefetch_begin([3, 5, 3, 99]), 2, "duplicates and out-of-range ids are skipped")
            self.assertEqual((int(pool.slot_view[3]), int(pool.slot_view[5])), (-1, -1))
            self.assertEqual(sorted(pool.pending), [3, 5])
            self.assertEqual(pool.publish_pending(), 2)
            self.assertTrue(int(pool.slot_view[3]) >= 0 and int(pool.slot_view[5]) >= 0)
            x = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
            idx = _idx(3, 5, 7, 9)
            exp, got = _reference_switch(x, idx, env.ref[0]), env.switch(0)(x, idx)
            mx.eval(exp, got)
            self.assertTrue(bool(mx.array_equal(exp, got)))
            pool.prefetch_begin([1, 2])                 # a normal placement publishes what is pending first
            pool.place(4, set())
            self.assertEqual(pool.pending, {})
            self._check_pool_invariant(env)
            pool.prefetch_begin([10])
            pool.resize(4)                              # a resize drops reads that were never published
            self.assertEqual(pool.pending, {})
            self._check_pool_invariant(env)
        finally:
            env.close()


class PrefillReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.snap = Path(self.tmp.name)
        self.ref = _write_synthetic_moe_snapshot(self.snap, num_layers=LAYERS, experts=EXPERTS)

    def _model(self, slots: int, native: bool = True, **kw):
        model = _WrapperModel(self.ref)
        for layer in model.model.layers:
            layer.mlp.top_k = K
            layer.mlp.gate = nn.Linear(64, EXPERTS, bias=False)
        handle = qes.install_expert_streaming(model, self.snap, slots=slots, use_native=native, prefill_reuse=True, **kw)
        self.addCleanup(handle.close)
        return model.model.layers, handle

    def _pass(self, layers, tokens: int, experts, batch: int = 1, seed: int = 0) -> None:
        """One forward pass through every layer; each output must equal the reference, computed with all experts in RAM."""
        rng = np.random.default_rng(seed)
        for i, layer in enumerate(layers):
            x = mx.array(rng.normal(size=(batch, tokens, 64)).astype(np.float32)).astype(mx.bfloat16)
            idx = mx.array(np.stack([[rng.choice(experts, K, replace=False) for _ in range(tokens)] for _ in range(batch)]).astype(np.uint32))
            want, got = _reference_switch(x, idx, self.ref[i]), layer.mlp.switch_mlp(x, idx)
            mx.eval(want, got)
            self.assertEqual(got.shape, want.shape)
            self.assertTrue(bool(mx.allclose(want, got, atol=1e-2, rtol=1e-2)), f"layer {i} tokens {tokens}")

    def test_outputs_match_for_every_chunk_shape_and_reader(self) -> None:
        for native in (True, False):
            for gpu in (True, False):
                layers, handle = self._model(8, native, gpu_resolve=gpu)
                for seed, (tokens, ids, batch) in enumerate([(4, 6, 1), (20, 16, 1), (1, 16, 1), (30, 7, 1), (20, 16, 2), (1, 16, 1),
                                                             (12, 16, 1), (1, 16, 3), (20, 16, 1)]):
                    self._pass(layers, tokens, np.arange(ids), batch, seed)
                self.assertEqual(handle.stats()["misses"] > 0, True)
                for pool in handle.state.pools:
                    self.assertEqual(len(pool.where) + len(pool.free) + len(pool.pending), pool.slots)
                    self.assertTrue(all(pool.slot_view is None or pool.slot_view[e] == s for e, s in pool.where.items()))

    def test_a_repeated_chunk_that_fits_reads_nothing(self) -> None:
        layers, handle = self._model(EXPERTS)
        self._pass(layers, 20, np.arange(12))
        before = handle.stats()["misses"]
        self._pass(layers, 20, np.arange(12), seed=1)
        self._pass(layers, 1, np.arange(12), seed=2)
        self.assertEqual(handle.stats()["misses"], before)

    def test_decode_after_a_wide_chunk_starts_warm(self) -> None:
        layers, handle = self._model(8)
        self._pass(layers, 40, np.arange(16))
        for pool in handle.state.pools:
            self.assertEqual(len(pool.where), 8)

    def test_failed_read_is_not_served_later(self) -> None:
        for slots in (EXPERTS, 8):
            layers, _ = self._model(slots, native=False)
            with ExpertStreamTests._failing_fill_once(self):
                with self.assertRaises(IOError):
                    self._pass(layers[:1], 20, np.arange(16))
            self._pass(layers, 20, np.arange(16))

    def test_idle_release_then_reuse(self) -> None:
        layers, handle = self._model(8, idle_slots=4, idle_s=60)
        self._pass(layers, 20, np.arange(16))
        self.assertTrue(handle.state.shrink_if_idle(now=handle.state.last_used + 61))
        self.assertIsNone(handle.state.stacks.sets)
        self._pass(layers, 20, np.arange(16), seed=3)
        self._pass(layers, 1, np.arange(16), seed=4)

    def test_uneven_pools_that_shrink_during_a_long_prompt(self) -> None:
        for native in (True, False):
            layers, handle = self._model(8, native, slot_profile=[12, 8, 4], prefill_slots=4, prefill_min_tokens=60, gpu_resolve=True)
            sizes = lambda: [p.slots for p in handle.state.pools]
            for turn in range(2):
                for chunk in range(3):                              # 30 + 30 reaches the limit: the pools shrink mid-prompt
                    self._pass(layers, 30, np.arange(16), seed=10 * turn + chunk)
                self.assertEqual(sizes(), [6, 4, 4])
                self._pass(layers, 1, np.arange(16), seed=50 + turn)  # the first decoded token grows them back
                self.assertEqual(sizes(), [12, 8, 4])
                self._pass(layers, 5, np.arange(3, 9), seed=60 + turn)  # a short follow-up
            for pool in handle.state.pools:
                self.assertEqual(len(pool.where) + len(pool.free) + len(pool.pending), pool.slots)
                self.assertTrue(all(pool.slot_view[e] == s for e, s in pool.where.items()))


if __name__ == "__main__":
    unittest.main()
