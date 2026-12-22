"""Qwen4 decode without the whole-KV copy: real upstream layer and cache, no model. Needs mlx-vlm 0.8.4:
    <mlx-vlm 0.8.4 env>/bin/python -I tests/test_qwen4_qsa_zero_copy.py   (skipped by pytest in other envs)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import mlx_vlm.models.qwen4_exp.qsa_kernel  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"needs mlx-vlm 0.8.4 ({exc})")
import mlx.core as mx  # noqa: E402
import qwen4_qsa_zero_copy_patch as patch  # noqa: E402
from mlx_vlm.models.qwen4_exp import language as L, qsa_kernel as Q  # noqa: E402
from mlx_vlm.models.qwen4_moe_text.config import TextConfig  # noqa: E402

UPSTREAM = L.dispatch_qsa_attention
assert patch.apply()
FORWARD = L._QWEN4_BATCH_INVARIANT_FORWARD
START = 2300          # sparse from 2,052 tokens on; decoding from here also crosses the buffer growth at 2,304


def layer():
    mx.random.seed(3)
    att = L.Qwen4ExpAttention(TextConfig.from_dict({
        "model_type": "qwen4_moe_text", "hidden_size": 256, "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 32,
        "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 32, "indexer_n_heads": 4,
        "indexer_kv_heads": 1, "num_hidden_layers": 4,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.5,
                            "mrope_section": [3, 3, 2], "mrope_interleaved": True}}))
    att.set_dtype(mx.bfloat16)
    return att


ATT = layer()


def prefilled(pads=(0,)):
    cache, batch = L.BatchQSAKVCache(list(pads)), len(pads)
    mx.random.seed(5)
    x = mx.random.normal((batch, START, 256)).astype(mx.bfloat16)
    pos = mx.broadcast_to(mx.arange(START)[None], (batch, START))
    mx.eval(ATT(x, mask="causal" if not any(pads) else cache.make_mask(START), cache=cache, position_ids=pos))
    return cache


def decode(enabled, steps=12, width=1, pads=(0,), spoil=False):
    patch.ENABLED = enabled
    patch.stats.update(zero_copy=0, fallback=0)
    cache, outs = prefilled(pads), []
    mx.random.seed(11)
    for i in range(steps):
        x = mx.random.normal((len(pads), width, 256)).astype(mx.bfloat16)
        if spoil and cache.kv_cache.keys.shape[2] > cache.kv_cache._idx + width:   # garbage behind the real length
            cache.kv_cache.keys[..., cache.kv_cache._idx + width:, :] = 900.0
            cache.kv_cache.values[..., cache.kv_cache._idx + width:, :] = 900.0
        pos = mx.broadcast_to(mx.arange(START + i * width, START + (i + 1) * width)[None], (len(pads), width))
        outs.append(FORWARD._qsa_attention(ATT, x, cache, pos, None))
        mx.eval(outs[-1])
    return mx.concatenate(outs, axis=1), dict(patch.stats)


class ZeroCopy(unittest.TestCase):
    def tearDown(self):
        patch.ENABLED = True

    def test_decode_is_bit_identical_across_buffer_growth(self):
        base, off = decode(False)
        fast, on = decode(True)
        self.assertEqual((off["zero_copy"], on), (0, {"zero_copy": 12, "fallback": 0}))
        self.assertTrue(bool(mx.array_equal(base, fast)))
        self.assertGreater(float(mx.abs(base).max()), 0)

    def test_unused_space_behind_the_conversation_is_never_read(self):
        self.assertTrue(bool(mx.array_equal(decode(False)[0], decode(True, spoil=True)[0])))

    def test_negative_control_a_too_large_end_does_read_the_garbage(self):
        cache = prefilled()
        kv, n = cache.kv_cache, START
        kv.keys[..., n:, :] = 900.0
        kv.values[..., n:, :] = 900.0
        q = mx.ones((1, 8, 1, 32), dtype=mx.bfloat16)
        blocks = mx.arange(512, dtype=mx.int32)[None, None]
        run = lambda end: Q.qsa_sparse_attention(q, kv.keys, kv.values, blocks, mx.array([[end]], dtype=mx.int32), scale=0.1,
                                                 block_size=4, allow_sparse_decode=True)
        self.assertLess(float(mx.abs(run(n)).max()), 100)
        self.assertGreater(float(mx.abs(run(n + 2)).max()), 100)

    def test_the_kernel_gets_the_cache_buffer_itself(self):
        seen, real = [], Q.qsa_sparse_attention
        try:
            Q.qsa_sparse_attention = lambda q, k, v, *a, **kw: (
                seen.append((k.shape[2], v.shape[2])) if q.shape[2] == 1 else None, real(q, k, v, *a, **kw))[1]
            decode(True, steps=1)
            decode(False, steps=1)
        finally:
            Q.qsa_sparse_attention = real
        self.assertEqual(len(seen), 2)
        self.assertGreater(min(seen[0]), START + 1)               # patched: the pre-allocated buffer
        self.assertEqual(seen[1], (START + 1, START + 1))         # upstream: the slice it then has to copy

    def test_other_shapes_keep_the_upstream_path(self):
        for kw in ({"width": 2, "steps": 3}, {"pads": (0, 0), "steps": 2}):
            base, _ = decode(False, **kw)
            same, stats = decode(True, **kw)
            self.assertEqual(stats["zero_copy"], 0, kw)
            self.assertTrue(bool(mx.array_equal(base, same)), kw)

    def test_disagreeing_lengths_and_padding_are_refused(self):
        cache = prefilled()
        kv = cache.kv_cache
        views = kv.keys[..., :START, :], kv.values[..., :START, :]
        self.assertIsNotNone(patch._whole_buffers(cache, *views))
        cache.index_offset -= 1
        self.assertIsNone(patch._whole_buffers(cache, *views))
        cache.index_offset += 1
        self.assertIsNone(patch._whole_buffers(cache, views[0][..., 1:, :], views[1][..., 1:, :]))
        kv._right_padding = mx.array([1])
        self.assertIsNone(patch._whole_buffers(cache, *views))
        self.assertIsNone(patch._whole_buffers(None, *views))

    def test_short_conversations_never_see_the_whole_buffer(self):
        seen, real = [], Q.scaled_dot_product_attention
        try:
            Q.scaled_dot_product_attention = lambda q, k, v, **kw: (seen.append(k.shape[2]), real(q, k, v, **kw))[1]
            cache = prefilled()
            kv = cache.kv_cache
            k, v = kv.keys[..., :START, :], kv.values[..., :START, :]
            L.dispatch_qsa_attention(mx.ones((1, 8, 1, 32), dtype=mx.bfloat16), k, v, mx.zeros((1, 1, 512), dtype=mx.int32),
                                     mx.array([[START]]), cache=cache, scale=0.1, block_size=4, causal=True, mask=None,
                                     mask_factory=lambda: None, allow_sparse_decode=False)      # the dense plan
        finally:
            Q.scaled_dot_product_attention = real
        self.assertEqual(seen, [START])

    def test_install_is_idempotent_and_keeps_upstream(self):
        now = L.dispatch_qsa_attention
        self.assertTrue(patch.apply())
        self.assertIs(L.dispatch_qsa_attention, now)
        self.assertIs(now._endeavor_original, UPSTREAM)


if __name__ == "__main__":
    unittest.main()
