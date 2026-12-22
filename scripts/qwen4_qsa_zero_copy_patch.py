"""Qwen4 decode without copying the whole KV cache for every token (mlx-vlm 0.8.4, ``qwen4_exp``).

Qwen Sparse Attention reads ~2,048 selected positions, but ``qsa_sparse_attention`` first runs ``mx.contiguous`` on keys and
values. The cache hands out ``buffer[..., :length, :]`` of a larger pre-allocated buffer, which is not contiguous, so each of
the 10 full-attention layers copied the entire conversation for every decoded token (~2.6 GB per token at 128k: 16 tok/s
instead of 35). This patch gives the same kernel the whole buffer, which is already contiguous. ``query_ends`` bounds every
read to the real length, so the result is bit-identical (tests/test_qwen4_qsa_zero_copy.py).

Only single-token, single-row decode on an unpadded ``BatchQSAKVCache`` whose lengths agree takes this path; everything else
goes to upstream unchanged. ``ENDEAVOR_QSA_ZERO_COPY=0`` turns it off (A/B).
"""
from __future__ import annotations

import os

ENABLED = True
stats = {"zero_copy": 0, "fallback": 0}


def _whole_buffers(cache, keys, values):
    """The cache's full K/V buffers when ``keys``/``values`` are exactly their first ``_idx`` positions, else None."""
    from mlx_vlm.models.cache import BatchKVCache
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache

    if type(cache) is not BatchQSAKVCache or type(cache.kv_cache) is not BatchKVCache:
        return None
    kv = cache.kv_cache
    length = int(kv._idx)
    if kv.keys is None or kv._right_padding is not None or cache.index_offset != length:
        return None
    for buffer, view in ((kv.keys, keys), (kv.values, values)):
        if view.shape[0] != 1 or view.shape[2] != length or buffer.shape[2] < length or buffer.dtype != view.dtype \
                or buffer.shape[:2] != view.shape[:2] or buffer.shape[3] != view.shape[3]:
            return None
    return kv.keys, kv.values


def apply() -> bool:
    try:
        from mlx_vlm.models.qwen4_exp import language, qsa_kernel

        original = language.dispatch_qsa_attention
        select, sparse = qsa_kernel.select_qsa_execution_plan, qsa_kernel.QSAExecutionPlan.INDEXED_SPARSE_PREFILL
        language.BatchQSAKVCache
    except (ImportError, AttributeError) as exc:
        print(f"endeavor_qsa_zero_copy: unavailable ({type(exc).__name__}: {exc})", flush=True)
        return False
    if getattr(original, "_endeavor_zero_copy", False):
        return True
    global ENABLED
    ENABLED = os.environ.get("ENDEAVOR_QSA_ZERO_COPY", "1").strip() != "0"

    def dispatch(queries, keys, values, block_indices, query_ends, *, cache, block_size, causal,
                 allow_sparse_decode=False, **kwargs):
        # The dense plans would attend past the real length: swap the buffers in only for the indexed kernel.
        if ENABLED and queries.shape[2] == 1 and select(
                queries, keys, values, block_indices, query_ends, block_size=block_size, causal=causal,
                allow_sparse_decode=allow_sparse_decode) is sparse:
            whole = _whole_buffers(cache, keys, values)
            if whole is not None:
                keys, values = whole
                stats["zero_copy"] += 1
            elif isinstance(cache, language.BatchQSAKVCache):  # else: a prompt's last token, one copy per request is fine
                if not stats["fallback"]:
                    print("endeavor_qsa_zero_copy: a decode step fell back to the copying path (slow on long "
                          f"conversations): cache={type(cache).__name__} batch={queries.shape[0]}", flush=True)
                stats["fallback"] += 1
        return original(queries, keys, values, block_indices, query_ends, cache=cache, block_size=block_size,
                        causal=causal, allow_sparse_decode=allow_sparse_decode, **kwargs)

    dispatch._endeavor_zero_copy = True
    dispatch._endeavor_original = original
    language.dispatch_qsa_attention = dispatch
    print(f"endeavor_qsa_zero_copy: {'enabled' if ENABLED else 'installed, OFF by ENDEAVOR_QSA_ZERO_COPY'}", flush=True)
    return True
