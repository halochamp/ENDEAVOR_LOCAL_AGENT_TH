"""Eliminate per-token O(L) KV/SSM cache copies on single-row Qwen3.5 APC hits.

In mlx-vlm 0.7.x, ``BatchGenerator`` wraps an APC-restored prompt cache in
``BatchKVCache`` even when ``batch_size == 1`` and ``left_padding == [0]``.
``Qwen3_5Model.__call__`` then takes its ``_is_single_row_batch_cache`` branch
on *every* decode step:

1. ``BatchKVCache.extract(0)`` copies the full KV buffer and trims its 256-token
   headroom back to exact ``_idx``.
2. ``KVCache.update_and_fetch`` immediately hits capacity and allocates +
   concatenates a fresh ``L + 256`` copy.
3. ``BatchKVCache.merge([row_cache])`` allocates a new zeroed buffer and copies
   the full KV cache a third time (trimming headroom back to 0 for the next
   token), while ``ArraysCache.merge`` also copies all 24 SSM state layers.

At 32k context on Qwen3.5-9B that burns ~3.2 GB/token (~24 ms/token wasted,
cutting decode speed from ~35.5 tok/s to ~21.5 tok/s and bloating ``mlx_cache``
by 4-10 GB).

This runtime patch intercepts only the exact zero-padding, single-row
``BatchKVCache`` + ``ArraysCache`` case: it moves (zero-copy, refcount=1) each
``BatchKVCache`` buffer into a temporary ``KVCache`` shell for the native
single-row forward pass and moves the updated buffer (with its 256-token
headroom preserved) back afterward. Any padded, quantized, multi-row, or
non-standard cache falls through to the unmodified upstream implementation.
"""
from __future__ import annotations

from typing import Any

_PATCH_MARKER = "_endeavor_qwen35_single_row_cache_patch"


def _is_zero_pad_single_row_batch_kv(entry: Any, batch_kv_cls: type, mx: Any) -> bool:
    if type(entry) is not batch_kv_cls:
        return False
    if getattr(entry, "_right_padding", None) is not None:
        return False
    lp = getattr(entry, "left_padding", None)
    offset = getattr(entry, "offset", None)
    idx = int(getattr(entry, "_idx", -1))
    if idx < 0:
        return False
    keys = getattr(entry, "keys", None)
    values = getattr(entry, "values", None)
    if (keys is None) != (values is None):
        return False
    if keys is not None and (keys.shape[0] != 1 or keys.shape[2] < idx):
        return False
    if values is not None and (values.shape[0] != 1 or values.shape[2] < idx):
        return False

    # Fast steady-state path: avoid .item() GPU pipeline sync when left_padding,
    # offset, and _idx are the exact verified objects written by our last step.
    # Any BatchKVCache mutation (prepare/finalize/trim/filter/extend/state/
    # update_and_fetch) binds new mx.array objects and/or changes _idx, which
    # invalidates this tuple and forces a full value re-check below.
    verified = getattr(entry, "_endeavor_verified_zero_pad", None)
    if (
        verified is not None
        and verified[0] is lp
        and verified[1] is offset
        and verified[2] == idx
    ):
        return True

    if not (isinstance(lp, mx.array) and lp.ndim > 0 and lp.size == 1):
        return False
    if not (isinstance(offset, mx.array) and offset.ndim > 0 and offset.size == 1):
        return False
    if int(lp.item()) != 0:
        return False
    if int(offset.item()) != idx:
        return False
    return True


def _is_zero_pad_single_row_arrays(entry: Any, arrays_cls: type, mx: Any) -> bool:
    if type(entry) is not arrays_cls:
        return False
    lp = getattr(entry, "left_padding", None)
    if lp is not None:
        if not (isinstance(lp, mx.array) and lp.ndim > 0 and lp.size == 1):
            return False
        if int(lp.item()) != 0:
            return False
    lengths = getattr(entry, "lengths", None)
    if lengths is not None:
        if not (isinstance(lengths, mx.array) and lengths.ndim > 0 and lengths.size == 1):
            return False
    for state in getattr(entry, "cache", ()):
        if state is not None and getattr(state, "shape", (0,))[0] != 1:
            return False
    return True


def _can_zero_copy_single_row(
    model_self: Any,
    inputs: Any,
    inputs_embeds: Any,
    cache: Any,
    hidden_sink: Any,
    batch_kv_cls: type,
    arrays_cls: type,
    mx: Any,
) -> bool:
    if cache is None or hidden_sink is not None:
        return False
    batch_tensor = inputs_embeds if inputs_embeds is not None else inputs
    if batch_tensor is None or batch_tensor.ndim < 1 or int(batch_tensor.shape[0]) != 1:
        return False
    fa_idx = getattr(model_self, "fa_idx", None)
    if fa_idx is None or not (0 <= fa_idx < len(cache)):
        return False
    if not _is_zero_pad_single_row_batch_kv(cache[fa_idx], batch_kv_cls, mx):
        return False
    for entry in cache:
        if entry is None:
            continue
        if _is_zero_pad_single_row_batch_kv(entry, batch_kv_cls, mx):
            continue
        if _is_zero_pad_single_row_arrays(entry, arrays_cls, mx):
            continue
        return False
    return True


def apply() -> bool:
    """Install the idempotent zero-copy single-row BatchKVCache patch on Qwen3_5Model."""
    try:
        import mlx.core as mx
        from mlx_vlm.models.cache import ArraysCache, BatchKVCache, KVCache
        from mlx_vlm.models.qwen3_5 import language as qwen35_lang
    except Exception as exc:
        print(
            f"endeavor_qwen35_cache_patch: unavailable ({type(exc).__name__}: {exc})",
            flush=True,
        )
        return False

    model_cls = getattr(qwen35_lang, "Qwen3_5Model", None)
    if model_cls is None or not hasattr(model_cls, "__call__"):
        print("endeavor_qwen35_cache_patch: Qwen3_5Model.__call__ not found", flush=True)
        return False

    current = model_cls.__call__
    if getattr(current, _PATCH_MARKER, False):
        return True

    original = current
    zero_lp = mx.array([0])
    mx.eval(zero_lp)

    def patched_call(
        self,
        inputs: mx.array,
        inputs_embeds=None,
        mask=None,
        cache=None,
        position_ids=None,
        capture_layer_ids=None,
        hidden_sink=None,
    ):
        if not _can_zero_copy_single_row(
            self,
            inputs,
            inputs_embeds,
            cache,
            hidden_sink,
            BatchKVCache,
            ArraysCache,
            mx,
        ):
            return original(
                self,
                inputs,
                inputs_embeds=inputs_embeds,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                capture_layer_ids=capture_layer_ids,
                hidden_sink=hidden_sink,
            )

        row_cache = []
        moved_kv: list[tuple[Any, Any]] = []
        saved_arrays_lp: list[tuple[Any, Any]] = []
        for entry in cache:
            if type(entry) is BatchKVCache:
                kv = KVCache()
                kv.keys = entry.keys
                kv.values = entry.values
                kv.offset = int(entry._idx)
                # Release BatchKVCache references before forward so MLX keeps
                # refcount == 1 and mutates the pre-allocated KV buffer in-place.
                entry.keys = None
                entry.values = None
                moved_kv.append((entry, kv))
                row_cache.append(kv)
            elif type(entry) is ArraysCache:
                if entry.left_padding is not None:
                    saved_arrays_lp.append((entry, entry.left_padding))
                    entry.left_padding = None
                row_cache.append(entry)
            else:
                row_cache.append(entry)

        try:
            return original(
                self,
                inputs,
                inputs_embeds=inputs_embeds,
                mask=mask,
                cache=row_cache,
                position_ids=position_ids,
                capture_layer_ids=capture_layer_ids,
                hidden_sink=hidden_sink,
            )
        finally:
            for batch_entry, kv in moved_kv:
                batch_entry.keys = kv.keys
                batch_entry.values = kv.values
                new_offset = int(kv.offset)
                new_offset_arr = mx.array([new_offset])
                batch_entry._idx = new_offset
                batch_entry.offset = new_offset_arr
                batch_entry.left_padding = zero_lp
                batch_entry._endeavor_verified_zero_pad = (
                    zero_lp,
                    new_offset_arr,
                    new_offset,
                )
                kv.keys = None
                kv.values = None
            for arr_entry, old_lp in saved_arrays_lp:
                if arr_entry.empty():
                    arr_entry.left_padding = old_lp

    setattr(patched_call, _PATCH_MARKER, True)
    setattr(patched_call, "_endeavor_original", original)
    model_cls.__call__ = patched_call
    print(
        "endeavor_qwen35_cache_patch: zero-copy single-row BatchKVCache/ArraysCache enabled on Qwen3_5Model",
        flush=True,
    )
    return True
