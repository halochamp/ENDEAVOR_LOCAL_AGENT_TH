"""Selective SSD expert streaming for MoE models (Qwen4-35B-A3B, Qwen3.6 35B Uncensored) on mlx-vlm.

Adapted from AiiStream Q4 (https://github.com/apirathaiya/aiistream-q4, Apache-2.0) by
apirathaiya, used by Agent TH's ``scripts/vlm_slot_launch.py`` (``qwen4_thai_head.py`` Thai
output-head repair, external PLE tables, lazy vision drop).

Agent TH runs the CPU path only (the normal lane): the GPU-side expert resolve and its
read-ahead from the original port were left out.

How it cuts resident RAM from ~18.4 GiB down to ~4 GiB:
- Each of the 40 MoE layers has 256 routed experts (~17.5 GiB total), but every generated token
  routes to only Top-8 experts.
- ``install_expert_streaming`` replaces every ``layer.mlp.switch_mlp`` BEFORE ``eval_resident``
  so the 17.5 GiB of routed experts are never evaluated into MLX memory.
- Decode (1 token) keeps a fixed LRU slot pool (default 32 slots/layer ≈ ~2.3 GiB) in
  GPU-visible memory and loads missing experts directly into place via native ``pread``
  worker threads (``qwen4_qio.c``; falls back to Python ``os.preadv`` if clang is unavailable).
- Long prefill (chunk >= block-kernel threshold) pipelines whole-stack reads into two rotating
  buffers (layer L+1 loads while layer L computes).
- Output stays mathematically identical to stock ``SwitchGLU`` (Top-8 exact, no retraining).
"""
from __future__ import annotations

import ctypes as C
import json
import os
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

TENSORS = tuple(
    f"{proj}.{kind}"
    for proj in ("gate_proj", "up_proj", "down_proj")
    for kind in ("weight", "scales", "biases")
)
_DTYPES = {"U32": np.uint32, "BF16": np.uint16, "F32": np.float32, "F16": np.float16}
_PIECE_BYTES = 8 << 20  # 8 MiB chunks for whole-stack prefill reads
_HERE = Path(__file__).resolve().parent
_QIO_SOURCE = _HERE / "qwen4_qio.c"
_QIO_LIB = Path(tempfile.gettempdir()) / f"endeavor_qwen4_qio_{os.getuid()}.dylib"
_native_libs: tuple[Any, Any] | None = None
_native_failed = False


def _gather_sort(x: mx.array, indices: mx.array):
    """Same sort helper as mlx_lm.layers.moe._gather_sort (kept local to avoid hard mlx_lm import in tests)."""
    try:
        from mlx_lm.layers.moe import _gather_sort as _gs
        return _gs(x, indices)
    except Exception:
        m = indices.shape[-1]
        indices = indices.flatten()
        order = mx.argsort(indices)
        inv_order = mx.argsort(order)
        return x.flatten(0, -3)[order // m], indices[order], inv_order


def _scatter_unsort(x: mx.array, inv_order: mx.array, shape: tuple[int, ...]):
    try:
        from mlx_lm.layers.moe import _scatter_unsort as _su
        return _su(x, inv_order, shape)
    except Exception:
        x = x[inv_order]
        return mx.unflatten(x, 0, shape)


def _load_native_qio() -> tuple[Any, Any] | None:
    """Compile and load qwen4_qio.c on first use; return None to fall back to Python preadv."""
    global _native_libs, _native_failed
    if _native_libs is not None:
        return _native_libs
    if _native_failed or not _QIO_SOURCE.exists():
        return None
    try:
        if not _QIO_LIB.exists() or _QIO_LIB.stat().st_mtime < _QIO_SOURCE.stat().st_mtime:
            fresh = _QIO_LIB.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run(
                ["clang", "-O2", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
                 "-o", str(fresh), str(_QIO_SOURCE)],
                check=True, capture_output=True,
            )
            os.replace(fresh, _QIO_LIB)
        quick, blocking = C.PyDLL(str(_QIO_LIB)), C.CDLL(str(_QIO_LIB))
        quick.qio_start.argtypes = [C.c_int]
        quick.qio_group.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        quick.qio_rebase.argtypes = [C.c_int, C.c_void_p]
        quick.qio_load.argtypes = [C.c_int, C.c_int, C.c_int]
        quick.qio_load.restype = C.c_void_p
        blocking.qio_wait.argtypes = [C.c_void_p]
        _native_libs = (quick, blocking)
        return _native_libs
    except Exception:
        _native_failed = True
        return None


def _io_threads() -> int:
    try:
        return max(1, min(32, int(os.environ.get("ENDEAVOR_QWEN4_IO_THREADS", "8"))))
    except ValueError:
        return 8


class _NativeJob:
    __slots__ = ("handle", "keep", "_wait")

    def __init__(self, handle: Any, keep: Any, wait_fn: Any):
        self.handle = handle
        self.keep = keep
        self._wait = wait_fn

    def result(self) -> None:
        if self.handle is None:
            return
        handle, self.handle = self.handle, None
        error = self._wait(handle)
        if error:
            raise IOError(f"native pread failed: {os.strerror(error)}")


class _NativeLoader:
    def __init__(self, buffers: "_Buffers", metas: list[tuple]):
        libs = _load_native_qio()
        if libs is None:
            raise RuntimeError("native qio unavailable")
        quick, blocking = libs
        if quick.qio_start(_io_threads()):
            raise RuntimeError("could not start native pread workers")
        n = len(metas)
        fd = (C.c_int * n)(*[m[0] for m in metas])
        base = (C.c_uint64 * n)(*[raw.ctypes.data for raw in buffers.raw])
        start = (C.c_int64 * n)(*[m[1] for m in metas])
        per = (C.c_int64 * n)(*buffers.per)
        self.group = quick.qio_group(n, fd, base, start, per)
        if self.group < 0:
            raise RuntimeError("qio group table full")
        self.buffers = buffers
        self.slots = buffers.shapes[0][0]
        self.experts = metas[0][4][0]
        self.bytes_per_expert = sum(buffers.per)
        self._load = quick.qio_load
        self._wait = blocking.qio_wait
        self._rebase = quick.qio_rebase

    def rebase(self, buffers: "_Buffers") -> None:
        """Re-point this layer's existing native group at resized buffers (no new group: the table never frees)."""
        n = len(buffers.raw)
        base = (C.c_uint64 * n)(*[raw.ctypes.data for raw in buffers.raw])
        if self._rebase(self.group, base):
            raise RuntimeError("qio_rebase failed")
        self.buffers = buffers
        self.slots = buffers.shapes[0][0]

    def load(self, slot: int, expert: int) -> _NativeJob:
        if not (0 <= slot < self.slots and 0 <= expert < self.experts):
            raise IndexError(f"slot {slot} / expert {expert} out of range")
        handle = self._load(self.group, slot, expert)
        if not handle:
            raise MemoryError("native load not queued")
        return _NativeJob(handle, self.buffers.buffers, self._wait)


class RowReader:
    """pread selected rows (axis 0) of tensors directly from safetensors shards."""

    def __init__(self, snapshot: str | os.PathLike[str], workers: int | None = None):
        self.snapshot = Path(snapshot)
        self.fds: list[int] = []
        self.meta: dict[str, tuple[int, int, int, str, tuple[int, ...]]] = {}
        for path in sorted(self.snapshot.glob("*.safetensors")):
            with path.open("rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                header = json.loads(fh.read(n))
            header.pop("__metadata__", None)
            fd = os.open(path, os.O_RDONLY)
            self.fds.append(fd)
            for key, m in header.items():
                self.meta[key] = (
                    fd,
                    8 + n + m["data_offsets"][0],
                    m["data_offsets"][1] - m["data_offsets"][0],
                    m["dtype"],
                    tuple(m["shape"]),
                )
        self.pool = ThreadPoolExecutor(workers or _io_threads())
        self.bytes = 0
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.pool.shutdown(wait=True)
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()

    @staticmethod
    def _fill(fd: int, view: memoryview, offset: int) -> None:
        got = 0
        while got < len(view):
            n = os.preadv(fd, [view[got:]], offset + got)
            if n <= 0:
                raise IOError(f"short preadv at {offset + got}")
            got += n

    @staticmethod
    def wait(jobs: list[Any]) -> None:
        """Wait for EVERY job, then raise the first error: a failed read must never leave sibling reads still
        writing into a buffer that the caller is about to reuse or hand back."""
        first: BaseException | None = None
        for job in jobs:
            try:
                job.result()
            except BaseException as exc:  # noqa: BLE001 - re-raised below after all jobs settled
                if first is None:
                    first = exc
        if first is not None:
            raise first

    def read(self, requests: list[tuple[str, list[int]]]) -> list[mx.array]:
        buffers, jobs = [], []
        for key, ids in requests:
            fd, start, nbytes, dtype, shape = self.meta[key]
            per = nbytes // shape[0]
            buf = np.empty((len(ids), per), dtype=np.uint8)
            for i, row in enumerate(ids):
                if not 0 <= row < shape[0]:
                    raise IndexError(f"row {row} outside {key} {shape}")
                jobs.append(self.pool.submit(self._fill, fd, memoryview(buf[i]), start + row * per))
            buffers.append((buf, dtype, (len(ids),) + shape[1:]))
            self.bytes += per * len(ids)
        self.wait(jobs)
        arrays = []
        for buf, dtype, shape in buffers:
            arr = mx.array(buf.view(_DTYPES[dtype]).reshape(shape))
            arrays.append(arr.view(mx.bfloat16) if dtype == "BF16" else arr)
        return arrays


class _Buffers:
    """``slots`` experts of all 9 SwitchGLU tensors in MLX memory, written via numpy views."""

    def __init__(self, reader: RowReader, prefix: str, slots: int):
        self.buffers: list[mx.array] = []
        self.raw: list[np.ndarray] = []
        self.shapes: list[tuple[int, ...]] = []
        self.dtypes: list[Any] = []
        self.per: list[int] = []
        for name in TENSORS:
            _, _, nbytes, dtype, shape = reader.meta[prefix + name]
            per = nbytes // shape[0]
            buf = mx.zeros((slots * per,), dtype=mx.uint8)
            mx.eval(buf)
            raw = np.asarray(buf)
            if not raw.flags.writeable or raw.ctypes.data != np.asarray(buf).ctypes.data:
                raise RuntimeError("numpy view does not share the MLX buffer")
            self.buffers.append(buf)
            self.raw.append(raw)
            self.shapes.append((slots,) + shape[1:])
            self.dtypes.append(mx.bfloat16 if dtype == "BF16" else mx.uint32)
            self.per.append(per)
        self.loading: dict[int, list[Any]] = {}

    @property
    def nbytes(self) -> int:
        return sum(b.nbytes for b in self.buffers)

    def finish(self, slots: list[int] | None = None) -> None:
        """Settle pending loads. Used before a slot or buffer is overwritten, so a load error is not raised here
        (whoever placed that load already reported it); the data is about to be replaced anyway."""
        for slot in list(self.loading) if slots is None else slots:
            try:
                RowReader.wait(self.loading.pop(slot, []))
            except Exception:
                pass

    def arrays(self) -> list[mx.array]:
        return [b.view(d).reshape(s) for b, d, s in zip(self.buffers, self.dtypes, self.shapes)]


class _Pool:
    """One layer's experts in ``slots`` GPU-visible slots (LRU eviction)."""

    def __init__(self, reader: RowReader, prefix: str, slots: int, use_native: bool):
        self.reader = reader
        self.prefix = prefix
        self.buffers = _Buffers(reader, prefix, slots)
        self.metas = [reader.meta[prefix + name] for name in TENSORS]
        self.loader = None
        self.lock = threading.RLock()
        if use_native:
            try:
                self.loader = _NativeLoader(self.buffers, self.metas)
            except Exception:
                self.loader = None
        self.empty()

    def empty(self) -> None:
        with self.lock:
            self.buffers.finish()
            self.where: OrderedDict[int, int] = OrderedDict()
            self.free = list(range(self.buffers.shapes[0][0]))

    def _load(self, slot: int, expert: int) -> None:
        if self.loader is not None:
            self.buffers.loading[slot] = [self.loader.load(slot, expert)]
            self.reader.bytes += self.loader.bytes_per_expert
            return
        jobs = []
        for (fd, start, _, _, _), raw, per in zip(self.metas, self.buffers.raw, self.buffers.per):
            jobs.append(
                self.reader.pool.submit(
                    self.reader._fill, fd, memoryview(raw[slot * per:(slot + 1) * per]), start + expert * per
                )
            )
            self.reader.bytes += per
        self.buffers.loading[slot] = jobs

    def forget(self, experts: list[int]) -> None:
        """Drop experts whose load failed: their slot data is incomplete, so a later hit must re-read them."""
        with self.lock:
            for expert in experts:
                slot = self.where.pop(expert, None)
                if slot is not None:
                    self.buffers.finish([slot])
                    self.free.append(slot)

    @property
    def slots(self) -> int:
        return self.buffers.shapes[0][0]

    def resize(self, new_slots: int) -> int:
        """Resize the pool in place, keeping the most recently used experts that fit (their bytes are copied, so a
        grow after an idle shrink starts warm). Caller holds the stream lock: nothing is computing or loading.
        Returns how many experts were kept."""
        with self.lock:
            return self._resize(new_slots)

    def _resize(self, new_slots: int) -> int:
        old = self.buffers
        if new_slots == self.slots:
            return len(self.where)
        old.finish()
        kept = list(self.where.items())[-new_slots:]  # LRU order: oldest first, newest last
        new = _Buffers(self.reader, self.prefix, new_slots)
        where: OrderedDict[int, int] = OrderedDict()
        for i, (expert, old_slot) in enumerate(kept):
            for raw_new, raw_old, per in zip(new.raw, old.raw, old.per):
                raw_new[i * per:(i + 1) * per] = raw_old[old_slot * per:(old_slot + 1) * per]
            where[expert] = i
        if self.loader is not None:
            self.loader.rebase(new)
        self.buffers = new
        self.where = where
        self.free = list(range(len(kept), new_slots))
        return len(kept)

    def place(self, expert: int, keep: set[int]) -> tuple[int, bool]:
        with self.lock:
            slot = self.where.get(expert)
            if slot is not None:
                self.where.move_to_end(expert)
                return slot, True
            if self.free:
                slot = self.free.pop()
            else:
                victim = next(e for e in self.where if e not in keep)
                slot = self.where.pop(victim)
                self.buffers.finish([slot])
            self._load(slot, expert)
            self.where[expert] = slot
            return slot, False


class _Stacks:
    """Two whole-stack buffer sets for long prefill, allocated lazily on first long prompt."""

    def __init__(self, reader: RowReader, prefixes: list[str], experts: int):
        self.reader = reader
        self.prefixes = prefixes
        self.experts = experts
        self.sets: list[_Buffers] | None = None
        self.holds: list[int | None] = [None, None]

    def _set(self, layer: int) -> _Buffers:
        if self.sets is None:
            self.sets = [_Buffers(self.reader, self.prefixes[0], self.experts) for _ in range(2)]
        return self.sets[layer % 2]

    def start(self, layer: int) -> None:
        buffers = self._set(layer)
        if self.holds[layer % 2] == layer:
            return
        buffers.finish()
        prefix = self.prefixes[layer]
        jobs = []
        for name, raw in zip(TENSORS, buffers.raw):
            fd, start, nbytes, _, shape = self.reader.meta[prefix + name]
            if nbytes != raw.nbytes or shape[0] != self.experts:
                raise ValueError(f"layer {layer} {name}: unexpected tensor size")
            view = memoryview(raw)
            for at in range(0, nbytes, _PIECE_BYTES):
                jobs.append(
                    self.reader.pool.submit(
                        self.reader._fill, fd, view[at:min(at + _PIECE_BYTES, nbytes)], start + at
                    )
                )
            self.reader.bytes += nbytes
        buffers.loading = {0: jobs}
        self.holds[layer % 2] = layer

    def arrays(self, layer: int) -> list[mx.array]:
        buffers = self._set(layer)
        if self.holds[layer % 2] != layer:
            raise RuntimeError(f"layer {layer} stack was not started")
        try:
            self.reader.wait(buffers.loading.pop(0, []))
        except Exception:
            self.holds[layer % 2] = None  # incomplete stack: the next start() must read it again
            raise
        return buffers.arrays()

    def forget(self) -> None:
        for buffers in self.sets or []:
            buffers.finish()
        self.holds = [None, None]

    def release(self) -> None:
        """Free both whole-stack buffer sets (idle); they are allocated again on the next long prompt."""
        self.forget()
        self.sets = None


class _StreamState:
    def __init__(self, layers: int, stacks: _Stacks, pools: list[_Pool], *, active_slots: int,
                 idle_slots: int | None = None, idle_s: float = 1800.0, async_decode: bool = True,
                 base_slots: list[int] | None = None, prefill_slots: int | None = None,
                 prefill_min_tokens: int = 8192):
        self.layers = layers
        # Per-layer pool sizes at the ACTIVE level (a profile: early layers miss more, so they get more slots at the
        # same total RAM). Without one every pool has ``active_slots``; an idle shrink scales the profile proportionally.
        self.base_slots = list(base_slots) if base_slots else [active_slots] * len(pools)
        self._level = active_slots
        self.top_k = 8
        # Decode only: submit each layer's expert compute right away (True) or let it join the next layer's eval (False).
        # Measured 2026-12-10 on qwen4-35b-vlm-stream: False = ~+10% tok/s (fewer submits, same maths).
        self.async_decode = async_decode
        self.stacks = stacks
        self.pools = pools
        self.hits = 0
        self.misses = 0
        # Idle shrink: after idle_s without a forward pass the pools drop to idle_slots to give
        # RAM back; the first forward pass afterwards grows them to active_slots again. One lock serialises every
        # forward call with a resize, so a pool is never resized while a token is being computed.
        self.lock = threading.Lock()
        self.active_slots = active_slots
        self.idle_slots = idle_slots
        # Long-prefill shrink: a prompt chunk reads whole expert stacks and never uses the pools, while
        # the KV cache and prefill buffers peak at the end of a long prompt (measured 34 GiB at 49k tokens vs 32 at decode).
        # After ``prefill_min_tokens`` uninterrupted prompt tokens the pools drop to ``prefill_slots``; the first decode
        # step grows them back. Lossless: only which experts stay resident changes.
        self.prefill_slots = prefill_slots
        self.prefill_min_tokens = prefill_min_tokens
        self._prefill_run = 0
        # Near the RAM limit scripts/ram_limit.py sets ``pressure``: the pools work at ``pressure_slots`` until it is cleared.
        self.pressure = False
        self.pressure_slots = prefill_slots or max(idle_slots or active_slots, active_slots // 2)
        self.idle_s = idle_s
        self.last_used = time.time()
        self.resizes = 0

    @property
    def current_slots(self) -> int:
        """The level (average slots per layer) the pools are at: ``active_slots`` or ``idle_slots``."""
        return self._level

    def _targets(self, slots: int) -> list[int]:
        if slots == self.active_slots:
            return list(self.base_slots)
        return [max(self.top_k, round(base * slots / self.active_slots)) for base in self.base_slots]

    def _resize_all(self, slots: int, why: str) -> None:
        t = time.time()
        kept = [pool.resize(target) for pool, target in zip(self.pools, self._targets(slots))]
        self._level = slots
        if why == "idle":
            self.stacks.release()
        mx.clear_cache()  # hand the freed pool/stack memory back (prompt-cache arrays are live, never touched)
        self.resizes += 1
        print(f"endeavor_expert_stream: {why} resize slots={slots} kept_experts={sum(kept)} "
              f"pool={sum(p.buffers.nbytes for p in self.pools) / 2**30:.2f}GiB "
              f"active={mx.get_active_memory() / 2**30:.2f}GiB took={time.time() - t:.2f}s", flush=True)

    def wake(self, layer: int = 0, tokens: int = 1) -> None:
        """Called under ``lock`` at the start of every forward call (``tokens`` = the chunk length at this layer)."""
        self.last_used = time.time()
        if self.pressure and self.pressure_slots < self.active_slots:
            if self.current_slots != self.pressure_slots:
                self._resize_all(self.pressure_slots, "pressure")
            return
        if self.prefill_slots and self.prefill_slots < self.active_slots:
            if tokens > 1:
                if layer == 0:
                    self._prefill_run += tokens
                if self._prefill_run >= self.prefill_min_tokens:
                    if self.current_slots != self.prefill_slots:
                        self._resize_all(self.prefill_slots, "prefill")
                    return
            elif layer == 0:
                self._prefill_run = 0
        if self.current_slots != self.active_slots:
            self._resize_all(self.active_slots, "active")

    def shrink_if_idle(self, now: float | None = None) -> bool:
        if not self.idle_slots or self.idle_slots >= self.active_slots:
            return False
        with self.lock:
            now = time.time() if now is None else now
            if self.current_slots == self.idle_slots or now - self.last_used < self.idle_s:
                return False
            self._resize_all(self.idle_slots, "idle")
            return True


class StreamingSwitchGLU(nn.Module):
    """Drop-in replacement for quantized SwitchGLU backed by LRU SSD streaming.

    Holds NO MLX parameters in ``self.parameters()`` so ``eval_resident`` never loads the
    full routed-expert bank into RAM.
    """

    def __init__(self, prefix: str, reader: RowReader, activation: Any, quant: dict[str, Any],
                 layer: int, state: _StreamState):
        super().__init__()
        self._prefix = prefix
        self._reader = reader
        self._activation = activation
        self._quant = quant
        self._layer = layer
        self._state = state

    def _project(self, h: mx.array, t: list[mx.array], idx: mx.array, sorted_indices: bool) -> mx.array:
        return mx.gather_qmm(
            h, t[0], t[1], t[2], rhs_indices=idx, transpose=True, sorted_indices=sorted_indices, **self._quant
        )

    def _direct(self, x: mx.array, indices: mx.array) -> mx.array:
        """Small multi-token chunk (e.g. 2..63 tokens): read only unique routed experts."""
        mx.eval(indices)
        src = np.array(indices)
        ids, remapped = np.unique(src, return_inverse=True)
        idx = mx.array(remapped.reshape(src.shape).astype(np.uint32))
        a = self._reader.read([(self._prefix + name, ids.tolist()) for name in TENSORS])
        gate, up, down = a[0:3], a[3:6], a[6:9]
        x = mx.expand_dims(x, (-2, -3))
        x_up = self._project(x, up, idx, False)
        x_gate = self._project(x, gate, idx, False)
        return self._project(self._activation(x_up, x_gate), down, idx, False).squeeze(-2)

    def _whole_stack(self, x: mx.array, indices: mx.array) -> mx.array | None:
        mx.eval(indices)
        state, layer = self._state, self._layer
        if not (indices.size >= 64 and indices.size // state.stacks.experts >= 4):
            return None
        state.stacks.start(layer)
        if layer + 1 < state.layers:
            state.stacks.start(layer + 1)
        a = state.stacks.arrays(layer)
        gate, up, down = a[0:3], a[3:6], a[6:9]
        x = mx.expand_dims(x, (-2, -3))
        shape = indices.shape
        x, idx, inv_order = _gather_sort(x, indices)
        x_up = self._project(x, up, idx, True)
        x_gate = self._project(x, gate, idx, True)
        x = self._project(self._activation(x_up, x_gate), down, idx, True)
        return _scatter_unsort(x, inv_order, shape).squeeze(-2)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        with self._state.lock:
            self._state.wake(self._layer, x.shape[1] if x.ndim == 3 else 1)
            return self._forward(x, indices)

    def _forward(self, x: mx.array, indices: mx.array) -> mx.array:
        # Decode = one new token per sequence (T == 1). With continuous batching several sequences decode together
        # (B > 1): they still go through the LRU pool while their unique experts fit in it; only a multi-token chunk
        # (prefill) or a batch wider than the pool reads directly from SSD.
        state = self._state
        pool = state.pools[self._layer]
        wanted: list[int] = []
        if x.ndim == 3 and x.shape[1] == 1:
            mx.eval(indices)
            wanted = np.array(indices).reshape(-1).tolist()
        if not wanted or len(set(wanted)) > pool.buffers.shapes[0][0]:
            out = self._whole_stack(x, indices) if x.shape[:2] != (1, 1) else None
            return out if out is not None else self._direct(x, indices)
        keep, slots, loaded = set(wanted), [], []
        try:
            with pool.lock:
                for expert in wanted:
                    slot, hit = pool.place(expert, keep)
                    slots.append(slot)
                    if not hit:
                        loaded.append(expert)
                    state.hits += hit
                    state.misses += not hit
            pool.reader.wait([j for s in slots for j in pool.buffers.loading.pop(s, [])])
        except Exception:
            pool.forget(loaded)  # never serve a half-read expert from the pool later
            raise
        a = pool.buffers.arrays()
        gate, up, down = a[0:3], a[3:6], a[6:9]
        idx = mx.array(np.array(slots, dtype=np.uint32).reshape(indices.shape))
        x = mx.expand_dims(x, (-2, -3))
        x_up = self._project(x, up, idx, False)
        x_gate = self._project(x, gate, idx, False)
        out = self._project(self._activation(x_up, x_gate), down, idx, False).squeeze(-2)
        if state.async_decode:
            mx.async_eval(out)
        return out


class ExpertStreamHandle:
    """Lifecycle handle attached to the patched model (stats + clean close)."""

    def __init__(self, reader: RowReader, state: _StreamState, *, slots: int, native: bool):
        self.reader = reader
        self.state = state
        self.slots = slots
        self.native = native
        self._stop = threading.Event()
        if state.idle_slots and state.idle_slots < state.active_slots:
            threading.Thread(target=self._idle_loop, name="expert-stream-idle", daemon=True).start()

    def _idle_loop(self) -> None:
        tick = max(1.0, min(30.0, self.state.idle_s / 4))
        while not self._stop.wait(tick):
            try:
                self.state.shrink_if_idle()
            except Exception as exc:  # never kill the server over a resize; the next tick tries again
                print(f"endeavor_expert_stream: idle resize failed: {type(exc).__name__}: {exc}", flush=True)

    @property
    def pool_bytes(self) -> int:
        return sum(p.buffers.nbytes for p in self.state.pools)

    def stats(self) -> dict[str, Any]:
        total = self.state.hits + self.state.misses
        return {
            "slots": self.slots,
            "current_slots": self.state.current_slots,
            "idle_slots": self.state.idle_slots,
            "resizes": self.state.resizes,
            "layers": self.state.layers,
            "native_qio": self.native,
            "pool_bytes": self.pool_bytes,
            "hits": self.state.hits,
            "misses": self.state.misses,
            "hit_rate": round(self.state.hits / total, 4) if total else None,
            "bytes_read": self.reader.bytes,
        }

    def close(self) -> None:
        self._stop.set()
        self.state.stacks.forget()
        for pool in self.state.pools:
            pool.empty()
        self.reader.close()


def _resolve_quant(snapshot: Path, switch_mlp: Any) -> dict[str, Any]:
    gate = getattr(switch_mlp, "gate_proj", None)
    if gate is not None and hasattr(gate, "group_size") and hasattr(gate, "bits"):
        return {
            "group_size": int(gate.group_size),
            "bits": int(gate.bits),
            "mode": str(getattr(gate, "mode", "affine")),
        }
    cfg_path = snapshot / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        q = cfg.get("quantization") or cfg.get("quantization_config") or {}
        if "group_size" in q and "bits" in q:
            return {
                "group_size": int(q["group_size"]),
                "bits": int(q["bits"]),
                "mode": str(q.get("mode", "affine")),
            }
    return {"group_size": 64, "bits": 4, "mode": "affine"}


def install_expert_streaming(
    model: Any,
    snapshot: str | os.PathLike[str],
    *,
    slots: int = 32,
    use_native: bool = True,
    idle_slots: int | None = None,
    prefill_slots: int | None = None,
    prefill_min_tokens: int = 8192,
    idle_s: float = 1800.0,
    async_decode: bool = True,
    slot_profile: list[int] | None = None,
) -> ExpertStreamHandle:
    """Replace every MoE layer's ``switch_mlp`` on ``model`` with an LRU SSD-streaming pool."""
    snap = Path(snapshot)
    backbone = getattr(model, "language_model", model)
    layers = list(getattr(backbone, "model", backbone).layers)
    raw_moe: list[tuple[int, Any]] = []
    for layer_id, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "switch_mlp"):
            raw_moe.append((layer_id, layer))
    if not raw_moe:
        raise ValueError("no MoE switch_mlp layers found on model")
    top_k = int(getattr(raw_moe[0][1].mlp, "top_k", 8))
    if slot_profile is not None:
        if len(slot_profile) != len(raw_moe) or any(type(n) is not int or n < top_k for n in slot_profile):
            raise ValueError(f"expert_slots_profile must list {len(raw_moe)} integers >= top_k ({top_k})")
        slots = int(round(sum(slot_profile) / len(slot_profile)))  # the level the idle shrink and the stats talk about
    if slots < top_k:
        raise ValueError(f"expert_slots ({slots}) must be >= top_k ({top_k})")
    if prefill_slots is not None and not top_k <= prefill_slots <= slots:
        raise ValueError(f"expert_prefill_slots ({prefill_slots}) must be between top_k ({top_k}) and expert_slots ({slots})")
    if idle_slots is not None and not top_k <= idle_slots <= slots:
        raise ValueError(f"expert_idle_slots ({idle_slots}) must be between top_k ({top_k}) and expert_slots ({slots})")

    reader = RowReader(snap)
    first_id = raw_moe[0][0]
    candidates = (
        ("language_model.model.layers.", "model.layers.")
        if hasattr(model, "language_model")
        else ("model.layers.", "language_model.model.layers.")
    )
    prefix_root = next(
        (root for root in candidates if f"{root}{first_id}.mlp.switch_mlp.gate_proj.weight" in reader.meta),
        None,
    )
    if prefix_root is None:
        reader.close()
        raise ValueError(f"safetensors snapshot missing {candidates[0]}{first_id}.mlp.switch_mlp.gate_proj.weight")

    moe_entries: list[tuple[int, Any, str]] = [
        (layer_id, layer, f"{prefix_root}{layer_id}.mlp.switch_mlp.")
        for layer_id, layer in raw_moe
    ]
    first_prefix = moe_entries[0][2]

    experts = reader.meta[first_prefix + "gate_proj.weight"][4][0]
    prefixes = [p for _, _, p in moe_entries]
    pools = [_Pool(reader, p, slot_profile[i] if slot_profile else slots, use_native) for i, p in enumerate(prefixes)]
    native_ok = any(p.loader is not None for p in pools)
    state = _StreamState(len(moe_entries), _Stacks(reader, prefixes, experts), pools,
                         active_slots=slots, idle_slots=idle_slots, idle_s=idle_s, async_decode=async_decode,
                         prefill_slots=prefill_slots, prefill_min_tokens=prefill_min_tokens,
                         base_slots=slot_profile)

    state.top_k = top_k

    for idx, (_layer_id, layer, prefix) in enumerate(moe_entries):
        old = layer.mlp.switch_mlp
        quant = _resolve_quant(snap, old)
        activation = old.activation
        # Drop old SwitchGLU (releasing lazy expert refs) and install streaming module.
        layer.mlp.switch_mlp = StreamingSwitchGLU(prefix, reader, activation, quant, idx, state)

    handle = ExpertStreamHandle(reader, state, slots=slots, native=native_ok)
    object.__setattr__(model, "_endeavor_expert_stream", handle)
    return handle
