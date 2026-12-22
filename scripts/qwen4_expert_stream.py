"""Selective SSD expert streaming for MoE models (Qwen4-35B-A3B, Qwen3.6 35B Uncensored) on mlx-vlm.

Adapted from AiiStream Q4 (https://github.com/apirathaiya/aiistream-q4, Apache-2.0) by
apirathaiya, used by Agent TH's ``scripts/vlm_slot_launch.py`` (``qwen4_thai_head.py`` Thai
output-head repair, external PLE tables, lazy vision drop).

Two optional speed-ups, both lossless (same text, only faster), each a slot flag:
- ``expert_gpu_resolve``: a decoded token looks its experts up on the GPU (see ``_GpuResolve``);
- ``expert_prefill_reuse``: a prompt chunk reads from SSD only what RAM does not hold yet
  (see ``expert_prefill.py``).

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
import sys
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

from scripts import expert_prefill as _ep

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


class _Pool(_ep.PrefillPool):
    """One layer's experts in ``slots`` GPU-visible slots (LRU eviction)."""

    def __init__(self, reader: RowReader, prefix: str, slots: int, use_native: bool):
        self.reader = reader
        self.prefix = prefix
        self.buffers = _Buffers(reader, prefix, slots)
        self.metas = [reader.meta[prefix + name] for name in TENSORS]
        self.loader = None
        # expert -> slot (-1 absent), readable by the GPU (see _GpuResolve); None until enable_slot_map(). Every place /
        # forget / empty / resize keeps it equal to ``where``, so the old (CPU) path and the GPU path can alternate.
        self.slot_map: mx.array | None = None
        self.slot_view: np.ndarray | None = None
        self.lock = threading.RLock()
        # Experts read ahead for the next layer of a prompt chunk: slot taken, bytes loading, but NOT yet in
        # ``where`` / ``slot_view`` -- the GPU must not see a slot whose bytes are incomplete (a hit skips the wait).
        self.pending: dict[int, int] = {}
        if use_native:
            try:
                self.loader = _NativeLoader(self.buffers, self.metas)
            except Exception:
                self.loader = None
        self.empty()

    def enable_slot_map(self, experts: int) -> None:
        with self.lock:
            words = max(int(experts), 64)  # >= 64 words: smaller arrays reach a kernel in the `constant` space
            arr = mx.zeros((words,), dtype=mx.int32)
            mx.eval(arr)
            view = np.asarray(arr)
            if not view.flags.writeable or view.ctypes.data != np.asarray(arr).ctypes.data:
                raise RuntimeError("numpy view does not share the MLX slot map")
            self.slot_map, self.slot_view = arr, view
            self._sync_slot_map()

    def _sync_slot_map(self) -> None:
        if self.slot_view is None:
            return
        self.slot_view[:] = -1
        for expert, slot in self.where.items():
            self.slot_view[expert] = slot

    def prefetch_begin(self, experts: list[int], limit: int = 8, keep: set[int] | None = None) -> int:
        """Start reading the first ``limit`` of ``experts`` (ranked, best first) that are not resident into slots taken from
        the LRU end; they stay invisible to the GPU until ``publish_pending`` has waited for their bytes. Returns the number
        of reads started."""
        started = 0
        with self.lock:
            if self.slot_view is None:
                return 0
            for expert in experts:
                if started >= limit:
                    break
                if expert in self.where or expert in self.pending or not 0 <= expert < len(self.slot_view):
                    continue
                if self.free:
                    slot = self.free.pop()
                elif self.where:
                    victim = next((e for e in self.where if not keep or e not in keep), None)
                    if victim is None:
                        break
                    slot = self.where.pop(victim)
                    self.buffers.finish([slot])
                    self.slot_view[victim] = -1
                else:
                    break
                self._load(slot, expert)
                self.pending[expert] = slot
                started += 1
        return started

    def publish_pending(self) -> int:
        """Wait for the read-ahead experts and make them resident (most recently used). A failed read frees its slot."""
        with self.lock:
            if not self.pending:
                return 0
            items, self.pending = list(self.pending.items()), {}
            published = 0
            for expert, slot in items:
                try:
                    RowReader.wait(self.buffers.loading.pop(slot, []))
                except Exception:
                    self.free.append(slot)
                    continue
                self.where[expert] = slot
                if self.slot_view is not None:
                    self.slot_view[expert] = slot
                published += 1
            return published

    def empty(self) -> None:
        with self.lock:
            self.buffers.finish()
            self.pending = {}
            self.where: OrderedDict[int, int] = OrderedDict()
            self.free = list(range(self.buffers.shapes[0][0]))
            self._sync_slot_map()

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
                    if self.slot_view is not None:
                        self.slot_view[expert] = -1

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
        self.pending = {}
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
        self._sync_slot_map()
        return len(kept)

    def place(self, expert: int, keep: set[int], publish: bool = True) -> tuple[int, bool]:
        with self.lock:
            if publish and self.pending:
                self.publish_pending()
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
                if self.slot_view is not None:
                    self.slot_view[victim] = -1
            self._load(slot, expert)
            self.where[expert] = slot
            if self.slot_view is not None:
                self.slot_view[expert] = slot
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
        self.blocks: list[Any] = []  # the MoE blocks in layer order: their routers predict the next layer's experts
        self._level = active_slots
        self.gpu: "_GpuResolve | None" = None
        self.top_k = 8
        self.prefill_reuse = isinstance(stacks, _ep.LayerStacks)  # slot flag ``expert_prefill_reuse``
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
        if self.gpu is not None:
            self.gpu.quiesce()  # a queued token may still be waiting for its experts: let it finish first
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


# --------------------------------------------------------------------------------------------------------------------
# GPU-side expert resolve (slot flag ``expert_gpu_resolve``; idea from Magnitude, Apache-2.0, magnitudedev/magnitude).
#
# The CPU path above stops after every layer: ``mx.eval(indices)`` -> CPU looks the experts up / loads the missing ones ->
# the slots go back to the GPU. That is 40 CPU<->GPU round trips per token plus the host time to build the next layer's
# graph while the GPU idles. Here the lookup runs on the GPU: one tiny kernel reads the router's indices and the pool's
# expert->slot map, posts the experts it lacks to a mailbox the host can see, and spins until the host answers. A worker
# thread reads the mailbox, loads the missing experts into the pool, updates the slot map and writes the answer word.
# The main thread therefore never blocks inside a layer: it queues the whole token and the GPU waits only for real misses.
#
# Facts this relies on (measured 2026-12-11, MLX 0.32.5, M5; plain / atomic / coherent(device) accesses do NOT work):
#   * the host and a RUNNING kernel see each other's words only through ``volatile coherent(system) device`` pointers with
#     system-scope fences; shared storage alone orders nothing, and a host store is invisible to a plain GPU load;
#   * a mailbox / flag array needs >= 64 words, smaller arrays reach the kernel in the ``constant`` address space;
#   * ``np.asarray(mx_array)`` of an evaluated array is a writable view of the same memory.
# Used only for decode with one row (B == 1, T == 1, indices.size == top_k); everything else (prefill, B > 1
# verify) keeps the CPU path, which stays correct because every pool keeps ``slot_map`` equal to ``where``.
# --------------------------------------------------------------------------------------------------------------------
_GPU_HEADER = """
#pragma METAL internals : enable
constant metal::thread_scope system_scope = static_cast<metal::thread_scope>(3);
inline void system_fence() {
    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, system_scope);
}
"""
_GPU_SOURCE = """
    volatile coherent(system) device uint* rw = (volatile coherent(system) device uint*)(&req[0]);
    volatile coherent(system) device uint* fl = (volatile coherent(system) device uint*)(&flag[0]);
    volatile coherent(system) device int* sm = (volatile coherent(system) device int*)(&slot_map[0]);
    uint sq = seq[0]; uint lay = layer[0]; uint kk = kcount[0]; uint maxs = maxspin[0];
    uint tag = (sq & 0xFFFFu) << 16;
    uint n = 0u;
    for (uint i = 0u; i < kk; i++) {
        uint e = uint(idx[i]);
        rw[16u + i] = e | tag;
        if (sm[e] < 0) { n++; }
    }
    rw[2] = lay | tag;
    rw[1] = n | tag;
    system_fence();
    rw[0] = sq;                                    // publish: the host reads the payload only after this word
    system_fence();
    uint spins = 0u; uint st = 0u;                 // st: 0 answered / nothing to wait for, 1 timed out, 2 aborted by host
    if (n > 0u) {
        st = 1u;
        while (spins < maxs) {
            system_fence();
            if (fl[0] == sq) { st = 0u; break; }
            if (fl[1] == sq) { st = 2u; break; }
            spins++;
        }
        if (st == 1u) { rw[3] = sq; system_fence(); }   // timeout: tell the host a token may be wrong (an abort is reported by the host's own error)
    }
    out[0] = n; out[1] = spins; out[2] = st;
"""
_GPU_MAX_K = 16          # mailbox payload words 16..31


def _gpu_spin_bound() -> int:
    """How many spins a layer's kernel waits for the host before it gives up. Measured: 0.26 us per spin on an M5,
    so the default 4,000,000 is ~1 s (a real answer takes < 1 ms; the bound only matters when the host is stuck or
    starved, and a wrong 'gave up' costs the whole answer, so it is generous). Cap 20,000,000 (~5 s)."""
    try:
        return max(1000, min(20_000_000, int(os.environ.get("ENDEAVOR_EXPERT_GPU_SPIN", "4000000"))))
    except ValueError:
        return 4000000


def gpu_resolve_requested(slot_flag: bool) -> bool:
    """The slot flag, unless ENDEAVOR_EXPERT_GPU_RESOLVE=0/1 overrides it (A/B tests)."""
    env = os.environ.get("ENDEAVOR_EXPERT_GPU_RESOLVE", "").strip()
    if env in ("0", "1"):
        return env == "1"
    return bool(slot_flag)


class _GpuResolve:
    """Mailbox + worker thread behind the GPU path (one per model; one request is outstanding at a time because each
    layer's kernel waits for its answer before the next layer can start)."""

    _kernel = None

    def __init__(self, state: "_StreamState", experts: int, top_k: int):
        if not 1 <= top_k <= _GPU_MAX_K:
            raise ValueError(f"top_k {top_k} outside 1..{_GPU_MAX_K}")
        self.state = state
        self.experts = experts
        self.top_k = top_k
        self.spin = _gpu_spin_bound()
        self.mail = self._words(64)
        self.flag = self._words(64)
        self.mail_v = np.asarray(self.mail)
        self.flag_v = np.asarray(self.flag)
        self.seq = 0
        self.error: BaseException | None = None
        self.requests = self.waits = self.mismatches = self.errors = self.timeouts = 0
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.busy = False
        self.last_active = 0.0
        self._consts = {
            "k": mx.array([top_k], dtype=mx.uint32),
            "spin": mx.array([self.spin], dtype=mx.uint32),
            "zero": mx.array(0, dtype=mx.uint32),
        }
        for pool in state.pools:
            pool.enable_slot_map(experts)
        self._self_test()

    @staticmethod
    def _words(n: int) -> mx.array:
        a = mx.zeros((n,), dtype=mx.uint32)
        mx.eval(a)
        view = np.asarray(a)
        if not view.flags.writeable or view.ctypes.data != np.asarray(a).ctypes.data:
            raise RuntimeError("numpy view does not share the MLX mailbox")
        return a

    @classmethod
    def kernel(cls):
        if cls._kernel is None:
            cls._kernel = mx.fast.metal_kernel(
                name="endeavor_resolve_wait",
                input_names=["idx", "slot_map", "req", "flag", "seq", "layer", "kcount", "maxspin"],
                output_names=["out"], header=_GPU_HEADER, source=_GPU_SOURCE)
        return cls._kernel

    def _launch(self, idx: mx.array, slot_map: mx.array, layer: int) -> mx.array:
        self.seq = self.seq % 0xFFFFFFFE + 1
        return self.kernel()(
            inputs=[idx.reshape(-1), slot_map, self.mail, self.flag, mx.array([self.seq], dtype=mx.uint32),
                    mx.array([layer], dtype=mx.uint32), self._consts["k"], self._consts["spin"]],
            output_shapes=[(3,)], output_dtypes=[mx.uint32], grid=(1, 1, 1), threadgroup=(1, 1, 1))[0]

    def _self_test(self) -> None:
        """Run the kernel twice before the model is used: (1) nothing missing, it must not wait; (2) every expert missing,
        a helper thread answers through the mailbox WHILE the kernel runs. (2) proves the host/GPU words really cross
        under this OS and MLX; if it does not, loading fails here and the caller keeps the CPU path."""
        probe = mx.array(np.arange(self.top_k, dtype=np.uint32))
        words = max(self.experts, 64)
        out = self._launch(probe, mx.zeros((words,), dtype=mx.int32), 0)
        mx.eval(out)
        got = [int(v) for v in np.asarray(out)]
        if got[0] != 0 or got[2] != 0:
            raise RuntimeError(f"gpu resolve self-test 1: unexpected kernel result {got}")
        if int(self.mail_v[0]) != self.seq or (int(self.mail_v[16]) >> 16) != (self.seq & 0xFFFF):
            raise RuntimeError("gpu resolve self-test 1: the host did not see the kernel's mailbox writes")

        missing = mx.full((words,), -1, dtype=mx.int32)
        out = self._launch(probe, missing, 0)
        seq, seen = self.seq, {}

        def answer() -> None:
            deadline = time.time() + 5
            while time.time() < deadline:
                if int(self.mail_v[0]) == seq:
                    seen["n"] = int(self.mail_v[1]) & 0xFFFF
                    self.flag_v[0] = seq
                    return
                time.sleep(0)

        helper = threading.Thread(target=answer, daemon=True)
        helper.start()
        t0 = time.time()
        mx.eval(out)
        helper.join(5)
        got = [int(v) for v in np.asarray(out)]
        if got[0] != self.top_k or got[2] != 0 or seen.get("n") != self.top_k:
            raise RuntimeError(f"gpu resolve self-test 2: handshake failed (kernel {got}, host saw {seen}, "
                               f"{time.time() - t0:.2f}s)")
        self.mail_v[3] = 0
        self.flag_v[:] = 0

    # ---- main thread
    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        if sys.getswitchinterval() > 2e-4:
            self._old_switch = sys.getswitchinterval()
            sys.setswitchinterval(2e-4)  # the worker must get the GIL within ~0.2 ms while the main thread builds graphs
        self.stop_flag.clear()
        self.thread = threading.Thread(target=self._run, name="expert-gpu-resolve", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_flag.set()
        if self.thread is not None:
            self.thread.join(2.0)
        old = getattr(self, "_old_switch", None)
        if old is not None:
            sys.setswitchinterval(old)
            self._old_switch = None

    def check(self) -> None:
        """Raise what the worker or a kernel reported since the last call (called before a token's next layer)."""
        err, self.error = self.error, None
        if err is not None:
            raise RuntimeError(f"expert streaming (GPU resolve) failed: {type(err).__name__}: {err}") from err
        if int(self.mail_v[3]) != 0:
            self.mail_v[3] = 0
            self.timeouts += 1
            raise RuntimeError("expert streaming (GPU resolve): a layer gave up waiting for the host; "
                               "that token may be wrong")

    def resolve(self, indices: mx.array, pool: "_Pool", layer: int) -> mx.array:
        """Lazy slots for ``indices``: queues the wait kernel and the slot lookup; nothing is evaluated here."""
        self.check()
        self.start()
        gate = self._launch(indices, pool.slot_map, layer)
        dep = mx.minimum(gate[0], self._consts["zero"]).astype(indices.dtype)  # == 0, orders the lookup after the wait
        return mx.take(pool.slot_map, indices + dep).astype(mx.uint32)

    def quiesce(self) -> None:
        """Before a pool is resized: let queued GPU work (and the requests it still posts) finish."""
        if self.thread is None:
            return
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        deadline = time.time() + 2.0
        while self.busy and time.time() < deadline:
            time.sleep(0.0005)

    # ---- worker thread
    def _read_request(self, seq: int) -> tuple[int, int, list[int]] | None:
        """The request ``seq`` published, or None when a newer one has replaced it (an earlier layer timed out and the
        GPU moved on). Payload words carry ``seq`` in their high half, so a half-written mailbox is never trusted."""
        tag = seq & 0xFFFF
        deadline = time.time() + 0.05
        while True:
            if int(self.mail_v[0]) != seq:
                return None
            n_word, lay_word = int(self.mail_v[1]), int(self.mail_v[2])
            words = [int(w) for w in self.mail_v[16:16 + self.top_k]]
            if (n_word >> 16) == tag and (lay_word >> 16) == tag and all((w >> 16) == tag for w in words):
                return n_word & 0xFFFF, lay_word & 0xFFFF, [w & 0xFFFF for w in words]
            if time.time() > deadline:
                raise RuntimeError(f"mailbox payload for request {seq} never became consistent")
            time.sleep(0)

    def _handle(self, seq: int) -> None:
        try:
            req = self._read_request(seq)
        except BaseException as exc:                           # noqa: BLE001
            self.errors += 1
            self.error = exc
            self.flag_v[1] = seq
            return
        if req is None:
            return
        n, layer, wanted = req
        pool = self.state.pools[layer]
        loaded: list[int] = []
        try:
            with pool.lock:
                keep, slots = set(wanted), []
                # 1) start the demand reads first, so they run in parallel with the read-ahead still in flight
                for expert in dict.fromkeys(wanted):
                    if expert in pool.where or expert in pool.pending:
                        continue
                    pool.place(expert, keep, publish=False)
                    loaded.append(expert)
                    self.state.misses += 1
                # 2) the read-ahead experts of this layer become resident (waits only for what is still loading)
                pool.publish_pending()
                started = set(loaded)
                for expert in wanted:
                    slot, hit = pool.place(expert, keep)
                    slots.append(slot)
                    if hit and expert not in started:
                        self.state.hits += 1
                jobs = [j for s in slots for j in pool.buffers.loading.pop(s, [])]
            pool.reader.wait(jobs)
        except BaseException as exc:                           # noqa: BLE001 - reported to the main thread
            pool.forget(loaded)                                # never serve a half-read expert from the pool later
            self.errors += 1
            self.error = exc
            self.flag_v[1] = seq                               # release the kernel: its token is lost, the next call raises
            return
        self.requests += 1
        if len(loaded) != n:
            self.mismatches += 1
        if n > 0:
            self.waits += 1
            self.flag_v[0] = seq                               # the answer: the slot map already holds the new slots

    def _run(self) -> None:
        last = int(self.mail_v[0])
        self.last_active = time.time()
        while not self.stop_flag.is_set():
            seq = int(self.mail_v[0])
            if seq != last:
                self.busy = True
                try:
                    self._handle(seq)
                finally:
                    last = seq
                    self.busy = False
                    self.last_active = time.time()
                continue
            if time.time() - self.last_active > 0.05:
                time.sleep(0.0005)                             # idle: poll gently; the first layer of a token waits <1 ms
            else:
                time.sleep(0)                                  # active decode: poll hot, yielding the GIL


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
        if (state.gpu is not None and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1
                and indices.size == state.top_k):
            return self._forward_gpu(x, indices, pool)
        wanted: list[int] = []
        if x.ndim == 3 and x.shape[1] == 1:
            mx.eval(indices)
            wanted = np.array(indices).reshape(-1).tolist()
        if not wanted or len(set(wanted)) > pool.buffers.shapes[0][0]:
            if state.prefill_reuse:
                return self._forward_host(x, indices, pool)
            out = self._whole_stack(x, indices) if x.shape[:2] != (1, 1) else None
            return out if out is not None else self._direct(x, indices)
        keep, slots, loaded = set(wanted), [], []
        try:
            with pool.lock:  # the GPU path's worker places into the same pool; a decode here follows its last request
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

    def _forward_host(self, x: mx.array, indices: mx.array, pool: "_Pool") -> mx.array:
        """A prompt chunk served from RAM where possible (slot flag ``expert_prefill_reuse``, see ``expert_prefill``)."""
        state, layer = self._state, self._layer
        if layer == 0:
            mx.synchronize()  # the previous pass may still be computing from these buffers
            if state.gpu is not None:
                state.gpu.quiesce()
        ahead = None
        if x.shape[1] > 8 and layer + 1 < state.layers:
            scores = state.blocks[layer + 1].gate(x).astype(mx.float32)
            ahead = mx.argpartition(-scores, kth=state.top_k - 1, axis=-1)[..., : state.top_k]
        mx.eval(indices) if ahead is None else mx.eval(indices, ahead)
        experts = state.stacks.experts
        ids = np.array(indices).reshape(-1)
        ranked = _ep.rank_experts(ids, experts)
        if len(ranked) <= pool.slots and state.stacks.holds[layer % 2] != layer:
            slot_of, read = pool.place_many(ranked)
            buffers, lut = pool.buffers, np.zeros(experts, dtype=np.uint32)
            lut[ranked] = [slot_of[e] for e in ranked]
            idx = mx.array(lut[ids].reshape(indices.shape))
        else:
            buffers, read = state.stacks.fill(layer, ranked, pool)
            idx = indices
        state.misses += read
        state.hits += len(ranked) - read

        a = buffers.arrays()
        gate, up, down = a[0:3], a[3:6], a[6:9]
        h = mx.expand_dims(x, (-2, -3))
        block = indices.size >= 64 and indices.size // experts >= 4  # same kernel choice as ``_whole_stack`` / ``_direct``
        order = None
        if block:
            h, idx, order = _gather_sort(h, idx)
        x_up = self._project(h, up, idx, block)
        x_gate = self._project(h, gate, idx, block)
        out = self._project(self._activation(x_up, x_gate), down, idx, block)
        if order is not None:
            out = _scatter_unsort(out, order, indices.shape)
        out = out.squeeze(-2)
        mx.async_eval(out)
        if ahead is not None:
            # The next layer's buffer was last read by layer L-1, whose output ``indices`` above already depended on.
            guess = _ep.rank_experts(np.array(ahead).reshape(-1), experts)
            nxt = state.pools[layer + 1]
            if len(guess) <= nxt.slots * 9 // 10:
                nxt.prefetch_begin(guess[::-1], limit=len(guess), keep=set(guess))
            else:
                with nxt.lock:
                    missing = [e for e in guess if e not in nxt.where and e not in nxt.pending]
                state.stacks.begin(layer + 1, missing)
        if buffers is not pool.buffers:
            pool.adopt(buffers, ranked)
        return out

    def _forward_gpu(self, x: mx.array, indices: mx.array, pool: "_Pool") -> mx.array:
        """One decode row: the GPU looks the experts up and waits for the missing ones; nothing blocks here."""
        slots = self._state.gpu.resolve(indices, pool, self._layer)
        a = pool.buffers.arrays()
        gate, up, down = a[0:3], a[3:6], a[6:9]
        x = mx.expand_dims(x, (-2, -3))
        x_up = self._project(x, up, slots, False)
        x_gate = self._project(x, gate, slots, False)
        out = self._project(self._activation(x_up, x_gate), down, slots, False).squeeze(-2)
        mx.async_eval(out)  # submit now: the host goes on building the next layer while the GPU runs this one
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
            "gpu_resolve": None if self.state.gpu is None else {
                "requests": self.state.gpu.requests, "waits": self.state.gpu.waits,
                "mismatches": self.state.gpu.mismatches, "errors": self.state.gpu.errors,
                "timeouts": self.state.gpu.timeouts, "spin_bound": self.state.gpu.spin},
        }

    def close(self) -> None:
        self._stop.set()
        if self.state.gpu is not None:
            self.state.gpu.stop()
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
    gpu_resolve: bool = False,
    slot_profile: list[int] | None = None,
    prefill_reuse: bool = False,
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
    env_reuse = os.environ.get("ENDEAVOR_EXPERT_PREFILL_REUSE", "").strip()  # 0/1 overrides the slot flag (A/B tests)
    if env_reuse in ("0", "1"):
        prefill_reuse = env_reuse == "1"
    stacks: Any = _Stacks(reader, prefixes, experts)
    if prefill_reuse:
        stacks = _ep.LayerStacks(reader, prefixes, experts, tensors=TENSORS, make_buffers=_Buffers,
                                 make_loader=_NativeLoader if use_native else None)
    print(f"endeavor_expert_prefill_reuse: {'on' if prefill_reuse else 'off'}", flush=True)
    state = _StreamState(len(moe_entries), stacks, pools,
                         active_slots=slots, idle_slots=idle_slots, idle_s=idle_s, async_decode=async_decode,
                         prefill_slots=prefill_slots, prefill_min_tokens=prefill_min_tokens,
                         base_slots=slot_profile)

    state.top_k = top_k
    state.blocks = [layer.mlp for _, layer, _ in moe_entries]
    if gpu_resolve_requested(gpu_resolve):
        try:
            state.gpu = _GpuResolve(state, experts, top_k)
            print(f"endeavor_expert_gpu_resolve: on top_k={top_k} spin_bound={state.gpu.spin}", flush=True)
        except Exception as exc:  # no coherent(system) kernels here: keep the CPU path
            state.gpu = None
            for pool in pools:
                pool.slot_map = pool.slot_view = None
            print(f"endeavor_expert_gpu_resolve: off (CPU path): {type(exc).__name__}: {exc}", flush=True)
    else:
        print("endeavor_expert_gpu_resolve: off", flush=True)

    for idx, (_layer_id, layer, prefix) in enumerate(moe_entries):
        old = layer.mlp.switch_mlp
        quant = _resolve_quant(snap, old)
        activation = old.activation
        # Drop old SwitchGLU (releasing lazy expert refs) and install streaming module.
        layer.mlp.switch_mlp = StreamingSwitchGLU(prefix, reader, activation, quant, idx, state)

    handle = ExpertStreamHandle(reader, state, slots=slots, native=native_ok)
    object.__setattr__(model, "_endeavor_expert_stream", handle)
    return handle
