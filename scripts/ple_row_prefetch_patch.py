"""Read the PLE rows of one decode token in parallel (slot flag ``ple_prefetch``).

Qwen4-family models keep their n-gram PLE tables (tens of GiB) in an external mmap store. For every decoded
token the HOST reads ``ngram_heads`` rows from it (16 per token) before the layer that owns the PLE can be submitted, so the
GPU idles meanwhile. mlx-vlm's ``QuantizedMMapNGramEmbedding._read_rows`` takes those rows with numpy fancy-indexing on
memmaps: the page faults happen one after another and the GIL is held while numpy touches the pages (a thread pool that only
touches pages does not help, measured 5.8 ms).

Measured on a Qwen4-family checkpoint (fresh ids, ABAB x3): 4.83 ms per lookup -> 1.39 ms,
outputs bit-identical. This wrapper issues ``os.pread`` for every needed row of every tensor in a thread pool (a syscall
releases the GIL, so the SSD sees a queue of requests), then calls the ORIGINAL ``_read_rows``, which now finds the pages in the
page cache. Lossless by construction: the original reads and builds every value; the prefetch only warms the cache and is
best effort (any failure is swallowed, the original still runs).

``ENDEAVOR_PLE_PREFETCH=0|1|measure`` overrides the slot flag for A/B runs (handled by the launcher).
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

_PATCH_FLAG = "_endeavor_ple_row_prefetch"
_WORKERS = 16
_MIN_ROWS = 2                      # one row has nothing to overlap with

_pool: ThreadPoolExecutor | None = None
_fds: dict[str, int] = {}
_lock = threading.Lock()
stats = {"calls": 0, "jobs": 0, "errors": 0, "lookups": 0, "seconds": 0.0}
_LOG_EVERY = 100                  # ENDEAVOR_PLE_PREFETCH_LOG=1 prints the mean lookup time every this many lookups
_window = {"n": 0, "seconds": 0.0}


def _fd(path: str) -> int:
    fd = _fds.get(path)
    if fd is None:
        with _lock:
            fd = _fds.get(path)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                _fds[path] = fd
    return fd


def _row_jobs(store, row_ids) -> list[tuple[int, int, int]]:
    """(fd, length, file offset) for every byte range the original read would touch for ``row_ids``."""
    jobs: list[tuple[int, int, int]] = []
    ids = [int(r) for r in row_ids]
    interleaved = getattr(store, "_interleaved", None)
    if interleaved is not None:
        stride = int(interleaved.strides[0])
        base = int(interleaved.offset)
        fd = _fd(str(interleaved.filename))
        for r in ids:
            jobs.append((fd, stride, base + r * stride))
        return jobs
    names = tuple(getattr(store, "_tensor_names", ()))
    for start, end, arrays in getattr(store, "_shards", ()):
        for r in ids:
            if start <= r < end:
                for name in names:
                    a = arrays[name]
                    row_bytes = int(a.strides[0])
                    jobs.append((_fd(str(a.filename)), row_bytes, int(a.offset) + (r - start) * row_bytes))
    return jobs


def _prefetch(store, row_ids) -> None:
    global _pool
    try:
        ids = list(row_ids)
        if len(ids) < _MIN_ROWS:
            return
        jobs = _row_jobs(store, ids)
        if not jobs:
            return
        if _pool is None:
            with _lock:
                if _pool is None:
                    _pool = ThreadPoolExecutor(_WORKERS, thread_name_prefix="ple-prefetch")
        stats["calls"] += 1
        stats["jobs"] += len(jobs)
        for _ in _pool.map(lambda j: os.pread(j[0], j[1], j[2]), jobs):
            pass
    except Exception:                                   # best effort: the original read below does the real work
        stats["errors"] += 1


def _record(seconds: float) -> None:
    stats["lookups"] += 1
    stats["seconds"] += seconds
    _window["n"] += 1
    _window["seconds"] += seconds
    if _window["n"] >= _LOG_EVERY and os.environ.get("ENDEAVOR_PLE_PREFETCH_LOG", "").strip() == "1":
        print(f"endeavor_ple_prefetch: lookups={stats['lookups']} mean_ms={1e3 * _window['seconds'] / _window['n']:.3f} "
              f"prefetch={'on' if _mode['prefetch'] else 'off'}", flush=True)
        _window["n"], _window["seconds"] = 0, 0.0


_mode = {"prefetch": True}


def apply(prefetch: bool = True) -> bool:
    """Wrap ``QuantizedMMapNGramEmbedding._read_rows``; True when installed (or already installed).

    ``prefetch=False`` only times the original read (A/B measurement mode, ENDEAVOR_PLE_PREFETCH=measure)."""
    try:
        from mlx_vlm.models.qwen4_exp import ple_storage
    except Exception:
        return False
    cls = getattr(ple_storage, "QuantizedMMapNGramEmbedding", None)
    original = getattr(cls, "_read_rows", None)
    if cls is None or original is None:
        return False
    _mode["prefetch"] = bool(prefetch)
    if getattr(original, _PATCH_FLAG, False):
        return True

    def _read_rows(self, row_ids):
        started = time.perf_counter()
        if _mode["prefetch"]:
            _prefetch(self, row_ids)
        result = original(self, row_ids)
        elapsed = time.perf_counter() - started
        _record(elapsed)
        if len(row_ids) >= 64 and os.environ.get("ENDEAVOR_PLE_PREFETCH_LOG", "").strip() == "1":     # a prefill chunk, not a decode token
            print(f"endeavor_ple_prefetch: big lookup rows={len(row_ids)} ms={1e3 * elapsed:.1f} "
                  f"prefetch={'on' if _mode['prefetch'] else 'off'}", flush=True)
        return result

    setattr(_read_rows, _PATCH_FLAG, True)
    _read_rows.__wrapped__ = original
    cls._read_rows = _read_rows
    print(f"endeavor_ple_prefetch: {'on' if prefetch else 'measure only'} workers={_WORKERS}", flush=True)
    return True
