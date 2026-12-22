# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""Prompt chunks on SSD Stream slots: read only the experts RAM does not already hold, and leave the useful ones there.

Without this every prompt chunk bypasses the per-layer pools: a short follow-up reads all its experts from SSD and throws
them away, a longer one reads every whole layer again whatever is already resident, and the first decoded tokens then
read the same experts once more. Used by ``qwen4_expert_stream`` (slot flag ``expert_prefill_reuse``). Lossless: only
where the bytes come from changes.
"""
from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import mlx.core as mx
import numpy as np

_COPY_POOL = ThreadPoolExecutor(6, thread_name_prefix="expert-copy")  # memmove releases the GIL: ~75 GiB/s with 4+ threads vs ~11 with 1


def copy_rows(dst: Any, src: Any, pairs: list[tuple[int, int]]) -> None:
    """Copy experts ``(dst_slot, src_slot)`` between two buffer sets in RAM (much cheaper than re-reading them)."""
    if not pairs:
        return
    plan = [(d.ctypes.data, s.ctypes.data, per) for d, s, per in zip(dst.raw, src.raw, dst.per)]

    def run(part: list[tuple[int, int]]) -> None:
        for to, frm in part:
            for d, s, per in plan:
                ctypes.memmove(d + to * per, s + frm * per, per)

    step = max(1, -(-len(pairs) // 6))
    for job in [_COPY_POOL.submit(run, pairs[i : i + step]) for i in range(0, len(pairs), step)]:
        job.result()


_TAIL_ROUTES = 2560  # the last 256 tokens x top-10


def rank_experts(ids: np.ndarray, experts: int) -> list[int]:
    """The distinct experts of a chunk, coldest first: use at the end of the chunk predicts the decode that follows."""
    total = np.bincount(ids, minlength=experts)
    score = total / max(1, ids.size) + 4.0 * np.bincount(ids[-_TAIL_ROUTES:], minlength=experts) / min(max(1, ids.size), _TAIL_ROUTES)
    order = np.argsort(score, kind="stable")
    return [int(e) for e in order if total[e]]


class PrefillPool:
    """Bulk operations of a per-layer LRU pool. The pool class provides ``lock``, ``where`` (expert -> slot, coldest first),
    ``free``, ``pending``, ``buffers``, ``slot_view``, ``slots``, ``place``, ``forget`` and ``publish_pending``."""

    def place_many(self, ranked: list[int]) -> tuple[dict[int, int], int]:
        """Make every expert of ``ranked`` (coldest first, at most ``slots``) resident and wait for the bytes.

        Returns (expert -> slot, number read from SSD). The LRU order ends with the hottest expert."""
        keep, loaded = set(ranked), []
        with self.lock:
            try:
                self.publish_pending()
                slot_of = {}
                for expert in ranked:
                    slot, hit = self.place(expert, keep, publish=False)
                    slot_of[expert] = slot
                    if not hit:
                        loaded.append(expert)
                self.wait_slots([slot_of[e] for e in loaded])
            except BaseException:
                self.forget(loaded)  # a half-read expert must never be served later
                raise
        return slot_of, len(loaded)

    def adopt(self, src: Any, ranked: list[int]) -> None:
        """Copy ``ranked`` experts (coldest first; ``src`` row = expert id) into this pool instead of re-reading them."""
        ranked = ranked[-self.slots :]
        keep, pairs = set(ranked), []
        with self.lock:
            self.publish_pending()
            for expert in ranked:
                slot = self.where.get(expert)
                if slot is None:
                    if self.free:
                        slot = self.free.pop()
                    else:
                        victim = next(e for e in self.where if e not in keep)
                        slot = self.where.pop(victim)
                        self.buffers.finish([slot])
                        if self.slot_view is not None:
                            self.slot_view[victim] = -1
                    pairs.append((slot, expert))
                    self.where[expert] = slot
                self.where.move_to_end(expert)
            copy_rows(self.buffers, src, pairs)
            if self.slot_view is not None:
                for slot, expert in pairs:
                    self.slot_view[expert] = slot

    def reserve_free(self, count: int, keep: set[int]) -> None:
        """Evict the coldest experts outside ``keep`` until ``count`` slots are free for the next pass's read-ahead."""
        with self.lock:
            need = count - len(self.free) - len(self.pending)
            for victim in [e for e in self.where if e not in keep][: max(0, need)]:
                slot = self.where.pop(victim)
                self.buffers.finish([slot])
                if self.slot_view is not None:
                    self.slot_view[victim] = -1
                self.free.append(slot)

    def wait_slots(self, slots: list[int]) -> None:
        jobs: list[Any] = []
        for s in slots:
            jobs.extend(self.buffers.loading.pop(s, []))
        if jobs:
            self.reader.wait(jobs)


class LayerStacks:
    """Two whole-layer buffers (row = expert id) for a prompt chunk that routes to more experts than a pool holds.

    Only the experts the chunk needs are filled: resident ones are copied from the pool, the rest are read from SSD. While
    layer L computes, layer L+1's buffer is already being filled with the experts L+1's router is predicted to pick."""

    def __init__(self, reader: Any, prefixes: list[str], experts: int, *, tensors: tuple[str, ...],
                 make_buffers: Callable[[Any, str, int], Any], make_loader: Callable[[Any, list], Any] | None):
        self.reader = reader
        self.prefixes = prefixes
        self.experts = experts
        self.tensors = tensors
        self.make_buffers = make_buffers
        self.make_loader = make_loader          # native reader, None = Python threads
        self.sets: list[Any] | None = None
        self.holds: list[int | None] = [None, None]
        self.have: list[set[int]] = [set(), set()]
        self.jobs: list[list[Any]] = [[], []]
        self.loaders: dict[int, Any] = {}

    def _open(self, layer_idx: int) -> int:
        """The buffer index for ``layer_idx``, emptied first when it still holds another layer."""
        side = layer_idx % 2
        if self.sets is None:
            self.sets = [self.make_buffers(self.reader, self.prefixes[0], self.experts) for _ in range(2)]
            for idx, loader in self.loaders.items():
                loader.rebase(self.sets[idx % 2])
        if self.holds[side] != layer_idx:
            self._settle(side)
            self.holds[side], self.have[side] = layer_idx, set()
        return side

    def _settle(self, side: int) -> None:
        jobs, self.jobs[side] = self.jobs[side], []
        try:
            self.reader.wait(jobs)
        except Exception:
            pass

    def _submit(self, side: int, layer_idx: int, expert: int) -> None:
        assert self.sets is not None
        buffers, metas = self.sets[side], [self.reader.meta[self.prefixes[layer_idx] + n] for n in self.tensors]
        if self.make_loader is not None and layer_idx not in self.loaders:
            try:
                self.loaders[layer_idx] = self.make_loader(buffers, metas)
            except Exception:
                self.make_loader = None
        loader = self.loaders.get(layer_idx)
        if loader is not None:
            self.jobs[side].append(loader.load(expert, expert))
        else:
            for (fd, start, _, _, _), raw, per in zip(metas, buffers.raw, buffers.per):
                self.jobs[side].append(
                    self.reader.pool.submit(
                        self.reader._fill, fd, memoryview(raw[expert * per : (expert + 1) * per]), start + expert * per
                    )
                )
        self.reader.bytes += sum(buffers.per)

    def begin(self, layer_idx: int, experts: list[int]) -> int:
        """Start reading the ``experts`` this layer's buffer does not have yet. Returns how many were queued."""
        side = self._open(layer_idx)
        fresh = [e for e in experts if e not in self.have[side]]
        for expert in fresh:
            self._submit(side, layer_idx, expert)
            self.have[side].add(expert)
        return len(fresh)

    def fill(self, layer_idx: int, experts: list[int], pool: PrefillPool) -> tuple[Any, int]:
        """Every expert of ``experts`` complete in this layer's buffer. Returns (buffers, number read just now)."""
        side = self._open(layer_idx)
        assert self.sets is not None
        buffers = self.sets[side]
        try:
            with pool.lock:
                pool.publish_pending()
                resident = [(e, pool.where[e]) for e in experts if e in pool.where and e not in self.have[side]]
                pool.wait_slots([slot for _, slot in resident])
                self.have[side].update(e for e, _ in resident)
                read = self.begin(layer_idx, experts)
                copy_rows(buffers, pool.buffers, resident)
            jobs, self.jobs[side] = self.jobs[side], []
            self.reader.wait(jobs)
        except BaseException:
            self._settle(side)
            self.holds[side], self.have[side] = None, set()
            raise
        return buffers, read

    def forget(self) -> None:
        """Settle every read in flight (before the files are closed)."""
        for side in (0, 1):
            self._settle(side)
            self.holds[side], self.have[side] = None, set()

    def release(self) -> None:
        if self.sets is None:
            return
        for side in (0, 1):
            self._settle(side)
        self.sets = None
        self.holds, self.have = [None, None], [set(), set()]
        for loader in self.loaders.values():
            loader.buffers = None  # do not keep the freed memory alive; _open() rebases before the next read
        mx.clear_cache()
