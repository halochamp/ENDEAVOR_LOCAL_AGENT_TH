# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""Agent TH uses at most this Mac's RAM minus 4 GiB: 12 of 16, 28 of 32, 44 of 48.

Counted: model server + agent (desktop server or CLI) + the agent's child processes, as physical footprint (Activity
Monitor's "Memory"). Three steps, mildest first:

1. Before a prompt is read: the prompt cache's own admission check (``APCManager._make_room``) sees the room left under the
   limit. Old conversation snapshots are dropped only when that room is not enough. The RAM the Mac has free at that moment
   does not count: programs left open would cost the conversation its cache, while macOS compresses or swaps them out as soon
   as we allocate. Only when macOS reports critical pressure (nothing left to move out) does the free RAM count again.
2. Every second, from 2 GiB below the limit: free MLX's unused buffers and let an SSD Stream engine work with half of its
   expert pool (slower, same text) until there is room again. Snapshots go only above the limit: rebuilding a pool takes a
   second, reading a long conversation again takes minutes.
3. Still above the limit after OVER_SECONDS: the running request ends with an error the user can read, instead of the Mac
   swapping.

``ENDEAVOR_RAM_LIMIT_GB`` overrides the limit. Installed only in the model server Agent TH starts itself; ``limit_bytes`` is
also read by context_budget.py (no MLX import at module level).
"""
from __future__ import annotations

import collections
import ctypes
import functools
import os
import statistics
import struct
import subprocess
import threading
import weakref

GIB = 1 << 30
LEFT_FOR_THE_MAC = 4 * GIB


def limit_bytes() -> int:
    override = os.environ.get("ENDEAVOR_RAM_LIMIT_GB")
    if override:
        return int(float(override) * GIB)
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") - LEFT_FOR_THE_MAC


def gpu_bytes() -> int:
    """How much of the RAM macOS lets the GPU keep resident: two thirds up to 36 GB, three quarters above, or the user's own
    ``iogpu.wired_limit_mb``. Known without importing MLX."""
    chosen, size = ctypes.c_int(0), ctypes.c_size_t(4)
    _libproc().sysctlbyname(b"iogpu.wired_limit_mb", ctypes.byref(chosen), ctypes.byref(size), None, 0)
    if chosen.value > 0:
        return chosen.value << 20
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return ram * 2 // 3 if ram <= 36 * GIB else ram * 3 // 4


@functools.lru_cache(maxsize=1)
def _libproc():
    return ctypes.CDLL("/usr/lib/libproc.dylib")


LIMIT = limit_bytes()
SOFT = LIMIT - 2 * GIB
OVER_SECONDS = 5
AGENT_PORT = int(os.environ.get("AGENT_SERVER_PORT") or 8765)
_OTHERS_EVERY = 5            # seconds between two looks at the agent's process tree


def footprint(pid: int) -> int:
    buf = ctypes.create_string_buffer(512)
    if _libproc().proc_pid_rusage(int(pid), 4, ctypes.byref(buf)):
        return 0             # gone, or not ours
    return struct.unpack_from("=Q", buf.raw, 72)[0]


def memory_pressure() -> int:
    """macOS memory pressure: 1 normal, 2 warning, 4 critical."""
    level, size = ctypes.c_int(1), ctypes.c_size_t(4)
    _libproc().sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(level), ctypes.byref(size), None, 0)
    return level.value


def agent_tree() -> list[int]:
    """The agent and everything it started (TTS, OCR, bash tools ...): the desktop server on its port, or the CLI that
    started this model server."""
    roots = subprocess.run(["lsof", "-nP", f"-iTCP:{AGENT_PORT}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True, timeout=5)
    tree = {int(p) for p in roots.stdout.split()}
    table = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True, timeout=5).stdout
    rows = [line.split(None, 2) for line in table.splitlines()]
    tree |= {int(row[0]) for row in rows if len(row) == 3 and int(row[0]) == os.getppid()
             and ("endeavor_agent.py" in row[2] or "agent_server.py" in row[2])}
    while tree:
        more = {int(row[0]) for row in rows if int(row[1]) in tree} - tree
        if not more:
            break
        tree |= more
    return sorted(tree - {os.getpid()})


class Guard:
    def __init__(self):
        self.others = 0
        self.manager = lambda: None      # weakref to the live APCManager
        self.state = None                # the SSD Stream engine's state, if any
        self.busy = False                # a request is running (told by the model thread)
        self.over = 0                    # seconds in a row a running request was above the limit after everything was freed
        self.stop_request = False
        self.outside = collections.deque(maxlen=10)   # footprint that is not MLX's, one reading a second
        self._tick = 0
        self._soft = False

    def total(self) -> int:
        return footprint(os.getpid()) + self.others

    def note_outside(self) -> None:
        import mlx.core as mx

        self.outside.append(footprint(os.getpid()) - mx.get_active_memory() - mx.get_cache_memory())

    def held(self) -> int:
        """total(), but memory MLX released a moment ago counts as free at once: macOS takes it out of the footprint later,
        and a dropped snapshot of several GiB would still look like it is there when the next one is weighed."""
        import mlx.core as mx

        total = self.total()
        if not self.outside:
            return total
        return min(total, mx.get_active_memory() + mx.get_cache_memory() + int(statistics.median(self.outside)) + self.others)

    def look_at_agent(self) -> None:
        try:
            self.others = sum(footprint(pid) for pid in agent_tree())
        except Exception:                # keep the last value: a slow lsof must not stop the guard
            pass

    def pool_growth(self) -> int:
        """Bytes the pools take when they go back from the reduced level to the full one."""
        s = self.state
        if s is None or not s.pressure or s.current_slots >= s.active_slots:
            return 0
        now = sum(p.buffers.nbytes for p in s.pools)
        return now * s.active_slots // s.current_slots - now

    def pool_spare(self) -> int:
        """Bytes the pools give back at the next forward pass when they go to the reduced level."""
        s = self.state
        if s is None or not s.pressure_slots or s.current_slots <= s.pressure_slots:
            return 0
        now = sum(p.buffers.nbytes for p in s.pools)
        return now - now * s.pressure_slots // s.current_slots

    def step(self) -> None:
        import mlx.core as mx

        if self._tick % _OTHERS_EVERY == 0:
            self.look_at_agent()
        self._tick += 1
        total = self.total()
        if total <= SOFT:
            self.over, self.stop_request = 0, False
            if self._soft and total + self.pool_growth() <= SOFT:
                self._soft = False
                if self.state is not None:
                    self.state.pressure = False
                print(f"endeavor_ram_limit: normal again total={total / GIB:.1f}GiB", flush=True)
            return
        if not self._soft:
            print(f"endeavor_ram_limit: total={total / GIB:.1f}GiB (agent {self.others / GIB:.1f}) near the limit "
                  f"{LIMIT / GIB:.0f}GiB: freeing buffers, then pools, then old snapshots", flush=True)
        self._soft = True
        if self.state is not None:
            self.state.pressure = True   # applied by the engine itself at its next forward pass
        mx.clear_cache()
        manager = self.manager()
        if manager is not None and self.total() > LIMIT:   # between the two limits the next request's own check decides
            manager._make_room()
            mx.clear_cache()
        self.over = self.over + 1 if self.busy and self.total() > LIMIT else 0
        announced, self.stop_request = self.stop_request, self.over >= OVER_SECONDS   # withdrawn as soon as it fits again
        if self.stop_request and not announced:
            print(f"endeavor_ram_limit: still {self.total() / GIB:.1f}GiB after {self.over}s: stopping the running request", flush=True)

    def run(self) -> None:
        wait = threading.Event()
        while not wait.wait(1.0):
            try:
                self.note_outside()
                self.step()
            except Exception as exc:
                print(f"endeavor_ram_limit: check failed ({type(exc).__name__}: {exc})", flush=True)


GUARD = Guard()


def watch_engine(state) -> None:
    GUARD.state = state


def apply() -> None:
    import mlx.core as mx
    from mlx_vlm import apc
    from mlx_vlm.server import generation

    original_headroom = apc.APCManager._memory_headroom

    def _memory_headroom(self):
        GUARD.manager = weakref.ref(self)
        # MLX's unused buffers and the pools' spare part count as room: both are released before the conversation grows.
        room = LIMIT - GUARD.held() + mx.get_cache_memory() + GUARD.pool_spare()
        if self._working_set_bytes is not None:
            room = min(room, self._working_set_bytes - mx.get_active_memory())
        return min(room, original_headroom(self)) if memory_pressure() >= 4 else room

    apc.APCManager._memory_headroom = _memory_headroom

    original_make_room = apc.APCManager._make_room

    def _make_room(self, allocation_bytes=0, *, retain_bytes=0):
        """To store a snapshot mlx-vlm asks for its size AND for a second copy the live conversation may need to grow.
        When it stores, that growth copy is already part of the RAM in use, so one of the two is enough."""
        if not retain_bytes:
            return original_make_room(self, allocation_bytes)
        with self.lock:
            growth = self._prefill_reserve_bytes
            self._prefill_reserve_bytes = max(0, growth - allocation_bytes)
            try:
                return original_make_room(self, allocation_bytes, retain_bytes=retain_bytes)
            finally:
                self._prefill_reserve_bytes = growth

    apc.APCManager._make_room = _make_room

    original_cancel = generation.ResponseGenerator._apply_cancellations   # the model thread, between tokens and prompt chunks

    def _apply_cancellations(self, batch_gen, active):
        original_cancel(self, batch_gen, active)
        GUARD.busy = bool(active)
        if GUARD.stop_request and batch_gen is not None and active:
            error = MemoryError(f"Agent TH reached its {LIMIT / GIB:.0f} GB RAM limit and stopped this request. "
                                "Compact or clear the conversation, then try again.")
            for uid in list(active):
                if batch_gen.remove(uid):   # False = not removable at this moment: tried again at the next call
                    generation._notify_queues([active.pop(uid)["rqueue"]], error, None)
                    GUARD.stop_request, GUARD.over = False, 0

    generation.ResponseGenerator._apply_cancellations = _apply_cancellations
    mx.set_memory_limit(LIMIT)           # above it MLX waits for running work and frees buffers before allocating
    threading.Thread(target=GUARD.run, name="endeavor-ram-limit", daemon=True).start()
    print(f"endeavor_ram_limit: on limit={LIMIT / GIB:.0f}GiB soft={SOFT / GIB:.0f}GiB", flush=True)
