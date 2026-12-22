"""scripts/ram_limit.py against the real mlx-vlm classes (no model). Needs mlx-vlm, so run it with a model-server env:
  <server env>/bin/python -I tests/test_ram_limit.py
(skipped by pytest in an env without mlx-vlm)."""
import os
import queue
import subprocess
import sys
import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

os.environ["ENDEAVOR_RAM_LIMIT_GB"] = "36"      # the numbers below are for a 40 GB Mac
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
try:
    import mlx_vlm.server.generation  # noqa: F401
    from mlx_vlm.apc import APCManager
    if not hasattr(APCManager, "_memory_headroom"):
        raise ImportError("mlx-vlm older than 0.7.10")
except ImportError as exc:
    os.environ.pop("ENDEAVOR_RAM_LIMIT_GB")
    raise unittest.SkipTest(f"needs a model-server env ({exc})")
import mlx.core as mx  # noqa: E402
from mlx_vlm import apc  # noqa: E402
from mlx_vlm.models.cache import KVCache  # noqa: E402
from mlx_vlm.server import generation  # noqa: E402

import ram_limit as rl  # noqa: E402

os.environ.pop("ENDEAVOR_RAM_LIMIT_GB")

GIB = rl.GIB
with patch.object(rl.threading, "Thread"):   # the tests drive step() themselves
    rl.apply()


def pools(slots, active=168, prefill=64):
    each = SimpleNamespace(buffers=SimpleNamespace(nbytes=slots * GIB // 10))
    return SimpleNamespace(pressure=False, current_slots=slots, active_slots=active, pressure_slots=prefill, pools=[each])


class Limit(unittest.TestCase):
    def setUp(self):
        self.guard = rl.Guard()
        patch.object(rl, "GUARD", self.guard).start()
        patch.object(self.guard, "look_at_agent").start()
        self.addCleanup(patch.stopall)

    def use(self, gib):
        self.guard.total = lambda: int(gib * GIB)

    def test_the_real_footprint_is_read_and_children_are_found(self):
        self.assertGreater(rl.footprint(os.getpid()), 20 << 20)
        self.assertEqual(rl.footprint(999_999), 0)
        child = subprocess.Popen(["sleep", "20"])
        try:
            real = subprocess.run

            def run(cmd, **kw):
                return SimpleNamespace(stdout=f"{os.getppid()}\n") if cmd[0] == "lsof" else real(cmd, **kw)

            with patch.object(rl.subprocess, "run", run):
                tree = rl.agent_tree()
            self.assertIn(child.pid, tree)
            self.assertNotIn(os.getpid(), tree)
        finally:
            child.kill()
            child.wait()

    def test_the_limit_is_this_macs_ram_minus_4_gb(self):
        for ram, want in ((16, 12), (32, 28), (48, 44)):
            pages = {"SC_PHYS_PAGES": ram * GIB // 16384, "SC_PAGE_SIZE": 16384}
            with patch.object(rl.os, "sysconf", pages.get):
                self.assertEqual(rl.limit_bytes(), want * GIB)
        with patch.dict(os.environ, {"ENDEAVOR_RAM_LIMIT_GB": "20"}):
            self.assertEqual(rl.limit_bytes(), 20 * GIB)

    def test_the_gpu_share_matches_what_mlx_reports(self):
        info = (getattr(mx, "device_info", None) or mx.metal.device_info)()
        self.assertAlmostEqual(rl.gpu_bytes() / GIB, info["max_recommended_working_set_size"] / GIB, delta=2)

    def test_far_below_the_limit_nothing_happens(self):
        self.use(28)
        self.guard.state = pools(168)
        self.guard.step()
        self.assertFalse(self.guard.state.pressure or self.guard.stop_request)

    def test_near_the_limit_the_pools_shrink_and_grow_back_only_when_they_fit(self):
        self.guard.state = s = pools(168)
        self.use(34.5)
        self.guard.step()
        self.assertTrue(s.pressure)
        s.current_slots, s.pools = 64, pools(64).pools        # what the engine does at its next forward pass: 6.4 GiB
        self.use(28)                                          # 28 + 10.4 would be above the soft limit again
        self.guard.step()
        self.assertTrue(s.pressure)
        self.use(20)
        self.guard.step()
        self.assertFalse(s.pressure)

    def test_only_a_lasting_overrun_stops_the_request_with_an_error(self):
        self.guard.busy = True
        self.use(37)
        for _ in range(rl.OVER_SECONDS - 1):
            self.guard.step()
        self.assertFalse(self.guard.stop_request)
        self.guard.step()
        self.assertTrue(self.guard.stop_request)
        removed, box = [], queue.Queue()
        generator = SimpleNamespace(_drain_cancellations=lambda: set(), _cancel=lambda uid: None)
        active = {7: {"rqueue": box}}
        generation.ResponseGenerator._apply_cancellations(generator, SimpleNamespace(remove=lambda uid: removed.append(uid) or True), active)
        self.assertEqual((removed, active), ([7], {}))
        self.assertIn("36 GB RAM limit", str(box.get_nowait()))
        self.assertIsNone(box.get_nowait())
        self.assertFalse(self.guard.stop_request, "the next request must run")

    def cancel_step(self, active, removed=True):
        generator = SimpleNamespace(_drain_cancellations=lambda: set(), _cancel=lambda uid: None)
        generation.ResponseGenerator._apply_cancellations(generator, SimpleNamespace(remove=lambda uid: removed), active)

    def test_falling_below_the_limit_withdraws_the_stop(self):
        self.cancel_step({7: {"rqueue": queue.Queue()}})
        self.use(37)
        for _ in range(rl.OVER_SECONDS):
            self.guard.step()
        self.use(35)                                          # freed in time: under the limit, still above the soft one
        self.guard.step()
        self.assertFalse(self.guard.stop_request)

    def test_seconds_above_the_limit_while_idle_do_not_kill_the_next_request(self):
        self.cancel_step({})
        self.use(37)
        for _ in range(3 * rl.OVER_SECONDS):
            self.guard.step()
        active = {7: {"rqueue": queue.Queue()}}
        self.cancel_step(active)
        self.assertIn(7, active)

    def test_a_request_the_batch_cannot_remove_yet_stays_tracked(self):
        active = {7: {"rqueue": queue.Queue()}}
        self.cancel_step(active)
        self.use(37)
        for _ in range(rl.OVER_SECONDS):
            self.guard.step()
        self.cancel_step(active, removed=False)
        self.assertIn(7, active, "else it generates on, unseen, up to max_tokens")
        self.assertTrue(self.guard.stop_request, "and it is tried again")
        self.cancel_step(active)
        self.assertEqual(active, {})

    def test_a_short_spike_is_forgiven(self):
        self.guard.busy = True
        for gib in (37, 37, 37, 33, 37, 37, 37):
            self.use(gib)
            self.guard.step()
        self.assertFalse(self.guard.stop_request)

    def cached(self):
        manager = apc.APCManager(num_blocks=16, block_size=16)
        kv = KVCache()
        kv.update_and_fetch(mx.ones((1, 2, 64, 8)), mx.ones((1, 2, 64, 8)))
        mx.eval(kv.state)

        def fill():
            manager._exact_cache = OrderedDict((i, SimpleNamespace(prompt_cache=[kv])) for i in range(2))

        fill()
        return manager, fill

    def test_programs_left_open_on_the_mac_do_not_cost_the_conversation_its_cache(self):
        manager, _ = self.cached()
        self.use(25)
        with patch.object(apc, "_free_ram_bytes", lambda: GIB):       # 1 GiB "available": the rest is other programs
            with patch.object(rl, "memory_pressure", lambda: 2):
                self.assertTrue(manager._make_room())
                self.assertEqual(len(manager._exact_cache), 2, "macOS moves idle programs out when we allocate")
            with patch.object(rl, "memory_pressure", lambda: 4):
                self.assertFalse(manager._make_room(), "critical: macOS has nothing left to move out")
        self.assertIn(rl.memory_pressure(), (1, 2, 4))

    def test_the_expert_pools_give_way_before_the_conversation(self):
        manager, fill = self.cached()
        self.guard.state = s = pools(168)                     # 16.8 GiB, 6.4 at the small level
        self.use(35)
        self.guard.manager = lambda: manager
        self.guard.step()
        self.assertTrue(s.pressure)
        self.assertEqual(len(manager._exact_cache), 2, "the next forward pass frees 10 GiB")
        s.current_slots, s.pools = 64, pools(64).pools
        self.guard.step()
        self.assertEqual(len(manager._exact_cache), 2, "35 GiB is allowed; a full copy of a long chat lasts two seconds")
        self.use(36.5)
        self.guard.step()
        self.assertEqual(len(manager._exact_cache), 0, "above the limit with small pools")
        fill()
        s.pressure_slots, s.current_slots = None, 168          # a slot without a small level cannot give anything
        self.guard.step()
        self.assertEqual(len(manager._exact_cache), 0)

    def test_storing_a_snapshot_does_not_ask_for_the_growth_room_twice(self):
        # A dense model at 85k tokens: 8.9 GiB free, a 5.3 GiB snapshot was refused because 11.2 was demanded, and
        # every request read the whole conversation again (minutes).
        manager, _ = self.cached()
        manager.memory_reserve_bytes, manager.memory_max_bytes = GIB // 2, 9 * GIB
        manager._prefill_reserve_bytes = int(5.4 * GIB)
        size = int(5.3 * GIB)
        self.use(27.1)
        self.assertTrue(manager._make_room(size, retain_bytes=size))
        self.assertEqual(manager._prefill_reserve_bytes, int(5.4 * GIB), "only for the call")
        self.use(31)
        self.assertFalse(manager._make_room(size, retain_bytes=size), "5 GiB free: it really does not fit")

    def test_memory_just_released_counts_as_free_at_once(self):
        # A dense model at 85k: the old snapshot (5.3 GiB) was dropped for the new one, but macOS still counted it
        # (footprint 30.9, MLX held 26.5): the new one was refused as well and the conversation was left with neither.
        manager, _ = self.cached()
        manager.memory_reserve_bytes, manager.memory_max_bytes = GIB // 2, 9 * GIB
        manager._prefill_reserve_bytes = int(5.4 * GIB)
        size = int(5.3 * GIB)
        self.use(30.9)
        with patch.object(mx, "get_active_memory", lambda: int(26.5 * GIB)), patch.object(mx, "get_cache_memory", lambda: 0):
            self.assertFalse(manager._make_room(size, retain_bytes=size), "nothing measured yet: the footprint decides")
            self.guard.outside.extend([int(0.4 * GIB)] * 6 + [int(4.4 * GIB)])      # one late reading does not matter
            self.assertTrue(manager._make_room(size, retain_bytes=size))
            self.use(26)                                                            # never above the footprint
            self.assertEqual(self.guard.held(), 26 * GIB)

    def test_the_prompt_cache_gives_way_before_the_limit(self):
        manager, fill = self.cached()
        self.use(10)
        fill()
        self.assertTrue(manager._make_room())
        self.assertEqual(len(manager._exact_cache), 2, "room left: nothing is dropped")
        self.use(35.9)
        self.assertFalse(manager._make_room())
        self.assertEqual(len(manager._exact_cache), 0)
        self.assertIs(self.guard.manager(), manager)


if __name__ == "__main__":
    unittest.main()
