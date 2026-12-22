"""The processed system prompt on SSD (scripts/base_prefix_disk.py), with mlx-vlm's real cache manager and file format.
No model: a tiny K/V cache stands in for the model state. Skipped where mlx-vlm is not installed."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import mlx.core as mx
    from mlx_vlm import apc
    from mlx_vlm.generate import ar
    from mlx_vlm.models.cache import KVCache
    apc.DiskBlockStore.exact_cache_bytes
except (ImportError, AttributeError) as exc:
    raise unittest.SkipTest(f"needs the mlx-vlm of the model server, 0.7.10 or later ({exc})")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import base_prefix_disk as bpd  # noqa: E402

START, USER, SALT = 9001, 9002, 77


def prompt(system: int, tail: int = 40) -> list[int]:
    """A system prompt of ``system`` tokens, then the first user message."""
    return [START, 5] + [10 + i % 900 for i in range(system - 2)] + [START, USER] + [3] * tail


def state(tokens: int, seed: int = 0):
    mx.random.seed(seed)
    layers = []
    for _ in range(2):
        layer = KVCache()
        layer.update_and_fetch(mx.random.normal((1, 1, tokens, 4)), mx.random.normal((1, 1, tokens, 4)))
        layers.append(layer)
    mx.eval([l.state for l in layers])
    return layers


class StaticLengthTests(unittest.TestCase):
    def test_everything_before_the_first_user_message(self) -> None:
        self.assertEqual(bpd.static_length(prompt(3000), START, [USER]), 3000)
        two_systems = prompt(3000)
        two_systems[1000] = START                       # Qwen4 writes the tools and the system prompt as two blocks
        self.assertEqual(bpd.static_length(two_systems, START, [USER]), 3000)

    def test_short_or_missing_is_zero(self) -> None:
        self.assertEqual(bpd.static_length(prompt(bpd.MIN_TOKENS - 1), START, [USER]), 0)
        self.assertEqual(bpd.static_length([START, 5] * 3000, START, [USER]), 0)


class BasePrefixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "model"

    def prefix(self, revision: str = "r1") -> bpd.BasePrefix:
        prefix = bpd.BasePrefix("some/model", revision, root=self.root)
        prefix.salts.add(SALT)
        prefix.marks = (START, [USER])
        return prefix

    def generator(self):
        manager = apc.APCManager(num_blocks=64, block_size=16, overrides={"checkpoint_entries": 2})
        return SimpleNamespace(apc_manager=manager)

    def files(self) -> list[Path]:
        return [p for p in self.root.rglob("*") if p.is_file()]

    def test_a_restart_restores_the_same_state(self) -> None:
        tokens, layers = prompt(2500), state(2500)
        self.assertTrue(self.prefix().save(tuple(tokens[:2500]), layers))
        self.assertEqual(len(self.files()), 1)
        self.assertEqual(stat.S_IMODE(os.stat(self.root).st_mode), 0o700)
        generator, again = self.generator(), self.prefix()          # another process
        self.assertTrue(again.restore(generator, tokens, SALT, 0))
        found, matched = generator.apc_manager.lookup_exact_cache(tokens, extra_hash=SALT)
        self.assertEqual(matched, 2500)
        for want, got in zip(layers, found):
            self.assertTrue(bool(mx.array_equal(want.state[0], got.state[0][..., :2500, :])))
            self.assertTrue(bool(mx.array_equal(want.state[1], got.state[1][..., :2500, :])))

    def test_only_the_agents_own_requests_and_only_when_memory_has_less(self) -> None:
        tokens = prompt(2500)
        self.prefix().save(tuple(tokens[:2500]), state(2500))
        generator, prefix = self.generator(), self.prefix()
        self.assertFalse(prefix.restore(generator, tokens, SALT + 1, 0))      # a helper, a picture or another program
        self.assertFalse(prefix.restore(generator, tokens, SALT, 2500))       # memory already holds the system prompt
        changed = [*tokens]
        changed[700] += 1                                                     # another system prompt
        self.assertFalse(prefix.restore(generator, changed, SALT, 0))
        self.assertFalse(self.prefix("r2").restore(generator, tokens, SALT, 0))   # another model revision

    def test_plan_marks_the_boundary_once_and_only_without_a_file(self) -> None:
        tokens, prefix = prompt(2500), self.prefix()
        row = lambda **kw: {"full_input_ids": list(tokens), "prefix_len": 0, "extra_hash": SALT, "checkpoint_lengths": [2530], **kw}
        fresh, helper, warm, off = row(), row(extra_hash=1), row(prefix_len=2510), row(checkpoint_lengths=[])
        prefix.plan(None, [fresh, None, helper, warm, off])
        self.assertEqual(fresh["checkpoint_lengths"], [2500, 2530])
        self.assertEqual([helper["checkpoint_lengths"], warm["checkpoint_lengths"], off["checkpoint_lengths"]], [[2530], [2530], []])
        layers = state(2500)
        batch = SimpleNamespace(_apc_meta=[fresh], prompt_cache=layers, _row_real_tokens_processed=lambda i: self.at)
        self.at = 2000
        prefix.store_due(batch)
        self.assertEqual(self.files(), [])
        self.at = 2500
        prefix.store_due(batch)
        self.assertEqual(len(self.files()), 1)
        self.assertEqual(fresh["checkpoint_stored"], 2500)          # mlx-vlm goes on with its own next checkpoint
        again = row()
        prefix.plan(None, [again])
        self.assertEqual(again["checkpoint_lengths"], [2530])

    def test_no_user_token_reaches_the_file(self) -> None:
        tokens, prefix = prompt(2500), self.prefix()
        prefix.save(tuple(tokens[:2500]), state(2500))
        saved, _salt, _cache = prefix.store()._load_exact_cache_file(next(iter(prefix.store()._exact_index.values())), min_capacity_tokens=None)
        self.assertEqual(list(saved), tokens[:2500])

    def test_the_last_three_are_kept_and_old_ones_expire(self) -> None:
        prefix, prompts = self.prefix(), [tuple([START, n] + list(range(2300))) for n in range(5)]
        for n, tokens in enumerate(prompts):
            prefix.save(tokens, state(8, n))
            for path in self.files():
                os.utime(path, (path.stat().st_mtime - 10,) * 2)
        self.assertEqual([prefix.exists(prefix.key(t)) for t in prompts], [False, False, True, True, True])
        path = prefix.store()._exact_index[prefix._number(prefix.key(prompts[4]))]
        os.utime(path, (1, 1))
        prefix.clean()
        self.assertEqual([prefix.exists(prefix.key(t)) for t in prompts], [False, False, True, True, False])

    def test_a_damaged_file_is_dropped_and_not_tried_again(self) -> None:
        tokens = tuple(prompt(2500)[:2500])
        self.prefix().save(tokens, state(2500))
        self.files()[0].write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00not a snapshot")
        prefix = self.prefix()
        self.assertIsNone(prefix.load(tokens))
        self.assertIsNone(prefix.load(tokens))


class HookTests(unittest.TestCase):
    def test_a_fault_never_reaches_the_request(self) -> None:
        saved = {(o, n): getattr(o, n) for o, n in (
            (apc, "semantic_extra_hash"), (ar.BatchGenerator, "_apc_pick_for"), (ar.BatchGenerator, "_build_apc_meta_for_cold"),
            (ar.BatchGenerator, "_build_mixed_prompt_batch"), (ar.PromptProcessingBatch, "_store_apc_exact_checkpoints"))}
        self.addCleanup(lambda: (delattr(ar.BatchGenerator, bpd._MARKER), [setattr(o, n, v) for (o, n), v in saved.items()]))
        broken = mock.Mock(salts=set())
        broken.restore.side_effect = broken.plan.side_effect = OSError("disk full")
        with mock.patch.object(ar.BatchGenerator, "_apc_pick_for", lambda self, seq, **kw: None), \
                mock.patch.object(ar.BatchGenerator, "_build_apc_meta_for_cold", lambda self, ids, kw: [None]):
            self.assertTrue(bpd.apply(broken))
            generator = SimpleNamespace(apc_manager=object(), _apc_extra_hash=lambda kw: 0)
            self.assertIsNone(ar.BatchGenerator._apc_pick_for(generator, (0, [1, 2], 5, None, None, None)))
            self.assertEqual(ar.BatchGenerator._build_apc_meta_for_cold(generator, [[1]], [None]), [None])
            media = {"audio": None, "video": None, "second_per_grid_ts": ()}       # what mlx-vlm 0.8.4 sends for plain text
            salt = apc.semantic_extra_hash(tenant=bpd.main_tenant(), image_hash=0, media=media)
            self.assertEqual(broken.salts, {salt})
            for other in ({"tenant": "endeavor-th-background"}, {"tenant": bpd.main_tenant(), "image_hash": 5},
                          {"tenant": bpd.main_tenant(), "media": {"audio": mx.ones((2,))}}, {}):
                apc.semantic_extra_hash(**other)
            self.assertEqual(broken.salts, {salt})


if __name__ == "__main__":
    unittest.main()
