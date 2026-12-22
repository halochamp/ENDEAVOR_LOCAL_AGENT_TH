"""LLM-free gate for context_budget: real-token counting, and a window that moves only when the ceiling forces it."""
import dataclasses
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_TMP = tempfile.TemporaryDirectory(prefix="context-budget-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

import context_budget as cb  # noqa: E402
import model_slots  # noqa: E402
import user_settings  # noqa: E402

STATIC = 21_000


def step(i, words=4000):
    return [AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": "read_file", "args": {"path": f"/f{i}"}}]),
            ToolMessage(content=f"{i} " + "word " * words, tool_call_id=f"c{i}", name="read_file")]


def no_orphans(messages):
    seen = set()
    for m in messages:
        if isinstance(m, AIMessage):
            seen.update(call["id"] for call in m.tool_calls)
        elif isinstance(m, ToolMessage) and m.tool_call_id not in seen:
            return False
    return True


class Window(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(cb, "static_tokens", return_value=STATIC).start()
        patch.object(cb, "max_tokens", return_value=128_000).start()

    def grow(self, new_turn_every=0, steps=120):
        """Every request of a growing conversation: (messages sent, did the prefix survive)."""
        msgs, previous, moves = [HumanMessage(content="first request")], None, 0
        for i in range(steps):
            if new_turn_every and i and i % new_turn_every == 0:
                msgs = msgs + [AIMessage(content=f"answer {i}"), HumanMessage(content=f"request {i}")]
            msgs = msgs + step(i)
            sent = cb.fit_window(msgs)
            latest = [m for m in msgs if isinstance(m, HumanMessage)][-1]
            self.assertIn(latest, sent, "the current request left the window")
            self.assertTrue(no_orphans(sent))
            self.assertLessEqual(cb.total(sent), cb.max_tokens())
            self.assertIs(sent[-1], msgs[-1])
            if previous is not None and sent[:len(previous)] != previous:
                moves += 1
                self.assertGreater(cb.total(previous) + 2 * 4100, cb.max_tokens(), "the window moved below the ceiling")
                self.assertLess(cb.total(sent), cb.max_tokens() * 3 // 4 + 1000)
            previous = sent
        return moves

    def test_one_long_turn_keeps_its_prefix_between_slides(self):
        # 120 steps x ~4k tokens = 480k; each slide frees ~32k, so about (480-117)/32 = 12 cuts, never one per step.
        self.assertIn(self.grow(), range(8, 16))

    def test_many_turns_keep_their_prefix_between_slides(self):
        self.assertIn(self.grow(new_turn_every=3), range(8, 16))

    def test_a_continue_note_of_the_graph_does_not_replace_the_question(self):
        """graph.py adds a user message when an answer is not finished; the window kept only that note."""
        question = HumanMessage(content="the user's question")
        msgs = [question, *[m for i in range(30) for m in step(i)], cb.continue_note(content="Continue: the tool never ran.")]
        msgs += [m for i in range(30, 60) for m in step(i)]
        sent = cb.fit_window(msgs)
        self.assertLess(len(sent), len(msgs))
        self.assertIs(sent[0], question)
        self.assertLessEqual(cb.total(sent), cb.max_tokens())

    def test_the_mark_of_a_continue_note_never_reaches_the_model(self):
        from langchain_openai.chat_models.base import _convert_message_to_dict
        self.assertEqual(_convert_message_to_dict(cb.continue_note(content="go on")), {"role": "user", "content": "go on"})

    def test_below_the_ceiling_the_list_is_returned_untouched(self):
        msgs = [HumanMessage(content="hi"), *step(1)]
        self.assertIs(cb.fit_window(msgs), msgs)

    def test_a_small_static_difference_does_not_move_the_cut(self):
        msgs = [HumanMessage(content="first request")] + [m for i in range(60) for m in step(i)]
        with patch.object(cb, "static_tokens", return_value=STATIC - 200):
            other = cb.window_start(msgs)
        self.assertEqual(cb.window_start(msgs), other)
        self.assertGreater(other, 0)

    def test_the_newest_step_is_never_dropped(self):
        msgs = [HumanMessage(content="read it"), *step(1), *step(2, words=200_000)]
        sent = cb.fit_window(msgs)
        self.assertEqual(sent, [msgs[0], *msgs[-2:]])


class Display(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.dict(cb.ctx_stats).start()
        patch.object(cb, "static_tokens", return_value=STATIC).start()

    def test_a_new_chat_already_carries_the_static_part(self):
        cb.note_state([])
        self.assertEqual(cb.snapshot(), (STATIC, cb.max_tokens()))

    def test_request_then_generation_then_the_servers_own_count(self):
        msgs = [HumanMessage(content="hello " * 100)]
        with cb.track():
            cb.note_request(msgs)
            estimate = cb.snapshot()[0]
            self.assertEqual(estimate, cb.total(msgs))
            for _ in range(7):
                cb.note_generated()
            self.assertEqual(cb.snapshot()[0], estimate + 7)
            cb.note_usage({"input_tokens": 20_000, "output_tokens": 9})
            self.assertEqual(cb.snapshot()[0], 20_009)
            cb.note_request(msgs)
            self.assertEqual(cb.snapshot()[0], 20_000, "the next request starts from the corrected number")

    def test_the_background_warm_up_does_not_move_the_display(self):
        cb.note_state([])
        cb.note_request([HumanMessage(content="hi")])
        cb.note_usage({"input_tokens": 5, "output_tokens": 5})
        self.assertEqual(cb.snapshot()[0], STATIC)

    def test_the_coloured_parts_add_up_to_the_servers_static_count(self):
        import react
        with patch.object(react, "active_static_request", return_value=("system text " * 50, [{"name": "tool " * 100}])):
            system, tools = cb.static_parts()
        self.assertEqual(system + tools, STATIC)
        self.assertGreater(system, 0)
        self.assertGreater(tools, 0)

    def test_a_thinking_chunk_is_marked_and_its_text_stays_out_of_the_message(self):
        from langchain_core.messages import AIMessageChunk
        from llm import ThinkingChunk, build_llm
        def chunk(**delta):
            return build_llm()._convert_chunk_to_generation_chunk({"choices": [{"delta": {"role": "assistant", **delta}}]}, AIMessageChunk, None)
        think, answer = chunk(content="", reasoning_content="SECRET"), chunk(content="hi", reasoning_content=None)
        self.assertIsInstance(think, ThinkingChunk)
        self.assertNotIsInstance(answer, ThinkingChunk)
        merged = think + answer
        self.assertEqual(merged.text, "hi")
        self.assertNotIn("SECRET", repr(merged))

    def test_a_stopped_turn_is_counted_again(self):
        cb.note_state([])
        with self.assertRaises(RuntimeError), cb.track():
            cb.note_request([HumanMessage(content="hi")])
            raise RuntimeError
        self.assertTrue(cb.ctx_stats["stale"])


class TheServerCorrectsTheCount(unittest.TestCase):
    """Models count tokens differently; the model server's own number decides."""

    def setUp(self):
        self.addCleanup(patch.stopall)
        for name, value in (("_scale", {}), ("_static", ("", 0)), ("_static_exact", False), ("_bias", 0), ("_counts", {})):
            patch.object(cb, name, value).start()
        cb.set_static_tokens(STATIC)
        self.msgs = [HumanMessage(content="word " * 10000), AIMessage(content="ok"), HumanMessage(content="next")]
        self.raw = cb.total(self.msgs) - STATIC
        patch.object(cb, "max_tokens", return_value=128_000).start()

    def request(self, messages, server_total):
        with cb.track():
            cb.note_request(messages)
            cb.note_usage({"input_tokens": server_total, "output_tokens": 0})

    def test_a_tokenizer_that_counts_too_little_is_corrected_everywhere(self):
        self.request(self.msgs, STATIC + 2 * self.raw)
        self.assertAlmostEqual(cb.note_state(self.msgs), STATIC + 2 * self.raw, delta=0.02 * self.raw)
        many = [m for i in range(15) for m in (HumanMessage(content=f"{i} " + "word " * 6000), AIMessage(content="ok"))]
        self.assertGreater(cb.window_start(many), 0, "90k by our count is 180k for the server: the window must cut")

    def test_the_next_request_is_not_corrected_twice(self):
        self.request(self.msgs, STATIC + 2 * self.raw)
        with cb.track():
            cb.note_request(self.msgs)
        self.assertAlmostEqual(cb.snapshot()[0], STATIC + 2 * self.raw, delta=0.02 * self.raw)

    def test_a_small_difference_changes_nothing_so_the_cache_survives(self):
        self.request(self.msgs, STATIC + int(1.03 * self.raw))
        self.assertEqual(cb.note_state(self.msgs), STATIC + self.raw)

    def test_images_do_not_teach_a_wrong_scale(self):
        image = HumanMessage(content=[{"type": "text", "text": "word " * 10000}, {"type": "image_url", "image_url": {"url": "x"}}])
        self.request([image], STATIC + 3 * self.raw)
        self.assertEqual(cb.note_state(self.msgs), STATIC + self.raw)

    def test_the_static_part_is_learned_when_the_warm_up_did_not_report_it(self):
        cb.forget_static()
        with patch.object(cb, "static_tokens", return_value=5000):
            self.request([HumanMessage(content="hi")], STATIC + 7)
        self.assertAlmostEqual(cb.static_tokens(), STATIC, delta=2)


class CompactPercent(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"V2_USER_SETTINGS_PATH": os.path.join(_TMP.name, "user_settings.json")})
        env.start()
        self.addCleanup(env.stop)

    def test_default_save_and_refusal(self):
        self.assertEqual(user_settings.compact_percent(), 50)
        user_settings.set_compact_percent(70)
        self.assertEqual(user_settings.compact_percent(), 70)
        for bad in (0, 55, 90, "50", 50.0, True, None):
            with self.assertRaises(ValueError):
                user_settings.set_compact_percent(bad)
        self.assertEqual(user_settings.compact_percent(), 70)



class CeilingFollowsTheModelAndTheMac(unittest.TestCase):
    """128k, less where three copies of that conversation do not fit under the RAM limit (this Mac's RAM - 4 GB).

    mlx-vlm refuses to store a snapshot that does not fit and says nothing: every request then reads the whole conversation
    again."""

    KB = {"cfg": {"layer_types": ["full_attention"] * 10, "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256}}

    def ceiling(self, limit_gb, weights_gb, gpu_gb=None, **runtime):
        slot = dataclasses.replace(model_slots.get_slot("qwen4-35b-vlm-ar"), runtime=runtime)
        with tempfile.TemporaryDirectory() as td, patch.object(model_slots, "_repo_cache_dir", lambda root, repo: Path(td)), \
                patch.object(cb, "_resident_bytes", lambda path, share=1.0: int(weights_gb * share * 2**30)), \
                patch.object(cb, "limit_bytes", lambda: int(limit_gb * 2**30)), \
                patch.object(cb, "gpu_bytes", lambda: int((gpu_gb or limit_gb) * 2**30)):
            snap = Path(td) / "snapshots" / slot.target.revision
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(json.dumps({"text_config": self.KB["cfg"]}))
            (snap / "model.safetensors").write_bytes(b"")
            return cb._ram_ceiling(slot)

    def test_a_small_mac_carries_less(self):
        self.assertGreater(self.ceiling(44, 19), 128_000)
        self.assertLess(self.ceiling(28, 19), self.ceiling(36, 19))
        self.assertLess(self.ceiling(20, 19), 0)

    def test_the_part_of_the_ram_the_gpu_may_keep_also_counts(self):
        self.assertLess(self.ceiling(28, 19, gpu_gb=21), self.ceiling(28, 19))

    def test_an_ssd_stream_slot_counts_only_the_experts_it_keeps(self):
        self.assertGreater(self.ceiling(12, 19, expert_slots=64), 60_000)

    def test_a_smaller_cache_limit_lowers_the_ceiling(self):
        self.assertLess(self.ceiling(44, 5, apc_memory_max_gb=1), 60_000)

    def test_every_slot_limits_the_buffers_mlx_keeps_and_names_its_snapshot_limit(self):
        for slot in model_slots.load_registry().slots:
            with self.subTest(slot=slot.slot_id):
                self.assertIsNotNone(slot.runtime.get("cache_limit_bytes"))
                self.assertIsNotNone(slot.runtime.get("apc_memory_max_gb"))

    def test_the_ceiling_changes_with_the_slot_and_stays_between_its_bounds(self):
        with patch.object(cb, "_ceilings", {}), patch.object(cb, "_slot", lambda: None):
            for slot_id, by_ram, want in (("a", 70_500, 70_000), ("b", 10**9, cb.config.CONTEXT_MAX_TOKENS), ("c", -5, cb._MIN_CEILING)):
                with patch.object(cb, "_ram_ceiling", lambda slot: by_ram), patch.object(cb.config, "get_slot_id", lambda: slot_id):
                    self.assertEqual(cb.max_tokens(), want)

    def test_a_small_ceiling_does_not_compact_on_every_turn(self):
        with patch.object(cb, "static_tokens", return_value=STATIC):
            with patch.object(cb, "max_tokens", return_value=128_000):
                self.assertEqual(cb.compact_trigger(50), 0.5)
            with patch.object(cb, "max_tokens", return_value=40_000):
                self.assertGreater(cb.compact_trigger(50) * 40_000, STATIC + 4_000)
                self.assertEqual(cb.compact_trigger(80), 0.8)


if __name__ == "__main__":
    unittest.main()
