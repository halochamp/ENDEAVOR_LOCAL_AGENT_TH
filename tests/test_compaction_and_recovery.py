"""Compaction and empty-answer recovery forked from Agent MAX VLM.

Deterministic, no live model: LLM clients are replaced with fakes so the tests
check message ordering, carryover tagging, cut selection and which client the
empty-answer recovery uses.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import graph
import react
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from llm import build_llm


class _FakeLLM:
    def __init__(self, reply: AIMessage):
        self.reply = reply
        self.calls: list[list] = []

    def invoke(self, messages, config=None):
        self.calls.append(list(messages))
        return self.reply


def _history() -> list:
    return [
        HumanMessage(content="first question " + "a" * 400, id="h1"),
        AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"path": "/tmp/report.txt"}, "id": "c1"}], id="a1"),
        ToolMessage(content="file body " + "b" * 400, tool_call_id="c1", name="read_file", id="t1"),
        AIMessage(content="first answer " + "c" * 400, id="a2"),
        HumanMessage(content="second question " + "d" * 400, id="h2"),
        AIMessage(content="second answer " + "e" * 400, id="a3"),
        HumanMessage(content="third question", id="h3"),
    ]


class TurnCutTests(unittest.TestCase):
    def test_cut_is_a_turn_boundary_that_summarizes_a_real_share(self) -> None:
        msgs = _history()
        cut = graph._find_turn_cut(msgs)
        self.assertGreater(cut, 0)
        self.assertIsInstance(msgs[cut], HumanMessage)
        total = sum(len(str(m.content)) for m in msgs)
        before = sum(len(str(m.content)) for m in msgs[:cut])
        self.assertGreaterEqual(before, total * graph._COMPACT_MIN_SUMMARIZED_SHARE)

    def test_fallback_never_starts_the_kept_tail_on_a_tool_message(self) -> None:
        msgs = [HumanMessage(content="q", id="h")]
        for i in range(4):
            msgs.append(AIMessage(content="", tool_calls=[{"name": "bash", "args": {}, "id": f"c{i}"}], id=f"a{i}"))
            msgs.append(ToolMessage(content="x" * 500, tool_call_id=f"c{i}", name="bash", id=f"t{i}"))
        msgs.append(AIMessage(content="done", id="end"))
        cut = graph._find_turn_cut(msgs)
        if cut:
            self.assertNotIsInstance(msgs[cut], ToolMessage)

    def test_leading_orphan_tool_messages_are_dropped(self) -> None:
        msgs = [ToolMessage(content="x", tool_call_id="c", name="bash"), HumanMessage(content="q")]
        self.assertEqual(len(graph._drop_leading_tool_messages(msgs)), 1)


class BuildCompactionTests(unittest.TestCase):
    def test_summary_lands_before_the_kept_tail_and_is_tagged(self) -> None:
        msgs = _history()
        cut = graph._find_turn_cut(msgs)
        update, window = graph._build_compaction(msgs, cut)
        removes = [m for m in update if isinstance(m, RemoveMessage)]
        self.assertEqual({m.id for m in removes}, {m.id for m in msgs})
        self.assertEqual(update[len(removes):], window)
        summary = window[0]
        self.assertTrue(summary.content.startswith(f"[Context summary — {cut} earlier messages]"))
        self.assertTrue(summary.additional_kwargs.get("_carryover"))
        self.assertIn("read_file requested path=/tmp/report.txt; result received", summary.content)
        kept = window[1:]
        self.assertEqual([m.content for m in kept], [m.content for m in msgs[cut:]])
        self.assertTrue(all(m.additional_kwargs.get("_carryover") for m in kept))
        self.assertFalse({m.id for m in kept} & {m.id for m in msgs})

    def test_cut_inside_one_turn_keeps_that_turns_request(self) -> None:
        msgs = _history()[:4]
        update, window = graph._build_compaction(msgs, 3)
        self.assertIsInstance(window[1], HumanMessage)
        self.assertEqual(window[1].content, msgs[0].content)

    def test_secrets_never_become_tool_facts(self) -> None:
        self.assertEqual(graph._compact_safe_fact("/Users/me/.ssh/id_rsa"), "")
        self.assertEqual(graph._compact_safe_fact("/Users/me/project/.agent_token"), "")
        self.assertEqual(graph._compact_safe_url("https://x.example/a?token=1"), "")
        self.assertEqual(graph._compact_safe_url("https://x.example/a"), "https://x.example/a")

    def test_carried_tool_facts_survive_a_second_compaction(self) -> None:
        msgs = _history()
        _, window = graph._build_compaction(msgs, graph._find_turn_cut(msgs))
        second = window + [AIMessage(content="later answer", id="z1"), HumanMessage(content="next", id="z2")]
        _, window2 = graph._build_compaction(second, len(second) - 1)
        self.assertEqual(window2[0].content.count("read_file requested path=/tmp/report.txt"), 1)


class SummarizerRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        graph.invalidate_llm_cache()

    def test_separate_summarizer_is_used_when_base_prefix_is_off(self) -> None:
        fake = _FakeLLM(AIMessage(content="summary"))
        with patch.object(graph, "_compact_base_request", return_value=None), \
                patch.object(graph, "_get_compact_llm", return_value=fake):
            self.assertEqual(graph._summarize_for_compact([HumanMessage(content="hi")]), "summary")
        self.assertEqual(len(fake.calls), 1)

    def test_base_prefix_summarizer_falls_back_on_a_tool_call(self) -> None:
        base = _FakeLLM(AIMessage(content="", tool_calls=[{"name": "bash", "args": {}, "id": "x"}]))
        sep = _FakeLLM(AIMessage(content="fallback"))
        with patch.object(graph, "_compact_base_request", return_value=("SYS", None)), \
                patch.object(graph, "_get_compact_base_llm", return_value=base), \
                patch.object(graph, "_get_compact_llm", return_value=sep):
            self.assertEqual(graph._summarize_for_compact([HumanMessage(content="hi")]), "fallback")
        self.assertEqual(base.calls[0][0].content, "SYS")


class EmptyAnswerRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        graph.invalidate_llm_cache()
        self.state = {"messages": [HumanMessage(content="ราคาทองวันนี้", id="h")]}
        empty = AIMessage(content="", id="e", response_metadata={"finish_reason": "stop"})
        self.out = {"messages": [*self.state["messages"], empty]}
        self.new_msgs = [empty]

    def test_text_turn_retries_on_the_primary_prefix(self) -> None:
        primary = _FakeLLM(AIMessage(content="คำตอบ"))
        synth = _FakeLLM(AIMessage(content="ไม่ควรถูกเรียก"))
        with patch.object(graph, "_get_primary_recovery_llm", return_value=primary), \
                patch.object(graph, "_get_synth_llm", return_value=synth), \
                patch.object(graph, "_turn_has_published_images", return_value=False):
            result = graph._recover_empty_final(self.out, self.new_msgs, [], self.state, {})
        self.assertEqual(result[-1].content, "คำตอบ")
        self.assertEqual(synth.calls, [])
        sent = primary.calls[0]
        self.assertIsInstance(sent[0], SystemMessage)
        self.assertNotIn("e", [getattr(m, "id", None) for m in sent])  # the empty reply is not part of the prompt
        self.assertIn("ห้ามเรียกเครื่องมือเพิ่ม", sent[-1].content if isinstance(sent[-1].content, str) else str(sent[-1].content))

    def test_tool_call_reply_falls_back_to_the_isolated_helper(self) -> None:
        primary = _FakeLLM(AIMessage(content="", tool_calls=[{"name": "web_search", "args": {}, "id": "x"}]))
        synth = _FakeLLM(AIMessage(content="สรุป"))
        with patch.object(graph, "_get_primary_recovery_llm", return_value=primary), \
                patch.object(graph, "_get_synth_llm", return_value=synth), \
                patch.object(graph, "_turn_has_published_images", return_value=False):
            result = graph._recover_empty_final(self.out, self.new_msgs, [], self.state, {})
        self.assertEqual(result[-1].content, "สรุป")
        self.assertEqual(len(synth.calls), 1)

    def test_image_turn_skips_the_primary_prefix(self) -> None:
        primary = _FakeLLM(AIMessage(content="x"))
        synth = _FakeLLM(AIMessage(content="ภาพ"))
        with patch.object(graph, "_get_primary_recovery_llm", return_value=primary), \
                patch.object(graph, "_get_synth_llm", return_value=synth), \
                patch.object(graph, "_turn_has_published_images", return_value=True):
            result = graph._recover_empty_final(self.out, self.new_msgs, [], self.state, {})
        self.assertEqual(result[-1].content, "ภาพ")
        self.assertEqual(primary.calls, [])

    def test_truncated_reply_uses_the_truncated_prompt(self) -> None:
        self.new_msgs[0].response_metadata["finish_reason"] = "length"
        primary = _FakeLLM(AIMessage(content="ok"))
        with patch.object(graph, "_get_primary_recovery_llm", return_value=primary), \
                patch.object(graph, "_turn_has_published_images", return_value=False):
            graph._recover_empty_final(self.out, self.new_msgs, [], self.state, {})
        self.assertIn("generation budget หมด", str(primary.calls[0][-1].content))

    def test_recovery_client_matches_the_main_thinking_switch(self) -> None:
        for thinking in (True, False):
            graph.invalidate_llm_cache()
            with patch.object(react, "_ACTIVE_THINKING", thinking), patch.object(react, "_ACTIVE_TOOLS", []):
                llm = graph._get_primary_recovery_llm()
            body = llm.extra_body
            self.assertEqual(body["enable_thinking"], thinking)
            if thinking:
                self.assertEqual(body["thinking_budget"], graph._PRIMARY_RECOVERY_THINKING_BUDGET)
            else:
                self.assertNotIn("thinking_budget", body)
            import config
            self.assertEqual(llm.default_headers["X-APC-Tenant"], config.APC_TENANT)


class BuildLLMBudgetOverrideTests(unittest.TestCase):
    def test_override_replaces_the_settings_budget(self) -> None:
        llm = build_llm(extra_body={"enable_thinking": True}, thinking_budget_override=256)
        self.assertEqual(llm.extra_body["thinking_budget"], 256)

    def test_override_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            build_llm(thinking_budget_override=0)

    def test_primary_tenant_is_kept(self) -> None:
        import config
        llm = build_llm(apc_cache=True, thinking_budget_override=64)
        self.assertEqual(llm.default_headers["X-APC-Tenant"], config.APC_TENANT)


class RuntimeCarryoverTests(unittest.TestCase):
    def test_final_scan_skips_carryover_messages(self) -> None:
        import runtime_common

        class _App:
            def stream(self, *_a, **_k):
                yield {"react": {"messages": [
                    AIMessage(content="old answer", additional_kwargs={"_carryover": True}),
                    AIMessage(content="new answer"),
                ]}}

        seen: list[str] = []
        with patch.object(runtime_common, "append_pair_to_history", lambda *a, **k: None), \
                patch.object(runtime_common, "enforce_db_limit", lambda *a, **k: None):
            final = runtime_common.run_turn_core(
                _App(), "q", {"configurable": {"thread_id": "t"}},
                thread_id="t", saver=None, db_conn=None,
                reset_web_counter=lambda: None, on_final=seen.append,
            )
        self.assertEqual(final, "new answer")
        self.assertEqual(seen, ["new answer"])


if __name__ == "__main__":
    unittest.main()
