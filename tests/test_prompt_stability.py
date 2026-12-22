"""The prompt of one turn must begin with the bytes of the previous one: the model server reuses its cache only then.

LLM-free: the model is a stub that records what it was sent, through the real graph, checkpointer and prompt renderer.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

_TMP = tempfile.TemporaryDirectory(prefix="prompt-stability-")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

import context_budget
import graph
import react
import tools.computer_use as computer_use

SENT: list[list[tuple[str, str]]] = []
REPLIES: list = []


class StubModel(BaseChatModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        SENT.append([(m.type, str(m.content) + str(getattr(m, "tool_calls", "") or "")) for m in messages])
        reply = REPLIES.pop(0) if REPLIES else AIMessage(content=f"answer {len(SENT)}")
        if isinstance(reply, BaseException):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self):
        return "stub"


@tool
def look(what: str) -> str:
    """Look something up."""
    return "found " + what


class PromptStability(unittest.TestCase):
    def setUp(self) -> None:
        SENT.clear()
        REPLIES.clear()
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {"V2_USER_SETTINGS_PATH": os.path.join(_TMP.name, "user_settings.json")}).start()
        patch.object(react, "build_llm", lambda **kw: StubModel()).start()
        patch.dict(context_budget.ctx_stats).start()
        patch.object(graph, "_UNSAVED_NOTES", {}).start()
        self.app = graph.build_graph(checkpointer=MemorySaver(), tools=[look])
        self.focus = ""

    def turn(self, text: str) -> None:
        self.app.invoke({"messages": [{"role": "user", "content": text}]}, config=self.config)

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": "t", "focus_folder": self.focus}}

    def assert_every_request_continues_the_last(self) -> None:
        for earlier, later in zip(SENT, SENT[1:]):
            self.assertEqual(later[:len(earlier)], earlier)

    def test_turns_with_tools_a_new_workspace_a_new_day_and_a_fuller_context(self) -> None:
        call = AIMessage(content="", tool_calls=[{"name": "look", "args": {"what": "x"}, "id": "c1"}])
        REPLIES.extend([call, AIMessage(content="done")])
        self.turn("first")
        self.focus = _TMP.name
        self.turn("second")
        with patch.object(react, "make_ctx_note", lambda: "\n\n[Today: 2099-01-01] [Context window: high]"), \
                patch.object(graph, "make_ctx_note", lambda: "\n\n[Today: 2099-01-01] [Context window: high]"):
            self.turn("third")
        self.turn("fourth")
        self.assertEqual(len(SENT), 5)
        self.assert_every_request_continues_the_last()
        last_users = [text for kind, text in SENT[-1] if kind == "human"]
        self.assertIn("Active Workspace: Not set", last_users[0])
        self.assertIn(os.path.realpath(_TMP.name), last_users[1])
        self.assertIn("2099-01-01", last_users[2])
        self.assertNotIn("2099-01-01", last_users[3])

    def test_a_directive_stays_with_its_own_request(self) -> None:
        with patch.object(graph, "_plan", lambda query: {"mode": "simple"}):
            self.turn("ค้นหาข่าวทองคำวันนี้")
            self.turn("ขอบคุณ")
        self.assertIn("[SEARCH DIRECTIVE", SENT[0][1][1])
        self.assertNotIn("[SEARCH DIRECTIVE", SENT[1][-1][1])
        self.assert_every_request_continues_the_last()

    def test_a_stopped_turn_does_not_change_the_prompt_either(self) -> None:
        self.turn("first")
        REPLIES.append(RuntimeError("stopped"))
        with self.assertRaises(RuntimeError):
            self.turn("second")
        self.turn("third")
        self.assert_every_request_continues_the_last()

    def test_the_history_keeps_what_the_user_typed(self) -> None:
        self.turn("สวัสดี")
        self.turn("อีกข้อ")
        messages = self.app.get_state(self.config).values["messages"]
        self.assertEqual([m.content for m in messages if isinstance(m, HumanMessage)], ["สวัสดี", "อีกข้อ"])
        self.assertEqual([m.type for m in messages], ["human", "ai", "human", "ai"])

    def test_a_compaction_keeps_the_notes_of_the_turns_it_keeps(self) -> None:
        for i in range(4):
            self.turn(f"request {i} " + "word " * 200)
        self.assertIn("cut", graph.force_compact(self.app, self.config))
        self.turn("after")
        kept = [text for kind, text in SENT[-1] if kind == "human" and "request 3" in text]
        self.assertEqual(kept, [text for kind, text in SENT[-2] if kind == "human" and "request 3" in text])
        self.turn("again")
        self.assertEqual(SENT[-1][:len(SENT[-2])], SENT[-2])

    def test_a_compaction_runs_by_itself_at_the_chosen_percentage(self) -> None:
        with patch.object(context_budget, "max_tokens", return_value=40_000), \
                patch.object(context_budget, "static_tokens", return_value=5_000), \
                patch.object(graph, "_compact_core", lambda msgs: "short summary"):
            for i in range(12):
                self.turn(f"request {i} " + "word " * 2_500)
            sizes = [sum(len(text) for _, text in sent[1:]) for sent in SENT]
        moved = [i for i in range(1, len(SENT)) if SENT[i][:len(SENT[i - 1])] != SENT[i - 1]]
        self.assertTrue(1 <= len(moved) <= 3, moved)      # a few cuts, not one per turn
        self.assertLess(max(sizes), 130_000)

    def test_a_background_awake_turn_is_limited_even_with_the_workspace_note(self) -> None:
        """The workspace note used to be written in front of the text, so "[AWAKE:" was never at the start."""
        with patch.object(computer_use, "set_computer_turn_scope") as scope:
            self.turn("[AWAKE:1] กดปุ่ม Allow")
        self.assertIn(unittest.mock.call(action_max=graph._AWAKE_COMPUTER_ACTION_MAX, block_destructive=True), scope.mock_calls)
        self.assertIn("[AWAKE-FIRED SCOPE", SENT[0][1][1])


if __name__ == "__main__":
    unittest.main()
