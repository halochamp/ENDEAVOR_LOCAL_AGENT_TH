"""Awake: continuing jobs, outcome recording, state files and the self-command shown in the chat. LLM-free."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import importlib
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent_server
import awake_engine
from awake_engine import AwakeEngine, Registry
import config

awake_tool = importlib.import_module("tools.awake")


class TempWorkspace(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for patcher in (patch.object(config, "WORKSPACE", str(self.root)), patch.object(awake_engine, "_migrated_folders", set())):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.registry = Registry(path=self.root / "test" / "watchers.json")

    def engine(self, **overrides) -> tuple[AwakeEngine, list]:
        created = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        record = {"id": "w1", "kind": "every", "target": "", "task": "continue the report", "interval_minutes": 30,
                  "times": [], "created": created, "last_fire": None, "state": {}, "consecutive_errors": 0,
                  "paused": False, **overrides}
        self.registry.mutate(lambda watchers: watchers.append(record))
        fired: list = []
        return AwakeEngine(fire=lambda wid, message: fired.append((wid, message)), registry=self.registry), fired

    def watcher(self) -> dict:
        return self.registry.load()[0]


class ContinuingJob(TempWorkspace):
    def call(self, **args) -> str:
        with patch.object(awake_tool, "_REGISTRY_PATH", self.registry.path):
            return awake_tool.awake.invoke(args)

    def test_registration_states_how_the_job_stops(self) -> None:
        out = self.call(action="every", interval_minutes=30, max_runs=16, task="continue the report")
        self.assertTrue(out.startswith("[ok]"), out)
        self.assertEqual((self.watcher()["max_runs"], self.watcher()["runs"]), (16, 0))
        self.assertIn(self.watcher()["id"], out)
        self.assertIn("รอบ 0/16", self.call(action="list"))

    def test_bad_arguments_are_refused(self) -> None:
        for args in ({"interval_minutes": 30, "max_runs": 49}, {"interval_minutes": 30, "max_runs": -1},
                     {"times": "09:00", "max_runs": 3}, {"interval_minutes": 30, "run_at": "2099-01-01 09:00"}):
            with self.subTest(args=args):
                self.assertTrue(self.call(action="every", task="x", **args).startswith("[error]"))
        self.assertTrue(self.call(action="once", delay_minutes=5, max_runs=3, task="x").startswith("[error]"))
        self.assertEqual(self.registry.load(), [])

    def test_it_counts_its_runs_and_removes_itself(self) -> None:
        engine, fired = self.engine(max_runs=2, runs=0)
        engine.tick()
        self.assertIn("รอบที่ 1/2", fired[0][1])
        self.assertIn('awake(action="stop", awake_id="w1")', fired[0][1])
        engine.tick(now=time.time() + 3600)
        self.assertIn("รอบที่ 2/2", fired[1][1])
        engine.tick(now=time.time() + 7200)
        self.assertIn("ครบ 2 รอบ", fired[2][1])
        self.assertEqual(self.registry.load(), [])

    def test_the_next_wait_starts_when_the_turn_ends(self) -> None:
        old = (datetime.now(timezone.utc) - timedelta(minutes=25)).isoformat()
        engine, _ = self.engine(max_runs=3, runs=1, last_fire=old)
        engine.record_result("w1", success=True)
        self.assertGreater(self.watcher()["last_fire"], old)

    def test_a_plain_repeat_is_unchanged(self) -> None:
        engine, fired = self.engine()
        engine.tick()
        self.assertEqual(fired, [("w1", "[AWAKE:w1] continue the report")])


class Outcome(TempWorkspace):
    def test_three_failed_turns_pause_the_watcher_and_a_success_resets_the_count(self) -> None:
        engine, fired = self.engine()
        for _ in range(2):
            engine.record_result("w1", success=False, error="boom")
        engine.record_result("w1", success=True)
        self.assertEqual(self.watcher()["consecutive_errors"], 0)
        for _ in range(3):
            engine.record_result("w1", success=False, error="boom")
        self.assertTrue(self.watcher()["paused"])

    def test_a_stopped_model_server_does_not_pause_it(self) -> None:
        import httpx
        import openai
        text = agent_server._turn_error_text(openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1")))
        engine, _ = self.engine()
        for _ in range(5):
            engine.record_result("w1", success=False, error=text)
        self.assertFalse(self.watcher()["paused"])
        self.assertEqual(self.watcher()["last_error"], text)


class StateFiles(TempWorkspace):
    def test_they_move_into_their_own_folder_once(self) -> None:
        (self.root / "watchers.json").write_text('{"watchers": [{"id": "kept"}]}', encoding="utf-8")
        (self.root / "awake").mkdir()
        (self.root / "awake" / "notes.txt").write_text("the user's own", encoding="utf-8")
        self.assertEqual([w["id"] for w in Registry().load()], ["kept"])
        self.assertEqual(awake_engine.registry_path(), self.root / "_awake" / "watchers.json")
        self.assertFalse((self.root / "watchers.json").exists())
        self.assertTrue((self.root / "awake" / "notes.txt").exists())

    def test_a_file_already_there_is_never_overwritten(self) -> None:
        (self.root / "_awake").mkdir()
        (self.root / "_awake" / "watchers.json").write_text('{"watchers": [{"id": "new"}]}', encoding="utf-8")
        (self.root / "watchers.json").write_text('{"watchers": [{"id": "stale"}]}', encoding="utf-8")
        self.assertEqual([w["id"] for w in Registry().load()], ["new"])
        self.assertTrue((self.root / "watchers.json").exists())

    def test_every_corrupt_registry_is_kept(self) -> None:
        for text in ("{broken one", "{broken two"):
            self.registry.path.parent.mkdir(exist_ok=True)
            self.registry.path.write_text(text, encoding="utf-8")
            self.assertEqual(self.registry.load(), [])
        kept = sorted(p.read_text(encoding="utf-8") for p in self.registry.path.parent.glob("*.corrupt.*"))
        self.assertEqual(kept, ["{broken one", "{broken two"])


class FakeSocket:
    def __init__(self, fail: str = "") -> None:
        self.sent: list[dict] = []
        self.fail = fail

    async def send_json(self, event: dict) -> None:
        if event["type"] == self.fail:
            raise RuntimeError("closed")
        self.sent.append(event)


class Host(unittest.TestCase):
    def run_turn(self, events: list[dict], socket: FakeSocket) -> tuple[bool, str]:
        self.queries: list[str] = []

        def worker(query, q, loop, *_args, **_kwargs):
            self.queries.append(query)
            for event in events:
                loop.call_soon_threadsafe(q.put_nowait, event)

        with patch.object(agent_server, "_run_agent_sync", worker), patch.object(agent_server, "_active_ws", socket):
            return asyncio.run(agent_server._run_awake_turn("w1", "[AWAKE:w1] สรุปข่าว\nรายละเอียด"))

    def test_the_chat_shows_the_self_command_before_the_answer(self) -> None:
        socket = FakeSocket()
        result = self.run_turn([{"type": "response", "content": "คำตอบ"}, {"type": "done"}], socket)
        self.assertEqual(result, (True, ""))
        self.assertEqual([e["type"] for e in socket.sent], ["awake_command", "response", "done"])
        self.assertIn("Awake สั่งตัวเอง [w1]", socket.sent[0]["content"])
        self.assertIn("สรุปข่าว\nรายละเอียด", socket.sent[0]["content"])
        self.assertNotIn("[AWAKE:", socket.sent[0]["content"])
        self.assertEqual(self.queries, ["[AWAKE:w1] สรุปข่าว\nรายละเอียด"])

    def test_a_failure_is_reported_and_shown(self) -> None:
        socket = FakeSocket()
        self.assertEqual(self.run_turn([{"type": "error", "msg": "boom"}], socket), (False, "boom"))
        self.assertIn("boom", socket.sent[1]["content"])

    def test_a_display_failure_does_not_stop_the_turn(self) -> None:
        socket = FakeSocket(fail="awake_command")
        self.assertTrue(self.run_turn([{"type": "response", "content": "ok"}, {"type": "done"}], socket)[0])
        self.assertEqual([e["type"] for e in socket.sent], ["response", "done"])

    def test_the_queue_worker_records_the_outcome(self) -> None:
        recorded: list = []

        async def turn(watch_id, message):
            return False, "boom"

        async def scenario():
            queue: asyncio.Queue = asyncio.Queue()
            with patch.object(agent_server, "_awake_queue", queue), patch.object(agent_server, "_awake_pending", {}), \
                    patch.object(agent_server, "_busy", asyncio.Lock()), patch.object(agent_server, "_run_awake_turn", turn), \
                    patch.object(agent_server._state, "app", object()), \
                    patch.object(agent_server, "_record_awake_result", lambda wid, **kw: recorded.append((wid, kw))):
                worker = asyncio.create_task(agent_server._awake_queue_worker())
                await agent_server._enqueue_awake("w1", "[AWAKE:w1] x")
                await asyncio.wait_for(queue.join(), 5)
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

        asyncio.run(scenario())
        self.assertEqual(recorded, [("w1", {"success": False, "error": "boom"})])


if __name__ == "__main__":
    unittest.main()
