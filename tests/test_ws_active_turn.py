"""A setting changed in the UI while a turn runs must be saved and must not lose the turn's own events (no model needed)."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient

import agent_server as srv
import user_settings


class ActiveTurnMessageTests(unittest.TestCase):
    def test_compact_percent_changed_while_a_turn_runs(self):
        release = threading.Event()

        def turn(content, q, loop, *_callbacks, **_kwargs):
            release.wait(10)
            for event in ({"type": "response", "content": "ok"}, {"type": "done"}):
                loop.call_soon_threadsafe(q.put_nowait, event)

        def save(percent):
            release.set()               # the turn ends while the setting is still being written
            threading.Event().wait(0.3)
            real_save(percent)

        real_save = user_settings.set_compact_percent
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "user_settings.json")
            with patch.dict(os.environ, {"V2_USER_SETTINGS_PATH": path}), \
                    patch.object(srv, "_AUTH_DISABLED", True), \
                    patch.object(srv, "_run_agent_sync", turn), \
                    patch.object(srv, "_sync_runtime_settings_from_owner_file_if_idle", lambda: None), \
                    patch.object(user_settings, "set_compact_percent", save), \
                    TestClient(srv.api).websocket_connect("/ws") as ws:
                def until(kind):
                    seen = []
                    while not seen or seen[-1]["type"] != kind:
                        seen.append(ws.receive_json())
                    return seen
                ws.send_json({"type": "query", "content": "hi"})
                until("start")
                ws.send_json({"type": "set_compact_percent", "percent": 70})
                answer = until("ctx_update")[-1]
                self.assertEqual((answer["compact_percent"], answer["error"]), (70, ""))
                self.assertIn("ok", [event.get("content") for event in until("done")])
                with open(path, encoding="utf-8") as handle:
                    self.assertEqual(json.load(handle)["compact_percent"], 70)


if __name__ == "__main__":
    unittest.main()
