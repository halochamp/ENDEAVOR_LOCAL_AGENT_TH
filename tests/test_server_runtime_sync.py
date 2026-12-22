from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("AGENT_SERVER_TOKEN", "test-runtime-sync-token")

import agent_server as srv


class ServerRuntimeSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        cfg = srv._config
        self._path = cfg._RUNTIME_SETTINGS_PATH
        self._model = cfg._current_model
        self._budget = cfg._current_thinking_budget
        self._standalone_model = cfg._current_standalone_model
        self._mode = cfg._current_server_mode
        self._port = cfg._current_server_port
        self._locked = cfg._LOCKED_MODEL
        self._override = cfg._MLX_BASE_URL_OVERRIDE
        self._url = cfg.MLX_BASE_URL
        self._tmp = tempfile.TemporaryDirectory()
        cfg._RUNTIME_SETTINGS_PATH = str(Path(self._tmp.name) / "runtime_settings.json")
        cfg._LOCKED_MODEL = ""
        cfg._MLX_BASE_URL_OVERRIDE = ""
        cfg._current_model = cfg.DEFAULT_MODEL
        cfg._current_standalone_model = cfg.DEFAULT_MODEL
        cfg._current_thinking_budget = 1024
        cfg._current_server_mode = "standalone"
        cfg._current_server_port = 8085
        cfg.MLX_BASE_URL = cfg.get_mlx_base_url()

    def tearDown(self) -> None:
        cfg = srv._config
        cfg._RUNTIME_SETTINGS_PATH = self._path
        cfg._current_model = self._model
        cfg._current_thinking_budget = self._budget
        cfg._current_standalone_model = self._standalone_model
        cfg._current_server_mode = self._mode
        cfg._current_server_port = self._port
        cfg._LOCKED_MODEL = self._locked
        cfg._MLX_BASE_URL_OVERRIDE = self._override
        cfg.MLX_BASE_URL = self._url
        self._tmp.cleanup()

    def _write(self, *, model: str, budget: int, mode: str = "standalone", port: int = 8085) -> None:
        Path(srv._config._RUNTIME_SETTINGS_PATH).write_text(
            json.dumps({
                "owner": "agent_th",
                "model": model,
                "standalone_model": model,
                "thinking_budget": budget,
                "server_mode": mode,
                "server_port": port,
            }),
            encoding="utf-8",
        )

    def test_runtime_payload_exposes_vlm_labels_consistently(self) -> None:
        payload = srv._runtime_settings_payload()
        options = {item["value"]: item for item in payload["model_options"]}
        # One menu entry per model slot; each carries its model repo.
        self.assertEqual(options["qwen35-9b-uncensored-ar"]["label"], "Qwen3.5 9B Uncensored · AR")
        self.assertEqual(options["qwen35-9b-uncensored-ar"]["model"], srv._config.DEFAULT_MODEL)
        self.assertEqual(options["qwen36-heretic-35b-stream"]["label"], "Qwen3.6 35B Uncensored · SSD Stream")
        self.assertEqual(options["qwen36-heretic-35b-stream"]["model"], srv._config.HIGH_QUALITY_MODEL)
        self.assertEqual(options["qwen4-35b-vlm-stream"]["model"], srv._config.NEXT_GENERATION_MODEL)
        self.assertEqual({o["model"] for o in options.values()}, set(srv._config.MODEL_CHOICES))
        self.assertEqual(payload["selected"], payload["slot_id"] or payload["model"])

    def test_authenticated_rest_runtime_route_uses_same_owner_apply_seam(self) -> None:
        expected = {"type": "runtime_settings", "switch_state": "ready"}

        async def fake_apply(model, budget, mode, port, *, confirmed_low_ram=False):
            self.assertEqual((model, budget, mode, port), (srv._config.DEFAULT_MODEL, 512, "standalone", 8085))
            self.assertFalse(confirmed_low_ram)
            return expected

        with patch.object(srv, "_sync_runtime_settings_from_owner_file_if_idle", return_value=False), \
             patch.object(srv, "_apply_runtime_settings", side_effect=fake_apply):
            result = asyncio.run(srv.post_runtime_settings({
                "model": srv._config.DEFAULT_MODEL,
                "thinking_budget": 512,
                "server_mode": "standalone",
                "server_port": 8085,
            }))
        self.assertIs(result, expected)
        self.assertIn("/runtime-settings", {route.path for route in srv.api.routes})

    def test_backend_adopts_cli_written_budget_and_port(self) -> None:
        model = srv._config.DEFAULT_MODEL
        self._write(model=model, budget=512, port=8091)
        with patch.object(srv, "_model_server_status", return_value={"healthy": True, "loaded_model": model}), \
             patch.object(srv, "_rebuild_runtime_llms") as rebuild:
            changed = srv._sync_runtime_settings_from_owner_file_if_idle()
        self.assertTrue(changed)
        self.assertEqual(srv._config.get_thinking_budget(), 512)
        self.assertEqual(srv._config.get_server_port(), 8091)
        rebuild.assert_called_once_with(reload_prompts=False)  # budget/port only: the prompt is not reloaded

    def test_watchdog_sync_adopts_external_standalone_model_before_reconcile(self) -> None:
        model = srv._config.NEXT_GENERATION_MODEL
        self._write(model=model, budget=512)
        events = []
        original_sync = srv._sync_runtime_settings_from_owner_file_if_idle

        def sync_owner_file():
            events.append("sync")
            changed = original_sync()
            events.append(("model", srv._config.get_model()))
            return changed

        with patch.object(srv, "_sync_runtime_settings_from_owner_file_if_idle", side_effect=sync_owner_file), \
             patch.object(srv, "_rebuild_runtime_llms"):
            self.assertTrue(srv._sync_watchdog_owner_file_if_idle())
        self.assertEqual(events, ["sync", ("model", model)])
        self.assertEqual(srv._config.get_model(), model)

    def test_watchdog_sync_runs_before_status_reconciliation(self) -> None:
        source = inspect.getsource(srv._model_server_watchdog_loop)
        sync_call = source.index("if not _sync_watchdog_owner_file_if_idle()")
        status_call = source.index("if get_server_mode() != \"standalone\"", sync_call)
        self.assertLess(sync_call, status_call)

    def test_watchdog_sync_refuses_while_busy_or_action_lock_is_held(self) -> None:
        with patch.object(srv, "_sync_runtime_settings_from_owner_file_if_idle") as sync:
            with patch.object(srv._busy, "locked", return_value=True):
                self.assertFalse(srv._sync_watchdog_owner_file_if_idle())
            with patch.object(srv._model_server_action_lock, "locked", return_value=True):
                self.assertFalse(srv._sync_watchdog_owner_file_if_idle())
        sync.assert_not_called()

    def test_shared_sync_adopts_actual_max_model(self) -> None:
        self._write(
            model=srv._config.DEFAULT_MODEL,
            budget=512,
            mode="shared_max",
            port=8085,
        )
        shared = srv._config.HIGH_QUALITY_MODEL
        with patch.object(srv, "_model_server_status", return_value={
            "healthy": True, "loaded_model": shared,
        }), patch.object(srv, "_rebuild_runtime_llms"):
            changed = srv._sync_runtime_settings_from_owner_file_if_idle()
        self.assertTrue(changed)
        self.assertEqual(srv._config.get_server_mode(), "shared_max")
        self.assertEqual(srv._config.get_model(), shared)

    def test_runtime_apply_shared_mode_never_calls_owner_start_stop_reset(self) -> None:
        shared = srv._config.HIGH_QUALITY_MODEL
        shared_status = {
            "healthy": True,
            "loaded_model": shared,
            "state": "shared_ready",
            "port": 8085,
        }
        with patch.object(srv, "_shared_max_server_status", return_value=shared_status), \
             patch.object(srv, "_model_server_status", return_value={"running": False, "owned": False}), \
             patch.object(srv, "_start_owner_model_server") as start, \
             patch.object(srv, "_stop_owner_model_server") as stop, \
             patch.object(srv, "_restart_owner_model_server") as reset, \
             patch.object(srv, "_rebuild_runtime_llms"):
            result = asyncio.run(srv._apply_runtime_settings(
                srv._config.DEFAULT_MODEL, 512, "shared_max", 8085,
            ))
        self.assertEqual(result["server_mode"], "shared_max")
        self.assertEqual(result["model"], shared)
        start.assert_not_called()
        stop.assert_not_called()
        reset.assert_not_called()

    def test_leaving_shared_mode_restores_previous_standalone_model(self) -> None:
        cfg = srv._config
        cfg.set_runtime_settings(
            model=cfg.DEFAULT_MODEL,
            thinking_budget=1024,
            server_mode="standalone",
            server_port=8091,
        )
        cfg.set_runtime_settings(
            model=cfg.HIGH_QUALITY_MODEL,
            thinking_budget=1024,
            server_mode="shared_max",
            server_port=8085,
        )
        cfg.adopt_shared_model(cfg.HIGH_QUALITY_MODEL)
        with patch.object(srv, "_start_owner_model_server", return_value={"healthy": True}), \
             patch.object(srv, "_rebuild_runtime_llms"):
            result = asyncio.run(srv._apply_runtime_settings(
                cfg.HIGH_QUALITY_MODEL, 512, "standalone", 8091,
            ))
        self.assertEqual(result["server_mode"], "standalone")
        self.assertEqual(result["model"], cfg.DEFAULT_MODEL)
        self.assertEqual(cfg.get_standalone_model(), cfg.DEFAULT_MODEL)

    def test_model_switch_reloads_prompts_and_reports_the_loaded_prompt_file(self) -> None:
        cfg = srv._config
        other = cfg.NEXT_GENERATION_MODEL
        self.assertNotEqual(cfg.DEFAULT_MODEL, other)
        warm = AsyncMock(return_value={"ready": True, "prefix_tokens": 18499, "seconds": 3.2})
        with patch.object(srv, "_rebuild_runtime_llms") as rebuild, \
             patch.object(srv, "_prepare_base_prompt_after_switch", new=warm), \
             patch.object(srv, "_start_owner_model_server", return_value={"healthy": True}), \
             patch.object(srv, "_restart_owner_model_server"):
            # Qwen4 warns on a small-RAM machine; the confirmation is not what this test is about.
            switched = asyncio.run(srv._apply_runtime_settings(other, 1024, "standalone", 8085,
                                                               confirmed_low_ram=True))
            level_only = asyncio.run(srv._apply_runtime_settings(other, 256, "standalone", 8085,
                                                                 confirmed_low_ram=True))
        self.assertEqual(switched["switch_state"], "ready")
        self.assertEqual(switched["model_label"], cfg.SLOT_LABELS["qwen4-35b-vlm-ar"])
        self.assertEqual(switched["base_prompt"]["file"], "system/qwen4_35b.py")
        self.assertGreater(switched["base_prompt"]["chars"], 1000)
        self.assertEqual(len(switched["base_prompt"]["sha12"]), 12)
        self.assertIs(switched["base_prompt"]["ready"], True)       # the real warm result is reported
        self.assertEqual(switched["base_prompt"]["prefix_tokens"], 18499)
        self.assertEqual(level_only["thinking_budget"], 256)
        self.assertEqual(warm.await_count, 2)      # Qwen4 reads its level at the start of the prompt: that is a new prompt
        reloads = [c.kwargs.get("reload_prompts") for c in rebuild.call_args_list]
        self.assertEqual(reloads, [True, False])  # model change reloads system/<model>.py, a level change does not

    def test_a_token_budget_change_does_not_prepare_the_prompt_again(self) -> None:
        cfg = srv._config
        self.assertIsNone(cfg.get_reasoning_effort())
        warm = AsyncMock(return_value={"ready": True})
        with patch.object(srv, "_rebuild_runtime_llms") as rebuild, \
             patch.object(srv, "_prepare_base_prompt_after_switch", new=warm), \
             patch.object(srv, "_start_owner_model_server", return_value={"healthy": True}), \
             patch.object(srv, "_restart_owner_model_server"):
            for budget in (512, 256):
                asyncio.run(srv._apply_runtime_settings(cfg.get_slot_id(), budget, "standalone", 8085,
                                                        confirmed_low_ram=True))
        self.assertTrue(rebuild.called)
        warm.assert_not_awaited()

    def test_prepare_base_prompt_reports_stopped_busy_timeout_and_success(self) -> None:
        run = lambda: asyncio.run(srv._prepare_base_prompt_after_switch())
        with patch.object(srv, "_model_server_status", return_value={"running": False, "healthy": False}), \
             patch.object(srv, "_warm_base_prompt_sync") as warm:
            self.assertEqual(run(), {"ready": False, "reason": "server_stopped"})
            warm.assert_not_called()  # nothing to prefill into: never touch a stopped server
        with patch.object(srv, "_model_server_status", return_value={"running": True, "healthy": True}), \
             patch.object(srv, "_warm_base_prompt_sync", return_value={"ready": True, "prefix_tokens": 7}) as warm:
            self.assertEqual(run(), {"ready": True, "prefix_tokens": 7})
            warm.assert_called_once_with()

            async def busy_case():
                async with srv._busy:
                    return await srv._prepare_base_prompt_after_switch()
            self.assertEqual(asyncio.run(busy_case()), {"ready": False, "reason": "agent_busy"})
        import time as _time
        with patch.object(srv, "_model_server_status", return_value={"running": True}), \
             patch.object(srv, "_BASE_WARM_TIMEOUT_SECONDS", 0.05), \
             patch.object(srv, "_warm_base_prompt_sync", side_effect=lambda: _time.sleep(0.3) or {"ready": True}):
            self.assertEqual(run(), {"ready": False, "reason": "warm_timeout"})

    def test_warm_base_prompt_runs_one_disposable_turn_and_cleans_up(self) -> None:
        msg = SimpleNamespace(usage_metadata={"input_tokens": 18168})
        calls = {}

        class FakeApp:
            def stream(self, payload, config=None, stream_mode=None):
                calls["payload"], calls["thread"] = payload, config["configurable"]["thread_id"]
                yield {"model": {"messages": [msg]}}
                yield {"tools": {"messages": []}}

        purged = []
        with patch.object(srv._state, "app", FakeApp()), patch.object(srv._state, "_db_conn", object()), \
             patch.object(srv, "_purge_thread", side_effect=lambda conn, tid: purged.append(tid)):
            result = srv._warm_base_prompt_sync()
        self.assertTrue(result["ready"]); self.assertEqual(result["prefix_tokens"], 18168)
        self.assertEqual(calls["thread"], "__cache_warm__")  # throw-away thread, never the user's
        self.assertEqual(calls["payload"], {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(purged, ["__cache_warm__", "__cache_warm__"])  # purged before and after

        class BrokenApp:
            def stream(self, *a, **k):
                raise ConnectionError("server down")
        purged.clear()
        with patch.object(srv._state, "app", BrokenApp()), patch.object(srv._state, "_db_conn", object()), \
             patch.object(srv, "_purge_thread", side_effect=lambda conn, tid: purged.append(tid)):
            failed = srv._warm_base_prompt_sync()
        self.assertEqual((failed["ready"], failed["reason"]), (False, "ConnectionError"))
        self.assertEqual(purged[-1], "__cache_warm__")  # cleaned up even on failure

    def test_rebuild_reloads_prompt_files_only_when_asked(self) -> None:
        with patch("system.reload_prompts", return_value=["qwen35_9b_uncensored"]) as reload, \
             patch.object(srv._graph, "invalidate_llm_cache"), patch.object(srv._planner, "invalidate_llm_cache"), \
             patch.object(srv._summarize_tool, "invalidate_llm_cache"), \
             patch.object(srv._state, "_rebuild_app"), patch.object(srv._state, "_get_skill_tools", return_value=[]):
            srv._rebuild_runtime_llms()
            reload.assert_not_called()
            srv._rebuild_runtime_llms(reload_prompts=True)
            reload.assert_called_once_with()

    def test_owner_file_model_change_triggers_a_prompt_reload(self) -> None:
        cfg = srv._config
        other = cfg.NEXT_GENERATION_MODEL
        def adopt():
            cfg._current_model = other
            return True
        with patch.object(cfg, "refresh_runtime_settings_from_file", side_effect=adopt), \
             patch.object(srv, "_model_server_status", return_value={"healthy": False}), \
             patch.object(srv, "_rebuild_runtime_llms") as rebuild:
            self.assertTrue(srv._sync_runtime_settings_from_owner_file_if_idle())
        rebuild.assert_called_once_with(reload_prompts=True)

    def test_shared_model_server_action_is_read_only(self) -> None:
        srv._config.set_runtime_settings(
            model=srv._config.HIGH_QUALITY_MODEL,
            thinking_budget=1024,
            server_mode="shared_max",
            server_port=8085,
        )
        with patch.object(srv, "_model_server_status", return_value={
            "mode": "shared_max", "managed_by_th": False, "state": "shared_ready",
            "healthy": True, "running": True, "owned": True, "port": 8085,
            "selected_model": srv._config.HIGH_QUALITY_MODEL,
            "loaded_model": srv._config.HIGH_QUALITY_MODEL,
            "watchdog_enabled": False, "desired_state": "shared", "error": "",
        }):
            result = asyncio.run(srv._apply_model_server_action("stop"))
        self.assertIn("read-only", result["error"])

    def test_generation_rate_uses_observed_interval_with_rolling_two_seconds(self) -> None:
        with srv.generation_meter.token_lock:
            old_times = list(srv.generation_meter.token_times)
            old_runs = set(srv.generation_meter.active_runs)
            srv.generation_meter.token_times.clear()
            srv.generation_meter.active_runs.clear()
        try:
            srv.generation_meter.run_start("run-a")
            for i in range(25):
                srv.generation_meter.mark_token(now=96.0 + (i * 0.16))
            self.assertAlmostEqual(srv.generation_meter.tokens_per_second(now=100.0), 6.25)
            srv.generation_meter.run_end("run-a")
            self.assertAlmostEqual(srv.generation_meter.tokens_per_second(now=100.0), 6.25)
            srv.generation_meter.run_start("run-b")
            self.assertAlmostEqual(srv.generation_meter.tokens_per_second(now=100.0), 6.25)
            srv.generation_meter.run_end("run-b")
            self.assertEqual(srv.generation_meter.tokens_per_second(now=105.0), 0.0)
        finally:
            with srv.generation_meter.token_lock:
                srv.generation_meter.token_times.clear()
                srv.generation_meter.token_times.extend(old_times)
                srv.generation_meter.active_runs.clear()
                srv.generation_meter.active_runs.update(old_runs)

    def test_generation_meter_counts_reasoning_or_tool_chunks_without_model_specific_tokenizer(self) -> None:
        reasoning = MagicMock()
        reasoning.message.content = ""
        reasoning.message.additional_kwargs = {"reasoning_content": "คิด"}
        reasoning.message.tool_call_chunks = []
        reasoning.message.tool_calls = []
        tool = MagicMock()
        tool.message.content = ""
        tool.message.additional_kwargs = {}
        tool.message.tool_call_chunks = [{"args": "{}"}]
        tool.message.tool_calls = []
        empty = MagicMock()
        empty.message.content = ""
        empty.message.additional_kwargs = {}
        empty.message.tool_call_chunks = []
        empty.message.tool_calls = []
        self.assertTrue(srv.generation_meter.has_payload("x", {}))
        self.assertTrue(srv.generation_meter.has_payload("", {"chunk": reasoning}))
        self.assertTrue(srv.generation_meter.has_payload("", {"chunk": tool}))
        self.assertFalse(srv.generation_meter.has_payload("", {"chunk": empty}))

    def test_system_telemetry_is_self_contained_and_portable(self) -> None:
        old_has_psutil = srv._HAS_PSUTIL
        old_ram_total = srv._SYSTEM_RAM_TOTAL
        old_net_prev = srv._system_net_prev
        fake_psutil = MagicMock()
        fake_psutil.cpu_percent.return_value = 12.5
        fake_psutil.virtual_memory.return_value = MagicMock(
            used=20 * (1024 ** 3), total=48 * (1024 ** 3), percent=41.7,
        )
        fake_psutil.net_io_counters.return_value = MagicMock(
            bytes_sent=3_000, bytes_recv=6_000,
        )
        try:
            srv._HAS_PSUTIL = True
            srv._SYSTEM_RAM_TOTAL = 48 * (1024 ** 3)
            srv._system_net_prev = (1_000, 2_000, 100.0)
            with patch.object(srv, "_psutil", fake_psutil), \
                 patch.object(srv, "_portable_ram_used_bytes", return_value=24 * (1024 ** 3)), \
                 patch.object(srv, "_portable_gpu_percent", return_value=75.0), \
                 patch.object(srv.time, "monotonic", return_value=102.0):
                sample = srv._collect_system_telemetry()
        finally:
            srv._HAS_PSUTIL = old_has_psutil
            srv._SYSTEM_RAM_TOTAL = old_ram_total
            srv._system_net_prev = old_net_prev

        self.assertEqual(sample["type"], "system_telemetry")
        self.assertEqual(sample["cpu_percent"], 12.5)
        self.assertEqual(sample["gpu_percent"], 75.0)
        self.assertEqual(sample["ram_used_bytes"], 24 * (1024 ** 3))
        self.assertEqual(sample["ram_total_bytes"], 48 * (1024 ** 3))
        self.assertEqual(sample["network_up_bytes_per_second"], 1_000.0)
        self.assertEqual(sample["network_down_bytes_per_second"], 2_000.0)
        self.assertEqual(sample["tokens_per_second_2s"], 0.0)

    def test_telemetry_does_not_depend_on_private_monitor_or_machine_paths(self) -> None:
        source = Path(srv.__file__).read_text(encoding="utf-8")
        self.assertNotIn("SERVER_MONITOR", source)
        self.assertNotIn("/Users/", source)
        with patch.object(srv.shutil, "which", return_value=None):
            self.assertIsNone(srv._portable_gpu_percent())

    def test_telemetry_is_scoped_to_explicit_desktop_transport(self) -> None:
        desktop = MagicMock()
        desktop.query_params = {"transport": "desktop"}
        custom = MagicMock()
        custom.query_params = {}
        self.assertEqual(srv._ws_transport(desktop), "desktop")
        self.assertEqual(srv._ws_transport(custom), "")
        renderer = (Path(srv.__file__).resolve().parent / "AGENT_UI" / "ui" / "renderer.js").read_text(
            encoding="utf-8",
        )
        self.assertIn("/ws?transport=desktop", renderer)

    def test_workspace_mentions_are_recursive_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "docs"
            nested.mkdir()
            target = nested / "world.doc"
            target.write_text("hello", encoding="utf-8")
            outside = root.parent / "outside-mention.txt"
            outside.write_text("outside", encoding="utf-8")
            try:
                with patch.object(srv, "WORKSPACE", str(root)):
                    index = srv._list_workspace_mentions()
                    self.assertTrue(any(item.get("relative_path") == "docs/world.doc" for item in index))
                    grounded = srv._augment_query_with_workspace_mentions(
                        "สรุปไฟล์ให้หน่อย", ["docs/world.doc"],
                    )
                    self.assertIn(str(target.resolve()), grounded)
                    self.assertIn("read_file", grounded)
                    with self.assertRaises(ValueError):
                        srv._augment_query_with_workspace_mentions("x", ["../outside-mention.txt"])
            finally:
                outside.unlink(missing_ok=True)

    def test_pdf_panel_routes_are_authenticated_backend_surfaces(self) -> None:
        paths = {getattr(route, "path", "") for route in srv.api.routes}
        self.assertIn("/pdf-to-text/start", paths)
        self.assertIn("/pdf-to-text/status", paths)
        source = (Path(srv.__file__).resolve().parent / "pdf_to_text.py").read_text(encoding="utf-8")
        self.assertNotIn("/Users/", source)
        self.assertNotIn("SERVER_MONITOR", source)
        self.assertIn("enable_thinking", source)
        self.assertIn('"thinking_budget": 0', source)

    def test_bundled_browser_ui_routes_are_retired(self) -> None:
        paths = {getattr(route, "path", "") for route in srv.api.routes}
        self.assertNotIn("/ui", paths)
        self.assertNotIn("/ui-token", paths)
        self.assertIn("/ws", paths)
        self.assertIn("/chat", paths)
        self.assertFalse((Path(srv.__file__).resolve().parent / "chat.html").exists())


if __name__ == "__main__":
    unittest.main()
