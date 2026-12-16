from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import config
import endeavor_agent
import llm as agent_llm
import runtime_model
import ui_cli


class SharedRuntimeConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self._path = config._RUNTIME_SETTINGS_PATH
        self._model = config._current_model
        self._budget = config._current_thinking_budget
        self._standalone_model = config._current_standalone_model
        self._slot_id = config._current_slot_id
        self._standalone_slot_id = config._current_standalone_slot_id
        self._mode = config._current_server_mode
        self._port = config._current_server_port
        self._locked = config._LOCKED_MODEL
        self._override = config._MLX_BASE_URL_OVERRIDE
        self._url = config.MLX_BASE_URL
        self._tmp = tempfile.TemporaryDirectory()
        config._RUNTIME_SETTINGS_PATH = str(Path(self._tmp.name) / "runtime_settings.json")
        config._LOCKED_MODEL = ""
        config._MLX_BASE_URL_OVERRIDE = ""
        config._current_model = config.DEFAULT_MODEL
        config._current_standalone_model = config.DEFAULT_MODEL
        config._current_slot_id = config.DEFAULT_SLOT_ID
        config._current_standalone_slot_id = config.DEFAULT_SLOT_ID
        config._current_thinking_budget = 1024
        config._current_server_mode = "standalone"
        config._current_server_port = 8085
        config.MLX_BASE_URL = config.get_mlx_base_url()

    def tearDown(self) -> None:
        config._RUNTIME_SETTINGS_PATH = self._path
        config._current_model = self._model
        config._current_thinking_budget = self._budget
        config._current_standalone_model = self._standalone_model
        config._current_slot_id = self._slot_id
        config._current_standalone_slot_id = self._standalone_slot_id
        config._current_server_mode = self._mode
        config._current_server_port = self._port
        config._LOCKED_MODEL = self._locked
        config._MLX_BASE_URL_OVERRIDE = self._override
        config.MLX_BASE_URL = self._url
        self._tmp.cleanup()

    def test_labels_options_and_default_server_contract(self) -> None:
        settings = config.get_runtime_settings()
        self.assertEqual(config.get_model_label(), "Qwen3.5 9B Uncensored · AR")
        self.assertEqual(config.MODEL_LABELS[config.BALANCED_VLM_MODEL], "Qwen3.8 27B · VLM")
        self.assertEqual(config.MODEL_LABELS[config.HIGH_QUALITY_MODEL], "Qwen3.6 35B Uncensored · VLM")
        self.assertEqual(config.MODEL_LABELS[config.NEXT_GENERATION_MODEL], "Qwen4 35B · VLM")
        self.assertEqual(settings["selected"], config.DEFAULT_SLOT_ID)
        self.assertEqual([x["value"] for x in settings["model_options"]], list(config.SLOT_CHOICES))
        self.assertEqual(config.get_thinking_budget_label(), "High")
        self.assertEqual(settings["server_mode"], "standalone")
        self.assertEqual(settings["server_port"], 8085)
        self.assertEqual(config.get_mlx_base_url(), "http://localhost:8085/v1")
        self.assertEqual(
            [x["value"] for x in settings["server_mode_options"]],
            ["standalone", "shared_max"],
        )
        self.assertEqual(
            [(x["label"], x["value"]) for x in settings["thinking_options"]],
            [("Low", 256), ("Medium", 512), ("High", 1024), ("xhigh", 2048), ("Max", 4096)],
        )

    def test_legacy_thinking_preset_migration_preserves_selected_level(self) -> None:
        owner_file = Path(config._RUNTIME_SETTINGS_PATH)
        for legacy_budget, expected_budget, expected_label in (
            (1536, 2048, "xhigh"),
            (2048, 4096, "Max"),
        ):
            legacy = {
                "owner": "agent_th",
                "model": config.HIGH_QUALITY_MODEL,
                "standalone_model": config.DEFAULT_MODEL,
                "thinking_budget": legacy_budget,
                "server_mode": "shared_max",
                "server_port": 8085,
            }
            owner_file.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(
                config.get_persisted_runtime_settings()["thinking_budget"],
                expected_budget,
            )
            self.assertTrue(config.refresh_runtime_settings_from_file())
            self.assertEqual(config.get_thinking_budget(), expected_budget)
            self.assertEqual(config.get_thinking_budget_label(), expected_label)
            self.assertEqual(config.get_server_mode(), "shared_max")
            self.assertEqual(config.get_standalone_model(), config.DEFAULT_MODEL)
            # The first explicit owner write establishes the new preset
            # version; later refreshes must never re-map xhigh into Max.
            config.set_runtime_settings(
                model=config.HIGH_QUALITY_MODEL,
                thinking_budget=expected_budget,
                server_mode="shared_max",
            )
            persisted = json.loads(owner_file.read_text(encoding="utf-8"))
            self.assertEqual(persisted["thinking_preset_version"], 2)
            self.assertEqual(persisted["thinking_budget"], expected_budget)
            self.assertEqual(
                config.get_persisted_runtime_settings()["thinking_budget"],
                expected_budget,
            )
        with self.assertRaisesRegex(ValueError, "unsupported thinking budget"):
            config.set_runtime_settings(
                model=config.HIGH_QUALITY_MODEL, thinking_budget=1536,
                server_mode="shared_max",
            )

    def test_th_client_sends_selected_thinking_budget_and_preserves_no_think(self) -> None:
        config._current_thinking_budget = 2048
        with patch.object(
            agent_llm, "VisionFallbackChatOpenAI", side_effect=lambda **kw: kw,
        ):
            thinking = agent_llm.build_llm()
            no_think = agent_llm.build_llm(
                extra_body={"enable_thinking": False},
            )
        self.assertEqual(thinking["extra_body"]["thinking_budget"], 2048)
        self.assertEqual(thinking["max_tokens"], config.MAX_TOKENS)
        self.assertNotIn("thinking_budget", no_think["extra_body"])
        self.assertIs(no_think["extra_body"]["enable_thinking"], False)

    def test_default_model_is_the_uncensored_9b_and_the_max_models_are_selectable(self) -> None:
        self.assertEqual(config.DEFAULT_MODEL, "TheCluster/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-MLX-mxfp4")
        self.assertEqual(config.BALANCED_VLM_MODEL, "mlx-community/Qwen3.8-27B-4bit")
        self.assertEqual(config.HIGH_QUALITY_MODEL, "froggeric/Qwen3.6-35B-A3B-Uncensored-Heretic-MLX-4bit")
        self.assertEqual(config.NEXT_GENERATION_MODEL, "mlx-community/Qwen4-35B-A3B-4bit")
        self.assertEqual(
            list(config.MODEL_CHOICES),
            [config.DEFAULT_MODEL, config.BALANCED_VLM_MODEL, config.HIGH_QUALITY_MODEL,
             config.NEXT_GENERATION_MODEL],
        )
        self.assertEqual(config.DEFAULT_SLOT_ID, "qwen35-9b-uncensored-ar")

    def test_a_slot_id_selects_its_model_and_persists(self) -> None:
        self.assertEqual(config.resolve_model_choice("qwen36-heretic-35b-stream"),
                         (config.HIGH_QUALITY_MODEL, "qwen36-heretic-35b-stream"))
        self.assertEqual(config.resolve_model_choice(config.HIGH_QUALITY_MODEL),
                         (config.HIGH_QUALITY_MODEL, "qwen36-heretic-35b-ar"))
        changed = config.set_runtime_settings(
            model="qwen36-heretic-35b-stream", thinking_budget=1024,
            server_mode="standalone", server_port=8085,
        )
        self.assertTrue(changed["model_changed"])
        self.assertEqual(config.get_slot_id(), "qwen36-heretic-35b-stream")
        self.assertEqual(config.get_model(), config.HIGH_QUALITY_MODEL)
        payload = json.loads(Path(config._RUNTIME_SETTINGS_PATH).read_text(encoding="utf-8"))
        self.assertEqual(payload["slot_id"], "qwen36-heretic-35b-stream")
        # The SSD Stream slot keeps its experts on disk, so it never asks for the low-RAM confirmation.
        self.assertFalse(config.high_quality_model_warning_required("qwen36-heretic-35b-stream", ram_bytes=8 * 2**30))
        self.assertTrue(config.high_quality_model_warning_required("qwen36-heretic-35b-ar", ram_bytes=8 * 2**30))
        with self.assertRaises(ValueError):
            config.resolve_model_choice("qwen38-flash-next-ar")

    def test_runtime_port_moves_endpoint_and_persists_owner_state(self) -> None:
        changed = config.set_runtime_settings(
            model=config.DEFAULT_MODEL,
            thinking_budget=512,
            server_mode="standalone",
            server_port=8091,
        )
        self.assertTrue(changed["server_port_changed"])
        self.assertEqual(config.get_mlx_base_url(), "http://localhost:8091/v1")
        payload = json.loads(Path(config._RUNTIME_SETTINGS_PATH).read_text(encoding="utf-8"))
        self.assertEqual(payload, {
            "owner": "agent_th",
            "model": config.DEFAULT_MODEL,
            "standalone_model": config.DEFAULT_MODEL,
            "slot_id": config.DEFAULT_SLOT_ID,
            "standalone_slot_id": config.DEFAULT_SLOT_ID,
            "thinking_budget": 512,
            "thinking_preset_version": 2,
            "server_mode": "standalone",
            "server_port": 8091,
        })

    def test_shared_max_mode_locks_model_but_not_thinking_budget(self) -> None:
        config.set_runtime_settings(
            model=config.HIGH_QUALITY_MODEL,
            thinking_budget=1024,
            server_mode="shared_max",
            server_port=8085,
        )
        settings = config.get_runtime_settings()
        self.assertTrue(settings["shared_server"])
        self.assertTrue(settings["model_locked"])
        self.assertEqual(settings["model_options"][0]["value"], config.HIGH_QUALITY_MODEL)
        changed = config.set_runtime_settings(
            model=config.HIGH_QUALITY_MODEL,
            thinking_budget=512,
            server_mode="shared_max",
            server_port=8085,
        )
        self.assertTrue(changed["thinking_budget_changed"])

    def test_35b_warning_is_only_below_24gb(self) -> None:
        gb = 1024 ** 3
        self.assertTrue(config.high_quality_model_warning_required(
            config.HIGH_QUALITY_MODEL, ram_bytes=16 * gb,
        ))
        self.assertFalse(config.high_quality_model_warning_required(
            config.HIGH_QUALITY_MODEL, ram_bytes=24 * gb,
        ))
        self.assertFalse(config.high_quality_model_warning_required(
            config.DEFAULT_MODEL, ram_bytes=16 * gb,
        ))

    def test_27b_warning_floor_is_below_35b_and_matches_weight_size(self) -> None:
        gb = 1024 ** 3
        floor_27b = config.get_model_spec(config.BALANCED_VLM_MODEL).ram_warning_below_gib
        floor_35b = config.get_model_spec(config.HIGH_QUALITY_MODEL).ram_warning_below_gib
        # 27B (15 GB weights) needs less than 35B (20 GB weights), so its floor must be lower
        self.assertEqual(floor_27b, 20)
        self.assertLess(floor_27b, floor_35b)
        for ram, warn_27b, warn_35b in ((16, True, True), (18, True, True), (20, False, True), (24, False, False)):
            with self.subTest(ram_gb=ram):
                self.assertEqual(
                    config.high_quality_model_warning_required(config.BALANCED_VLM_MODEL, ram_bytes=ram * gb), warn_27b)
                self.assertEqual(
                    config.high_quality_model_warning_required(config.HIGH_QUALITY_MODEL, ram_bytes=ram * gb), warn_35b)

    def test_cli_warning_names_the_selected_model_not_a_hardcoded_one(self) -> None:
        gb = 1024 ** 3
        shown: list[str] = []
        with patch.object(config, "physical_memory_bytes", return_value=16 * gb), \
             patch.object(endeavor_agent, "prompt_user", return_value="n"), \
             patch("builtins.print", side_effect=lambda *a, **k: shown.append(" ".join(map(str, a)))):
            endeavor_agent._confirm_high_quality_model_on_low_ram(config.BALANCED_VLM_MODEL)
        text = "\n".join(shown)
        self.assertIn("Qwen3.8 27B", text)
        self.assertNotIn("35B", text)

    def test_cli_35b_low_ram_warning_is_confirmable_not_blocked(self) -> None:
        gb = 1024 ** 3
        with patch.object(config, "high_quality_model_warning_required", return_value=True), \
             patch.object(config, "physical_memory_bytes", return_value=16 * gb), \
             patch.object(endeavor_agent, "prompt_user", return_value="y"):
            self.assertTrue(endeavor_agent._confirm_high_quality_model_on_low_ram(config.HIGH_QUALITY_MODEL))
        with patch.object(config, "high_quality_model_warning_required", return_value=True), \
             patch.object(config, "physical_memory_bytes", return_value=16 * gb), \
             patch.object(endeavor_agent, "prompt_user", return_value="n"):
            self.assertFalse(endeavor_agent._confirm_high_quality_model_on_low_ram(config.HIGH_QUALITY_MODEL))

    def test_cli_budget_change_does_not_restart_owner_server(self) -> None:
        with patch.object(endeavor_agent, "restart_owner_model_server") as restart:
            changed = endeavor_agent._apply_cli_runtime_settings(config.DEFAULT_MODEL, 512)
        self.assertTrue(changed["thinking_budget_changed"])
        self.assertFalse(changed["model_changed"])
        restart.assert_not_called()

    def test_cli_model_change_restarts_owned_standalone_server(self) -> None:
        new = config.NEXT_GENERATION_MODEL
        with patch.object(endeavor_agent, "get_model_server_control_settings", return_value={"desired_state": "running"}), \
             patch.object(endeavor_agent, "restart_owner_model_server", return_value={"healthy": True}) as restart:
            changed = endeavor_agent._apply_cli_runtime_settings(new, 2048)
        self.assertTrue(changed["model_changed"])
        self.assertEqual(config.get_model(), new)
        restart.assert_called_once_with(timeout=240.0, previous_port=8085)

    def test_cli_port_change_moves_owned_standalone_server(self) -> None:
        with patch.object(endeavor_agent, "get_model_server_control_settings", return_value={"desired_state": "running"}), \
             patch.object(endeavor_agent, "restart_owner_model_server", return_value={"healthy": True}) as restart:
            changed = endeavor_agent._apply_cli_runtime_settings(config.DEFAULT_MODEL, 1024, 8091)
        self.assertTrue(changed["server_port_changed"])
        self.assertEqual(config.get_server_port(), 8091)
        self.assertEqual(config.get_mlx_base_url(), "http://localhost:8091/v1")
        restart.assert_called_once_with(timeout=240.0, previous_port=8085)

    def test_cli_port_change_while_stopped_only_persists(self) -> None:
        with patch.object(endeavor_agent, "get_model_server_control_settings", return_value={"desired_state": "stopped"}), \
             patch.object(endeavor_agent, "restart_owner_model_server") as restart:
            changed = endeavor_agent._apply_cli_runtime_settings(config.DEFAULT_MODEL, 1024, 8091)
        self.assertTrue(changed["server_port_changed"])
        self.assertEqual(config.get_server_port(), 8091)
        restart.assert_not_called()

    def test_cli_port_write_is_seen_by_fresh_electron_config_refresh(self) -> None:
        with patch.object(endeavor_agent, "get_model_server_control_settings", return_value={"desired_state": "stopped"}):
            endeavor_agent._apply_cli_runtime_settings(config.DEFAULT_MODEL, 1024, 8091)
        config._current_server_port = 8085
        config.MLX_BASE_URL = "http://localhost:8085/v1"
        self.assertTrue(config.refresh_runtime_settings_from_file())
        self.assertEqual(config.get_server_port(), 8091)
        self.assertEqual(config.get_mlx_base_url(), "http://localhost:8091/v1")

    def test_cli_shared_mode_refuses_model_change(self) -> None:
        config.set_runtime_settings(
            model=config.HIGH_QUALITY_MODEL,
            thinking_budget=1024,
            server_mode="shared_max",
            server_port=8085,
        )
        with self.assertRaisesRegex(ValueError, "external server"):
            endeavor_agent._apply_cli_runtime_settings(config.DEFAULT_MODEL, 512)

    def test_cli_shared_port_change_verifies_max_and_never_mutates_server(self) -> None:
        config.set_runtime_settings(
            model=config.HIGH_QUALITY_MODEL,
            thinking_budget=1024,
            server_mode="shared_max",
            server_port=8085,
        )
        shared = {
            "healthy": True,
            "loaded_model": config.HIGH_QUALITY_MODEL,
            "port": 8091,
        }
        with patch.object(endeavor_agent, "shared_max_server_status", return_value=shared) as status, \
             patch.object(endeavor_agent, "restart_owner_model_server") as restart, \
             patch.object(endeavor_agent, "start_owner_model_server") as start, \
             patch.object(endeavor_agent, "_stop_owned_model_server") as stop:
            changed = endeavor_agent._apply_cli_runtime_settings(
                config.HIGH_QUALITY_MODEL, 512, 8091,
            )
        self.assertTrue(changed["server_port_changed"])
        self.assertEqual(config.get_server_port(), 8091)
        status.assert_called_once_with(port=8091)
        restart.assert_not_called()
        start.assert_not_called()
        stop.assert_not_called()

    def test_cli_runtime_menu_exposes_same_port_state_as_electron_config(self) -> None:
        settings = config.get_runtime_settings()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ui_cli.print_mode_menu()
            ui_cli.print_runtime_settings_menu(settings)
        out = buf.getvalue()
        self.assertIn("Model / Think Budget / Port", out)
        self.assertIn("Standalone", out)
        self.assertIn("เปลี่ยน Model Server Port", out)
        self.assertIn(":8085", out)

    def test_cli_runtime_match_uses_model_server_status(self) -> None:
        with patch.object(endeavor_agent, "model_server_status", return_value={
            "healthy": True, "loaded_model": config.DEFAULT_MODEL,
        }):
            matches, active = endeavor_agent._runtime_model_matches_active_server()
        self.assertTrue(matches)
        self.assertEqual(active, config.DEFAULT_MODEL)


class RuntimeModelDiscoveryTests(unittest.TestCase):
    def test_model_parser_supports_space_and_equals_forms(self) -> None:
        self.assertEqual(
            runtime_model.model_from_process_command("python -m mlx_vlm.server --model Qwen/Test --port 8085"),
            "Qwen/Test",
        )
        self.assertEqual(
            runtime_model.model_from_process_command("python server.py --model=Qwen/Test"),
            "Qwen/Test",
        )

    def test_active_local_model_uses_listener_process_not_catalogue(self) -> None:
        lsof = subprocess.CompletedProcess([], 0, stdout="p1234\n", stderr="")
        ps = subprocess.CompletedProcess([], 0, stdout="python server.py --model Qwen/Test --port 8085\n", stderr="")
        with patch.object(runtime_model.subprocess, "run", side_effect=[lsof, ps]) as run:
            model = runtime_model.active_local_mlx_model("http://localhost:8085/v1")
        self.assertEqual(model, "Qwen/Test")
        self.assertEqual(run.call_count, 2)

    def test_remote_backend_is_not_process_inspected(self) -> None:
        with patch.object(runtime_model.subprocess, "run") as run:
            model = runtime_model.active_local_mlx_model("https://example.invalid/v1")
        self.assertEqual(model, "")
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
