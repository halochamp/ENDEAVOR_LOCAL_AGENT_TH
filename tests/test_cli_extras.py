# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""CLI bar, tok/s and the commands shared with the desktop app (LLM-free, no real model is touched)."""
from __future__ import annotations

import contextlib
import io
import os
import re
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_TMP = tempfile.TemporaryDirectory()

import cli_extras
import config
import context_budget
import endeavor_agent as main
import generation_meter
import runtime_common
import ui_cli
import user_settings
from rich.cells import cell_len

MODEL = {"id": "org/m", "name": "Model M", "state": "installed", "size_gb": 5.0, "done_gb": 5.0, "download": {}}
PLAN = {"ok": True, "freed_gb": 5.0, "kept_gb": 0, "folders": ["~/x"]}


def setUpModule():
    patcher = mock.patch.dict(os.environ, {"V2_USER_SETTINGS_PATH": os.path.join(_TMP.name, "user_settings.json")})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


def plain(text: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", text)


def run(name, *args, answer="", set_internet=None, server=True):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        took = cli_extras.handle(name, list(args), ask=lambda q: answer, set_internet=set_internet or (lambda v: True),
                                 ensure_server=lambda: server)
    return took, plain(out.getvalue())


class Bar(unittest.TestCase):
    def tearDown(self):
        ui_cli.set_ctx_source(None)

    def test_parts_have_their_colours_and_fill_the_bar_exactly(self):
        for tokens, system, tools in ((0, 0, 0), (300, 100, 100), (25_000, 9_000, 16_000), (64_000, 9_000, 16_000),
                                      (128_000, 9_000, 16_000), (200_000, 9_000, 16_000), (5_000, 9_000, 16_000)):
            cells = ui_cli._bar_cells(tokens, 128_000, system, tools)
            self.assertTrue(all(c >= 0 for c in cells) and sum(cells) <= ui_cli._BAR_CELLS, (tokens, cells))
        self.assertEqual(sum(ui_cli._bar_cells(128_000, 128_000, 9_000, 16_000)), ui_cli._BAR_CELLS)
        ui_cli.set_ctx_source(lambda: {"tokens": 64_000, "max_tokens": 128_000, "system": 9_000, "tools": 16_000,
                                       "tps": 41.6, "thinking": True, "compact": 70})
        with mock.patch.object(ui_cli.shutil, "get_terminal_size", return_value=os.terminal_size((120, 30))):
            line = ui_cli._render_ctx_bar()
            self.assertNotIn("tok/s", ui_cli._render_ctx_bar(live=False))
        order = [line.index(c + "▓") for c in (ui_cli.C_RED, ui_cli.C_ORANGE, ui_cli.C_YELLOW)]
        self.assertEqual(order, sorted(order))
        for text in ("50%", "64.0k / 128.0k", "42 tok/s (คิด)", "ย่อที่ 70%"):
            self.assertIn(text, plain(line))

    def test_the_bar_never_wraps_and_never_raises(self):
        ui_cli.set_ctx_source(lambda: {"tokens": 64_000, "max_tokens": 128_000, "tps": 40, "compact": 70})
        with mock.patch.object(ui_cli.shutil, "get_terminal_size", return_value=os.terminal_size((60, 30))):
            self.assertLess(cell_len(plain(ui_cli._render_ctx_bar())), 60)
        ui_cli.set_ctx_source(lambda: 1 / 0)
        self.assertIn("0%", plain(ui_cli._render_ctx_bar()))

    def test_tokens_move_the_bar_and_the_meter_during_a_turn(self):
        callback = main._UICallback(main._Turn(), None, "t")
        with generation_meter.token_lock:
            generation_meter.token_times.clear()
        before = dict(context_budget.ctx_stats)
        try:
            context_budget.ctx_stats.update(tokens=100, live=0, in_request=True)
            for _ in range(5):
                callback.on_llm_new_token("x")
            callback.on_llm_new_token("")  # an empty keep-alive is not a token
            self.assertEqual(context_budget.snapshot()[0], 105)
            self.assertEqual(len(generation_meter.token_times), 5)
        finally:
            context_budget.ctx_stats.clear()
            context_budget.ctx_stats.update(before)


class Settings(unittest.TestCase):
    def test_compact_percent(self):
        run("compact", "70")
        self.assertEqual(user_settings.compact_percent(), 70)
        for bad in ("75", "x", "๗๐", "-70"):
            self.assertIn("usage", run("compact", bad)[1])
        self.assertEqual(user_settings.compact_percent(), 70)
        self.assertEqual(runtime_common.parse_builtin_command("/compact 70")["args"], ["70"])

    def test_internet_rebuilds_only_on_a_change_and_reports_a_failure(self):
        user_settings.set_internet(True)
        calls = []
        run("internet", "on", set_internet=lambda v: calls.append(v) or True)
        run("internet", set_internet=lambda v: calls.append(v) or True)
        self.assertEqual(calls, [])
        _, text = run("internet", "off", set_internet=lambda v: calls.append(v) and False)
        self.assertEqual((calls, text), ([False], ""))  # endeavor_agent.py already said why

    def test_ocr_engine_that_cannot_run_is_refused(self):
        status = {"selected": "apple", "effective": "apple", "engines": {
            "apple": {"available": True, "detail": ""}, "openthai": {"available": False, "detail": "no weights"}}}
        with mock.patch("tools._ocr.engine_status", return_value=status):
            self.assertIn("no weights", run("ocr", "openthai")[1])
        self.assertEqual(user_settings.ocr_engine(), "apple")

    def test_awake_lists_and_stops(self):
        import importlib
        awake = importlib.import_module("tools.awake")
        with mock.patch.object(awake, "_REGISTRY_PATH", Path(_TMP.name) / "awake.json"):
            awake._register("once", "", "say hello", 0, state={"run_at": "2099-01-01T00:00:00+00:00"})
            _, text = run("awake")
            self.assertIn("say hello", text)
            self.assertIn("⚠", run("awake", "stop", "nope")[1])
            run("awake", "stop", "all")
            self.assertNotIn("say hello", run("awake")[1])

    def test_unknown_command_is_left_to_the_caller(self):
        self.assertFalse(run("model", "list")[0])


class Models(unittest.TestCase):
    def call(self, *args, answer="", model=MODEL, plan=PLAN):
        calls = []

        def fake(*a):
            calls.append(a)
            if a[0] == "list":
                return {"ok": True, "machine": {}, "models": [model]}
            return plan if a[0] == "delete_info" else {"ok": True, "freed_gb": 5.0, "state": "cancelled"}

        with mock.patch.object(cli_extras, "_models_call", side_effect=fake):
            return calls, run("models", *args, answer=answer)[1]

    def test_delete_needs_an_explicit_yes(self):
        for answer in ("", "n", "delete", "yy"):
            calls, _ = self.call("delete", "1", answer=answer)
            self.assertNotIn(("delete", "org/m"), calls, answer)
        calls, text = self.call("delete", "1", answer="y")
        self.assertEqual(calls[-1], ("delete", "org/m"))
        self.assertIn("~/x", text)

    def test_a_refused_delete_never_asks_or_deletes(self):
        calls, text = self.call("delete", "1", answer="y", plan={"ok": False, "error": "กำลังใช้อยู่"})
        self.assertNotIn(("delete", "org/m"), calls)
        self.assertIn("กำลังใช้อยู่", text)

    def test_wrong_numbers_do_nothing(self):
        for number in ("0", "2", "-1", "nope"):
            calls, _ = self.call("delete", number, answer="y")
            self.assertEqual([c[0] for c in calls], ["list"], number)

    def test_download_line(self):
        m = {"state": "downloading", "percent": 41.2, "done_gb": 8.4, "size_gb": 20.4,
             "download": {"speed_mbps": 35.5, "eta_s": 340}}
        self.assertEqual(cli_extras.model_status(m), "กำลังโหลด 41% · 8.4 / 20.4 GB · 35.5 MB/s · เหลือ ~6 นาที")
        self.assertEqual(cli_extras.eta_text(3900), "เหลือ ~1 ชม. 5 นาที")

    def test_a_download_is_reported_done_only_when_its_worker_has_ended(self):
        # complete files with a worker still closing: a delete would be refused right after "done"
        steps = [{"state": "downloading", "download": {"state": "downloading"}},
                 {"state": "installed", "download": {"state": "downloading"}},
                 {"state": "installed", "download": {"state": "done"}}]
        left = [{"ok": True, "models": [{**MODEL, **step}]} for step in steps]
        with mock.patch.object(cli_extras, "_models_call", side_effect=lambda *a: left.pop(0)), \
             mock.patch.object(cli_extras.time, "sleep"), contextlib.redirect_stdout(io.StringIO()) as out:
            cli_extras._follow_download(MODEL)
        self.assertEqual(left, [])
        self.assertIn("ดาวน์โหลดแล้ว", plain(out.getvalue()))

    def test_the_script_is_there(self):
        self.assertTrue(cli_extras.MODELS_SCRIPT.is_file())


class Jobs(unittest.TestCase):
    def setUp(self):
        self.file = Path(_TMP.name) / "a.md"
        self.file.write_text("hello", encoding="utf-8")

    def test_ctrl_c_waits_for_the_job_to_stop(self):
        ended = []

        class Stopped(RuntimeError):
            pass

        def work(progress, stopped):
            progress("a")
            time.sleep(0.3)  # let the caller reach its wait
            os.kill(os.getpid(), signal.SIGINT)  # what the terminal does on Ctrl+C
            while not stopped():
                time.sleep(0.01)
            time.sleep(0.3)
            ended.append(True)
            raise OSError("the helper died from the same Ctrl+C")

        with self.assertRaises(Stopped):
            cli_extras.run_job("x", work, str, Stopped)
        self.assertEqual(ended, [True])

    def test_translate_resumes_from_the_same_checkpoint(self):
        import translate_documents
        seen = []

        def fake(source, **kw):
            seen.append(kw["checkpoint_path"])
            return {"output_path": "/out.md", "warnings": []}

        with mock.patch.object(translate_documents, "translate_document", side_effect=fake):
            self.assertIn("/out.md", run("translate", str(self.file))[1])
            run("translate", str(self.file))
            run("translate", str(self.file), server=False)  # no model server: nothing starts
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0].parent, Path(config.TRANSLATE_PRIVATE_DIR))

    def test_bad_input_never_starts_a_job(self):
        with mock.patch.object(cli_extras, "run_job", side_effect=AssertionError("started")):
            for name, *args in (("translate",), ("translate", "/no/such.pdf"), ("translate", str(self.file), "x"),
                                ("tts", str(self.file), "--speed", "9"), ("tts", str(self.file), "--voice", "nobody"),
                                ("tts", str(self.file), "--speed")):
                self.assertIn("⚠", run(name, *args)[1], (name, args))

    def test_every_new_command_is_registered_for_the_cli_only(self):
        names = {"models", "internet", "ocr", "awake", "translate", "tts"}
        cli = [c["name"] for c in runtime_common.builtin_commands_for_surface("cli")]
        electron = [c["name"] for c in runtime_common.builtin_commands_for_surface("electron")]
        self.assertLessEqual(names, set(cli))
        self.assertFalse(names & set(electron))
        self.assertEqual((cli.count("compact"), electron.count("compact")), (1, 1))

    def test_a_missing_speech_engine_is_said_before_the_job(self):
        import text_to_speech
        with mock.patch.object(text_to_speech, "engine_status", return_value={"ready": False, "reason": "no engine"}), \
                mock.patch.object(cli_extras, "run_job", side_effect=AssertionError("started")):
            self.assertIn("no engine", run("tts", str(self.file))[1])


class Turn(unittest.TestCase):
    def test_ctrl_c_during_a_turn_returns_to_the_prompt(self):
        out = io.StringIO()
        with mock.patch.object(main, "run_turn_core", side_effect=KeyboardInterrupt), contextlib.redirect_stdout(out):
            main._run_turn(None, "q", {}, thread_id="t", saver=None, db_conn=None)
        self.assertIn("ยกเลิก", out.getvalue())


if __name__ == "__main__":
    unittest.main()
