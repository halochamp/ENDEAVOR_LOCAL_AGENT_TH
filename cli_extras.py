# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""CLI versions of the desktop app's Settings switches, Model page and document tools.

Every command calls the function the desktop app calls, so both always do the same thing and share their saved settings.
``handle`` returns True when it took the command.  endeavor_agent.py passes in what belongs to the running session (asking the
user a question, rebuilding the agent for Internet/Offline, making sure the model server is up).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import config
import user_settings
from ui_cli import C_AGENT, C_GREEN, C_META, C_ORANGE, C_WARN, R, Spinner

MODELS_SCRIPT = Path(__file__).resolve().parent / "AGENT_UI" / "tools" / "models.py"
_YES = {"y", "yes", "ใช่", "ตกลง"}


class UsageError(ValueError):
    """Wrong arguments: printed as `usage: …`."""


def _ok(text: str) -> None:
    print(f" {C_GREEN}✓{R} {text}\n")


def _warn(text: str) -> None:
    print(f" {C_WARN}⚠ {text}{R}\n")


def _on_off(args: list[str], usage: str) -> bool | None:
    """None = show the state."""
    if not args:
        return None
    word = args[0].casefold()
    if len(args) == 1 and word in ("on", "online"):
        return True
    if len(args) == 1 and word in ("off", "offline"):
        return False
    raise UsageError(usage)


# ── settings ─────────────────────────────────────────────────────────────────

def compact_setting(args: list[str]) -> None:
    choices = "|".join(str(p) for p in user_settings.COMPACT_PERCENTS)
    raw = args[0].rstrip("%") if len(args) == 1 else ""
    if not raw.isascii() or not raw.isdigit() or int(raw) not in user_settings.COMPACT_PERCENTS:
        raise UsageError(f"/compact (ย่อเดี๋ยวนี้) หรือ /compact {choices} (ตั้งจุดย่ออัตโนมัติ)")
    user_settings.set_compact_percent(int(raw))
    _ok(f"ย่อ context อัตโนมัติเมื่อถึง {int(raw)}% (มีผลตั้งแต่เทิร์นถัดไป)")


def _internet(args: list[str], set_internet: Callable[[bool], bool]) -> None:
    wanted = _on_off(args, "/internet [on|off]")
    if wanted is not None and wanted != user_settings.internet_online() and not set_internet(wanted):
        return
    state = "Online: ใช้ web tools ได้" if user_settings.internet_online() else "Offline: ปิด web tools"
    _ok(f"Internet {state}")
    if wanted is not None:
        print(f"   {C_META}แอป desktop ที่เปิดอยู่จะใช้ค่านี้เมื่อเปิดใหม่{R}\n")


def _ocr(args: list[str]) -> None:
    from tools import _ocr as ocr_tool

    usage = f"/ocr [{'|'.join(user_settings.OCR_ENGINES)}]"
    if len(args) > 1 or (args and args[0].casefold() not in user_settings.OCR_ENGINES):
        raise UsageError(usage)
    status = ocr_tool.engine_status()
    if args:
        engine = args[0].casefold()
        option = status["engines"].get(engine, {})
        if not option.get("available"):
            _warn(f"{engine} OCR ยังใช้ไม่ได้: {option.get('detail') or 'unavailable'}")
            return
        user_settings.set_ocr_engine(engine)
        status = ocr_tool.engine_status()
    for name, option in status["engines"].items():
        mark = f"{C_GREEN}●{R}" if name == status["selected"] else f"{C_META}○{R}"
        print(f"   {mark} {name}  {C_META}{'พร้อมใช้' if option.get('available') else option.get('detail') or 'ยังใช้ไม่ได้'}{R}")
    print()


# ── models: the desktop Model page ───────────────────────────────────────────

def _models_call(*args: str) -> dict:
    try:
        run = subprocess.run([sys.executable, str(MODELS_SCRIPT), *args], capture_output=True, text=True, timeout=180)
        return json.loads(run.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
        return {"ok": False, "error": f"อ่านรายการโมเดลไม่ได้ ({type(exc).__name__})"}


def eta_text(seconds) -> str:
    if seconds is None:
        return "กำลังคำนวณเวลา"
    if seconds < 60:
        return "เหลือไม่ถึง 1 นาที"
    hours, minutes = divmod(round(seconds / 60), 60)
    return "เหลือ ~" + (f"{hours} ชม. {minutes} นาที" if hours else f"{minutes} นาที")


def model_status(m: dict) -> str:
    state, dl = m.get("state"), m.get("download") or {}
    if state == "installed":
        return "ดาวน์โหลดแล้ว"
    if state == "queued":
        return "รอคิวดาวน์โหลด"
    if state == "downloading":
        size = f" / {m['size_gb']} GB" if m.get("size_gb") else " GB"
        parts = [f"กำลังโหลด {m.get('percent') or 0:.0f}%", f"{m.get('done_gb') or 0}{size}"]
        if dl.get("speed_mbps") is not None:
            parts.append(f"{dl['speed_mbps']:.1f} MB/s")
        parts.append(eta_text(dl.get("eta_s")))
        return " · ".join(parts)
    text = "ใช้ได้ (ยังขาดส่วนเสริม)" if state == "partial" else "ยังไม่ได้โหลด"
    if state != "partial" and m.get("leftover_gb"):
        text += f" · มีไฟล์ค้าง {m['leftover_gb']} GB"
    if dl.get("state") == "error" and dl.get("error"):
        text += f" · โหลดไม่สำเร็จ: {dl['error']}"
    return text


def _print_models(data: dict) -> None:
    machine = data.get("machine") or {}
    print(f"   {C_META}เครื่องนี้ RAM {machine.get('ram_gb')} GB · ที่ว่างในดิสก์ {machine.get('disk_free_gb')} GB{R}")
    for i, m in enumerate(data["models"], 1):
        size = f"{m['size_gb']} GB" if m.get("size_gb") else "ไม่ทราบขนาด"
        ram = f" · RAM ~{m['ram_gb']} GB" if m.get("ram_gb") else ""
        print(f"   {C_ORANGE}{i}.{R} {m['name']}  {C_META}{size}{ram}{R}\n      {C_AGENT}{model_status(m)}{R}")
    print(f"\n   {C_META}/models download <เลข> · cancel <เลข> · delete <เลข> · สลับโมเดลด้วย menu → 3{R}\n")


def pick_model(models: list[dict], raw: str) -> dict:
    if raw.isascii() and raw.isdigit():
        if 1 <= int(raw) <= len(models):
            return models[int(raw) - 1]
        raise ValueError(f"ไม่มีโมเดลหมายเลข {raw}")
    found = [m for m in models if raw.casefold() in (m["id"].casefold(), m["name"].casefold())]
    if len(found) != 1:
        raise ValueError(f"ไม่พบโมเดล '{raw}' ใช้หมายเลขจาก /models")
    return found[0]


def _follow_download(model: dict) -> None:
    """Show speed and time left until it ends.  Ctrl+C only leaves this view: the download is its own process."""
    try:
        with Spinner(f"กำลังโหลด {model['name']} (Ctrl+C = กลับไปคุยต่อ การโหลดไม่หยุด)") as sp:
            while True:
                data = _models_call("list")
                now = next((m for m in data.get("models", []) if m["id"] == model["id"]), None)
                if now is not None:
                    # the files are complete a few seconds before the worker ends; until then a delete is refused
                    busy = ("queued", "downloading")
                    if now["state"] not in busy and (now.get("download") or {}).get("state") not in busy:
                        break
                    sp.update_sub(model_status(now))
                time.sleep(2)
    except KeyboardInterrupt:
        print(f"\n   {C_META}ยังโหลดต่ออยู่เบื้องหลัง ดูความคืบหน้าด้วย /models{R}\n")
        return
    (_ok if now["state"] in ("installed", "partial") else _warn)(f"{now['name']}: {model_status(now)}")


def _models(args: list[str], ask: Callable[[str], str]) -> None:
    usage = "/models [list | download <เลข> | cancel <เลข> | delete <เลข>]"
    action = args[0].casefold() if args else "list"
    if action == "list" and len(args) <= 1:
        with Spinner("กำลังตรวจโมเดลในเครื่อง…"):
            data = _models_call("list", "--check")
        if not data.get("ok"):
            _warn(data.get("error") or "อ่านรายการโมเดลไม่ได้")
            return
        _print_models(data)
        return
    if action not in ("download", "cancel", "delete") or len(args) != 2:
        raise UsageError(usage)
    data = _models_call("list")
    if not data.get("ok"):
        _warn(data.get("error") or "อ่านรายการโมเดลไม่ได้")
        return
    model = pick_model(data["models"], args[1])
    if action == "download":
        result = _models_call("download", model["id"])
        if not result.get("ok"):
            _warn(result.get("error") or "เริ่มดาวน์โหลดไม่ได้")
        elif result.get("state") == "installed":
            _ok(f"{model['name']} อยู่ในเครื่องแล้ว")
        else:
            _follow_download(model)
        return
    if action == "cancel":
        result = _models_call("cancel", model["id"])
        if not result.get("ok"):
            _warn(result.get("error") or "หยุดไม่ได้")
        elif result.get("state") == "cancelled":
            _ok(f"หยุดโหลด {model['name']} แล้ว ไฟล์ที่ได้มาเก็บไว้ สั่ง download อีกครั้งเพื่อโหลดต่อ")
        else:
            _ok(f"{model['name']} ไม่ได้กำลังโหลดอยู่")
        return
    # Nothing is deleted before the user has seen the folders and the space, and typed yes.
    with Spinner("กำลังตรวจไฟล์ที่จะลบ…"):
        info = _models_call("delete_info", model["id"])
    if not info.get("ok"):
        _warn(info.get("error") or "ตรวจไฟล์ไม่ได้")
        return
    usable = model["state"] in ("installed", "partial")
    print(f" {C_WARN}{'ลบ ' + model['name'] + ' ออกจากเครื่อง' if usable else 'ลบไฟล์ที่โหลดค้างของ ' + model['name']}?{R}")
    print(f"   ได้พื้นที่คืนประมาณ {info['freed_gb']} GB")
    if info.get("kept_gb", 0) >= 0.1:
        print(f"   {C_META}อีก {info['kept_gb']} GB ยังไม่คืน เพราะมีไฟล์เดียวกันอยู่ที่อื่นด้วย{R}")
    for folder in info.get("folders") or []:
        print(f"   {C_META}{folder}{R}")
    print(f"   {C_META}ลบแล้วกู้คืนไม่ได้ ต้องดาวน์โหลดใหม่{R}")
    if ask("พิมพ์ y เพื่อลบ อย่างอื่น = ยกเลิก").strip().casefold() not in _YES:
        print(f"   {C_META}ยกเลิก ไม่ได้ลบอะไร{R}\n")
        return
    with Spinner("กำลังลบ…"):
        result = _models_call("delete", model["id"])
    if result.get("ok"):
        _ok(f"ลบ {model['name']} แล้ว ได้พื้นที่คืน {result.get('freed_gb')} GB")
    else:
        _warn(result.get("error") or "ลบไม่สำเร็จ")


# ── awake ────────────────────────────────────────────────────────────────────

def _awake(args: list[str]) -> None:
    awake = importlib.import_module("tools.awake")  # `from tools import awake` gives the tool, not its module

    if not args or (len(args) == 1 and args[0].casefold() == "list"):
        text = awake._do_list()
    elif len(args) == 2 and args[0].casefold() == "stop":
        text = awake._do_stop(args[1])
    else:
        raise UsageError("/awake [list | stop <id|all>]")
    if text.startswith("[error]"):
        _warn(text.removeprefix("[error]").strip())
        return
    print(f" {text.removeprefix('[ok]').strip()}")
    print(f"   {C_META}งานตั้งเวลาจะทำงานเมื่อแอป desktop เปิดอยู่ CLI ใช้ดูและหยุดได้อย่างเดียว{R}\n")


# ── document tools ───────────────────────────────────────────────────────────

def run_job(label: str, work: Callable, show: Callable[..., str], cancelled: type[Exception] | None = None):
    """Run one long job in a worker thread under the spinner.

    `work(progress, stop_requested)` does it.  Ctrl+C asks it to stop and waits until it has really stopped, so no helper
    process is left behind.  The terminal sends Ctrl+C to the helper process too, so any error after it counts as `cancelled`."""
    stop, ended = threading.Event(), threading.Event()
    box: dict = {}

    with Spinner(label) as sp:
        def progress(*event) -> None:
            sp.update_sub(show(*event))

        def target() -> None:
            try:
                box["result"] = work(progress, stop.is_set)
            except BaseException as exc:  # handed to the caller below
                box["error"] = exc
            finally:
                ended.set()

        threading.Thread(target=target, daemon=True, name="cli-job").start()
        while True:  # not Thread.join: a Ctrl+C inside it can make a running thread look finished
            try:
                if ended.wait(0.2):
                    break
            except KeyboardInterrupt:
                stop.set()
                sp.update("กำลังหยุด…")
    if "error" in box:
        if cancelled is not None and stop.is_set():
            raise cancelled("stopped by the user") from box["error"]
        raise box["error"]
    return box["result"]


def _source_file(raw: str, suffixes, max_bytes: int | None = None) -> Path:
    from tools._safety import resolve_read_path

    path = Path(resolve_read_path(raw)).resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() not in suffixes:
        raise ValueError("ใช้ได้กับไฟล์ " + " ".join(sorted(suffixes)))
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("ไฟล์ว่าง")
    if max_bytes and size > max_bytes:
        raise ValueError(f"ไฟล์ใหญ่กว่า {max_bytes // (1024 * 1024)} MB")
    return path


def _options(args: list[str], usage: str, values: set[str], flags: set[str] = frozenset()) -> tuple[str, dict]:
    """One path plus `--name value` / `--flag`."""
    path, found = "", {}
    items = iter(args)
    for item in items:
        if item in values:
            found[item] = next(items, None)
            if found[item] is None:
                raise UsageError(usage)
        elif item in flags:
            found[item] = True
        elif item.startswith("--") or path:
            raise UsageError(usage)
        else:
            path = item
    if not path:
        raise UsageError(usage)
    return path, found


def _finished(result: dict, what: str) -> None:
    _ok(f"{what}: {result.get('output_path') or '-'}")
    for warning in result.get("warnings") or []:
        print(f"   {C_META}{warning}{R}")
    if result.get("warnings"):
        print()


def _translate(args: list[str], ensure_server: Callable[[], bool]) -> None:
    import translate_documents as td

    raw, _ = _options(args, "/translate <path>", set())
    source = _source_file(raw, td._ALLOWED_EXTENSIONS, config.TRANSLATE_MAX_BYTES)
    if not ensure_server():
        return
    # the same file continues where it stopped; translate_document itself checks that content and model still match
    checkpoint = Path(config.TRANSLATE_PRIVATE_DIR) / f"cli-{hashlib.sha256(str(source).encode()).hexdigest()[:20]}.json"

    def show(stage, page, total, stats) -> str:
        if stage == "translate":
            return f"ส่วนที่ {stats.get('block')}/{stats.get('blocks')} · หน้า {page}/{total}"
        return "อ่านเอกสาร" if stage == "extract" else "เขียนไฟล์"

    try:
        result = run_job(
            f"กำลังแปล {source.name} เป็นไทย (Ctrl+C = พัก)",
            lambda progress, stopped: td.translate_document(
                source, source_name=source.name, output_dir=config.TRANSLATE_OUTPUT_DIR,
                checkpoint_path=checkpoint, progress=progress, should_pause=stopped),
            show, td.TranslationPaused)
    except td.TranslationPaused:
        _warn("พักไว้แล้ว ส่วนที่แปลเสร็จเก็บไว้ สั่ง /translate ไฟล์เดิมเพื่อทำต่อ")
        return
    _finished(result, "แปลเสร็จแล้ว")


def _tts(args: list[str]) -> None:
    import text_to_speech as tts

    if len(args) == 1 and args[0].casefold() == "voices":
        for voice in tts.list_voices():
            print(f"   {C_ORANGE}{voice['id']}{R}  {C_META}{voice['label']}{R}")
        print()
        return
    usage = "/tts <path .md/.txt> [--speed 0.8-1.2] [--voice <id>] หรือ /tts voices"
    raw, opts = _options(args, usage, {"--speed", "--voice"})
    try:
        speed = float(opts.get("--speed", tts.DEFAULT_SPEED))
    except ValueError:
        raise UsageError(usage) from None
    if not 0.8 <= speed <= 1.2:
        raise UsageError(usage)
    voice = opts.get("--voice", tts.DEFAULT_VOICE)
    if voice not in {v["id"] for v in tts.list_voices()}:
        raise ValueError(f"ไม่มีเสียง '{voice}' ดูรายชื่อด้วย /tts voices")
    source = _source_file(raw, {".md", ".markdown", ".txt"}, config.TTS_MAX_BYTES)
    engine = tts.engine_status()
    if not engine["ready"]:
        raise ValueError(engine["reason"])

    def show(stage, done, total, stats) -> str:
        if stage != "synth":
            return {"read": "อ่านและทำความสะอาดข้อความ", "plan": "แบ่งข้อความ", "resume": "ทำต่อจากครั้งก่อน",
                    "master": "รวมเสียงและบันทึกไฟล์"}.get(stage, stage)
        return f"ชิ้นที่ {min(done + 1, total)}/{total}" + (f" · {eta_text(stats['eta_sec'])}" if stats.get("eta_sec") else "")

    try:
        result = run_job(
            f"กำลังอ่าน {source.name} เป็นเสียง (Ctrl+C = หยุด)",
            lambda progress, stopped: tts.synthesize_document(
                source, source_name=source.name, options=tts.Options(speed=speed, voice=voice),
                progress=progress, should_cancel=stopped),
            show, tts.TtsCancelled)
    except tts.TtsCancelled:
        _warn("หยุดแล้ว ชิ้นที่ทำเสร็จเก็บไว้ สั่งไฟล์เดิมเพื่อทำต่อ")
        return
    _finished(result, "ไฟล์เสียงพร้อมแล้ว")


# ── entry point ──────────────────────────────────────────────────────────────

def handle(name: str, args: list[str], *, ask: Callable[[str], str], set_internet: Callable[[bool], bool],
           ensure_server: Callable[[], bool]) -> bool:
    commands = {
        "compact": lambda: compact_setting(args),
        "internet": lambda: _internet(args, set_internet),
        "ocr": lambda: _ocr(args),
        "models": lambda: _models(args, ask),
        "awake": lambda: _awake(args),
        "translate": lambda: _translate(args, ensure_server),
        "tts": lambda: _tts(args),
    }
    run = commands.get(name)
    if run is None:
        return False
    try:
        run()
    except UsageError as exc:
        _warn(f"usage: {exc}")
    except FileNotFoundError:
        _warn("ไม่พบไฟล์นี้")
    except Exception as exc:  # one failed command must not close the CLI
        _warn(f"/{name} ไม่สำเร็จ: {exc}")
    return True
