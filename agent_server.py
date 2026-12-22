# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""agent_server.py — WebSocket + REST backend for ENDEAVOR Agent V2 UI

WebSocket  ws://localhost:8765/ws       — real-time chat + event stream (Electron)
POST       http://localhost:8765/chat   — sync request/response (Telegram, future)
GET        http://localhost:8765/status — health check
GET        http://localhost:8765/files  — list workspace files
GET        http://localhost:8765/file   — read file (?path=...)
"""
from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import os
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import unquote

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from langchain_core.callbacks import BaseCallbackHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from activity_text import arguments_preview, result_preview
from agent_log import AgentLogger
from awake_engine import MODEL_DOWN_MARKER, AwakeEngine, Registry, drain_notices, restore_notices
import config as _config
import pdf_to_text
import text_to_speech
import translate_documents
import user_settings
from config import (
    RECURSION_LIMIT, WORKSPACE, MESSAGE_MAX_CHARS, SERVER_PORT, AUTH_DISABLED,
    READ_FILE_MAX_BYTES, READ_FILE_AUDIO_VIDEO_MAX_BYTES,
    get_model, get_thinking_budget, get_runtime_settings, set_runtime_settings,
    get_mlx_base_url, get_server_mode, get_server_port,
)
from model_runtime import (
    reconcile_runtime_server as _reconcile_runtime_server,
    model_server_status as _model_server_status,
    shared_max_server_status as _shared_max_server_status,
    auto_attach_max_test_server_if_present as _auto_attach_max_test_server_if_present,
    start_owner_model_server as _start_owner_model_server,
    stop_owner_model_server as _stop_owner_model_server,
    restart_owner_model_server as _restart_owner_model_server,
    stop_model_server as _stop_owned_model_server,
    get_model_server_control_settings as _get_model_server_control_settings,
    set_model_server_watchdog as _set_model_server_watchdog,
)
import graph as _graph
import planner as _planner
from graph import build_graph, force_compact, rewarm_after_compact, summarize_history
from react import get_system_prompt, render_turn_notes as _render_turn_notes
import context_budget
from context_budget import ctx_stats as _ctx_stats
from llm import ThinkingChunk
from runtime_model import (
    active_local_mlx_model as _active_local_mlx_model,
    model_from_process_command as _model_from_process_command,
)
from runtime_common import (
    mlx_up as _mlx_up, internet_up as _internet_up,
    parse_plan_steps as _parse_plan_steps,
    extract_tool_content as _extract_tool_content,
    parse_tool_args as _parse_tool_args,
    guard_db_schema as _guard_db_schema, open_memory_store as _open_memory_store,
    load_memory_md as _load_memory_md, purge_thread as _purge_thread,
    scan_skill_roles as _scan_skill_roles, first_role_line as _first_role_line,
    builtin_commands_for_surface as _builtin_commands_for_surface,
    canonical_pinned_file_paths as _canonical_pinned_file_paths,
    canonical_attachment_paths as _shared_canonical_attachment_paths,
    _attachment_hint as _shared_attachment_hint,
    attachment_content as _shared_attachment_content,
    prepare_file_context as _prepare_file_context,
    PINNED_FILE_MAX as _PINNED_FILE_PER_TURN_MAX,
    PINNED_IMAGE_EXTS as _PINNED_IMAGE_EXTS,
    ThinkingTimer, run_turn_core,
    _MEMORY_DB, _MEMORY_MD, _MEMORY_THREAD, _SKILLS_DIR, _DB_SCHEMA_VERSION,
    _MAX_DB_ROWS, load_history_pairs as _load_history_pairs,
)
from tools import ALL_TOOLS, SKILL_TOOLS
from tools import _summarize as _summarize_tool
from tools._progress import (
    set_callback as set_progress_callback,
    set_phase_callback,
    set_plan_callback,
    set_run_callbacks,
    ToolCancelled,
)
from tools._safety import (
    plan_write as _plan_write,
    resolve_path as _resolve_write_path,
    check_path as _check_write_path,
    resolve_read_path as _resolve_read_path,
    validate_approved_edit_folder as _validate_approved_edit_folder,
)
from tools.edit_access import (
    MAX_APPROVED_EDIT_FOLDERS as _MAX_APPROVED_EDIT_FOLDERS,
    add_approved_edit_folders as _add_approved_edit_folders,
    get_focus_folder as _get_focus_folder,
    load_edit_access_state as _load_edit_access_state,
    remove_approved_edit_folder as _remove_approved_edit_folder,
    save_focus_folder as _save_focus_folder,
    path_is_approved_for_edit as _path_is_approved_for_edit,
)
from tools._transcribe import _AUDIO_EXT, _VIDEO_EXT
from tools.read_image import _KNOWN_IMG_EXTS
from tools.web_cache import web_count_reset as _reset_web_counter

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Desktop telemetry is intentionally self-contained in this public project.
# psutil is part of the documented install set, but keep collection fail-soft so
# the Agent remains usable even in a minimal/custom environment.
try:
    import psutil as _psutil
    _HAS_PSUTIL = True
    _psutil.cpu_percent(interval=None)  # prime the non-blocking CPU baseline
    _SYSTEM_RAM_TOTAL = int(_psutil.virtual_memory().total)
except Exception:
    _psutil = None
    _HAS_PSUTIL = False
    _SYSTEM_RAM_TOTAL = 0

try:
    _SYSTEM_TELEMETRY_INTERVAL_SECONDS = max(
        1.0, float(os.getenv("V2_SYSTEM_TELEMETRY_INTERVAL_SECONDS", "5")),
    )
except (TypeError, ValueError):
    _SYSTEM_TELEMETRY_INTERVAL_SECONDS = 5.0
try:
    _SYSTEM_TELEMETRY_PUBLISH_SECONDS = max(
        0.25, float(os.getenv("V2_SYSTEM_TELEMETRY_PUBLISH_SECONDS", "1")),
    )
except (TypeError, ValueError):
    _SYSTEM_TELEMETRY_PUBLISH_SECONDS = 1.0

_system_net_prev: tuple[int, int, float] | None = None
_system_net_lock = threading.Lock()
_system_telemetry_task: asyncio.Task | None = None
_internet_probe_task: asyncio.Task | None = None
_INTERNET_PROBE_SECONDS = float(os.getenv("V2_INTERNET_PROBE_SECONDS", "30"))
_internet_reachable: bool | None = None

_GENERATION_RATE_WINDOW_SECONDS = 2.0
_generation_token_times: deque[float] = deque()
_generation_active_runs: set[str] = set()
_generation_token_lock = threading.Lock()

_WEB_TOOLS = {
    "web_search", "browse_url", "browser_use", "recall_web",
    "research_orchestrator",
}

PORT = SERVER_PORT

# Leading-JSON-echo filter (see _WSCallback.on_llm_new_token): if brace depth hasn't
# balanced within this many chars, it wasn't JSON — flush the held-back text instead
# of suppressing the whole response. Large enough that a multi-step plan/tool-result
# JSON echo still balances within the window; runaway prose that merely starts with
# "{" would not balance even at this size, so it still gets caught.
_JSON_GUARD_MAX_CHARS = 4000

# ── Auth (static token on every request) ──────────────────────────────────────
# Electron generates a token and passes it via env AGENT_SERVER_TOKEN; explicit custom clients may provide one too.
# Standalone runs (Telegram / headless) generate + persist a token file instead.
# AGENT_AUTH_DISABLED=1 turns auth off for browser dev (opening a UI directly).
_AUTH_DISABLED = AUTH_DISABLED
_TOKEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".agent_token")


def _load_or_create_token() -> str:
    env_tok = os.getenv("AGENT_SERVER_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    try:
        if os.path.exists(_TOKEN_FILE):
            with open(_TOKEN_FILE, encoding="utf-8") as f:
                t = f.read().strip()
            if t:
                return t
        t = secrets.token_urlsafe(32)
        with open(_TOKEN_FILE, "w", encoding="utf-8") as f:
            f.write(t)
        try:
            os.chmod(_TOKEN_FILE, stat.S_IRUSR | stat.S_IWUSR)  # 0600
        except Exception:
            pass
        return t
    except Exception:
        return secrets.token_urlsafe(32)  # ephemeral fallback — still better than no auth


_AUTH_TOKEN = _load_or_create_token()


_ALLOWED_ORIGINS = {f"http://127.0.0.1:{SERVER_PORT}", f"http://localhost:{SERVER_PORT}"}


# The desktop app's own pages: Electron sends "file://" / "null"; the Tauri app (AGENT_UI_RUST) is served from the
# tauri:// scheme and sends "tauri://localhost" (macOS/Linux) or "http://tauri.localhost" (Windows). A web page cannot
# claim either scheme, so allowing them keeps the DNS-rebinding protection below intact.
_OPAQUE_ORIGINS = {"null", "file://", "tauri://localhost", "http://tauri.localhost"}


def _origin_ok(origin: str | None) -> bool:
    """Reject cross-origin browser requests (DNS rebinding to 127.0.0.1).

    Browsers always send Origin on fetch()/WS; non-browser clients (curl, bots)
    typically omit it, so a missing header is allowed. A page loaded from
    file:// (AGENT_UI's Electron renderer) has an opaque origin — live-reproduced
    2026-08-16: every WS connection from AGENT_UI got HTTP 403'd here, the
    loading screen stuck forever (confirmed via Chrome DevTools Protocol
    against the actual running renderer, not assumed): this Electron build
    sends the literal string "file://", not the spec-standard "null" a regular
    browser would send for the same opaque-origin case — first fixing only
    "null" was verified insufficient live before landing this. Allowing either
    doesn't weaken the DNS-rebinding protection this exists for — that attack
    needs a real attacker-controlled domain as Origin, never one of these two
    literal opaque-origin strings.
    """
    return origin is None or origin in _OPAQUE_ORIGINS or origin in _ALLOWED_ORIGINS


def _require_token(x_auth_token: str | None = Header(default=None)):
    """FastAPI dependency — reject REST requests without a valid X-Auth-Token header."""
    if _AUTH_DISABLED:
        return
    if not (x_auth_token and secrets.compare_digest(x_auth_token, _AUTH_TOKEN)):
        raise HTTPException(status_code=401, detail="unauthorized")

# ── Session state (single-session; Telegram can extend with session_id) ───────

def _load_skill_content(sname: str) -> str | None:
    if not sname or any(c in sname for c in ("/", "\\")) or ".." in sname:
        return None
    path = os.path.join(_SKILLS_DIR, f"{sname}.md")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _compose_skill_query(query: str, skill_name: str, skill_content: str) -> str:
    """Prefix a query with a skill's content in the format the agent already expects."""
    return f"[SKILL: {skill_name}]\n{skill_content}\n---\n{query}" if skill_name else query


def _resolve_skill_once(raw) -> tuple[str, str] | None:
    """Validate ``skill_once`` from a query message: one turn under a named skill.

    A persistent skill mode is untouched. Skills that bind their own tools need a
    rebuilt app, which a single turn must not do, so they have to be opened as a mode.
    """
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ValueError("skill_once must be a string")
    name = raw.strip().lower()
    # Names come from skills/<name>.md; anything path-like is never looked up.
    if not re.fullmatch(r"\w[\w-]*", name):
        raise ValueError(f"ไม่พบ skill '{name}'")
    content = _load_skill_content(name)
    if content is None:
        raise ValueError(f"ไม่พบ skill '{name}'")
    if SKILL_TOOLS.get(name):
        raise ValueError(f"skill '{name}' มีเครื่องมือเฉพาะ ต้องเปิดเป็นโหมดด้วย /{name} ก่อน")
    return name, content


def _load_builtin_cmds() -> list[dict]:
    return _builtin_commands_for_surface("electron")


def _list_skills() -> list[dict]:
    return [{"name": n, "desc": role or "skill mode"} for n, role in _scan_skill_roles(_SKILLS_DIR)]


class _State:
    def __init__(self):
        self.thread_id = str(uuid.uuid4())
        self._db_conn, self._saver = _open_memory_store(_MEMORY_DB, verbose=False)
        # Owner choice from Settings (user_settings.json), NOT a probe: a one-shot startup ping that failed once
        # used to hide web_search for the whole session while the UI still showed Internet as up.
        self.online = user_settings.internet_online()
        self._rebuild_app()
        self.skill = ""
        self.skill_content = ""
        self.logger = AgentLogger()

    def _get_skill_tools(self, skill: str) -> list:
        tools = SKILL_TOOLS.get(skill, [])
        if not self.online:
            return [t for t in tools if t.name not in _WEB_TOOLS]
        return tools

    def _rebuild_app(self, extra_tools: list | None = None):
        active_tools = [t for t in ALL_TOOLS if self.online or t.name not in _WEB_TOOLS]
        all_tools = active_tools + (extra_tools or [])
        self.app = build_graph(
            checkpointer=self._saver,
            memory=_load_memory_md(),
            tools=all_tools,
        )
        bound = {t.name for t in all_tools}
        log.info("agent graph built: internet=%s tools=%d web_tools=%s",
                 "online" if self.online else "offline", len(bound), ",".join(sorted(bound & _WEB_TOOLS)) or "none")
        self.cfg = {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": self.thread_id},
        }

    def set_online(self, online: bool) -> dict | None:
        """Apply the owner's Internet/Offline choice: save it, rebuild the tool binding, keep both consistent.

        Order: persist first (cheap, can fail early), then rebuild.  If the rebuild fails the previous choice is
        written back and the previous graph kept, so the file, ``self.online`` and the graph always describe the
        same mode.  Returns None on success, else a bounded error frame."""
        previous = self.online
        if online == previous:
            return None
        old_app, old_cfg = self.app, self.cfg
        try:
            user_settings.set_internet(online)
        except OSError:
            log.exception("internet setting could not be saved")
            return {"error": True, "msg": "บันทึกการตั้งค่า Internet ไม่สำเร็จ"}
        self.online = online
        try:
            self._rebuild_app()
        except Exception:
            self.online = previous
            self.app, self.cfg = old_app, old_cfg
            try:
                user_settings.set_internet(previous)
            except OSError:
                log.exception("internet setting rollback could not be saved")
            log.exception("internet mode rebuild failed; previous mode restored")
            return {"error": True, "msg": "สลับโหมด Internet ไม่สำเร็จ — ใช้ค่าเดิมต่อ"}
        return None

    def clear(self):
        if self.thread_id != _MEMORY_THREAD:
            _purge_thread(self._db_conn, self.thread_id)
        self.thread_id = str(uuid.uuid4())
        self.cfg = {
            "recursion_limit": RECURSION_LIMIT,
            "configurable": {"thread_id": self.thread_id},
        }

    def toggle_skill(self, sname: str) -> dict:
        sname = sname.lstrip("/").strip().lower()
        old_extra = self._get_skill_tools(self.skill)
        if sname == self.skill or sname in ("exit", "quit"):
            old = self.skill
            self.skill = ""
            self.skill_content = ""
            new_extra = self._get_skill_tools("")
            if old_extra != new_extra:
                self._rebuild_app(new_extra)
            return {"skill": "", "msg": f"ปิด {old} mode" if old else ""}
        content = _load_skill_content(sname)
        if content is None:
            return {"skill": self.skill, "msg": f"ไม่พบ skill '{sname}'", "error": True}
        self.skill = sname
        self.skill_content = content
        new_extra = self._get_skill_tools(sname)
        if old_extra != new_extra:
            self._rebuild_app(new_extra)
        return {"skill": sname, "msg": f"เปิด {sname} mode"}


_state = _State()
_busy = asyncio.Lock()


async def _ws_busy_guard(websocket: WebSocket, msg: str = "agent กำลังทำงานอยู่") -> bool:
    """Return True (and send an error frame) if _busy is held; caller should `continue`."""
    if _busy.locked():
        await websocket.send_json({"type": "error", "msg": msg})
        return True
    return False


def _active_mlx_model() -> str:
    """Resolve active local model from the current owner/shared endpoint."""
    return _active_local_mlx_model(get_mlx_base_url())


_VLM_SWITCH_TIMEOUT_SECONDS = 240.0
_MODEL_WATCHDOG_INTERVAL_SECONDS = 5.0
_MODEL_WATCHDOG_RETRY_SECONDS = 20.0
_model_watchdog_task: asyncio.Task | None = None
_model_server_action_lock = asyncio.Lock()


def _runtime_settings_payload(
    *,
    switch_state: str = "idle",
    error: str = "",
    confirmation_required: bool = False,
    ram_gb: int = 0,
    model_label: str = "",
    warning_gib: int = 0,
) -> dict:
    state = str(switch_state or "idle")
    if error and state == "idle":
        state = "error"
    return {
        "type": "runtime_settings",
        **get_runtime_settings(),
        "switching": state == "switching",
        "switch_state": state,
        "confirmation_required": bool(confirmation_required),
        "ram_gb": int(ram_gb or 0),
        "model_label": str(model_label or ""),
        "warning_gib": int(warning_gib or 0),
        "error": str(error or ""),
    }


_BASE_WARM_THREAD_ID = "__cache_warm__"
_BASE_WARM_TIMEOUT_SECONDS = 120.0


def _warm_base_prompt_sync() -> dict:
    """Prepare the active model's base system prompt: one disposable greeting through the real graph.

    The graph sends exactly the system prompt + tool schema a real first turn sends, so the server's
    prompt cache holds that prefix afterwards (same approach as the CLI's startup warm). Runs on a
    throw-away thread id that is purged before and after, so nothing reaches the user's history.
    Returns {"ready": bool, "reason": str, "prefix_tokens": int|None, "seconds": float}."""
    started = time.monotonic()
    tokens = None
    cfg = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": _BASE_WARM_THREAD_ID}}
    try:
        _purge_thread(_state._db_conn, _BASE_WARM_THREAD_ID)
        for chunk in _state.app.stream({"messages": [{"role": "user", "content": "hi"}]},
                                       config=cfg, stream_mode="updates"):
            for update in (chunk or {}).values():
                for message in (update.get("messages") or []) if isinstance(update, dict) else []:
                    used = (getattr(message, "usage_metadata", None) or {}).get("input_tokens")
                    if tokens is None and isinstance(used, int) and used > 0:
                        tokens = used
        return {"ready": True, "prefix_tokens": tokens, "seconds": round(time.monotonic() - started, 1)}
    except Exception as exc:
        log.warning("base system prompt warm failed (%s)", type(exc).__name__)
        return {"ready": False, "reason": type(exc).__name__, "seconds": round(time.monotonic() - started, 1)}
    finally:
        try:
            _purge_thread(_state._db_conn, _BASE_WARM_THREAD_ID)
        except Exception:
            pass


async def _prepare_base_prompt_after_switch() -> dict:
    """Warm the new model's base prompt after a switch and report what really happened (never assumed)."""
    try:
        status = await asyncio.to_thread(_model_server_status)
    except Exception:
        status = {}
    if not (status.get("healthy") or status.get("running")):
        return {"ready": False, "reason": "server_stopped"}
    if _busy.locked():
        return {"ready": False, "reason": "agent_busy"}
    async with _busy:
        try:
            return await asyncio.wait_for(asyncio.to_thread(_warm_base_prompt_sync), _BASE_WARM_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            return {"ready": False, "reason": "warm_timeout"}


def _model_switch_notice(warm: dict | None = None) -> dict:
    """What the user is told after a model switch: the model, the system prompt file it uses, and whether
    that base prompt was really prepared (``warm`` = the result of the warm that just ran, if any)."""
    model = get_model()
    label = _config.get_model_label()
    try:
        import system as _system_prompts
        prompt = _system_prompts.prompt_info_for(model)
    except Exception:
        prompt = {}
    return {"model": model, "label": label, "base_prompt": {**prompt, **(warm or {})}}


def _edit_access_payload(*, state: dict | None = None, error: str = "") -> dict:
    current = state or _load_edit_access_state()
    return {
        "type": "approved_edit_folders",
        "folders": list(current.get("folders") or []),
        "focus_folder": str(current.get("focus_folder") or ""),
        "max_folders": _MAX_APPROVED_EDIT_FOLDERS,
        "error": str(error or ""),
    }


def _validated_edit_folders(raw_folders: object) -> list[str]:
    if not isinstance(raw_folders, list):
        raise ValueError("approved edit folders must be a list")
    normalized: list[str] = []
    for value in raw_folders:
        if not isinstance(value, str):
            raise ValueError("approved edit folder path must be a string")
        folder = _validate_approved_edit_folder(value)
        if folder not in normalized:
            normalized.append(folder)
    return normalized


async def _apply_add_approved_edit_folders(raw_folders: object) -> dict:
    if _busy.locked():
        return _edit_access_payload(error="agent is busy")
    try:
        folders = _validated_edit_folders(raw_folders)
        state = await asyncio.to_thread(_add_approved_edit_folders, folders)
        return _edit_access_payload(state=state)
    except (OSError, TypeError, ValueError) as exc:
        return _edit_access_payload(error=str(exc))


async def _apply_remove_approved_edit_folder(raw_folder: object) -> dict:
    if _busy.locked():
        return _edit_access_payload(error="agent is busy")
    if not isinstance(raw_folder, str) or not raw_folder.strip():
        return _edit_access_payload(error="approved edit folder path is required")
    try:
        state = await asyncio.to_thread(_remove_approved_edit_folder, raw_folder)
        return _edit_access_payload(state=state)
    except (OSError, TypeError, ValueError) as exc:
        return _edit_access_payload(error=str(exc))


async def _apply_focus_folder(raw_folder: object) -> dict:
    if _busy.locked():
        return _edit_access_payload(error="agent is busy")
    if raw_folder is None:
        raw_folder = ""
    if not isinstance(raw_folder, str):
        return _edit_access_payload(error="active workspace path must be a string")
    try:
        normalized = "" if not raw_folder.strip() else _validate_approved_edit_folder(raw_folder)
        # Active Workspace is process/session state only. It deliberately never calls the
        # persistent approval mutator, even when the folder is new.
        state = await asyncio.to_thread(_save_focus_folder, normalized)
        return _edit_access_payload(state=state)
    except (OSError, TypeError, ValueError) as exc:
        return _edit_access_payload(error=str(exc))


def _model_server_progress_payload(action_state: str) -> dict:
    control = _get_model_server_control_settings()
    shared = get_server_mode() == "shared_max"
    return {
        "type": "model_server_status",
        "owner": "agent_max_vlm" if shared else "agent_th",
        "mode": get_server_mode(),
        "managed_by_th": not shared,
        "port": get_server_port(),
        "selected_model": get_model(),
        "watchdog_enabled": False if shared else bool(control.get("watchdog_enabled", True)),
        "desired_state": "shared" if shared else str(control.get("desired_state") or "running"),
        "action_state": str(action_state or ""),
        "error": "",
    }


async def _model_server_status_payload(*, error: str = "", action_state: str = "") -> dict:
    try:
        status = await asyncio.to_thread(_model_server_status)
    except Exception as exc:
        shared = get_server_mode() == "shared_max"
        control = _get_model_server_control_settings()
        status = {
            "owner": "agent_max_vlm" if shared else "agent_th",
            "mode": get_server_mode(),
            "managed_by_th": not shared,
            "port": get_server_port(),
            "selected_model": get_model(),
            "watchdog_enabled": False if shared else bool(control.get("watchdog_enabled", True)),
            "desired_state": "shared" if shared else str(control.get("desired_state") or "running"),
            "running": False,
            "owned": False,
            "healthy": False,
            "state": "error",
            "loaded_model": "",
            "error": str(exc),
        }
    if error:
        status["error"] = str(error)
    return {"type": "model_server_status", **status, "action_state": str(action_state or "")}


def _rebuild_runtime_llms(*, reload_prompts: bool = False) -> None:
    """Drop every cached model-bound client, then rebuild the active agent graph.

    ``reload_prompts`` is True only when the model changed: the Agent then re-reads system/<model>.py
    so the prompt it builds is the file's current text. A budget-only change keeps the prompt."""
    if reload_prompts:
        import system as _system_prompts
        reloaded = _system_prompts.reload_prompts()
        log.info("system prompts reloaded from disk on model change: %s", ",".join(reloaded) or "-")
    _graph.invalidate_llm_cache()
    _planner.invalidate_llm_cache()
    _summarize_tool.invalidate_llm_cache()
    _state._rebuild_app(_state._get_skill_tools(_state.skill))


def _sync_runtime_settings_from_owner_file_if_idle() -> bool:
    """Adopt CLI-written owner settings before the next idle Desktop action."""
    if _busy.locked():
        return False
    previous_model = get_model()
    if not _config.refresh_runtime_settings_from_file():
        return False
    try:
        status = _model_server_status()
        if status.get("healthy") and get_server_mode() == "shared_max":
            _config.adopt_shared_model(str(status.get("loaded_model") or ""))
    except Exception:
        pass
    _rebuild_runtime_llms(reload_prompts=previous_model != get_model())
    log.info(
        "runtime settings synced model=%s budget=%s mode=%s port=%s",
        get_model(), get_thinking_budget(), get_server_mode(), get_server_port(),
    )
    return True


def _sync_watchdog_owner_file_if_idle() -> bool:
    """Adopt external owner settings before watchdog status/reconcile work."""
    if _busy.locked() or _model_server_action_lock.locked():
        return False
    _sync_runtime_settings_from_owner_file_if_idle()
    return True


async def _apply_model_server_action(action: str) -> dict:
    action = str(action or "").strip().lower()
    if action not in {"start", "stop", "reset"}:
        return await _model_server_status_payload(error=f"unsupported model server action: {action}")
    if _busy.locked():
        return await _model_server_status_payload(error="agent is busy")
    if _model_server_action_lock.locked():
        return await _model_server_status_payload(error="model server action is busy")

    async with _model_server_action_lock:
        fn = {
            "start": _start_owner_model_server,
            "stop": _stop_owner_model_server,
            "reset": _restart_owner_model_server,
        }[action]
        try:
            if action == "stop":
                await asyncio.to_thread(fn)
            else:
                await asyncio.to_thread(fn, _VLM_SWITCH_TIMEOUT_SECONDS)
        except Exception as exc:
            return await _model_server_status_payload(error=f"{action} failed: {exc}")
    return await _model_server_status_payload()


async def _apply_model_server_watchdog(enabled: bool) -> dict:
    try:
        await asyncio.to_thread(_set_model_server_watchdog, bool(enabled))
    except Exception as exc:
        return await _model_server_status_payload(error=f"watchdog update failed: {exc}")
    return await _model_server_status_payload()


async def _apply_runtime_settings(
    model: str,
    thinking_budget: int,
    server_mode: str,
    server_port: int,
    *,
    confirmed_low_ram: bool = False,
) -> dict:
    """Apply Agent TH owner settings or attach to MAX's read-only test server."""
    if _busy.locked():
        return _runtime_settings_payload(error="agent is busy")
    if _model_server_action_lock.locked():
        return _runtime_settings_payload(error="model server action is busy")

    requested_model = str(model or "").strip()
    requested_mode = str(server_mode or "standalone").strip()
    try:
        requested_port = int(server_port)
        requested_budget = int(thinking_budget)
    except (TypeError, ValueError):
        return _runtime_settings_payload(error="invalid runtime settings")

    old = get_runtime_settings()
    # A slot id when one is known, so a rollback restores AR vs SSD Stream too.
    old_model = str(old.get("slot_id") or old.get("model") or get_model())
    old_shared_model = str(old.get("model") or get_model())
    old_budget = int(old.get("thinking_budget") or get_thinking_budget())
    old_mode = str(old.get("server_mode") or get_server_mode())
    old_port = int(old.get("server_port") or get_server_port())
    old_standalone_model = str(
        old.get("standalone_slot_id") or old.get("standalone_model") or _config.DEFAULT_SLOT_ID
    )
    if requested_mode == "standalone" and old_mode == "shared_max":
        requested_model = old_standalone_model

    if (
        requested_mode == "standalone"
        and _config.high_quality_model_warning_required(requested_model)
        and not confirmed_low_ram
    ):
        ram_bytes = _config.physical_memory_bytes()
        ram_gb = max(1, round(ram_bytes / (1024 ** 3))) if ram_bytes else 0
        requested_repo, _requested_slot = _config.resolve_model_choice(requested_model)
        return _runtime_settings_payload(
            confirmation_required=True,
            ram_gb=ram_gb,
            model_label=_config.get_model_label(requested_model),
            warning_gib=_config.get_model_spec(requested_repo).ram_warning_below_gib or 0,
        )

    control = _get_model_server_control_settings()
    desired_running = control.get("desired_state") == "running"
    warm: dict | None = None

    async with _model_server_action_lock:
        try:
            if requested_mode == "shared_max":
                shared = await asyncio.to_thread(
                    _shared_max_server_status, port=requested_port,
                )
                if not shared.get("healthy"):
                    return _runtime_settings_payload(
                        error=shared.get("error") or "MAX test server is unavailable"
                    )
                requested_model = str(shared.get("loaded_model") or "")
                if old_mode == "standalone" and old_port != requested_port:
                    old_status = await asyncio.to_thread(_model_server_status)
                    if old_status.get("running") and old_status.get("owned"):
                        await asyncio.to_thread(_stop_owned_model_server, port=old_port)
                changed = set_runtime_settings(
                    model=requested_model,
                    thinking_budget=requested_budget,
                    server_mode="shared_max",
                    server_port=requested_port,
                )
                _config.adopt_shared_model(requested_model)
            else:
                changed = set_runtime_settings(
                    model=requested_model,
                    thinking_budget=requested_budget,
                    server_mode="standalone",
                    server_port=requested_port,
                )
                server_changed = any(changed.get(key) for key in (
                    "model_changed", "server_mode_changed", "server_port_changed",
                ))
                if desired_running and server_changed:
                    if old_mode == "standalone":
                        await asyncio.to_thread(
                            _restart_owner_model_server,
                            _VLM_SWITCH_TIMEOUT_SECONDS,
                            previous_port=old_port,
                        )
                    else:
                        await asyncio.to_thread(
                            _start_owner_model_server,
                            _VLM_SWITCH_TIMEOUT_SECONDS,
                        )
        except Exception as exc:
            rollback_error = ""
            try:
                set_runtime_settings(
                    model=old_model,
                    thinking_budget=old_budget,
                    server_mode=old_mode,
                    server_port=old_port,
                )
                if old_mode == "shared_max":
                    _config.adopt_shared_model(old_shared_model)
                elif desired_running:
                    await asyncio.to_thread(
                        _start_owner_model_server,
                        _VLM_SWITCH_TIMEOUT_SECONDS,
                    )
            except Exception as rollback_exc:
                rollback_error = f"; rollback failed: {rollback_exc}"
            return _runtime_settings_payload(
                switch_state="error",
                error=f"runtime/server switch failed: {exc}{rollback_error}",
            )

        if any(changed.get(key) for key in (
            "model_changed", "thinking_budget_changed", "server_mode_changed", "server_port_changed",
        )):
            _rebuild_runtime_llms(reload_prompts=bool(changed.get("model_changed")))
            log.info(
                "runtime settings applied model=%s budget=%s mode=%s port=%s",
                get_model(), get_thinking_budget(), get_server_mode(), get_server_port(),
            )
            if changed.get("model_changed"):
                warm = await _prepare_base_prompt_after_switch()
                log.info("base system prompt after switch: %s", warm)

    payload = _runtime_settings_payload(
        switch_state="ready"
        if any(changed.get(key) for key in ("model_changed", "server_mode_changed", "server_port_changed"))
        else "idle"
    )
    if changed.get("model_changed"):
        notice = _model_switch_notice(warm)
        payload["model_label"] = notice["label"]
        payload["base_prompt"] = notice["base_prompt"]
    return payload


async def _model_server_watchdog_loop() -> None:
    """Recover only a missing Agent TH-owned standalone server."""
    retry_at = 0.0
    loop = asyncio.get_running_loop()
    while True:
        try:
            await asyncio.sleep(_MODEL_WATCHDOG_INTERVAL_SECONDS)
            if not _sync_watchdog_owner_file_if_idle():
                continue
            if get_server_mode() != "standalone":
                continue
            control = _get_model_server_control_settings()
            if not control.get("watchdog_enabled", True) or control.get("desired_state") != "running":
                continue
            if _busy.locked() or _model_server_action_lock.locked():
                continue
            status = await asyncio.to_thread(_model_server_status)
            if status.get("running"):
                continue
            now = loop.time()
            if now < retry_at:
                continue
            retry_at = now + _MODEL_WATCHDOG_RETRY_SECONDS
            async with _model_server_action_lock:
                latest = _get_model_server_control_settings()
                if get_server_mode() != "standalone":
                    continue
                if not latest.get("watchdog_enabled", True) or latest.get("desired_state") != "running":
                    continue
                try:
                    await asyncio.to_thread(
                        _reconcile_runtime_server,
                        _VLM_SWITCH_TIMEOUT_SECONDS,
                    )
                    retry_at = 0.0
                    log.info("Standalone Agent TH model-server watchdog recovered owner server")
                except Exception as exc:
                    log.warning("Standalone Agent TH model-server recovery failed: %s", exc)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Agent TH model-server watchdog iteration failed")


def _generation_run_start(run_id) -> None:
    key = str(run_id or "default")
    with _generation_token_lock:
        # One Agent turn can contain several adjacent LLM runs. Keep one true
        # process-level rolling 2s window across those run boundaries; samples
        # expire only by timestamp, never because another run starts.
        _generation_active_runs.add(key)


def _generation_run_end(run_id) -> None:
    key = str(run_id or "default")
    with _generation_token_lock:
        _generation_active_runs.discard(key)


def _generation_run_cleanup(run_ids) -> None:
    with _generation_token_lock:
        for run_id in run_ids:
            _generation_active_runs.discard(str(run_id or "default"))


_generation_thinking = False     # the newest generated token belongs to the model's thinking


def _mark_generation_token(now: float | None = None, *, thinking: bool = False) -> None:
    global _generation_thinking
    _generation_thinking = thinking
    stamp = time.monotonic() if now is None else float(now)
    cutoff = stamp - _GENERATION_RATE_WINDOW_SECONDS
    with _generation_token_lock:
        _generation_token_times.append(stamp)
        while _generation_token_times and _generation_token_times[0] < cutoff:
            _generation_token_times.popleft()


def _generation_tokens_per_second(now: float | None = None) -> float:
    """Return the current model's real streamed-token rate over a rolling 2s window.

    The meter counts generation callbacks, not characters and not a model-specific
    tokenizer. mlx/OpenAI-compatible streaming emits one callback for each output
    token/chunk produced by the active model; reasoning/tool-call chunks are counted
    too when the callback carries generation payload. Before the two-second window
    fills, divide by the interval actually observed so short generations are not
    systematically understated. No model ID is assumed.
    """
    stamp = time.monotonic() if now is None else float(now)
    cutoff = stamp - _GENERATION_RATE_WINDOW_SECONDS
    with _generation_token_lock:
        while _generation_token_times and _generation_token_times[0] < cutoff:
            _generation_token_times.popleft()
        if not _generation_token_times:
            return 0.0
        observed_seconds = min(
            _GENERATION_RATE_WINDOW_SECONDS,
            max(0.0, stamp - _generation_token_times[0]),
        )
        if observed_seconds <= 0.0:
            return 0.0
        return len(_generation_token_times) / observed_seconds


def _callback_has_generation_payload(token: str, kwargs: dict) -> bool:
    if token:
        return True
    chunk = kwargs.get("chunk")
    if isinstance(chunk, ThinkingChunk):
        return True
    message = getattr(chunk, "message", None)
    if message is None:
        return False
    content = getattr(message, "content", None)
    if content:
        return True
    extra = getattr(message, "additional_kwargs", None) or {}
    if extra.get("reasoning_content") or extra.get("reasoning"):
        return True
    return bool(
        getattr(message, "tool_call_chunks", None)
        or getattr(message, "tool_calls", None)
    )


def _portable_ram_used_bytes() -> int | None:
    """Best-effort host RAM usage without machine-specific constants.

    On macOS, ``vm_stat`` includes unified-memory pressure that ``psutil.used``
    may under-report for MLX/Metal workloads. Other platforms fall back to the
    portable psutil value. Every executable is capability-discovered at runtime;
    no private path or host identity is assumed.
    """
    if sys.platform == "darwin":
        vm_stat = shutil.which("vm_stat")
        if vm_stat:
            try:
                out = subprocess.check_output([vm_stat], text=True, timeout=2)
                page_size = 4096
                match = re.search(r"page size of (\d+) bytes", out)
                if match:
                    page_size = int(match.group(1))

                def pages(pattern: str) -> int:
                    m = re.search(pattern, out)
                    return int(m.group(1).replace(",", "").replace(".", "")) if m else 0

                anonymous = pages(r"Anonymous pages:\s+([\d,.]+)")
                wired = pages(r"Pages wired down:\s+([\d,.]+)")
                occupied = pages(r"Pages occupied by compressor:\s+([\d,.]+)")
                free = pages(r"Pages free:\s+([\d,.]+)")
                speculative = pages(r"Pages speculative:\s+([\d,.]+)")
                active = pages(r"Pages active:\s+([\d,.]+)")
                inactive = pages(r"Pages inactive:\s+([\d,.]+)")
                throttled = pages(r"Pages throttled:\s+([\d,.]+)")
                total_pages = _SYSTEM_RAM_TOTAL // page_size if _SYSTEM_RAM_TOTAL else 0
                accounted = free + speculative + active + inactive + wired + occupied + throttled
                unaccounted = max(0, total_pages - accounted)
                return (anonymous + wired + occupied + unaccounted) * page_size
            except Exception:
                pass
    if _HAS_PSUTIL and _psutil is not None:
        try:
            return int(_psutil.virtual_memory().used)
        except Exception:
            pass
    return None


def _portable_gpu_percent() -> float | None:
    """Best-effort GPU utilisation using only locally available platform tools.

    Apple Silicon uses ``ioreg`` when present; NVIDIA hosts use ``nvidia-smi``.
    Unsupported systems simply report ``None`` so this public UI degrades to
    ``GPU —`` instead of assuming a particular machine or external monitor.
    """
    if sys.platform == "darwin":
        ioreg = shutil.which("ioreg")
        if ioreg:
            for cls in ("AGXAccelerator", "IOAccelerator"):
                try:
                    out = subprocess.check_output(
                        [ioreg, "-r", "-c", cls], text=True, timeout=2,
                    )
                    m = re.search(r'"Device Utilization %"\s*=\s*(\d+(?:\.\d+)?)', out)
                    if m:
                        return float(m.group(1))
                except Exception:
                    continue

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [
                    nvidia_smi,
                    "--query-gpu=utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            )
            values = [float(line.strip()) for line in out.splitlines() if line.strip()]
            if values:
                return max(values)
        except Exception:
            pass
    return None


def _collect_system_telemetry() -> dict:
    """Collect one portable host-telemetry snapshot for the Electron status bar."""
    global _system_net_prev
    data = {
        "type": "system_telemetry",
        "cpu_percent": None,
        "gpu_percent": None,
        "ram_percent": None,
        "ram_used_bytes": None,
        "ram_total_bytes": _SYSTEM_RAM_TOTAL or None,
        "network_up_bytes_per_second": None,
        "network_down_bytes_per_second": None,
        "tokens_per_second_2s": _generation_tokens_per_second(),
    }
    if _HAS_PSUTIL and _psutil is not None:
        try:
            data["cpu_percent"] = float(_psutil.cpu_percent(interval=None))
            vm = _psutil.virtual_memory()
            used = _portable_ram_used_bytes()
            total = int(_SYSTEM_RAM_TOTAL or getattr(vm, "total", 0) or 0)
            data["ram_used_bytes"] = used
            data["ram_total_bytes"] = total or None
            if used is not None and total > 0:
                data["ram_percent"] = used / total * 100
            else:
                data["ram_percent"] = float(getattr(vm, "percent", 0.0))
        except Exception:
            pass

        try:
            nio = _psutil.net_io_counters()
            now = time.monotonic()
            with _system_net_lock:
                if _system_net_prev is not None:
                    previous_up, previous_down, previous_at = _system_net_prev
                    dt = now - previous_at
                    delta_up = int(nio.bytes_sent) - previous_up
                    delta_down = int(nio.bytes_recv) - previous_down
                    if dt > 0 and delta_up >= 0 and delta_down >= 0:
                        data["network_up_bytes_per_second"] = delta_up / dt
                        data["network_down_bytes_per_second"] = delta_down / dt
                _system_net_prev = (int(nio.bytes_sent), int(nio.bytes_recv), now)
        except Exception:
            pass

    data["gpu_percent"] = _portable_gpu_percent()
    return data


def _ctx_update_event() -> dict:
    """The context bar: tokens carried now (with what the running request generated so far), ceiling and coloured parts."""
    tokens, max_tokens = context_budget.snapshot()
    system_tokens, tool_tokens = context_budget.static_parts()
    return {"type": "ctx_update", "tokens": tokens, "max_tokens": max_tokens,
            "system_tokens": system_tokens, "tool_tokens": tool_tokens,
            "compact_percent": user_settings.compact_percent()}


def _recount_context() -> None:
    """After a start, a model change or a reloaded history nothing has counted the conversation yet."""
    messages = list((_state.app.get_state(_state.cfg).values or {}).get("messages", []))
    if _ctx_stats.get("stale"):  # a turn that began meanwhile has fresher numbers
        context_budget.note_state(_render_turn_notes(messages))


async def _set_compact_percent_from_ui(raw: object) -> dict:
    """Used from the next turn on; no busy check, the running turn has already decided."""
    error = ""
    try:
        await asyncio.to_thread(user_settings.set_compact_percent, raw)
    except ValueError as exc:
        error = str(exc)
    except OSError:
        log.exception("compact percent not saved")
        error = "บันทึกไม่สำเร็จ"
    return {**await asyncio.to_thread(_ctx_update_event), "error": error}


async def _system_telemetry_loop() -> None:
    """Publish desktop telemetry cheaply while keeping generation rate responsive."""
    cached: dict | None = None
    next_system_sample_at = 0.0
    loop = asyncio.get_running_loop()
    while True:
        try:
            await asyncio.sleep(_SYSTEM_TELEMETRY_PUBLISH_SECONDS)
            target = _active_ws
            if target is None or _ws_transport(target) != "desktop":
                continue

            now = loop.time()
            if cached is None or now >= next_system_sample_at:
                cached = await asyncio.to_thread(_collect_system_telemetry)
                next_system_sample_at = now + _SYSTEM_TELEMETRY_INTERVAL_SECONDS
            else:
                cached = {
                    **cached,
                    "tokens_per_second_2s": _generation_tokens_per_second(),
                }

            if _ctx_stats.get("stale") and not _busy.locked():
                try:
                    await asyncio.to_thread(_recount_context)
                except Exception as exc:
                    _ctx_stats["stale"] = False  # the next turn counts anyway: do not retry every second
                    log.warning("context recount failed (%s)", type(exc).__name__)
            context = await asyncio.to_thread(_ctx_update_event)
            if _active_ws is not target:
                continue
            try:
                await target.send_json({
                    **cached,
                    "tokens_thinking": _generation_thinking,
                    **{f"ctx_{key}": value for key, value in context.items() if key != "type"},
                })
            except Exception:
                # Connection cleanup remains owned by ws_endpoint's reader/finally.
                pass
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("System telemetry iteration failed")


# ── Agent Awake — host wiring ──────────────────────────────────────────────────
# This server owns ONE shared conversation thread (_state.thread_id) across
# every /chat and /ws caller. An awake-fired turn is deliberately run on that
# SAME thread via the SAME _run_agent_sync path post_chat/ws_endpoint use —
# NOT a separate "awake" thread — so it becomes an ordinary turn in the one
# live conversation. The macOS notification in _post_awake_notification is
# only a "something happened" nudge for when nobody is looking at the UI right
# now, not a transcript channel.
#
# Only the most-recently-connected WS is tracked (consistent with this file's
# single-session design elsewhere — no multi-connection fan-out).
_active_ws: WebSocket | None = None
_active_ws_loop: asyncio.AbstractEventLoop | None = None


def _ws_transport(websocket: WebSocket | None) -> str:
    if websocket is None:
        return ""
    try:
        return str(websocket.query_params.get("transport") or "").strip().lower()
    except Exception:
        return ""


# Ceiling for one fired turn's total wall time. Nobody is watching a fired
# turn — post_chat/ws_endpoint have no such timeout because a human notices a
# stuck request and can restart, but a wedged LLM server (Metal-crash/GPU-hang
# class scripts_max's monitor watches for) would otherwise hold _busy forever
# on this path, silently 503-ing every future /chat and WS query with nobody
# around to notice. Generous — real multi-tool research turns can run several
# minutes — but bounded.
_AWAKE_TURN_TIMEOUT_SEC = 600

# Captured once in the FastAPI startup hook so AwakeEngine's fire callback —
# invoked from the engine's OWN daemon thread (awake_engine.AwakeEngine._run)
# — has a live loop to schedule onto.
_awake_loop: asyncio.AbstractEventLoop | None = None
_awake_engine: AwakeEngine | None = None

# FIFO queue of pending awake fires (holds watch_ids only — the message for
# each lives in _awake_pending, see _enqueue_awake) + watch_id -> latest
# message for ids currently queued or running (dedup/coalescing guard) + the
# single consumer task draining the queue (see _awake_queue_worker). All
# three set together in _start_awake_engine, once a running loop exists.
_awake_queue: asyncio.Queue | None = None
_awake_pending: dict[str, str] = {}
_awake_worker_task: asyncio.Task | None = None


def _notification_snippet(text: str, limit: int = 80) -> str:
    """First line of `text`, minus a leading [AWAKE:id] tag (redundant — the
    caller already puts watch_id in the notification separately), sanitized
    for a literal AppleScript string and capped at `limit` chars."""
    first_line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    first_line = re.sub(r"^\[AWAKE:[^\]]+\]\s*", "", first_line)
    first_line = first_line.replace("\\", "").replace('"', "'")
    return first_line[:limit] + ("…" if len(first_line) > limit else "")


def _post_awake_notification(watch_id: str, snippet: str) -> None:
    """Best-effort macOS notification for when no WS client is connected to
    receive the fired turn's result — the user learns something happened even
    with the UI closed. Runs via subprocess (blocking) — callers MUST invoke
    this off the event loop (run_in_executor), never awaited directly.
    try/except-everything: a failed notification must never take down the
    awake turn or the server."""
    try:
        text = f"awake {watch_id}: {snippet}" if snippet else f"awake {watch_id} fired"
        script = f'display notification "{text}" with title "ENDEAVOR TH"'
        subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)
    except Exception as e:
        log.warning("awake: notification failed for %s: %s", watch_id, e)


def _awake_fire(watch_id: str, message: str) -> None:
    """AwakeEngine fire callback — called SYNCHRONOUSLY from the engine's own
    daemon thread (awake_engine.py: tick() calls self._fire(wid, message)
    directly, not awaited, wrapped only in a broad try/except). Must therefore
    schedule-and-return immediately: running the turn inline here would stall
    every OTHER watcher's check for as long as this turn takes, on every tick.
    Schedules _enqueue_awake (dedup + FIFO put, see its docstring) onto the
    server's own asyncio loop (captured at startup) — the actual turn runs
    later, drained one at a time by _awake_queue_worker."""
    loop = _awake_loop
    if loop is None:
        log.warning("awake: fire(%s) dropped — server loop not captured yet (starting up?)", watch_id)
        return
    try:
        asyncio.run_coroutine_threadsafe(_enqueue_awake(watch_id, message), loop)
    except Exception as e:
        # Defensive belt-and-suspenders: the engine already try/excepts fire(),
        # but a scheduling failure here (e.g. loop closing during shutdown)
        # must never propagate back onto the engine thread.
        log.warning("awake: could not schedule fire(%s): %s", watch_id, e)


async def _enqueue_awake(watch_id: str, message: str) -> None:
    """Runs on the server's own event loop (scheduled via
    run_coroutine_threadsafe from the engine's daemon thread, see
    _awake_fire). Dedup/coalescing guard: if `watch_id` is already queued or
    running, don't enqueue a second copy — but DO overwrite its stored
    message with this newer one, so the eventual run uses whatever was most
    recent rather than silently discarding a distinct occurrence.

    Needed because "every" watchers re-detect due on every tick while queued
    behind a long turn — e.g. interval_minutes=5 stuck behind a 20-minute user
    turn would otherwise re-trigger at t=5,10,15 and pile up 4 near-identical
    copies of the same task by the time the queue finally drains. The worker
    reads _awake_pending[watch_id] at the LATEST possible moment (after
    acquiring _busy, right before running) so a coalesce that lands anywhere
    from "still queued" to "still waiting for the lock" is honored — only a
    coalesce that lands after the turn has already started running is too
    late to change anything."""
    if watch_id in _awake_pending:
        log.info("awake: fire(%s) coalesced — already queued/running, message updated to latest", watch_id)
        _awake_pending[watch_id] = message
        return
    _awake_pending[watch_id] = message
    await _awake_queue.put(watch_id)


def _record_awake_result(watch_id: str, *, success: bool, error: str = "") -> None:
    """Persist a completed queue-worker outcome on the owning Awake engine."""
    engine = _awake_engine
    if engine is None:
        log.error("awake: cannot record %s result; engine is unavailable", watch_id)
        return
    try:
        engine.record_result(watch_id, success=success, error=error)
    except Exception:
        log.exception("awake: could not persist %s result", watch_id)


async def _awake_queue_worker() -> None:
    """Single consumer draining _awake_queue in FIFO order, one turn at a
    time — this is what gives colliding awake fires in-order execution
    without a separate lock (a second/third queued fire just waits its turn
    behind this loop). Started once by _start_awake_engine, runs for the
    process lifetime, cancelled in _stop_awake_engine.

    Each dequeued item still competes for _busy against real user turns
    (post_chat/ws_endpoint) exactly as before — a queued fire waits as long as
    it takes for the current user turn to finish, it is never dropped for
    waiting too long (single-GPU rule — awake and user turns still never run
    concurrently)."""
    while True:
        watch_id = await _awake_queue.get()
        ran = False
        result_recorded = False
        failure = "awake turn did not start"
        message = None
        try:
            if getattr(_state, "app", None) is None:
                log.warning("awake: fire(%s) dropped — _state.app not ready (server booting/offline)", watch_id)
                continue
            await _busy.acquire()
            try:
                message = _awake_pending.get(watch_id, "")
                success, failure = await _run_awake_turn(watch_id, message)
                result_recorded = True
                _record_awake_result(watch_id, success=success, error=failure)
                ran = True
            finally:
                _busy.release()
        except asyncio.CancelledError:
            failure = "awake queue worker cancelled before successful completion"
            raise
        except Exception:
            failure = "awake queue worker failed before successful completion"
            log.exception("awake: queue worker crashed handling fire(%s)", watch_id)
        finally:
            if not result_recorded:
                _record_awake_result(watch_id, success=False, error=failure)
            # A coalesce that lands WHILE _run_awake_turn above is already
            # executing updates _awake_pending with nothing left to consume it
            # — popping unconditionally here would silently discard that newer
            # fire (a times= watcher's second slot lost for the whole day,
            # since awake_engine already marked it fired at detection time).
            # Re-queue once instead: if the pending message no longer matches
            # what we just ran, a coalesce happened during the run. Gated on
            # `ran` — without it, the "dropped, _state.app not ready" continue
            # path leaves message=None while _awake_pending[watch_id] is a
            # real string, so None != string is always true and the watch_id
            # re-queues itself forever with no delay (tight spin).
            if ran and watch_id in _awake_pending and _awake_pending[watch_id] != message:
                log.info("awake: fire(%s) coalesced during its own run — re-queuing the newer message", watch_id)
                await _awake_queue.put(watch_id)
            else:
                _awake_pending.pop(watch_id, None)
            _awake_queue.task_done()


async def _deliver_awake_result(watch_id: str, parts: list[str], message: str) -> None:
    """Deliver a finished awake turn — forward finished response part(s) + a
    trailing 'done' to whatever WS is currently connected, reusing event types
    the renderer already handles. No parts (error/cancelled with nothing to
    show) or a dead WS both fall back to the notification: even with a live
    WS, a silent 'done' with zero text is not useful feedback on its own.

    Split out from _run_awake_turn so this branch is unit-testable with a
    fake WS object — it does not touch _busy/_run_agent_sync/_state at all."""
    delivered = False
    if _active_ws is not None and parts:
        try:
            for part in parts:
                await _active_ws.send_json({"type": "response", "content": part})
            await _active_ws.send_json({"type": "done"})
            delivered = True
        except Exception:
            delivered = False  # WS died between fire-start and now

    if not delivered:
        snippet = _notification_snippet(parts[0] if parts else message)
        await asyncio.get_running_loop().run_in_executor(None, _post_awake_notification, watch_id, snippet)


def _awake_self_command_text(watch_id: str, message: str) -> str:
    """What the UI shows for a turn Awake started on its own: a header that says so plus the instruction itself (the
    engine's text without its machine prefix). Without it the user sees an answer with no question."""
    prefix = f"[AWAKE:{watch_id}]"
    body = message[len(prefix):].lstrip() if message.startswith(prefix) else message
    return f"⏰ Awake สั่งตัวเอง [{watch_id}]\n{body}"


async def _announce_awake_self_command(watch_id: str, message: str) -> None:
    """Best effort: a display failure must never fail the turn."""
    target = _active_ws
    if target is None:
        return
    try:
        await target.send_json({"type": "awake_command", "watch_id": watch_id,
                                "content": _awake_self_command_text(watch_id, message)})
    except Exception:
        log.warning("awake: could not show the self-command for %s", watch_id)


async def _run_awake_turn(watch_id: str, message: str) -> tuple[bool, str]:
    """Executes one awake-fired turn's body, delivers the result and returns (success, reason it failed). `message`
    is the engine's own text verbatim ("[AWAKE:id] <task>" + any file/screen
    context hints) — passed straight through to _run_agent_sync as the query,
    same as a real user message.

    Caller (_awake_queue_worker) must already hold _busy and is responsible
    for releasing it — this function neither acquires nor releases it, so it
    stays a pure run-and-deliver unit, independently testable the same way
    _deliver_awake_result is. Bounded by _AWAKE_TURN_TIMEOUT_SEC — with a
    human on a real user turn, a stuck request is noticed and the server
    restarted; a fired turn has nobody watching, so an unattended hang here
    would hold _busy forever and silently 503 every future query."""
    parts: list[str] = []
    success, failure = False, "worker produced no done/error event"
    try:
        await _announce_awake_self_command(watch_id, message)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        cancel_event = threading.Event()
        threading.Thread(
            target=_run_agent_sync, args=(message, q, loop, None, None, None, cancel_event),
            daemon=True,
        ).start()
        deadline = loop.time() + _AWAKE_TURN_TIMEOUT_SEC
        while True:
            timeout = max(0.01, deadline - loop.time())
            try:
                event = await asyncio.wait_for(q.get(), timeout=timeout)
            except asyncio.TimeoutError:
                log.error("awake: fire(%s) gave no done/error within %ss — abandoning wait",
                          watch_id, _AWAKE_TURN_TIMEOUT_SEC)
                cancel_event.set()
                failure = f"worker gave no done/error within {_AWAKE_TURN_TIMEOUT_SEC}s"
                break
            etype = event.get("type")
            if etype == "response":
                parts.append(event.get("content", ""))
            elif etype in ("done", "error", "cancelled"):
                success = etype == "done"
                if etype == "error":
                    failure = str(event.get("msg") or "agent turn failed")
                    log.warning("awake: fire(%s) turn error: %s", watch_id, failure)
                elif etype == "cancelled":
                    failure = "agent turn cancelled"
                break
            # progress/phase — discarded here; no live streaming feed for an
            # awake turn yet.
    except Exception as e:
        success, failure = False, f"{type(e).__name__}: {e}"
        log.warning("awake: fire(%s) run failed: %s", watch_id, failure)

    await _deliver_awake_result(watch_id, parts or ([] if success else [f"⚠ Awake ทำงานไม่สำเร็จ: {failure}"]), message)
    return success, "" if success else failure


# ── Tool detail helper ─────────────────────────────────────────────────────────

def _tool_detail(name: str, args: dict) -> str:
    def _strip(url: str, limit: int = 120) -> str:
        return url.replace("https://", "").replace("http://", "")[:limit]

    if name == "web_search":
        q = args.get("query", "")
        if isinstance(q, list):  # a concurrent multi-query batch
            q = " | ".join(str(item) for item in q)
        return f'"{q}"' if q else ""
    if name == "browse_url":
        mode = str(args.get("mode", "read") or "read")
        if mode == "sitemap":
            return f"sitemap: {_strip(args.get('url', ''), 100)}"
        urls = args.get("urls")
        if isinstance(urls, list):
            preview = " | ".join(_strip(u, 45) for u in urls[:3])
            suffix = f" +{len(urls)-3}" if len(urls) > 3 else ""
            return f"{len(urls)} URLs — {preview}{suffix}" if preview else f"{len(urls)} URLs"
        url = args.get("url", "")
        uq = args.get("user_query", "") or args.get("task", "")
        base = _strip(url, 120)
        if args.get("table_index") is not None:
            base += f"  [table {args.get('table_index')}]"
        return f"{base}  [{uq[:60]}]" if uq else base
    if name in ("recall_web", "browser_use"):
        url = args.get("url", "")
        uq = args.get("user_query", "") or args.get("task", "")
        base = _strip(url, 120)
        return f"{base}  [{uq[:60]}]" if uq else base
    if name in ("read_file", "edit"):
        p = args.get("path", "")
        parts = p.replace("\\", "/").split("/")
        return "/".join(parts[-3:]) if len(parts) >= 3 else p
    if name == "bash":
        cmd = args.get("command", "").strip()
        return cmd[:150]
    if name == "python_exec":
        code = args.get("code", "")
        lines = [l.strip() for l in code.splitlines() if l.strip() and not l.strip().startswith("#")]
        return lines[0][:120] if lines else code[:120]
    if name == "remember":
        return str(args.get("fact", ""))[:100]
    if name == "research_orchestrator":
        topic = args.get("topic", "")
        n = args.get("n", "")
        kw = args.get("keywords", "")
        kw_str = f"  [{kw[:60]}]" if kw else ""
        return f"{topic} ({n} sources){kw_str}" if n else topic
    if name == "mcp_call_tool":
        return f"{args.get('server', '')}/{args.get('tool_name', '')}".strip("/")
    if name == "create_plan":
        return args.get("query", "")[:100]
    if name == "plot":
        return args.get("description", "")[:100]
    return ""


# ── WebSocket callback ─────────────────────────────────────────────────────────

def _response_has_tool_calls(response) -> bool:
    """Return True if an LLMResult's first generation contains tool calls."""
    try:
        msg = response.generations[0][0].message
        return bool(getattr(msg, "tool_calls", None) or msg.additional_kwargs.get("tool_calls"))
    except Exception:
        return False


class _CancelledError(BaseException):
    """Raised inside LangGraph callbacks when the user cancels a turn.
    Must extend BaseException (not Exception) so LangChain's handle_event
    cannot swallow it via `except Exception` even when raise_error=False."""


class _WSCallback(BaseCallbackHandler):
    raise_error = False

    def __init__(
        self,
        q: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
        logger,
        turn_id: str,
        cancel_event: threading.Event | None = None,
    ):
        super().__init__()
        self._q = q
        self._loop = loop
        self._run_to_name: dict = {}
        self._timer = ThinkingTimer(emit=lambda label: self._put({"type": "phase", "label": label}))
        self._log = logger
        self._tid = turn_id
        self._cancel = cancel_event
        self._generation_runs: set[str] = set()
        # Buffer tokens per LLM run_id. Only flushed to client after on_llm_end
        # confirms no tool calls — prevents pre-tool deliberation tokens from leaking.
        self._run_buffers: dict = {}     # str(run_id) -> int (token count)
        self._run_json_depth: dict = {}  # str(run_id) -> int (brace depth; >0 = inside JSON)
        self._run_json_done: dict = {}   # str(run_id) -> bool (True once leading JSON stripped)
        self._run_json_buf: dict = {}    # str(run_id) -> str (suppressed text, in case it's not JSON)

    def _check_cancel(self) -> None:
        if self._cancel and self._cancel.is_set():
            raise _CancelledError("turn cancelled by user")

    def _put(self, event: dict):
        self._loop.call_soon_threadsafe(self._q.put_nowait, event)

    def _cancel_timer(self) -> None:
        self._timer.cancel()

    def on_superseded_answer(self) -> None:
        """graph.py is about to replace an answer that was already streamed (the tool-claim follow-up): drop the draft."""
        self._put({"type": "discard_stream"})

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        run_key = str(run_id or "default")
        self._generation_runs.add(run_key)
        _generation_run_start(run_key)
        self._timer.start()
        if self._timer.had_tool:
            self._put({"type": "synthesis_start"})

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self._check_cancel()
        if _callback_has_generation_payload(token, kwargs):
            _mark_generation_token(thinking=isinstance(kwargs.get("chunk"), ThinkingChunk))
            context_budget.note_generated()
        if not token:
            return
        run_key = str(kwargs.get("run_id", "default"))
        if run_key not in self._run_buffers:
            self._run_buffers[run_key] = 0
            self._run_json_depth[run_key] = 0
            self._run_json_buf[run_key] = ""
            # Detect leading JSON echo (e.g. create_plan result re-echoed by Qwen3)
            self._run_json_done[run_key] = token.lstrip()[:1] != "{"
            self._timer.cancel()  # LLM is generating — stop thinking timer

        self._run_buffers[run_key] += 1

        # JSON filter: suppress leading JSON block so prose reasoning shows but JSON doesn't
        if not self._run_json_done[run_key]:
            depth = self._run_json_depth[run_key]
            for ch in token:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
            self._run_json_depth[run_key] = depth
            if depth <= 0:
                self._run_json_done[run_key] = True  # JSON block closed; future tokens shown
                self._run_json_buf.pop(run_key, None)
                return
            buf = self._run_json_buf[run_key] + token
            if len(buf) <= _JSON_GUARD_MAX_CHARS:
                self._run_json_buf[run_key] = buf
                return  # suppress token while inside JSON
            # Brace never balanced within the guard window — not JSON after all,
            # flush what was held back and stop suppressing.
            self._run_json_done[run_key] = True
            self._run_json_buf.pop(run_key, None)
            self._put({"type": "token", "text": buf})
            return

        self._put({"type": "token", "text": token})

    def on_llm_end(self, response, *, run_id, **kwargs):
        self._timer.cancel()
        run_key = str(run_id) if run_id else "default"
        _generation_run_end(run_key)
        self._generation_runs.discard(run_key)
        token_count = self._run_buffers.pop(run_key, 0)
        self._run_json_depth.pop(run_key, None)
        self._run_json_done.pop(run_key, None)
        self._run_json_buf.pop(run_key, None)

        if _response_has_tool_calls(response):
            # Pre-tool deliberation — tokens already streamed but should not be shown
            if token_count > 0:
                self._put({"type": "discard_stream"})
            if self._timer.had_tool:
                self._put({"type": "phase", "label": "executing..."})
        # else: direct response / synthesis — tokens already streamed, nothing to do

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._timer.cancel()
        run_key = str(run_id) if run_id else "default"
        _generation_run_end(run_key)
        self._generation_runs.discard(run_key)
        token_count = self._run_buffers.pop(run_key, 0)
        self._run_json_depth.pop(run_key, None)
        self._run_json_done.pop(run_key, None)
        self._run_json_buf.pop(run_key, None)
        if token_count > 0:
            self._put({"type": "discard_stream"})

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self._check_cancel()
        self._timer.cancel()
        self._timer.mark_tool()
        name = serialized.get("name", "")
        args = _parse_tool_args(input_str, kwargs)
        self._run_to_name[str(run_id)] = name
        # `detail` is the short legacy line; `call_id` + redacted `arguments` let the
        # Activity log show the whole call and attach its result later.
        self._put({
            "type": "tool", "name": name, "detail": _tool_detail(name, args),
            "call_id": str(run_id), "arguments": arguments_preview(args),
        })
        self._log.tool_call(name, args, self._tid)

    def _publish_tool_result(self, run_id, name: str, output, *, error: bool = False) -> None:
        self._put({"type": "tool_result", "call_id": str(run_id), "name": name,
                   **result_preview(output, error=error)})

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._check_cancel()  # fire immediately after tool completes, before LLM processes result
        name = self._run_to_name.get(str(run_id), "")
        result_text = _extract_tool_content(output)
        self._log.tool_result(name, result_text, self._tid)
        self._publish_tool_result(run_id, name, result_text)
        if name == "create_plan":
            steps = _parse_plan_steps(result_text)
            if steps:
                self._loop.call_soon_threadsafe(self._q.put_nowait, {"type": "plan", "steps": steps})
        if self._timer.had_tool:
            self._put({"type": "phase", "label": "executing..."})

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._timer.cancel()
        self._publish_tool_result(
            run_id, self._run_to_name.get(str(run_id), ""), f"{type(error).__name__}: {error}", error=True
        )
        if self._timer.had_tool:
            self._put({"type": "phase", "label": "executing..."})


# ── Agent runner (sync, runs in thread) ───────────────────────────────────────

def _turn_error_text(exc: Exception) -> str:
    """What the chat shows when a turn fails."""
    if {"APIConnectionError", "ConnectError"} & {cls.__name__ for cls in type(exc).__mro__} \
            and "APITimeoutError" not in type(exc).__name__:
        return MODEL_DOWN_MARKER + " (อาจกำลังเริ่มระบบหรือปิดอยู่) รอสักครู่แล้วส่งข้อความเดิมอีกครั้ง"
    # In a stream the server's own text is only in ``body`` (openai: "An error occurred during streaming").
    reason = f"{exc} {getattr(exc, 'body', '')}"
    if "RAM limit" in reason or "APC prefill memory budget" in reason:   # scripts/ram_limit.py; sending it again fails again
        return ("หยุดคำขอนี้เพราะ Agent TH ใช้ RAM ถึงขีดจำกัดของเครื่อง (RAM ทั้งหมดลบ 4 GB) "
                "พิมพ์ /compact หรือกด Clear เพื่อลดบทสนทนา หรือเลือกโมเดลที่เล็กลง แล้วส่งข้อความใหม่")
    return str(exc)


def _run_agent_sync(
    query: str,
    q: asyncio.Queue,
    loop: asyncio.AbstractEventLoop,
    sub_cb=None,
    phase_cb=None,
    plan_cb=None,
    cancel_event: threading.Event | None = None,
    *,
    turn_context: dict | None = None,
    skill_override: tuple[str, str] | None = None,
) -> None:
    # Bind per-run callbacks as ContextVars so parallel tool threads (LangGraph
    # ToolNode uses ThreadPoolExecutor.submit which copies context) inherit them
    # without touching the module-level globals used by the REST /chat path.
    set_run_callbacks(
        sub_cb, phase_cb, plan_cb,
        cancel_check=(cancel_event.is_set if cancel_event else None),
    )
    # A one-shot skill (`/skill <instruction>`) applies to this turn only and wins
    # over the persistent mode without changing it.
    skill_name, skill_content = skill_override or (_state.skill, _state.skill_content)
    actual_q = _compose_skill_query(query, skill_name, skill_content)
    tid = str(uuid.uuid4())[:8]
    _state.logger.turn_start(query, tid)
    cb = _WSCallback(q, loop, _state.logger, tid, cancel_event)
    stream_cfg = {**_state.cfg, "callbacks": [cb]}
    if turn_context:
        configurable = dict(stream_cfg.get("configurable") or {})
        configurable.update(turn_context)
        stream_cfg["configurable"] = configurable
    try:
        final = run_turn_core(
            _state.app, actual_q, stream_cfg,
            thread_id=_state.thread_id, saver=_state._saver, db_conn=_state._db_conn,
            reset_web_counter=_reset_web_counter,
            on_final=lambda _: cb._put({"type": "phase", "label": "synthesizing…"}),
        )
        cb._cancel_timer()
        _state.logger.final_response(final or "", tid)
        loop.call_soon_threadsafe(
            q.put_nowait, {"type": "response", "content": final or "_(ไม่มีคำตอบ)_"}
        )
        loop.call_soon_threadsafe(q.put_nowait, {"type": "done"})
    except (_CancelledError, ToolCancelled):
        cb._cancel_timer()
        loop.call_soon_threadsafe(q.put_nowait, {"type": "cancelled"})
    except Exception as e:
        cb._cancel_timer()
        _state.logger.error(e, tid)
        log.exception("agent error")
        loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "msg": _turn_error_text(e)})
    finally:
        _generation_run_cleanup(cb._generation_runs)
        cb._generation_runs.clear()
        try:
            _state.logger.flush()
        except Exception:
            pass


# ── Direct PDF -> Text jobs (Electron-only surface) ───────────────────────────
# The conversion pipeline is independent from the chat/graph worker: native PDF
# text + local OCR work without an LLM; optional Thai rewrite calls the currently
# selected local runtime model directly with no-think.
_PDF_TEXT_STATE_LOCK = threading.RLock()
_pdf_text_state: dict | None = None
_pdf_text_task: asyncio.Task | None = None
_PDF_TEXT_UPLOAD_DIR = Path(_config.PDF_TO_TEXT_PRIVATE_DIR) / "uploads"
_MANAGED_PDF_TEXT_PREFIX = "th-pdf-to-text-"


def _pdf_text_snapshot() -> dict:
    with _PDF_TEXT_STATE_LOCK:
        if not _pdf_text_state:
            return {
                "job_id": "", "status": "idle", "event": "idle", "message": "พร้อม",
                "source_name": "", "rewrite_thai": False, "page": 0, "total_pages": 0,
                "stats": {}, "warnings": [], "output_path": "", "error": "",
            }
        snap = dict(_pdf_text_state)
        snap["stats"] = dict(snap.get("stats") or {})
        snap["warnings"] = list(snap.get("warnings") or [])
        return snap


def _update_pdf_text_state(job_id: str, **changes) -> None:
    with _PDF_TEXT_STATE_LOCK:
        if not _pdf_text_state or _pdf_text_state.get("job_id") != job_id:
            return
        _pdf_text_state.update(changes)


def _pdf_text_progress(job_id: str, stage: str, page: int, total: int, stats: dict) -> None:
    detail = dict(stats or {})
    index, pages = int(detail.get("index") or 0), int(detail.get("pages") or 0)
    if stage == "extract":
        message = f"กำลังอ่าน PDF หน้า {page}/{total}…"
    elif stage == "ocr":
        message = f"กำลัง OCR หน้า {page}/{total} (หน้านี้ไม่มี text layer)…"
    elif stage == "rewrite":
        message = f"กำลังเตรียมหน้า {page}/{total} ให้โมเดล ({index}/{pages})…"
    elif stage == "render":
        message = f"กำลังวาดหน้า {page}/{total} เป็นภาพให้โมเดลดู ({index}/{pages})…"
    elif stage == "model":
        message = f"รอโมเดลเขียน Markdown หน้า {page}/{total} ({index}/{pages})…"
    elif stage == "write":
        message = "กำลังเขียนไฟล์ Markdown…"
    else:
        message = "กำลังแปลง PDF เป็น Markdown…"
    _update_pdf_text_state(
        job_id,
        status="running",
        event=stage,
        message=message,
        page=int(page or 0),
        total_pages=int(total or 0),
        stats=detail,
    )


def _cleanup_pdf_text_uploads(*, keep: Path | None = None) -> None:
    try:
        entries = [
            item for item in _PDF_TEXT_UPLOAD_DIR.iterdir()
            if item.name.startswith(_MANAGED_PDF_TEXT_PREFIX)
            and item.is_file()
            and not item.is_symlink()
        ]
    except OSError:
        return
    cutoff = time.time() - _config.PDF_TO_TEXT_CACHE_MAX_AGE_SECONDS
    for item in entries:
        if item == keep:
            continue
        try:
            if item.stat().st_mtime <= cutoff:
                item.unlink()
        except OSError:
            pass


async def _run_pdf_text_job(job_id: str, source: Path, source_name: str, rewrite_thai: bool) -> None:
    try:
        result = await asyncio.to_thread(
            pdf_to_text.convert_pdf,
            source,
            source_name=source_name,
            rewrite_thai=rewrite_thai,
            progress=lambda stage, page, total, stats: _pdf_text_progress(
                job_id, stage, page, total, stats
            ),
        )
        _update_pdf_text_state(
            job_id,
            status="done",
            event="done",
            message="แปลง PDF → MD เสร็จแล้ว",
            total_pages=int(result.get("total_pages") or 0),
            output_path=str(result.get("output_path") or ""),
            stats=dict(result.get("stats") or {}),
            warnings=list(result.get("warnings") or []),
            error="",
        )
    except Exception as exc:
        log.exception("PDF to MD job failed")
        _update_pdf_text_state(
            job_id,
            status="error",
            event="error",
            message="PDF to MD ไม่สำเร็จ",
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        try:
            source.unlink(missing_ok=True)
        except OSError:
            pass


# ── Translate panel (resumable document → Thai translation jobs) ─────────────

_TRANSLATE_STATE_LOCK = threading.RLock()

_translate_state: dict | None = None

_translate_task: asyncio.Task | None = None

_translate_control: dict[str, threading.Event] | None = None

_TRANSLATE_UPLOAD_DIR = Path(_config.TRANSLATE_PRIVATE_DIR) / "uploads"

_MANAGED_TRANSLATE_PREFIX = "th-translate-"

_TRANSLATE_JOB_ID_RE = re.compile(r"translate-\d+-[0-9a-f]{8}\Z")



def _translate_snapshot() -> dict:
    with _TRANSLATE_STATE_LOCK:
        _restore_translate_state_locked()
        if not _translate_state:
            return {
                "job_id": "", "status": "idle", "event": "idle", "message": "พร้อม",
                "source_name": "", "target_language": "th", "page_basis": "",
                "model": "", "page": 0, "total_pages": 0, "stats": {},
                "warnings": [], "output_path": "", "error": "",
            }
        snap = dict(_translate_state)
        snap["stats"] = dict(snap.get("stats") or {})
        snap["warnings"] = list(snap.get("warnings") or [])
        snap.pop("source_path", None)
        snap.pop("checkpoint_path", None)
        return snap



def _translate_state_file() -> Path:
    return Path(_config.TRANSLATE_PRIVATE_DIR) / "active_job.json"



def _persist_translate_state_locked() -> None:
    """Persist only the active job metadata needed to resume after a server reload."""
    if not _translate_state:
        return
    source_value = str(_translate_state.get("source_path") or "")
    source = Path(source_value) if source_value else None
    job_id = str(_translate_state.get("job_id") or "")
    checkpoint_value = str(_translate_state.get("checkpoint_path") or "")
    if (
        source is None or not source.is_file() or source.is_symlink()
        or not source.name.startswith(_MANAGED_TRANSLATE_PREFIX)
        or _valid_translate_paths(job_id, source_value, checkpoint_value) is None
    ):
        return
    destination = _translate_state_file()
    temporary: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent,
            prefix=".active-translate-", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(_translate_state, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
    except OSError as exc:
        log.warning("Could not persist Translate resume metadata: %s", exc)
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass



def _clear_translate_state_file(job_id: str) -> None:
    path = _translate_state_file()
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("job_id") == job_id:
            path.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
        pass



def _valid_translate_paths(job_id: str, source_value: str, checkpoint_value: str) -> tuple[Path, Path] | None:
    if not _TRANSLATE_JOB_ID_RE.fullmatch(job_id):
        return None
    upload_dir = _TRANSLATE_UPLOAD_DIR.resolve()
    source = Path(source_value)
    checkpoint = Path(checkpoint_value)
    try:
        if source.is_symlink() or not source.is_file() or not source.name.startswith(_MANAGED_TRANSLATE_PREFIX):
            return None
        if source.resolve().parent != upload_dir:
            return None
        if checkpoint.is_symlink():
            return None
        private_dir = Path(_config.TRANSLATE_PRIVATE_DIR).resolve()
        expected_checkpoint = private_dir / f"{job_id}.json"
        if checkpoint.resolve() != expected_checkpoint:
            return None
        if checkpoint.exists() and not checkpoint.is_file():
            return None
        return source, expected_checkpoint
    except OSError:
        return None



def _restore_translate_state_locked() -> None:
    """Restore a paused Translate job after an Agent server restart."""
    global _translate_state, _translate_control
    if _translate_state is not None:
        return
    state_path = _translate_state_file()
    restored: dict | None = None
    try:
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            saved = {}
        job_id = str(saved.get("job_id") or "")
        paths = _valid_translate_paths(
            job_id, str(saved.get("source_path") or ""), str(saved.get("checkpoint_path") or ""),
        )
        if paths and saved.get("status") in {"uploading", "queued", "running", "pausing", "paused", "error", "cancelling"}:
            source, checkpoint = paths
            restored = dict(saved)
            restored["source_path"] = str(source)
            restored["checkpoint_path"] = str(checkpoint)
            if restored.get("status") in {"uploading", "queued", "running", "pausing", "cancelling"}:
                restored.update(
                    status="paused", event="paused",
                    message="กู้คืนงานแปลหลัง Agent server เริ่มใหม่ · ทำต่อจาก checkpoint ล่าสุดได้",
                )
    except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
        pass

    # Older jobs predate the sidecar. Recover a matching upload by the SHA-256
    # recorded in its checkpoint so a code reload does not strand that job.
    if restored is None:
        try:
            checkpoints = sorted(
                (path for path in Path(_config.TRANSLATE_PRIVATE_DIR).glob("translate-*.json")
                 if path.is_file() and not path.is_symlink() and _TRANSLATE_JOB_ID_RE.fullmatch(path.stem)),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            uploads = [
                path for path in _TRANSLATE_UPLOAD_DIR.iterdir()
                if path.is_file() and not path.is_symlink() and path.name.startswith(_MANAGED_TRANSLATE_PREFIX)
            ]
            cutoff = time.time() - _config.TRANSLATE_CACHE_MAX_AGE_SECONDS
            for checkpoint in checkpoints:
                try:
                    if checkpoint.stat().st_mtime <= cutoff:
                        continue
                    data = json.loads(checkpoint.read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        continue
                    source_hash = str(data.get("source_sha256") or "")
                    source_name = str(data.get("source_name") or "")
                    if not source_hash or not source_name:
                        continue
                    source = next((
                        path for path in uploads
                        if path.stat().st_mtime > cutoff and translate_documents._sha256(path) == source_hash
                    ), None)
                    if source is None:
                        continue
                    job_id = checkpoint.stem
                    translated = data.get("translated") or {}
                    page_numbers = [
                        int(match.group(1)) for key in translated
                        if (match := re.fullmatch(r"p(\d+)-b\d+", str(key)))
                    ]
                    restored = {
                        "job_id": job_id, "status": "paused", "event": "paused",
                        "source_name": source_name, "target_language": "th",
                        "page_basis": str(data.get("page_basis") or ""),
                        "model": str(data.get("model") or _config.get_model()),
                        "page": max(page_numbers, default=0), "total_pages": 0,
                        "stats": {"block": int(data.get("next_index") or 0), "blocks": 0},
                        "warnings": [], "output_path": "", "error": "",
                        "message": "กู้คืนงานแปลที่ค้างไว้ · ทำต่อจาก checkpoint ล่าสุดได้",
                        "source_path": str(source), "checkpoint_path": str(checkpoint),
                    }
                    break
                except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
                    continue
        except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
            restored = None

    if restored is not None:
        _translate_state = restored
        _translate_control = {"pause": threading.Event(), "cancel": threading.Event()}
        _persist_translate_state_locked()



def _restore_translate_state() -> None:
    with _TRANSLATE_STATE_LOCK:
        _restore_translate_state_locked()



def _update_translate_state(job_id: str, **changes) -> None:
    with _TRANSLATE_STATE_LOCK:
        if not _translate_state or _translate_state.get("job_id") != job_id:
            return
        _translate_state.update(changes)
        _persist_translate_state_locked()



def _translate_progress(job_id: str, stage: str, page: int, total: int, stats: dict) -> None:
    detail = dict(stats or {})
    if stage == "extract":
        message = f"กำลังอ่านเอกสาร หน้า {page}/{total}…"
    elif stage == "translate":
        block = int(detail.get("block") or 0)
        blocks = int(detail.get("blocks") or 0)
        message = f"กำลังแปลเป็นไทย หน้า {page}/{total} · block {block}/{blocks} · no-think"
    elif stage == "export":
        message = "กำลังเขียน Markdown…"
    else:
        message = "กำลังเตรียมเอกสาร…"
    with _TRANSLATE_STATE_LOCK:
        if not _translate_state or _translate_state.get("job_id") != job_id:
            return
        pending = _translate_state.get("status") in {"pausing", "cancelling"}
        _translate_state.update(page=int(page or 0), total_pages=int(total or 0), stats=detail)
        if not pending:
            _translate_state.update(status="running", event=stage, message=message)
        _persist_translate_state_locked()



def _cleanup_translate_uploads(*, keep: Path | None = None) -> None:
    try:
        entries = [
            item for item in _TRANSLATE_UPLOAD_DIR.iterdir()
            if item.name.startswith(_MANAGED_TRANSLATE_PREFIX)
            and item.is_file() and not item.is_symlink()
        ]
    except OSError:
        return
    cutoff = time.time() - _config.TRANSLATE_CACHE_MAX_AGE_SECONDS
    for item in entries:
        if item == keep:
            continue
        try:
            if item.stat().st_mtime <= cutoff:
                item.unlink()
        except OSError:
            pass



def _translate_control_value(job_id: str, key: str) -> bool:
    with _TRANSLATE_STATE_LOCK:
        if not _translate_state or _translate_state.get("job_id") != job_id:
            return False
        control = _translate_control or {}
        event = control.get(key)
        return bool(event and event.is_set())



async def _run_translate_job(job_id: str, source: Path, source_name: str, checkpoint: Path) -> None:
    cleanup = False
    try:
        if _translate_control_value(job_id, "cancel"):
            raise translate_documents.TranslationCancelled("ผู้ใช้ยกเลิกงานแปล")
        result = await asyncio.to_thread(
            translate_documents.translate_document,
            source,
            source_name=source_name,
            output_dir=_config.TRANSLATE_OUTPUT_DIR,
            checkpoint_path=checkpoint,
            progress=lambda stage, page, total, stats: _translate_progress(
                job_id, stage, page, total, stats
            ),
            should_pause=lambda: _translate_control_value(job_id, "pause"),
            should_cancel=lambda: _translate_control_value(job_id, "cancel"),
        )
        if _translate_control_value(job_id, "cancel"):
            try:
                Path(str(result.get("output_path") or "")).unlink(missing_ok=True)
            except OSError:
                pass
            raise translate_documents.TranslationCancelled("ผู้ใช้ยกเลิกงานแปล")
        cleanup = True
        _update_translate_state(
            job_id, status="done", event="done", message="แปลเอกสารเป็นไทยเสร็จแล้ว",
            total_pages=int(result.get("total_pages") or 0),
            output_path=str(result.get("output_path") or ""),
            page_basis=str(result.get("page_basis") or ""),
            model=str(result.get("model") or ""),
            warnings=list(result.get("warnings") or []),
            stats={
                "translated_pages": int(result.get("translated_pages") or 0),
                "total_blocks": int(result.get("total_blocks") or 0),
            }, error="",
        )
    except translate_documents.TranslationPaused as exc:
        _update_translate_state(
            job_id, status="paused", event="paused", message=str(exc) or "พักงานแปลแล้ว",
        )
    except translate_documents.TranslationCancelled as exc:
        cleanup = True
        _update_translate_state(
            job_id, status="cancelled", event="cancelled", message="ยกเลิกงานแปลแล้ว",
            error=str(exc),
        )
    except Exception as exc:
        log.exception("Translate job failed")
        _update_translate_state(
            job_id, status="error", event="error", message="แปลเอกสารไม่สำเร็จ",
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if cleanup:
            try:
                source.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                checkpoint.unlink(missing_ok=True)
            except OSError:
                pass
            _clear_translate_state_file(job_id)



def _translate_allowed_name(name: str) -> bool:
    return Path(name).suffix.casefold() in {
        ".pdf", ".txt", ".md", ".markdown", ".log", ".rst", ".csv", ".tsv",
        ".html", ".htm", ".rtf", ".doc", ".docx", ".xlsx", ".xls",
    }



# ── Workspace file helpers ─────────────────────────────────────────────────────

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".svg", ".tiff"}


def _is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in _IMAGE_EXTS


_IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
    ".ico": "image/x-icon", ".svg": "image/svg+xml", ".tiff": "image/tiff",
}

_IMAGE_MAX_BYTES = 8 * 1024 * 1024  # 8MB cap for inline base64 preview


def _read_image_data_url(path: str) -> str | None:
    """Read an image file and return it as a base64 data: URL, or None on failure/oversize."""
    try:
        if os.path.getsize(path) > _IMAGE_MAX_BYTES:
            return None
        ext = os.path.splitext(path)[1].lower()
        mime = _IMAGE_MIME.get(ext, "application/octet-stream")
        with open(path, "rb") as f:
            data = f.read()
        import base64
        return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    except Exception:
        return None


def _safe_real(path: str) -> str | None:
    """Return realpath only if inside WORKSPACE, else None."""
    ws = os.path.realpath(WORKSPACE)
    real = os.path.realpath(path)
    return real if (real == ws or real.startswith(ws + os.sep)) else None


def _focus_root() -> str | None:
    """Return the live, canonical Active Workspace root or ``None`` when it is unset.

    Active Workspace is deliberately revalidated on every request.  This keeps a cleared
    or replaced Active Workspace from retaining edit/read access in a stale websocket.
    """
    raw = _get_focus_folder()
    if not raw:
        return None
    try:
        return _validate_approved_edit_folder(raw)
    except (OSError, ValueError):
        return None


def _safe_focus_real(path: str) -> str | None:
    root = _focus_root()
    if root is None:
        return None
    real = os.path.realpath(path)
    return real if (real == root or real.startswith(root + os.sep)) else None


def _safe_scoped_real(path: str, scope: object = "workspace") -> str | None:
    return _safe_focus_real(path) if str(scope or "workspace") == "focus" else _safe_real(path)


def _validated_edit_target(path: object) -> str:
    raw = str(path or "").strip()
    if not raw or not os.path.isabs(raw):
        raise HTTPException(status_code=403, detail="edit target must be an absolute path")
    real = os.path.realpath(raw)
    if not (_safe_real(real) or _safe_focus_real(real) or _path_is_approved_for_edit(real)):
        raise HTTPException(status_code=403, detail="edit target is outside approved edit scope")
    if not os.path.isfile(real):
        raise HTTPException(status_code=400, detail="edit target must be an existing file")
    effective, error, _note = _plan_write(real, allow_approved_edit=True)
    if error:
        raise HTTPException(status_code=403, detail=error)
    return os.path.realpath(effective)


def _list_dir(path: str) -> list[dict]:
    result = []
    try:
        for fname in sorted(os.listdir(path), key=str.lower):
            fpath = os.path.join(path, fname)
            is_dir = os.path.isdir(fpath)
            stat = os.stat(fpath)
            result.append({
                "name": fname,
                "path": fpath,
                "type": "dir" if is_dir else "file",
                "size": 0 if is_dir else stat.st_size,
                "mtime": stat.st_mtime,
            })
    except Exception:
        pass
    dirs  = sorted([e for e in result if e["type"] == "dir"],  key=lambda x: x["name"].lower())
    files = sorted([e for e in result if e["type"] == "file"], key=lambda x: x["mtime"], reverse=True)
    return dirs + files


def _list_workspace() -> list[dict]:
    return _list_dir(WORKSPACE)


_WORKSPACE_MENTION_INDEX_MAX = 1000
_WORKSPACE_MENTION_PER_TURN_MAX = 10


def _list_workspace_mentions() -> list[dict]:
    """Return a bounded recursive file index for Desktop @-mention autocomplete."""
    root = os.path.realpath(WORKSPACE)
    result: list[dict] = []
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            [name for name in dirnames if not os.path.islink(os.path.join(current, name))],
            key=str.lower,
        )
        for name in sorted(filenames, key=str.lower):
            path = os.path.join(current, name)
            try:
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                real = _safe_real(path)
                if real is None:
                    continue
                stat_info = os.stat(real)
            except OSError:
                continue
            result.append({
                "name": name,
                "relative_path": os.path.relpath(real, root).replace(os.sep, "/"),
                "size": stat_info.st_size,
                "mtime": stat_info.st_mtime,
            })
            if len(result) >= _WORKSPACE_MENTION_INDEX_MAX:
                return result
    return result


def _list_focus_mentions() -> list[dict]:
    root = _focus_root()
    if root is None:
        return []
    result: list[dict] = []
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            [name for name in dirnames if not os.path.islink(os.path.join(current, name))],
            key=str.lower,
        )
        for name in sorted(filenames, key=str.lower):
            path = os.path.join(current, name)
            try:
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                real = _safe_focus_real(path)
                if real is None:
                    continue
                stat_info = os.stat(real)
            except OSError:
                continue
            result.append({
                "name": name,
                "relative_path": os.path.relpath(real, root).replace(os.sep, "/"),
                "size": stat_info.st_size,
                "mtime": stat_info.st_mtime,
            })
            if len(result) >= _WORKSPACE_MENTION_INDEX_MAX:
                return result
    return result


def _workspace_mention_paths(
    raw_mentions: object,
    *,
    skip_real_paths: set[str] | None = None,
) -> list[str]:
    """Validate client-selected Workspace-relative files and return real paths."""
    if raw_mentions in (None, []):
        return []
    if not isinstance(raw_mentions, list):
        raise ValueError("workspace_mentions must be a list")
    if len(raw_mentions) > _WORKSPACE_MENTION_PER_TURN_MAX:
        raise ValueError(f"tag ไฟล์ได้สูงสุด {_WORKSPACE_MENTION_PER_TURN_MAX} ไฟล์ต่อข้อความ")

    root = os.path.realpath(WORKSPACE)
    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_mentions:
        if not isinstance(item, str):
            raise ValueError("workspace mention path must be a string")
        rel = item.strip().replace("/", os.sep)
        if not rel or os.path.isabs(rel):
            raise ValueError("workspace mention path ไม่ถูกต้อง")
        real = _safe_real(os.path.join(root, rel))
        if real is None:
            raise ValueError(f"ไม่พบไฟล์ที่ tag ใน Workspace: {item}")
        if skip_real_paths and real in skip_real_paths:
            continue
        if not os.path.isfile(real):
            raise ValueError(f"ไม่พบไฟล์ที่ tag ใน Workspace: {item}")
        if real not in seen:
            seen.add(real)
            resolved.append(real)
    return resolved


def _focus_mention_paths(
    raw_mentions: object,
    *,
    skip_real_paths: set[str] | None = None,
) -> list[str]:
    if raw_mentions in (None, []):
        return []
    if not isinstance(raw_mentions, list):
        raise ValueError("focus_mentions must be a list")
    if len(raw_mentions) > _WORKSPACE_MENTION_PER_TURN_MAX:
        raise ValueError(f"tag ไฟล์ได้สูงสุด {_WORKSPACE_MENTION_PER_TURN_MAX} ไฟล์ต่อข้อความ")
    root = _focus_root()
    if root is None:
        raise ValueError("Active Workspace ยังไม่ได้ตั้งค่าหรือใช้งานไม่ได้")
    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_mentions:
        if not isinstance(item, str):
            raise ValueError("focus mention path must be a string")
        rel = item.strip().replace("/", os.sep)
        if not rel or os.path.isabs(rel):
            raise ValueError("focus mention path ไม่ถูกต้อง")
        real = _safe_focus_real(os.path.join(root, rel))
        if real is None or not os.path.isfile(real):
            raise ValueError(f"ไม่พบไฟล์ที่ tag ใน Active Workspace: {item}")
        if skip_real_paths and real in skip_real_paths:
            continue
        if real not in seen:
            seen.add(real)
            resolved.append(real)
    return resolved


def _augment_query_with_workspace_mention_paths(content: str, paths: list[str]) -> str:
    if not paths:
        return content
    lines = ["ผู้ใช้ tag ไฟล์จาก Workspace โดยตรง:"]
    for index, path in enumerate(paths, 1):
        lines.append(f"{index}. {path}")
    lines.append(
        "ใช้ read_image สำหรับไฟล์รูปภาพ และ read_file สำหรับไฟล์เอกสาร "
        "อ่านไฟล์ที่ tag ก่อนตอบคำถามเมื่อคำถามอ้างถึงไฟล์เหล่านี้"
    )
    return content.rstrip() + "\n\n" + "\n".join(lines)


def _augment_query_with_focus_mention_paths(content: str, paths: list[str]) -> str:
    if not paths:
        return content
    lines = ["ผู้ใช้ tag ไฟล์จาก Active Workspace โดยตรง:"]
    for index, path in enumerate(paths, 1):
        lines.append(f"{index}. {path}")
    lines.append(
        "ใช้ read_image สำหรับไฟล์รูปภาพ และ read_file สำหรับไฟล์เอกสาร "
        "อ่านไฟล์ที่ tag ก่อนตอบคำถามเมื่อคำถามอ้างถึงไฟล์เหล่านี้"
    )
    return content.rstrip() + "\n\n" + "\n".join(lines)


def _augment_query_with_workspace_mentions(content: str, raw_mentions: object) -> str:
    return _augment_query_with_workspace_mention_paths(
        content, _workspace_mention_paths(raw_mentions)
    )


def _pinned_file_paths(raw_pins: object) -> tuple[list[str], list[dict[str, str]]]:
    """Compatibility wrapper around the shared read-path Pin validator."""
    return _canonical_pinned_file_paths(raw_pins)


def _canonical_attachment_paths(raw_paths: object) -> list[str]:
    """Compatibility wrapper around the shared protected read-path validator."""
    return _shared_canonical_attachment_paths(raw_paths)


def _attachment_hint(path: str) -> str:
    return _shared_attachment_hint(path)


def _attachment_content(question: str, paths: list[str]) -> str:
    return _shared_attachment_content(question, paths)


def _read_file(path: str) -> str:
    real = _safe_real(path)
    if real is None:
        return "[error] Access denied"
    try:
        with open(real, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        return f"[error] {e}"


# ── FastAPI app ────────────────────────────────────────────────────────────────

api = FastAPI(title="ENDEAVOR Agent Server")
# No CORS middleware: browser same-origin policy then blocks cross-origin
# reads from drive-by sites. A custom UI uses token-gated WS/REST (see below),
# so neither needs CORS headers.


async def _broadcast_status() -> None:
    target = _active_ws
    if target is None:
        return
    try:
        await target.send_json({"type": "status", **await asyncio.to_thread(get_status)})
    except Exception:
        log.debug("status push to the desktop client failed", exc_info=True)


async def _internet_probe_loop() -> None:
    """Header dot = "is the internet reachable right now": display only, independent of the Settings choice."""
    global _internet_reachable
    while True:
        try:
            up = await asyncio.to_thread(_internet_up, 2)
            if up != _internet_reachable:
                _internet_reachable = up
                await _broadcast_status()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("internet reachability probe failed")
        await asyncio.sleep(_INTERNET_PROBE_SECONDS)


def _ocr_status_fields() -> dict:
    """OCR engine fields of /status; a failure here must never break the status poll."""
    try:
        from tools import _ocr as _ocr_tool

        status = _ocr_tool.engine_status()
        return {"ocr_engine": status["selected"], "ocr_effective": status["effective"], "ocr_engines": status["engines"]}
    except Exception:
        log.exception("ocr engine status unavailable")
        return {"ocr_engine": "apple", "ocr_effective": "apple", "ocr_engines": {}}


def _ocr_engine_state_frame(error: str = "") -> dict:
    """Saved OCR engine + which engines are ready, for the Settings -> OCR switch (tools/_ocr.py owns the facts)."""
    from tools import _ocr as _ocr_tool

    status = _ocr_tool.engine_status()
    return {
        "type": "ocr_engine_state",
        "engine": status["selected"],
        "effective": status["effective"],
        "engines": status["engines"],
        "error": error,
    }


async def _set_ocr_engine_from_ui(raw_engine: object) -> dict:
    """Settings -> OCR.  Saved at once and read by every OCR call (read_image, pdf_to_text, computer_use, ...) on its
    next run, so nothing needs rebuilding.  Refused while a run is active (one job must not mix engines) and when
    the chosen engine cannot run, so the switch never shows an engine that is not really in use."""
    if not isinstance(raw_engine, str) or raw_engine not in user_settings.OCR_ENGINES:
        return await asyncio.to_thread(_ocr_engine_state_frame, "engine must be one of: " + ", ".join(user_settings.OCR_ENGINES))
    if _busy.locked():
        return await asyncio.to_thread(_ocr_engine_state_frame, "agent is busy")
    state = await asyncio.to_thread(_ocr_engine_state_frame)
    option = state["engines"].get(raw_engine, {})
    if not option.get("available"):
        state["error"] = f"{raw_engine} OCR is not ready: {option.get('detail') or 'unavailable'}"
        return state
    try:
        await asyncio.to_thread(user_settings.set_ocr_engine, raw_engine)
    except OSError:
        log.exception("ocr engine setting could not be saved")
        return await asyncio.to_thread(_ocr_engine_state_frame, "บันทึกการตั้งค่า OCR ไม่สำเร็จ")
    return await asyncio.to_thread(_ocr_engine_state_frame)


def _internet_state_frame(error: str = "") -> dict:
    return {"type": "internet_state", "enabled": _state.online, "error": error}


async def _set_internet_from_ui(raw_online: object) -> dict:
    """Settings -> Internet/Offline.  Saved at once; the web tools are bound or hidden by the same single flag the
    graph is built from.  Refused while a run is active (the tool set must not change under it)."""
    if not isinstance(raw_online, bool):
        return _internet_state_frame("online must be true or false")
    if _busy.locked():
        return _internet_state_frame("agent is busy")
    frame = await asyncio.to_thread(_state.set_online, raw_online)
    return _internet_state_frame(str((frame or {}).get("msg") or ""))


@api.get("/status", dependencies=[Depends(_require_token)])
def get_status():
    return {
        "server_up": _mlx_up(),
        # `online` = the header dot: the periodic reachability probe (display only, /status never probes).
        # `internet_enabled` = the owner's saved Internet/Offline choice, which alone binds or hides the web tools.
        "online": _internet_reachable if _internet_reachable is not None else _internet_up(retries=1),
        "internet_enabled": _state.online,
        **_ocr_status_fields(),
        "skill": _state.skill,
        "skills": _list_skills(),
        "builtin_cmds": _load_builtin_cmds(),
        "model": get_model(),
        "model_server_mode": get_server_mode(),
        "model_server_port": get_server_port(),
    }


@api.post("/runtime-settings", dependencies=[Depends(_require_token)])
async def post_runtime_settings(payload: dict):
    """Authenticated Electron control path using the same owner lifecycle seam as WS."""
    if not isinstance(payload, dict):
        return _runtime_settings_payload(error="runtime settings must be an object")
    _sync_runtime_settings_from_owner_file_if_idle()
    result = await _apply_runtime_settings(
        str(payload.get("model", "")),
        payload.get("thinking_budget", get_thinking_budget()),
        str(payload.get("server_mode", get_server_mode())),
        payload.get("server_port", get_server_port()),
        confirmed_low_ram=bool(payload.get("confirmed_low_ram", False)),
    )
    return result


@api.get("/files", dependencies=[Depends(_require_token)])
def get_files():
    return {"files": _list_workspace()}


@api.get("/file", dependencies=[Depends(_require_token)])
def get_file(path: str):
    return {"content": _read_file(path)}


@api.post("/edit-access/authorize", dependencies=[Depends(_require_token)])
def authorize_edit_access(payload: dict):
    """Revalidate the current runtime Active Workspace/approval state for Electron native open."""
    return {"path": _validated_edit_target(payload.get("path"))}


@api.post("/edit-access/delete", dependencies=[Depends(_require_token)])
def delete_edit_access_file(payload: dict):
    real = _validated_edit_target(payload.get("path"))
    try:
        os.remove(real)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"delete failed: {exc}") from exc
    return {"deleted": True, "path": real}


@api.post("/pdf-to-text/start", dependencies=[Depends(_require_token)])
async def pdf_to_text_start(request: Request):
    """Stream one PDF into private staging and start the direct conversion pipeline."""
    global _pdf_text_state, _pdf_text_task

    original_name = unquote(request.headers.get("x-file-name", ""))
    name = Path(original_name).name.strip()
    if (
        not name
        or name in {".", ".."}
        or len(name) > 512
        or "\x00" in name
        or Path(name).suffix.casefold() != ".pdf"
    ):
        return JSONResponse({"ok": False, "error": "กรุณาเลือกไฟล์ PDF ที่ชื่อถูกต้อง"}, status_code=400)

    length = request.headers.get("content-length")
    if length:
        try:
            declared_length = int(length)
        except ValueError:
            return JSONResponse({"ok": False, "error": "ขนาด PDF ไม่ถูกต้อง"}, status_code=400)
        if declared_length <= 0 or declared_length > _config.PDF_TO_TEXT_MAX_BYTES:
            return JSONResponse(
                {"ok": False, "error": f"PDF ใหญ่เกิน {_config.PDF_TO_TEXT_MAX_BYTES // 1024 // 1024}MB"},
                status_code=413,
            )

    rewrite_thai = request.headers.get("x-rewrite-thai", "0").strip().casefold() in {
        "1", "true", "yes", "on",
    }
    with _PDF_TEXT_STATE_LOCK:
        if _pdf_text_state and _pdf_text_state.get("status") in {"uploading", "queued", "running"}:
            return {"ok": True, "already_running": True, "job": _pdf_text_snapshot()}
        job_id = f"pdf-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"
        _pdf_text_state = {
            "job_id": job_id,
            "status": "uploading",
            "event": "uploading",
            "source_name": name,
            "rewrite_thai": bool(rewrite_thai),
            "page": 0,
            "total_pages": 0,
            "stats": {},
            "warnings": [],
            "output_path": "",
            "error": "",
            "message": "กำลังรับ PDF…",
        }

    stored_path: Path | None = None
    try:
        _PDF_TEXT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        _PDF_TEXT_UPLOAD_DIR.chmod(0o700)
        _cleanup_pdf_text_uploads()
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=_MANAGED_PDF_TEXT_PREFIX,
            suffix=".pdf",
            dir=_PDF_TEXT_UPLOAD_DIR,
            delete=False,
        ) as handle:
            stored_path = Path(handle.name)
            total = 0
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > _config.PDF_TO_TEXT_MAX_BYTES:
                    raise ValueError("too_large")
                handle.write(chunk)
            if total <= 0:
                raise ValueError("empty")
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o600)
        with stored_path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError("not_pdf")
    except Exception as exc:
        if stored_path is not None:
            try:
                stored_path.unlink(missing_ok=True)
            except OSError:
                pass
        if str(exc) == "too_large":
            error = f"PDF ใหญ่เกิน {_config.PDF_TO_TEXT_MAX_BYTES // 1024 // 1024}MB"
            code = 413
        elif str(exc) == "empty":
            error = "PDF ว่าง"
            code = 400
        else:
            error = "ไฟล์ที่เลือกไม่ใช่ PDF ที่อ่านได้"
            code = 400
        _update_pdf_text_state(job_id, status="error", event="error", message="รับ PDF ไม่สำเร็จ", error=error)
        return JSONResponse({"ok": False, "error": error}, status_code=code)

    _update_pdf_text_state(job_id, status="queued", event="queued", message="รับ PDF แล้ว · กำลังเริ่มแปลง…")
    _pdf_text_task = asyncio.create_task(_run_pdf_text_job(job_id, stored_path, name, rewrite_thai))
    return {"ok": True, "already_running": False, "job": _pdf_text_snapshot()}


@api.get("/pdf-to-text/status", dependencies=[Depends(_require_token)])
def pdf_to_text_status(job_id: str = ""):
    snapshot = _pdf_text_snapshot()
    if job_id and snapshot.get("job_id") != job_id:
        return JSONResponse({"ok": False, "error": "ไม่พบ PDF to MD job นี้"}, status_code=404)
    return {"ok": True, "job": snapshot}


# ── Text to Speech panel ───────────────────────────────────────────────────────
# One job at a time.  The job runs in a worker thread (text_to_speech.synthesize_document) and is controlled through two
# events: pause (cooperative, takes effect before the next piece) and cancel.  Nothing here loads a model: the voice worker
# is a child process of the job and ends with it.

_TTS_STATE_LOCK = threading.RLock()
_tts_state: dict | None = None
_tts_task: asyncio.Task | None = None
_tts_control: dict[str, threading.Event] = {"pause": threading.Event(), "cancel": threading.Event()}
_TTS_UPLOAD_DIR = Path(_config.TTS_PRIVATE_DIR) / "uploads"
_MANAGED_TTS_PREFIX = "th-tts-"
_TTS_ACTIVE = {"uploading", "queued", "running", "pausing", "paused", "cancelling"}


def _tts_snapshot() -> dict:
    with _TTS_STATE_LOCK:
        if not _tts_state:
            return {"job_id": "", "status": "idle", "event": "idle", "message": "พร้อม", "source_name": "", "voice": "",
                    "done": 0, "total": 0, "eta_sec": 0, "stats": {}, "warnings": [], "output_path": "", "duration_sec": 0, "error": ""}
        snap = dict(_tts_state)
        snap["stats"] = dict(snap.get("stats") or {})
        snap["warnings"] = list(snap.get("warnings") or [])
        return snap


def _update_tts_state(job_id: str, **changes) -> None:
    with _TTS_STATE_LOCK:
        if not _tts_state or _tts_state.get("job_id") != job_id:
            return
        _tts_state.update(changes)


def _tts_progress(job_id: str, stage: str, done: int, total: int, stats: dict) -> None:
    done, total = int(done or 0), int(total or 0)
    with _TTS_STATE_LOCK:
        if not _tts_state or _tts_state.get("job_id") != job_id:
            return
        cancelling = _tts_control["cancel"].is_set()
        if stage == "paused":
            status, message = ("cancelling", "กำลังยกเลิก…") if cancelling else ("paused", f"หยุดชั่วคราว · อ่านแล้ว {done}/{total} ชิ้น")
        elif stage == "synth":
            status = "cancelling" if cancelling else ("pausing" if _tts_control["pause"].is_set() else "running")
            message = f"กำลังอ่านออกเสียง ชิ้น {min(done + 1, total)}/{total}…" if done < total else "อ่านครบทุกชิ้นแล้ว"
        elif stage == "master":
            status, message = "running", "กำลังต่อเสียงและปรับระดับความดัง…"
        elif stage == "load":
            status, message = "running", "กำลังโหลดโมเดลเสียง…"
        elif stage == "plan":
            status, message = "running", "กำลังแบ่งข้อความ…"
        else:
            status, message = "running", "กำลังอ่านไฟล์…"
        _tts_state.update(status=status, event=stage, message=message, done=done, total=total,
                          eta_sec=int((stats or {}).get("eta_sec") or 0))


def _cleanup_tts_uploads() -> None:
    try:
        entries = [p for p in _TTS_UPLOAD_DIR.iterdir() if p.name.startswith(_MANAGED_TTS_PREFIX) and p.is_file() and not p.is_symlink()]
    except OSError:
        return
    cutoff = time.time() - _config.TTS_CACHE_MAX_AGE_SECONDS
    for item in entries:
        try:
            if item.stat().st_mtime <= cutoff:
                item.unlink()
        except OSError:
            pass


async def _run_tts_job(job_id: str, source: Path, source_name: str, voice: str, speed: float) -> None:
    try:
        result = await asyncio.to_thread(
            text_to_speech.synthesize_document,
            source,
            source_name=source_name,
            options=text_to_speech.Options(voice=voice, speed=speed),
            progress=lambda stage, done, total, stats: _tts_progress(job_id, stage, done, total, stats),
            should_pause=_tts_control["pause"].is_set,
            should_cancel=_tts_control["cancel"].is_set,
        )
        _update_tts_state(job_id, status="done", event="done", message="อ่านออกเสียงเสร็จแล้ว",
                          done=int(result.get("pieces") or 0), total=int(result.get("pieces") or 0), eta_sec=0,
                          output_path=str(result.get("output_path") or ""), duration_sec=float(result.get("duration_sec") or 0),
                          stats=dict(result.get("stats") or {}), warnings=list(result.get("warnings") or []), error="")
    except text_to_speech.TtsCancelled:
        _update_tts_state(job_id, status="cancelled", event="cancelled", message="ยกเลิกแล้ว", eta_sec=0)
    except Exception as exc:
        log.exception("Text to Speech job failed")
        text = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
        _update_tts_state(job_id, status="error", event="error", message="Text to Speech ไม่สำเร็จ", error=text[:500], eta_sec=0)
    finally:
        try:
            source.unlink(missing_ok=True)
        except OSError:
            pass


@api.get("/tts/voices", dependencies=[Depends(_require_token)])
def tts_voices():
    return {"ok": True, "engine": text_to_speech.engine_status(), "voices": text_to_speech.list_voices(),
            "voices_dir": str(text_to_speech.voices_root()), "outputs": text_to_speech.list_outputs(10)}


@api.post("/tts/start", dependencies=[Depends(_require_token)])
async def tts_start(request: Request):
    """Stream one .txt/.md file into private staging and start reading it aloud (X-Voice = voice id, X-Speed = 0.8-1.2)."""
    global _tts_state, _tts_task
    name = Path(unquote(request.headers.get("x-file-name", ""))).name.strip()
    if not name or name in {".", ".."} or len(name) > 512 or "\x00" in name or Path(name).suffix.casefold() not in {".txt", ".md", ".markdown"}:
        return JSONResponse({"ok": False, "error": "เลือกไฟล์ .txt หรือ .md"}, status_code=400)
    length = request.headers.get("content-length")
    if length:
        try:
            declared = int(length)
        except ValueError:
            return JSONResponse({"ok": False, "error": "ขนาดไฟล์ไม่ถูกต้อง"}, status_code=400)
        if declared <= 0:
            return JSONResponse({"ok": False, "error": "ไฟล์ว่าง"}, status_code=400)
        if declared > _config.TTS_MAX_BYTES:
            return JSONResponse({"ok": False, "error": f"ไฟล์ใหญ่เกิน {_config.TTS_MAX_BYTES // (1024 * 1024)}MB"}, status_code=413)
    voice = request.headers.get("x-voice", "").strip()
    try:
        speed = float(request.headers.get("x-speed", text_to_speech.DEFAULT_SPEED))
    except ValueError:
        return JSONResponse({"ok": False, "error": "ความเร็วต้องเป็นตัวเลข 0.8–1.2"}, status_code=400)
    engine = text_to_speech.engine_status()
    if not engine["ready"]:
        return JSONResponse({"ok": False, "error": engine["reason"]}, status_code=400)
    if text_to_speech.resolve_voice(voice) is None:
        return JSONResponse({"ok": False, "error": "เลือกเสียงที่ใช้ได้ก่อน (โฟลเดอร์เสียงต้องมี ref_voice.wav และ ref_voice.txt)"}, status_code=400)
    with _TTS_STATE_LOCK:
        if _tts_state and _tts_state.get("status") in _TTS_ACTIVE:
            return {"ok": True, "already_running": True, "job": _tts_snapshot()}
        job_id = f"tts-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"
        _tts_control["pause"].clear()
        _tts_control["cancel"].clear()
        _tts_state = {"job_id": job_id, "status": "uploading", "event": "uploading", "message": "กำลังรับไฟล์…", "source_name": name,
                      "voice": voice, "done": 0, "total": 0, "eta_sec": 0, "stats": {}, "warnings": [], "output_path": "",
                      "duration_sec": 0, "error": ""}
    stored_path: Path | None = None
    try:
        _TTS_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        _TTS_UPLOAD_DIR.chmod(0o700)
        _cleanup_tts_uploads()
        with tempfile.NamedTemporaryFile(mode="wb", prefix=_MANAGED_TTS_PREFIX, suffix=Path(name).suffix.casefold(), dir=_TTS_UPLOAD_DIR, delete=False) as handle:
            stored_path = Path(handle.name)
            total = 0
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > _config.TTS_MAX_BYTES:
                    raise ValueError("too_large")
                handle.write(chunk)
            if total <= 0:
                raise ValueError("empty")
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o600)
    except Exception as exc:
        if stored_path is not None:
            try:
                stored_path.unlink(missing_ok=True)
            except OSError:
                pass
        if str(exc) == "too_large":
            error, code = f"ไฟล์ใหญ่เกิน {_config.TTS_MAX_BYTES // (1024 * 1024)}MB", 413
        elif str(exc) == "empty":
            error, code = "ไฟล์ว่าง", 400
        else:
            error, code = "รับไฟล์ไม่สำเร็จ", 400
        _update_tts_state(job_id, status="error", event="error", message="รับไฟล์ไม่สำเร็จ", error=error)
        return JSONResponse({"ok": False, "error": error}, status_code=code)
    _update_tts_state(job_id, status="queued", event="queued", message="รับไฟล์แล้ว · กำลังเริ่มอ่าน…")
    _tts_task = asyncio.create_task(_run_tts_job(job_id, stored_path, name, voice, speed))
    return {"ok": True, "already_running": False, "job": _tts_snapshot()}


@api.get("/tts/status", dependencies=[Depends(_require_token)])
def tts_status(job_id: str = ""):
    snapshot = _tts_snapshot()
    if job_id and snapshot.get("job_id") != job_id:
        return JSONResponse({"ok": False, "error": "ไม่พบ Text to Speech job นี้"}, status_code=404)
    return {"ok": True, "job": snapshot}


def _tts_control_endpoint(job_id: str, action: str):
    snapshot = _tts_snapshot()
    if job_id and snapshot.get("job_id") != job_id:
        return JSONResponse({"ok": False, "error": "ไม่พบ Text to Speech job นี้"}, status_code=404)
    status = snapshot.get("status")
    if status not in _TTS_ACTIVE:
        return JSONResponse({"ok": False, "error": "ไม่มีงานที่กำลังทำอยู่", "job": snapshot}, status_code=409)
    jid = snapshot["job_id"]
    if action == "pause":
        _tts_control["pause"].set()
        _update_tts_state(jid, status="pausing" if status == "running" else status, message="จะหยุดหลังชิ้นนี้อ่านเสร็จ…")
    elif action == "resume":
        _tts_control["pause"].clear()
        _update_tts_state(jid, status="running" if status in {"paused", "pausing"} else status, message="กำลังอ่านต่อ…")
    else:
        _tts_control["cancel"].set()
        _update_tts_state(jid, status="cancelling", message="กำลังยกเลิก…")
    return {"ok": True, "job": _tts_snapshot()}


@api.post("/tts/pause", dependencies=[Depends(_require_token)])
def tts_pause(job_id: str = ""):
    return _tts_control_endpoint(job_id, "pause")


@api.post("/tts/resume", dependencies=[Depends(_require_token)])
def tts_resume(job_id: str = ""):
    return _tts_control_endpoint(job_id, "resume")


@api.post("/tts/cancel", dependencies=[Depends(_require_token)])
def tts_cancel(job_id: str = ""):
    return _tts_control_endpoint(job_id, "cancel")



@api.post("/translate/start", dependencies=[Depends(_require_token)])
async def translate_start(request: Request):
    """Upload one supported document and start the Thai translation job."""
    global _translate_state, _translate_task, _translate_control
    original_name = unquote(request.headers.get("x-file-name", ""))
    name = Path(original_name).name.strip()
    if not name or len(name) > 512 or "\x00" in name or not _translate_allowed_name(name):
        return JSONResponse({"ok": False, "error": "ชนิดไฟล์ไม่รองรับสำหรับการแปล"}, status_code=400)
    target = request.headers.get("x-target-language", "th").strip().casefold()
    if target not in {"th", "thai"}:
        return JSONResponse({"ok": False, "error": "Translate รองรับปลายทางภาษาไทยเท่านั้น"}, status_code=400)
    length = request.headers.get("content-length")
    if length:
        try:
            declared_length = int(length)
        except ValueError:
            return JSONResponse({"ok": False, "error": "ขนาดไฟล์ไม่ถูกต้อง"}, status_code=400)
        if declared_length <= 0 or declared_length > _config.TRANSLATE_MAX_BYTES:
            return JSONResponse({"ok": False, "error": f"ไฟล์ใหญ่เกิน {_config.TRANSLATE_MAX_BYTES // (1024 * 1024)}MB"}, status_code=413)
    _restore_translate_state()
    with _TRANSLATE_STATE_LOCK:
        if _translate_state and _translate_state.get("status") in {"uploading", "queued", "running", "pausing", "paused", "cancelling", "error"}:
            return {"ok": True, "already_running": True, "job": _translate_snapshot()}
        job_id = f"translate-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"
        _translate_state = {
            "job_id": job_id, "status": "uploading", "event": "uploading",
            "source_name": name, "target_language": "th", "page_basis": "",
            "model": _config.get_model(), "page": 0, "total_pages": 0,
            "stats": {}, "warnings": [], "output_path": "", "error": "",
            "message": "กำลังรับไฟล์…", "source_path": "", "checkpoint_path": "",
        }
        _translate_control = {"pause": threading.Event(), "cancel": threading.Event()}
    stored_path: Path | None = None
    try:
        _TRANSLATE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        _TRANSLATE_UPLOAD_DIR.chmod(0o700)
        _cleanup_translate_uploads()
        suffix = Path(name).suffix.casefold()
        with tempfile.NamedTemporaryFile(mode="wb", prefix=_MANAGED_TRANSLATE_PREFIX, suffix=suffix, dir=_TRANSLATE_UPLOAD_DIR, delete=False) as handle:
            stored_path = Path(handle.name)
            total = 0
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > _config.TRANSLATE_MAX_BYTES:
                    raise ValueError("too_large")
                handle.write(chunk)
            if total <= 0:
                raise ValueError("empty")
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o600)
        checkpoint = Path(_config.TRANSLATE_PRIVATE_DIR) / f"{job_id}.json"
    except asyncio.CancelledError:
        if stored_path is not None:
            try:
                stored_path.unlink(missing_ok=True)
            except OSError:
                pass
        _update_translate_state(job_id, status="cancelled", event="cancelled", message="ยกเลิกการรับไฟล์")
        raise
    except Exception as exc:
        if stored_path is not None:
            try:
                stored_path.unlink(missing_ok=True)
            except OSError:
                pass
        if str(exc) == "too_large":
            error, code = f"ไฟล์ใหญ่เกิน {_config.TRANSLATE_MAX_BYTES // (1024 * 1024)}MB", 413
        elif str(exc) == "empty":
            error, code = "ไฟล์ว่าง", 400
        else:
            error, code = "รับไฟล์ไม่สำเร็จ", 400
        _update_translate_state(job_id, status="error", event="error", message=error, error=error)
        return JSONResponse({"ok": False, "error": error}, status_code=code)
    if _translate_control_value(job_id, "cancel"):
        stored_path.unlink(missing_ok=True)
        _update_translate_state(job_id, status="cancelled", event="cancelled", message="ยกเลิกการรับไฟล์")
        return {"ok": True, "already_running": False, "job": _translate_snapshot()}
    _update_translate_state(job_id, status="queued", event="queued", message="รับไฟล์แล้ว · กำลังเริ่มแปล…", source_path=str(stored_path), checkpoint_path=str(checkpoint))
    _translate_task = asyncio.create_task(_run_translate_job(job_id, stored_path, name, checkpoint))
    return {"ok": True, "already_running": False, "job": _translate_snapshot()}



@api.get("/translate/status", dependencies=[Depends(_require_token)])
def translate_status(job_id: str = ""):
    snapshot = _translate_snapshot()
    if job_id and snapshot.get("job_id") != job_id:
        return JSONResponse({"ok": False, "error": "ไม่พบ Translate job นี้"}, status_code=404)
    return {"ok": True, "job": snapshot}



@api.post("/translate/pause", dependencies=[Depends(_require_token)])
def translate_pause(job_id: str = ""):
    _restore_translate_state()
    with _TRANSLATE_STATE_LOCK:
        if not _translate_state or (job_id and _translate_state.get("job_id") != job_id):
            return JSONResponse({"ok": False, "error": "ไม่พบ Translate job นี้"}, status_code=404)
        current = str(_translate_state.get("status") or "")
        if current not in {"queued", "running"}:
            return {"ok": True, "job": _translate_snapshot()}
        if _translate_control:
            _translate_control["pause"].set()
        _translate_state["status"] = "pausing"
        _translate_state["event"] = "pausing"
        _translate_state["message"] = "กำลังพักหลังจบส่วนที่กำลังแปล…"
        _persist_translate_state_locked()
    return {"ok": True, "job": _translate_snapshot()}



@api.post("/translate/resume", dependencies=[Depends(_require_token)])
async def translate_resume(job_id: str = ""):
    global _translate_task
    _restore_translate_state()
    with _TRANSLATE_STATE_LOCK:
        if not _translate_state or (job_id and _translate_state.get("job_id") != job_id):
            return JSONResponse({"ok": False, "error": "ไม่พบ Translate job นี้"}, status_code=404)
        if _translate_state.get("status") not in {"paused", "error"}:
            return {"ok": True, "job": _translate_snapshot()}
        source = Path(str(_translate_state.get("source_path") or ""))
        checkpoint = Path(str(_translate_state.get("checkpoint_path") or ""))
        if not source.is_file():
            return JSONResponse({"ok": False, "error": "ไม่พบไฟล์ชั่วคราวสำหรับทำงานต่อ"}, status_code=409)
        if _translate_control:
            _translate_control["pause"].clear()
            _translate_control["cancel"].clear()
        _translate_state["status"] = "queued"
        _translate_state["event"] = "queued"
        _translate_state["message"] = "กำลังทำงานต่อ…"
        _persist_translate_state_locked()
        _translate_task = asyncio.create_task(_run_translate_job(
            str(_translate_state["job_id"]), source, str(_translate_state["source_name"]), checkpoint,
        ))
    return {"ok": True, "job": _translate_snapshot()}



@api.post("/translate/cancel", dependencies=[Depends(_require_token)])
async def translate_cancel(job_id: str = ""):
    _restore_translate_state()
    with _TRANSLATE_STATE_LOCK:
        if not _translate_state or (job_id and _translate_state.get("job_id") != job_id):
            return JSONResponse({"ok": False, "error": "ไม่พบ Translate job นี้"}, status_code=404)
        current = _translate_state.get("status")
        if current in {"done", "cancelled", "idle"}:
            return {"ok": True, "job": _translate_snapshot()}
        if _translate_control:
            _translate_control["cancel"].set()
        if current in {"paused", "error"}:
            source = Path(str(_translate_state.get("source_path") or ""))
            if source.is_file():
                source.unlink(missing_ok=True)
            checkpoint = Path(str(_translate_state.get("checkpoint_path") or ""))
            if checkpoint.is_file():
                checkpoint.unlink(missing_ok=True)
            _clear_translate_state_file(str(_translate_state.get("job_id") or ""))
            _translate_state["status"] = "cancelled"
            _translate_state["event"] = "cancelled"
            _translate_state["message"] = "ยกเลิกงานแปลแล้ว"
        else:
            _translate_state["status"] = "cancelling"
            _translate_state["event"] = "cancelling"
            _translate_state["message"] = "กำลังยกเลิก…"
            _persist_translate_state_locked()
    return {"ok": True, "job": _translate_snapshot()}



@api.post("/chat", dependencies=[Depends(_require_token)])
async def post_chat(body: dict):
    """Sync endpoint for Telegram / future clients."""
    _sync_runtime_settings_from_owner_file_if_idle()
    query = body.get("query", "")
    session_id = body.get("session_id", "default")
    if not query:
        return JSONResponse({"error": "query required"}, status_code=400)
    if _busy.locked():
        return JSONResponse({"error": "agent is busy"}, status_code=503)

    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    set_progress_callback(lambda msg: loop.call_soon_threadsafe(q.put_nowait, {"type": "progress", "msg": msg}))
    set_phase_callback(lambda label: loop.call_soon_threadsafe(q.put_nowait, {"type": "phase", "label": label}))

    async with _busy:
        threading.Thread(target=_run_agent_sync, args=(query, q, loop), daemon=True).start()
        response = ""
        while True:
            event = await q.get()
            if event["type"] == "response":
                response = event["content"]
            elif event["type"] in ("done", "error"):
                if event["type"] == "error":
                    response = f"[error] {event['msg']}"
                break

    set_progress_callback(None)
    set_phase_callback(None)
    return {"response": response, "skill": _state.skill}


def _sanitize_upload_name(name: str) -> str:
    """basename only — no directory separators or traversal can survive this,
    so the caller never needs to think about a hostile filename escaping uploads/"""
    base = os.path.basename((name or "").strip().replace("\x00", ""))
    base = re.sub(r"[^\w.\-]", "_", base) or "upload"
    if base in (".", ".."):
        base = "upload"
    return base[:200]


_upload_lock = asyncio.Lock()  # serializes _unique_upload_path()'s check against the write
                                # that claims it — both run under this lock in post_upload,
                                # so two concurrent uploads of the same filename can never
                                # race into the same path between the check and the write.


def _unique_upload_path(base: str) -> str:
    """avoid clobbering an existing upload or a file the agent already produced.
    Caller MUST hold _upload_lock across this call and the write that follows it —
    on its own this is a check-then-act race."""
    stem, ext = os.path.splitext(base)
    candidate = os.path.join("uploads", base)
    n = 1
    while os.path.exists(_resolve_write_path(candidate)):
        candidate = os.path.join("uploads", f"{stem}_{n}{ext}")
        n += 1
    return candidate


def _write_upload_file(abs_path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "wb") as f:
        f.write(data)


def _attach_hint(rel_path: str) -> str:
    """Text hint injected into the query so the model knows an attached file exists
    and which tool reads it — mirrors the Electron upload hint, with
    direct-vision read_image and optional OCR/detail sensors."""
    ext = os.path.splitext(rel_path)[1].lower()
    if ext in _KNOWN_IMG_EXTS:
        return (f"[ไฟล์แนบ (รูปภาพ): {rel_path}]\n"
                f"ใช้ tool: read_image (ส่งภาพต้นฉบับให้ VLM โดยตรง; ถ้าต้องการอ่านข้อความ/ตาราง/QR ค่อยใช้ detail=text)")
    if ext in _AUDIO_EXT:
        return f"[ไฟล์แนบ (เสียง): {rel_path}]\nใช้ tool: read_file (จะถอดเสียงเป็นข้อความอัตโนมัติ)"
    if ext in _VIDEO_EXT:
        return f"[ไฟล์แนบ (วิดีโอ): {rel_path}]\nใช้ tool: read_file (จะถอดเสียงจากวิดีโอเป็นข้อความอัตโนมัติ)"
    return f"[ไฟล์แนบ: {rel_path}]\nใช้ tool: read_file"


@api.post("/upload", dependencies=[Depends(_require_token)])
async def post_upload(request: Request):
    """Save a client-uploaded file into workspace/uploads/ and return a text hint.

    The Electron renderer and any explicit custom client use this backend endpoint
    as the attach mechanism: bytes cross the local loopback transport once, land in
    workspace, then read_file/read_image (already sandboxed to that boundary) do
    the actual reading. There is no bundled browser HTML UI.

    Takes raw Request rather than `file: UploadFile = File(...)` on purpose: FastAPI
    resolves File() params (i.e. parses the full multipart body into a spooled temp
    file) BEFORE the endpoint body runs, and Starlette's parser has no size limit on
    individual file parts — so a size check placed inside the function body, no matter
    where, is always too late to stop the full upload from being received and spooled
    to disk first. Reading Content-Length ourselves before touching the body is the
    only way to reject an oversized upload before paying for it."""
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > READ_FILE_AUDIO_VIDEO_MAX_BYTES:
                return JSONResponse(
                    {"error": f"request too large (max {READ_FILE_AUDIO_VIDEO_MAX_BYTES // (1024 * 1024)}MB)"},
                    status_code=413,
                )
        except ValueError:
            pass  # malformed header — let the body-size check below catch it instead

    form = await request.form()
    file = form.get("file")
    if file is None or not hasattr(file, "filename"):
        return JSONResponse({"error": "file field required"}, status_code=400)

    safe_name = _sanitize_upload_name(file.filename or "upload")
    ext = os.path.splitext(safe_name)[1].lower()
    cap = READ_FILE_AUDIO_VIDEO_MAX_BYTES if ext in _AUDIO_EXT or ext in _VIDEO_EXT else READ_FILE_MAX_BYTES
    data = await file.read(cap + 1)
    await file.close()
    if len(data) > cap:
        return JSONResponse({"error": f"file too large (max {cap // (1024 * 1024)}MB)"}, status_code=413)
    if not data:
        return JSONResponse({"error": "empty file"}, status_code=400)

    async with _upload_lock:
        rel_path = _unique_upload_path(safe_name)
        err = _check_write_path(rel_path)
        if err:
            return JSONResponse({"error": err}, status_code=400)
        abs_path = _resolve_write_path(rel_path)
        await run_in_threadpool(_write_upload_file, abs_path, data)
    return {"path": rel_path, "hint": _attach_hint(rel_path)}


@api.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    # Token rides in Sec-WebSocket-Protocol (browser WS can't set arbitrary
    # headers, but it CAN offer a subprotocol) — keeps it out of access logs
    # (MN-6). ?token= stays as fallback for older clients/scripts.
    if not _origin_ok(websocket.headers.get("origin")):
        await websocket.close(code=1008)  # policy violation
        return
    _offered = (websocket.headers.get("sec-websocket-protocol") or "").split(",")[0].strip() or None
    if not _AUTH_DISABLED:
        tok = _offered or websocket.query_params.get("token", "")
        if not (tok and secrets.compare_digest(tok, _AUTH_TOKEN)):
            await websocket.close(code=1008)  # policy violation
            return
    # Must echo the offered subprotocol or the browser aborts the connection
    await websocket.accept(subprotocol=_offered)
    global _active_ws, _active_ws_loop
    _active_ws = websocket
    _active_ws_loop = asyncio.get_running_loop()
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    # Dedicated WS reader: one persistent task owns websocket.receive_json().
    # The pump loop reads from ws_in_q instead, so cancelling ws_in_q.get() is
    # safe and never corrupts Starlette's internal WebSocket receive state.
    ws_in_q: asyncio.Queue = asyncio.Queue()

    async def _ws_reader():
        try:
            while True:
                await ws_in_q.put(await websocket.receive_json())
        except Exception:
            await ws_in_q.put(None)  # sentinel: connection closed / error

    ws_reader_task = asyncio.create_task(_ws_reader())

    # Per-connection progress lambdas — passed to each agent thread as args and
    # bound as ContextVars inside the thread (D-1). Never written to globals, so
    # a second concurrent WS connection (future) can't clobber another's callbacks.
    _ws_sub_cb = lambda msg: loop.call_soon_threadsafe(q.put_nowait, {"type": "progress", "msg": msg})
    _ws_phase_cb = lambda label: loop.call_soon_threadsafe(q.put_nowait, {"type": "phase", "label": label})

    def _ws_plan_cb(plan_text: str):
        steps = _parse_plan_steps(plan_text)
        loop.call_soon_threadsafe(q.put_nowait, {"type": "tool", "name": "create_plan", "detail": ""})
        if steps:
            loop.call_soon_threadsafe(q.put_nowait, {"type": "plan", "steps": steps})

    ws_root = os.path.realpath(WORKSPACE)
    await websocket.send_json({"type": "status", **get_status()})
    await websocket.send_json({
        "type": "files", "files": _list_workspace(),
        "path": ws_root, "root": ws_root,
    })

    try:
        while True:
            data = await ws_in_q.get()
            if data is None:
                break  # WS closed / reader error
            msg_type = data.get("type")

            if msg_type == "query":
                _sync_runtime_settings_from_owner_file_if_idle()
                content = data.get("content", "")
                if not isinstance(content, str):
                    await websocket.send_json({"type": "error", "msg": "query must be a string"})
                    continue
                user_query = data.get("user_query", content)
                if not isinstance(user_query, str):
                    await websocket.send_json({"type": "error", "msg": "user_query must be a string"})
                    continue
                try:
                    skill_override = _resolve_skill_once(data.get("skill_once"))
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "msg": str(exc)})
                    continue
                try:
                    raw_pins = data.get("pinned_files", [])
                    file_context = _prepare_file_context(
                        user_query,
                        raw_pins,
                        data.get("attached_files", []) if "attached_files" in data else [],
                    )
                    pin_identity_set = file_context["pin_identities"]
                    focus_root = _focus_root()
                    if focus_root:
                        mention_paths = _focus_mention_paths(
                            data.get("focus_mentions", []),
                            skip_real_paths=pin_identity_set,
                        )
                    else:
                        mention_paths = _workspace_mention_paths(
                            data.get("workspace_mentions", []),
                            skip_real_paths=pin_identity_set,
                        )
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "msg": str(exc)})
                    continue

                effective_attachments = file_context["effective_attachments"]
                attachment_set = set(effective_attachments)
                effective_mentions = [p for p in mention_paths if p not in attachment_set]
                if "attached_files" in data:
                    content = file_context["content"]
                content = (
                    _augment_query_with_focus_mention_paths(content, effective_mentions)
                    if focus_root
                    else _augment_query_with_workspace_mention_paths(content, effective_mentions)
                )
                focus_folder = focus_root or ""
                turn_context = {
                    **file_context["turn_context"],
                    "focus_folder": focus_folder,
                } if (file_context["turn_context"] or focus_folder) else None
                if len(content) > MESSAGE_MAX_CHARS:
                    await websocket.send_json({
                        "type": "error",
                        "msg": f"message too large: maximum is {MESSAGE_MAX_CHARS} characters",
                    })
                    continue
                if await _ws_busy_guard(websocket): continue
                async with _busy:
                    run_id = str(uuid.uuid4())[:8]
                    cancel_event = threading.Event()
                    await websocket.send_json({"type": "start", "run_id": run_id})
                    threading.Thread(
                        target=_run_agent_sync,
                        args=(content, q, loop,
                              _ws_sub_cb, _ws_phase_cb, _ws_plan_cb, cancel_event),
                        kwargs={
                            **({"turn_context": turn_context} if turn_context else {}),
                            **({"skill_override": skill_override} if skill_override else {}),
                        },
                        daemon=True,
                    ).start()
                    ws_alive = True
                    while True:
                        if ws_alive:
                            q_fut = asyncio.ensure_future(q.get())
                            ws_fut = asyncio.ensure_future(ws_in_q.get())
                            done, _ = await asyncio.wait(
                                {q_fut, ws_fut}, return_when=asyncio.FIRST_COMPLETED
                            )
                            # Handle incoming WS message (cancel or other command)
                            if ws_fut in done:
                                try:
                                    msg = ws_fut.result()
                                    if msg is None:  # WS closed mid-turn
                                        ws_alive = False
                                    elif (msg.get("type") == "command" and
                                            msg.get("cmd") == "cancel" and
                                            msg.get("run_id") == run_id):
                                        cancel_event.set()
                                    elif msg.get("type") == "set_compact_percent":  # can be changed while a turn runs
                                        await websocket.send_json(await _set_compact_percent_from_ui(msg.get("percent")))
                                except Exception:
                                    ws_alive = False
                            else:
                                ws_fut.cancel()
                                try: await ws_fut
                                except (asyncio.CancelledError, Exception): pass
                            # Handle queue event
                            if q_fut.done():  # not "in done": it may finish while a message above is answered
                                event = q_fut.result()
                                if ws_alive:
                                    try:
                                        ev_type = event["type"]
                                        if cancel_event.is_set() and ev_type == "token":
                                            pass  # swallow post-cancel tokens
                                        elif cancel_event.is_set() and ev_type == "done":
                                            await websocket.send_json({"type": "cancelled"})
                                        else:
                                            await websocket.send_json(event)
                                    except Exception:
                                        ws_alive = False
                                if event["type"] in ("done", "error", "cancelled"):
                                    break
                            else:
                                q_fut.cancel()
                                try: await q_fut
                                except (asyncio.CancelledError, Exception): pass
                        else:
                            # WS gone — drain queue until agent thread finishes
                            event = await q.get()
                            if event["type"] in ("done", "error", "cancelled"):
                                break
                    if not ws_alive:
                        return  # WS is gone; skip post-turn file/ctx_update sends
                ws_root = os.path.realpath(WORKSPACE)
                await websocket.send_json({
                    "type": "files", "files": _list_workspace(),
                    "path": ws_root, "root": ws_root,
                })
                compact_n = _ctx_stats.get("compact_msg")
                if compact_n:
                    _ctx_stats["compact_msg"] = None
                    await websocket.send_json({
                        "type": "compact_result",
                        "cut": compact_n,
                        "before": _ctx_stats.get("compact_before", 0),
                        "after": context_budget.snapshot()[0],
                    })
                await websocket.send_json(await asyncio.to_thread(_ctx_update_event))

            elif msg_type == "command":
                cmd = data.get("cmd", "").strip().lower()
                if cmd == "/clear":
                    if await _ws_busy_guard(websocket): continue
                    async with _busy:
                        _state.clear()
                        await asyncio.to_thread(context_budget.note_state, [])
                    await websocket.send_json({"type": "clear_ok"})
                    await websocket.send_json(await asyncio.to_thread(_ctx_update_event))
                elif cmd == "/compact":
                    if await _ws_busy_guard(websocket): continue
                    async with _busy:
                        result = await asyncio.get_running_loop().run_in_executor(
                            None, force_compact, _state.app, _state.cfg
                        )
                    if "error" in result:
                        await websocket.send_json({"type": "compact_result", "error": result["error"]})
                    else:
                        await websocket.send_json({
                            "type": "compact_result",
                            "cut": result["cut"],
                            "before": result["before"],
                            "after": result["after"],
                        })
                        await websocket.send_json(await asyncio.to_thread(_ctx_update_event))
                        _seed_msgs = list(_state.app.get_state(_state.cfg).values.get("messages", []))
                        threading.Thread(
                            target=rewarm_after_compact,
                            args=(_state.app, _state._db_conn, _seed_msgs),
                            daemon=True,
                        ).start()
                elif cmd == "/history":
                    if await _ws_busy_guard(websocket): continue
                    def _do_history():
                        # Blocking: sqlite reads + update_state + LLM topic summary —
                        # must not run on the event loop (freezes every connection).
                        loaded_msgs, loaded_chars, total_pairs = _load_history_pairs(_state._saver)
                        if loaded_msgs:
                            _state.app.update_state(_state.cfg, {"messages": loaded_msgs})
                            _ctx_stats["stale"] = True
                        loaded_pairs = sum(1 for m in loaded_msgs if hasattr(m, "type") and m.type == "human")
                        _hist_cfg = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": _MEMORY_THREAD}}
                        hist = summarize_history(_state.app, _hist_cfg)
                        return loaded_pairs, loaded_chars, total_pairs, hist
                    async with _busy:
                        try:
                            loaded_pairs, loaded_chars, total_pairs, hist = (
                                await asyncio.get_running_loop().run_in_executor(None, _do_history)
                            )
                        except Exception as e:
                            await websocket.send_json({"type": "error", "msg": f"/history ล้มเหลว: {e}"})
                            continue
                    await websocket.send_json({
                        "type": "memory_ok",
                        "total": hist["total"],
                        "turns": hist["turns"],
                        "total_pairs": total_pairs,
                        "loaded_pairs": loaded_pairs,
                        "loaded_chars": loaded_chars,
                        "topics": hist["topics"],
                    })
                elif cmd in ("/status", "status"):
                    await websocket.send_json({"type": "status", **get_status()})
                elif cmd == "cancel":
                    pass  # stale cancel — agent already finished; safe to ignore
                else:
                    result = _state.toggle_skill(cmd)
                    await websocket.send_json({"type": "skill_change", **result})

            elif msg_type == "get_workspace_mentions":
                await websocket.send_json({
                    "type": "workspace_mentions",
                    "files": _list_workspace_mentions(),
                })

            elif msg_type == "get_focus_mentions":
                await websocket.send_json({
                    "type": "focus_mentions",
                    "files": _list_focus_mentions(),
                    "root": _focus_root() or "",
                })

            elif msg_type == "get_approved_edit_folders":
                await websocket.send_json(_edit_access_payload())

            elif msg_type == "add_approved_edit_folders":
                await websocket.send_json(
                    await _apply_add_approved_edit_folders(data.get("folders", []))
                )

            elif msg_type == "remove_approved_edit_folder":
                await websocket.send_json(
                    await _apply_remove_approved_edit_folder(data.get("folder", ""))
                )

            elif msg_type == "set_focus_folder":
                result = await _apply_focus_folder(data.get("folder", ""))
                await websocket.send_json(result)
                await websocket.send_json({
                    "type": "focus_mentions",
                    "files": _list_focus_mentions(),
                    "root": _focus_root() or "",
                })

            elif msg_type == "get_files":
                scope = str(data.get("scope") or "workspace")
                req_path = data.get("path") or (_focus_root() if scope == "focus" else WORKSPACE)
                real = _safe_scoped_real(req_path, scope)
                if real is None or not os.path.isdir(real):
                    await websocket.send_json({"type": "error", "msg": "Access denied"})
                    continue
                root = _focus_root() if scope == "focus" else os.path.realpath(WORKSPACE)
                await websocket.send_json({
                    "type": "files", "files": _list_dir(real),
                    "path": real, "root": root or "", "scope": scope,
                })

            elif msg_type == "open_file":
                path = data.get("path", "")
                scope = str(data.get("scope") or "workspace")
                real = _safe_scoped_real(path, scope)
                if real is None:
                    await websocket.send_json({"type": "error", "msg": "Access denied"})
                elif os.path.isdir(real):
                    root = _focus_root() if scope == "focus" else os.path.realpath(WORKSPACE)
                    await websocket.send_json({
                        "type": "files", "files": _list_dir(real),
                        "path": real, "root": root or "", "scope": scope,
                    })
                elif _is_image(real):
                    data_url = await asyncio.get_running_loop().run_in_executor(
                        None, _read_image_data_url, real
                    )
                    if data_url is None:
                        await websocket.send_json({"type": "error", "msg": "เปิดรูปไม่ได้ (ไฟล์ใหญ่เกินไปหรืออ่านไม่ได้)"})
                    else:
                        await websocket.send_json({"type": "file_image", "path": real, "data_url": data_url})
                else:
                    await websocket.send_json({
                        "type": "file_content", "path": real,
                        "content": _read_file(real),
                    })

            elif msg_type == "delete_file":
                path = data.get("path", "")
                scope = str(data.get("scope") or "workspace")
                real = _safe_scoped_real(path, scope)
                if real is None or os.path.isdir(real):
                    await websocket.send_json({"type": "error", "msg": "ลบไม่ได้: path ไม่ถูกต้อง"})
                else:
                    try:
                        os.remove(real)
                        root = _focus_root() if scope == "focus" else os.path.realpath(WORKSPACE)
                        parent = os.path.dirname(real)
                        await websocket.send_json({
                            "type": "files", "files": _list_dir(parent),
                            "path": parent, "root": root or "", "scope": scope,
                            "deleted": real,
                        })
                    except Exception as e:
                        await websocket.send_json({"type": "error", "msg": f"ลบไม่ได้: {e}"})

            elif msg_type == "open_with_os":
                import subprocess
                path = data.get("path", "")
                real = _safe_scoped_real(path, data.get("scope", "workspace"))
                if real is None:
                    await websocket.send_json({"type": "error", "msg": "Access denied"})
                else:
                    try:
                        subprocess.Popen(["open", real])
                        await websocket.send_json({"type": "open_with_os_ok", "path": real})
                    except Exception as e:
                        await websocket.send_json({"type": "error", "msg": f"เปิดไม่ได้: {e}"})

            elif msg_type == "get_status":
                await websocket.send_json({"type": "status", **get_status()})

            elif msg_type == "get_ocr_engine":
                await websocket.send_json(await asyncio.to_thread(_ocr_engine_state_frame))

            elif msg_type == "set_compact_percent":
                await websocket.send_json(await _set_compact_percent_from_ui(data.get("percent")))
            elif msg_type == "set_ocr_engine":
                await websocket.send_json(await _set_ocr_engine_from_ui(data.get("engine")))
                await websocket.send_json({"type": "status", **get_status()})

            elif msg_type == "get_internet":
                await websocket.send_json(_internet_state_frame())

            elif msg_type == "set_internet":
                await websocket.send_json(await _set_internet_from_ui(data.get("online")))
                await websocket.send_json({"type": "status", **get_status()})

            elif msg_type == "get_runtime_settings":
                _sync_runtime_settings_from_owner_file_if_idle()
                await websocket.send_json(_runtime_settings_payload())

            elif msg_type == "set_runtime_settings":
                _sync_runtime_settings_from_owner_file_if_idle()
                result = await _apply_runtime_settings(
                    str(data.get("model", "")),
                    data.get("thinking_budget", get_thinking_budget()),
                    str(data.get("server_mode", get_server_mode())),
                    data.get("server_port", get_server_port()),
                    confirmed_low_ram=bool(data.get("confirmed_low_ram", False)),
                )
                await websocket.send_json(result)
                await websocket.send_json({"type": "status", **get_status()})
                await websocket.send_json(await _model_server_status_payload())

            elif msg_type == "get_model_server_status":
                await websocket.send_json(await _model_server_status_payload())

            elif msg_type == "set_model_server_watchdog":
                await websocket.send_json(
                    await _apply_model_server_watchdog(bool(data.get("enabled", False)))
                )

            elif msg_type == "model_server_action":
                action = str(data.get("action", "")).strip().lower()
                if action in {"start", "stop", "reset"}:
                    await websocket.send_json(_model_server_progress_payload({
                        "start": "starting", "stop": "stopping", "reset": "resetting",
                    }[action]))
                await websocket.send_json(await _apply_model_server_action(action))

            elif msg_type == "get_history":
                # Open a fresh read-only connection to avoid thread-safety issues
                # with the shared _state._saver connection. Must close it in finally —
                # in WAL mode an unclosed reader connection blocks WAL checkpointing,
                # so the .wal file grows for every history-panel open over a session.
                fresh_conn = None
                try:
                    fresh_conn, fresh_saver = _open_memory_store(_MEMORY_DB, verbose=False)
                    msgs, _, total = _load_history_pairs(fresh_saver, max_chars=999_999)
                    pairs, i = [], 0
                    while i < len(msgs):
                        m = msgs[i]
                        if hasattr(m, "type") and m.type == "human":
                            q_text = str(m.content or "").strip()
                            a_text = ""
                            ts = None
                            if i + 1 < len(msgs) and hasattr(msgs[i + 1], "type") and msgs[i + 1].type == "ai":
                                a_msg = msgs[i + 1]
                                a_text = str(a_msg.content or "").strip()
                                ts = (a_msg.additional_kwargs or {}).get("saved_at")
                                i += 1
                            if q_text:
                                pairs.append({"q": q_text, "a": a_text, "ts": ts})
                        i += 1
                    await websocket.send_json({"type": "history_list", "pairs": pairs, "total": total})
                except Exception as e:
                    log.warning(f"get_history error: {e}")
                    await websocket.send_json({"type": "history_list", "pairs": [], "total": 0})
                finally:
                    if fresh_conn is not None:
                        try:
                            fresh_conn.close()
                        except Exception:
                            pass

    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
    finally:
        if _active_ws is websocket:
            _active_ws = None
            _active_ws_loop = None
        ws_reader_task.cancel()
        try:
            await ws_reader_task
        except (asyncio.CancelledError, Exception):
            pass


# ── Agent Awake — engine lifecycle ─────────────────────────────────────────────

@api.on_event("startup")
async def _start_awake_engine() -> None:
    """Start standalone model ownership/watchdog, telemetry, then Awake."""
    global _awake_loop, _awake_engine, _awake_queue, _awake_worker_task, _model_watchdog_task, _system_telemetry_task, _internet_probe_task
    _awake_loop = asyncio.get_running_loop()

    runtime = get_runtime_settings()
    if not runtime.get("runtime_locked"):
        try:
            shared = await asyncio.to_thread(_auto_attach_max_test_server_if_present)
            if shared is not None:
                log.info(
                    "Detected Agent MAX VLM test server on :%s; using read-only shared mode",
                    get_server_port(),
                )
            startup_model = await asyncio.to_thread(_reconcile_runtime_server)
            log.info(
                "Model server startup mode=%s state=%s port=%s",
                get_server_mode(), startup_model.get("state"), get_server_port(),
            )
        except Exception as exc:
            # Keep the control plane/UI available even if the model is missing,
            # occupied, loading, or the optional MAX test server is offline.
            log.error("Model server startup reconcile failed: %s", exc)
        _model_watchdog_task = asyncio.create_task(_model_server_watchdog_loop())

    _system_telemetry_task = asyncio.create_task(_system_telemetry_loop())
    _internet_probe_task = asyncio.create_task(_internet_probe_loop())
    _awake_queue = asyncio.Queue()
    _awake_worker_task = asyncio.create_task(_awake_queue_worker())
    _awake_engine = AwakeEngine(fire=_awake_fire, registry=Registry(), owner="agent_server")
    _awake_engine.start()
    restore_notices(drain_notices())


@api.on_event("shutdown")
async def _stop_awake_engine() -> None:
    global _awake_worker_task, _model_watchdog_task, _system_telemetry_task, _internet_probe_task
    if _awake_engine is not None:
        _awake_engine.stop()
    if _awake_worker_task is not None:
        _awake_worker_task.cancel()
        _awake_worker_task = None
    if _model_watchdog_task is not None:
        _model_watchdog_task.cancel()
        _model_watchdog_task = None
    if _system_telemetry_task is not None:
        _system_telemetry_task.cancel()
        _system_telemetry_task = None
    if _internet_probe_task is not None:
        _internet_probe_task.cancel()
        _internet_probe_task = None
    # A pending coalesced fire left in _awake_pending would coalesce-skip
    # every future fire for that watch_id forever (the guard checks
    # `if watch_id in _awake_pending`) — clear it so a restart starts clean.
    _awake_pending.clear()


if __name__ == "__main__":
    log.info(f"Starting ENDEAVOR agent server on port {PORT}")
    if _AUTH_DISABLED:
        log.warning("AUTH DISABLED (AGENT_AUTH_DISABLED=1) — dev only, do not run alongside a browser")
    elif not os.getenv("AGENT_SERVER_TOKEN"):
        log.info(f"Auth token persisted at {_TOKEN_FILE} (0600) — clients must send X-Auth-Token / ?token=")
    uvicorn.run(api, host="127.0.0.1", port=PORT, log_level="warning")
