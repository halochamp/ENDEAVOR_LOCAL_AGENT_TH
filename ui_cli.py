# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""ui.py — Terminal UI for ENDEAVOR_AGENT_V2

ใช้ rich สำหรับ markdown rendering + ANSI colors + Spinner
"""
from __future__ import annotations
import sys
import threading
import time
import itertools
import re
import shutil

from prompt_toolkit.application import Application as _Application
from prompt_toolkit.auto_suggest import AutoSuggest, Suggestion
from prompt_toolkit.buffer import Buffer as _Buffer
from prompt_toolkit.formatted_text import ANSI as _ANSI
from prompt_toolkit.key_binding import KeyBindings as _KeyBindings, merge_key_bindings as _merge_kb
from prompt_toolkit.key_binding.defaults import load_key_bindings as _load_kb
from prompt_toolkit.layout import Layout as _Layout, HSplit as _HSplit, Window as _Window
from prompt_toolkit.layout.controls import BufferControl as _BufferControl, FormattedTextControl as _FTControl
from prompt_toolkit.layout.processors import AppendAutoSuggestion as _AppendAutoSuggestion

from rich.cells import cell_len

_skill_completions: list[str] = []


class _SkillAutoSuggest(AutoSuggest):
    """Ghost-text suggestion for /skill commands — shows remainder as dimmed inline text."""

    def get_suggestion(self, buffer, document):
        text = document.text_before_cursor
        if text.startswith("/") and len(text) > 1:
            for c in _skill_completions:
                if c.startswith(text) and len(c) > len(text):
                    return Suggestion(c[len(text):])
        return None


def setup_skill_completer(skill_names: list[str]) -> None:
    """Set exact public completion tokens (skills and registry commands)."""
    global _skill_completions
    _skill_completions = [str(name) for name in skill_names if str(name)]

from rich.console import Console
from rich.markdown import Markdown
from rich.theme import Theme

_theme = Theme({
    "markdown.h1":         "bold white",
    "markdown.h2":         "bold white",
    "markdown.h3":         "bold white",
    "markdown.code":       "bold cyan",
    "markdown.code_block": "dim",
})
_console = Console(theme=_theme, highlight=False)

# ── ANSI colors ─────────────────────────────────────────────────────────────
R      = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

C_USER   = "\033[38;5;75m"    # blue  — You
C_AGENT  = "\033[38;5;86m"    # green — Endeavor
C_TOOL   = "\033[38;5;208m"   # orange — tool calls
C_META   = "\033[38;5;244m"   # gray  — metadata
C_ARROW  = "\033[38;5;240m"   # dark gray
C_WARN   = "\033[38;5;214m"   # amber
C_DIM    = "\033[38;5;237m"   # very dark — divider
C_HEADER = "\033[38;5;252m"   # near-white
C_ORANGE = "\033[38;5;208m"   # prompt marker
C_REF    = "\033[38;5;69m"    # blue-ish — references

WIDTH = 62

# ── Tool labels ──────────────────────────────────────────────────────────────
_TOOL_LABELS: dict[str, str] = {
    "web_search":        "Web Search",
    "browse_url":        "Browse",
    "browser_use":       "Browser",
    "recall_web":        "Recall",
    "bash":              "Bash",
    "python_exec":       "Python",
    "plot":              "Plot",
    "read_file":         "Read",
    "edit":              "Edit",
    "create_plan":       "Planning",
    "remember":          "Remember",
}

_SPINNER_LABELS: dict[str, str] = {
    "web_search":        "web_search",
    "browse_url":        "browse_url",
    "browser_use":       "browser_use",
    "recall_web":        "recall_web",
    "bash":              "bash",
    "python_exec":       "python_exec",
    "plot":              "plot",
    "read_file":         "read_file",
    "edit":              "edit",
    "create_plan":       "create_plan",
    "remember":          "remember",
}

# Default phase labels
PHASE_THINKING  = "thinking…"
PHASE_EXECUTING = "executing…"
PHASE_SYNTH     = "synthesizing…"


# All stdout access (spinner frames + main-thread prints) is serialized through
# this lock so the animating spinner thread and the main thread never interleave
# cursor-control writes. RLock so live_print's fn may itself print safely.
_IO_LOCK = threading.RLock()


# ── Spinner ───────────────────────────────────────────────────────────────────
class Spinner:
    """Two-line spinner: main label (phase) + sub-status (tool internals).

    Layout (terminal):
        ⠹ <main label>
              ⎿  <sub-status>

    Both lines are refreshed via cursor-up + clear, so output stays in place.

    ONE spinner thread is created per turn (see main._Turn): tool events only
    mutate `label`/`sub`, never start/stop the thread. This avoids per-tool
    thread churn — under concurrent tool dispatch (langgraph ToolNode runs
    multiple tool calls in parallel threads) a start/stop-per-tool design
    orphaned spinner threads whose `_stop` was never set (B2 hang).
    """
    FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, label: str = "Thinking…"):
        self.label    = label
        self.sub      = ""
        self._stop    = threading.Event()
        self._thread  = threading.Thread(target=self._spin, daemon=True, name="spinner")
        self._lines   = 0  # how many lines we've drawn (0 = nothing yet)

    def _clear(self) -> None:
        # Erase exactly _lines lines from bottom up. Caller holds _IO_LOCK.
        if self._lines == 0:
            sys.stdout.write("\r\033[2K")
        else:
            for i in range(self._lines):
                sys.stdout.write("\r\033[2K")
                if i < self._lines - 1:
                    sys.stdout.write("\033[F")
        sys.stdout.flush()

    def _draw(self, frame: str) -> None:
        # Caller holds _IO_LOCK.
        self._clear()
        n = 0
        sys.stdout.write(f"   {C_META}{frame} {self.label}{R}")
        n += 1
        if self.sub:
            sys.stdout.write(f"\n      {C_ARROW}{DIM}⎿  {self.sub[:60]}{R}")
            n += 1
        # Box frame below status — top border / empty (user's spot) / bottom border
        sys.stdout.write(f"\n{_BORDER}\n\n{_BORDER}\n")
        n += 3
        sys.stdout.write(_render_ctx_bar())
        n += 1
        self._lines = n
        sys.stdout.flush()

    def _spin(self) -> None:
        for frame in itertools.cycle(self.FRAMES):
            if self._stop.is_set():
                break
            with _IO_LOCK:
                if self._stop.is_set():  # re-check under lock — stop() may have fired
                    break
                self._draw(frame)
            time.sleep(0.08)
        with _IO_LOCK:
            self._clear()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join(timeout=2.0)  # don't block forever if a write is mid-flight

    def update(self, label: str) -> None:
        """Change main label (phase)."""
        self.label = label

    def update_sub(self, msg: str) -> None:
        """Change sub-status (tool internals)."""
        self.sub = msg or ""

    def live_print(self, fn) -> None:
        """Run a main-thread print without racing the spinner: clear the spinner
        lines, run `fn` (which prints permanent output), then let the next frame
        redraw the spinner below it. Serialized via _IO_LOCK."""
        with _IO_LOCK:
            self._clear()
            self._lines = 0
            fn()


# ── Header ────────────────────────────────────────────────────────────────────
def print_header(
    model: str,
    tool_count: int,
    online: bool = True,
    *,
    thinking_budget: int | None = None,
    thinking_label: str = "",
) -> None:
    short = model.split("/")[-1]
    net = f"\033[38;5;82m● online{R}" if online else f"\033[38;5;196m● offline{R}"
    inner = WIDTH - 2
    bar = f" {C_DIM}{'═' * WIDTH}{R}"
    _title_txt = "  ENDEAVOR_LOCAL_AGENT_TH_CLI"
    _power_txt = "  Powered by HaloChamp  champoomwat@gmail.com"
    _license_txt = "  License  MIT + Commons Clause  ·  poomwat.com"
    pad_title = max(0, inner - len(_title_txt))
    pad_model = max(0, inner - len("  Model  ") - len(short))
    think_text = ""
    if thinking_budget is not None:
        label = thinking_label.strip()
        think_text = f"  Think  {label + ' · ' if label else ''}{thinking_budget}"
    pad_think = max(0, inner - len(think_text))
    pad_power = max(0, inner - len(_power_txt))
    pad_license = max(0, inner - len(_license_txt))
    print()
    print(bar)
    print(f" {C_DIM}║{R}  {BOLD}\033[38;5;220mENDEAVOR_LOCAL_AGENT_TH_CLI{R}"
          f"{C_DIM}{'':>{pad_title}}║{R}")
    print(f" {C_DIM}║{R}  {C_META}Model  {R}{BOLD}{C_AGENT}{short}{R}"
          f"{C_DIM}{'':>{pad_model}}║{R}")
    if think_text:
        print(f" {C_DIM}║{R}  {C_META}Think  {R}{BOLD}{C_AGENT}"
              f"{thinking_label + ' · ' if thinking_label else ''}{thinking_budget}{R}"
              f"{C_DIM}{'':>{pad_think}}║{R}")
    print(f" {C_DIM}║{R}  {C_META}Powered by {R}{C_HEADER}HaloChamp{R}"
          f"  {C_META}champoomwat@gmail.com{R}"
          f"{C_DIM}{'':>{pad_power}}║{R}")
    print(f" {C_DIM}║{R}  {C_META}License  {R}{C_HEADER}MIT + Commons Clause{R}"
          f"  {C_META}·  {R}{C_HEADER}poomwat.com{R}"
          f"{C_DIM}{'':>{pad_license}}║{R}")
    print(bar)
    print(f"   {C_META}{tool_count} tools{R}  {net}")
    print()


def print_startup_hint() -> None:
    print(f"   {C_DIM}Type {R}{C_ORANGE}menu{R}{C_DIM} to see options{R}")
    print()


# ── Divider ────────────────────────────────────────────────────────────────────
def print_divider() -> None:
    print(f"\n{C_DIM}{'╌' * (WIDTH // 2)}{R}\n")


# ── User prompt ────────────────────────────────────────────────────────────────
def print_user_prompt(text: str, mode: str = "") -> None:
    mode_tag = f" {C_DIM}[{mode}]{R}" if mode else ""
    print(f" {C_USER}{BOLD}You{R}{mode_tag}  {text}")
    print()


# ── Tool step (⎿ style) ────────────────────────────────────────────────────────
def print_tool_step(name: str, detail: str = "") -> None:
    label = _TOOL_LABELS.get(name, name)
    line = f"   {C_TOOL}⎿ {label}{R}"
    if detail:
        line += f"  {C_META}{DIM}{detail[:60]}{R}"
    print(f"\n{line}")


# ── Plan block ────────────────────────────────────────────────────────────────
def print_plan(steps: list[str]) -> None:
    print(f"\n   {C_META}แผน · {len(steps)} ขั้นตอน{R}")
    for i, s in enumerate(steps, 1):
        print(f"   {C_ARROW}{DIM} {i}. {s[:65]}{R}")
    print(f"   {C_META}(กำลังดำเนินการ…){R}")


# ── Synthesis indicator ────────────────────────────────────────────────────────
def print_synthesizing() -> None:
    sys.stdout.write(f"\n   {C_TOOL}⎿ Synthesizing…{R}\n")
    sys.stdout.flush()


# ── Agent response (rich markdown) ────────────────────────────────────────────
def print_agent_response(text: str) -> None:
    print()
    _console.print(Markdown(text), end="\n")


# ── Web references ────────────────────────────────────────────────────────────
def print_web_refs(refs: list[tuple[str, str]]) -> None:
    """refs = [(title, url), ...]"""
    if not refs:
        return
    print(f"\n   {C_META}📎 แหล่งอ้างอิง{R}")
    for i, (title, url) in enumerate(refs, 1):
        short_title = title[:55] if title else url
        print(f"   {C_ARROW}{DIM} {i}. {short_title}{R}")
        print(f"      {C_REF}{url}{R}")


def extract_refs_from_search_result(text: str) -> list[tuple[str, str]]:
    """ดึง (title, url) จาก web_search/browse_url ToolMessage — format: [web:<url>] evidence,
    หรือ [web:<url>] ตามด้วยบรรทัด `Title: <title>` (web_search)"""
    refs: list[tuple[str, str]] = []
    pending_title_for_last = False
    for line in (text or "").splitlines():
        m = re.match(r"^\[web:(https?://[^\]]+)\]\s*(.*)", line)
        if m:
            url = m.group(1)
            summary = m.group(2).strip()
            title = summary[:55] if summary else url
            refs.append((title, url))
            pending_title_for_last = not summary
            continue
        if pending_title_for_last and refs:
            pending_title_for_last = False
            t = re.match(r"^Title:\s*(.+)", line)
            if t:
                refs[-1] = (t.group(1).strip()[:55], refs[-1][1])
    return refs


C_GREEN = "\033[38;5;82m"
C_RED   = "\033[38;5;196m"

# ── Context status bar ────────────────────────────────────────────────────────
# Same colours as the desktop bar: system prompt red, tool docstrings orange, conversation yellow.
C_YELLOW = "\033[38;5;220m"
_BAR_CELLS = 18
_ctx_source = None  # () -> dict(tokens, max_tokens, system, tools, tps, thinking, compact)


def set_ctx_source(source) -> None:
    """The bar asks `source` on every redraw, so it moves while the model reads, thinks and writes."""
    global _ctx_source
    _ctx_source = source


def fmt_tokens(v: int) -> str:
    return f"{v / 1000:.1f}k" if v >= 1000 else str(v)


def _bar_cells(tokens: int, max_tokens: int, system: int, tools: int) -> tuple[int, int, int]:
    """Cells for (system, tools, conversation); a part that is there shows at least one cell while there is room."""
    system = min(system, tokens)
    tools = min(tools, tokens - system)
    used = 0
    cells = []
    end = 0
    for part in (system, tools, tokens - system - tools):
        used += part
        stop = min(_BAR_CELLS, round(used / max(1, max_tokens) * _BAR_CELLS))
        stop = min(_BAR_CELLS, max(stop, end + (1 if part > 0 else 0)))
        cells.append(stop - end)
        end = stop
    return tuple(cells)


def _render_ctx_bar(live: bool = True) -> str:
    """live=False: the waiting prompt is redrawn only on a key press, so a speed would stay frozen there."""
    try:
        info = _ctx_source() if _ctx_source else {}
    except Exception:  # display only: never break the prompt or a running turn
        info = {}
    tokens, max_t = int(info.get("tokens") or 0), int(info.get("max_tokens") or 0)
    pct = tokens / max_t * 100 if max_t > 0 else 0
    c_pct = C_RED if pct >= 90 else C_WARN if pct >= 70 else C_META
    n_sys, n_tools, n_talk = _bar_cells(tokens, max_t, int(info.get("system") or 0), int(info.get("tools") or 0))
    empty = _BAR_CELLS - n_sys - n_tools - n_talk
    line = (
        f" {C_DIM}⎿{R}  "
        f"{c_pct}{pct:.0f}%{R}  "
        f"{C_RED}{'▓' * n_sys}{C_ORANGE}{'▓' * n_tools}{C_YELLOW}{'▓' * n_talk}{C_DIM}{'░' * empty}{R}  "
        f"{C_META}{fmt_tokens(tokens)} / {fmt_tokens(max_t)} tokens{R}"
    )
    extras = []
    tps = float(info.get("tps") or 0)
    if live and tps > 0:
        extras.append((f"{tps:.0f} tok/s" + (" (คิด)" if info.get("thinking") else ""), C_AGENT))
    if info.get("compact"):
        extras.append((f"ย่อที่ {info['compact']}%", C_META))
    # one terminal row only: the spinner erases a fixed number of lines
    room = shutil.get_terminal_size((100, 24)).columns - 1 - cell_len(re.sub(r"\033\[[0-9;]*m", "", line))
    for text, color in extras:
        room -= cell_len(text) + 3
        if room < 0:
            break
        line += f" {C_DIM}·{R} {color}{text}{R}"
    return line


def print_compact_notice(n_msgs: int) -> None:
    print(f"   {C_META}⎿ context compacted — {n_msgs} messages → summary{R}")


# ── Mode menu ────────────────────────────────────────────────────────────────────
def print_mode_menu() -> None:
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {C_ORANGE}[1]{R} Skills")
    print(f"   {C_ORANGE}[2]{R} Special Commands")
    print(f"   {C_ORANGE}[3]{R} Model / Think Budget / Port")
    print(f"   {C_ORANGE}[4]{R} Approved Edit Folders / Active Workspace")
    print(f"   {C_ORANGE}[q]{R} Quit")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print()


def print_edit_access_menu(state: dict) -> None:
    folders = list(state.get("folders") or [])
    focus = str(state.get("focus_folder") or "")
    max_folders = int(state.get("max_folders") or 10)
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {BOLD}{C_HEADER}Approved Edit Folders / Active Workspace{R}")
    print(f"   {C_META}Persistent approvals:{R} {C_AGENT}{len(folders)} / {max_folders}{R}")
    for idx, folder in enumerate(folders, 1):
        print(f"      {C_ORANGE}{idx}.{R} {C_AGENT}{folder}{R}")
    print(f"   {C_META}Active Workspace:{R} {C_AGENT}{focus or 'Not set'}{R}")
    print(f"   {C_DIM}Active Workspace is temporary and never auto-adds to persistent approvals.{R}")
    print()
    print(f"   {C_ORANGE}[1]{R} เพิ่ม Approved Edit Folder")
    print(f"   {C_ORANGE}[2]{R} ลบ Approved Edit Folder")
    print(f"   {C_ORANGE}[3]{R} ตั้ง Active Workspace")
    print(f"   {C_ORANGE}[4]{R} ล้าง Active Workspace")
    print(f"   {C_ORANGE}[b]{R} Back")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print()


def print_runtime_settings_menu(settings: dict) -> None:
    model = str(settings.get("selected") or settings.get("model") or "")
    model_label = next(
        (str(item.get("label") or item.get("value") or "")
         for item in settings.get("model_options", [])
         if item.get("value") == model),
        model.split("/")[-1],
    )
    budget = int(settings.get("thinking_budget") or 0)
    budget_label = next(
        (str(item.get("label") or "")
         for item in settings.get("thinking_options", [])
         if int(item.get("value") or 0) == budget),
        str(budget),
    )
    lock_note = " · model locked" if settings.get("model_locked") else ""
    mode = str(settings.get("server_mode") or "standalone")
    mode_label = "Shared MAX" if mode == "shared_max" else "Standalone"
    port = int(settings.get("server_port") or 8085)
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {BOLD}{C_HEADER}Model / Think Budget / Port{R}")
    print(f"   {C_META}Mode:{R}  {C_AGENT}{mode_label}{R}")
    print(f"   {C_META}Model:{R} {C_AGENT}{model_label}{R}{C_DIM}{lock_note}{R}")
    print(f"   {C_META}Think:{R} {C_AGENT}{budget_label} · {budget}{R}")
    print(f"   {C_META}Port:{R}  {C_AGENT}:{port}{R}")
    print()
    print(f"   {C_ORANGE}[1]{R} เปลี่ยน Model")
    print(f"   {C_ORANGE}[2]{R} เปลี่ยน Think Budget")
    print(f"   {C_ORANGE}[3]{R} เปลี่ยน Model Server Port")
    print(f"   {C_ORANGE}[b]{R} Back")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print()


def print_runtime_choices(title: str, options: list[dict], current: object) -> None:
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {BOLD}{C_HEADER}{title}{R}")
    for idx, item in enumerate(options, 1):
        value = item.get("value")
        label = str(item.get("label") or value or "")
        suffix = f" {C_GREEN}✓ current{R}" if value == current else ""
        detail = f" · {value}" if title == "Think Budget" else ""
        print(f"   {C_ORANGE}[{idx}]{R} {label}{C_META}{detail}{R}{suffix}")
    print(f"   {C_ORANGE}[b]{R} Back")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print()


def print_special_commands(builtin_cmds: list | None = None) -> None:
    commands = builtin_cmds or []
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {BOLD}{C_HEADER}Special Commands{R}")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    for command in commands:
        usage = str(command.get("usage") or f"/{command.get('name', '')}")
        desc = str(command.get("desc") or "")
        aliases = command.get("aliases") if isinstance(command.get("aliases"), list) else []
        if aliases:
            desc = f"{desc} · aliases: {', '.join(str(alias) for alias in aliases)}"
        pad = max(1, 42 - len(usage))
        print(f"   {C_ORANGE}{usage}{R}{' ' * pad}{C_META}{desc}{R}")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print()


def print_cli_help(builtin_cmds: list | None = None, skills: list | None = None) -> None:
    """Render direct commands and live skill modes from shared registry data."""
    commands = builtin_cmds or []
    available = skills or []
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {BOLD}{C_HEADER}ENDEAVOR Agent TH CLI{R}")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {C_META}Commands{R}")
    for command in commands:
        usage = str(command.get("usage") or f"/{command.get('name', '')}")
        desc = str(command.get("desc") or "")
        aliases = command.get("aliases") if isinstance(command.get("aliases"), list) else []
        if aliases:
            desc = f"{desc} · aliases: {', '.join(str(alias) for alias in aliases)}"
        pad = max(1, 40 - len(usage))
        print(f"   {C_ORANGE}{usage}{R}{' ' * pad}{C_META}{desc}{R}")
    print(f"\n   {C_META}Skills{R}")
    if available:
        for skill in available:
            name = str(skill.get("name") or "")
            desc = str(skill.get("description") or "—")[:70]
            pad = max(1, 12 - len(name))
            print(f"   {C_ORANGE}/{name}{R}{' ' * pad}{C_HEADER}{desc}{R}")
    else:
        print(f"   {C_META}(ยังไม่มี skill){R}")
    print(f"\n   {C_META}แถบ context:{R} {C_RED}▓{R} system prompt · {C_ORANGE}▓{R} tools · {C_YELLOW}▓{R} บทสนทนา · tok/s ขณะคิดและตอบ")
    print(f"   {C_META}Ctrl+C = หยุดงานที่ทำอยู่ · Ctrl+D = ออก{R}")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print()


def print_runtime_status(settings: dict, server: dict, control: dict) -> None:
    """Display the owner/runtime snapshot already used by Electron Settings."""
    shared = settings.get("server_mode") == "shared_max"
    mode = "Shared MAX (read-only)" if shared else "Standalone"
    model = str(settings.get("model") or "unknown")
    budget = settings.get("thinking_budget", "unknown")
    port = settings.get("server_port", "unknown")
    owner = str(server.get("owner") or ("agent_max_vlm" if shared else "agent_th"))
    state = str(server.get("state") or "unknown")
    if server.get("healthy"):
        health = "healthy"
    elif server.get("state") in {"foreign", "ambiguous", "error"}:
        health = "unverified"
    else:
        health = "unhealthy" if server.get("running") else "stopped"
    loaded = str(server.get("loaded_model") or "—")
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {BOLD}{C_HEADER}Runtime{R} · {mode}")
    print(f"   Model: {model}")
    print(f"   Think Budget: {budget}")
    print(f"   Port: :{port} · owner: {owner}")
    print(f"   Server: {health} ({state}) · loaded model: {loaded}")
    if shared:
        print(f"   Watchdog: disabled · desired state: shared (managed by MAX owner)")
    else:
        watchdog = "enabled" if control.get("watchdog_enabled") else "disabled"
        desired = str(control.get("desired_state") or server.get("desired_state") or "unknown")
        print(f"   Watchdog: {watchdog} · desired state: {desired}")
    if server.get("error"):
        print(f"   {C_WARN}Status detail: {server['error']}{R}")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}\n")


def print_context_parts(info: dict) -> None:
    """What the context bar is made of, with the colours it uses."""
    tokens, max_t = int(info.get("tokens") or 0), int(info.get("max_tokens") or 0)
    system, tools = int(info.get("system") or 0), int(info.get("tools") or 0)
    talk = max(0, tokens - system - tools)
    print(f"   {C_META}Context:{R} {fmt_tokens(tokens)} / {fmt_tokens(max_t)} tokens · "
          f"{C_RED}▓{R} system {fmt_tokens(system)} · {C_ORANGE}▓{R} tools {fmt_tokens(tools)} · "
          f"{C_YELLOW}▓{R} สนทนา {fmt_tokens(talk)} · ย่ออัตโนมัติที่ {info.get('compact') or '-'}%")
    print()


def print_skill_help(data: dict) -> None:
    """แสดง skill guide โหลดจาก skills/skill.json"""
    usage   = data.get("usage", [])
    skills  = data.get("skills", [])
    print()
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print(f"   {BOLD}{C_HEADER}Skills{R}  {C_META}— extend agent with /commands{R}")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    if usage:
        print(f"   {C_META}Usage:{R}")
        for key, desc in usage:
            pad = max(1, 10 - len(key))
            print(f"   {C_ORANGE}{key}{R}{' ' * pad}{C_META}{desc}{R}")
    print()
    if skills:
        print(f"   {C_META}Available:{R}")
        for s in skills:
            name = s.get("name", "")
            desc = s.get("description", "")[:55]
            pad  = max(1, 10 - len(name))
            print(f"   {C_ORANGE}/{name}{R}{' ' * pad}{C_HEADER}{desc}{R}")
    else:
        print(f"   {C_META}(ยังไม่มี skill){R}")
    print(f" {C_DIM}{'─' * (WIDTH - 2)}{R}")
    print()




# ── Input prompt ────────────────────────────────────────────────────────────────
_BORDER = f" {C_DIM}{'─' * (WIDTH - 2)}{R}"

def prompt_user(mode: str = "") -> str:
    """Draw the full input box, with the ctx bar pinned directly below it and
    real-time ghost-text skill completion — all visible while typing.

    Layout (a single non-fullscreen prompt_toolkit Application, 4 windows):
        ─────────────────────  ← top border
         > /bu[ild]            ← input + dim ghost text (AppendAutoSuggestion)
        ─────────────────────  ← bottom border
         ⎿  0%  ░░  0/200k     ← ctx bar (FormattedTextControl, redraws live)

    This replaces PromptSession.prompt(bottom_toolbar=...) — bottom_toolbar
    anchors to the terminal's physical bottom (black reverse-video bar + a big
    blank gap when the screen isn't full). A custom HSplit renders the 4 lines
    adjacent at the cursor instead, so the ctx bar sits right under the box and
    stays visible the whole time the user is composing.
    """
    mode_tag = f"{C_DIM}[{mode}]{R} " if mode else ""
    prefix = _ANSI(f" {mode_tag}{C_ORANGE}{BOLD}>{R}  ")

    buf = _Buffer(auto_suggest=_SkillAutoSuggest(), multiline=False)

    kb = _KeyBindings()

    @kb.add("enter")
    def _accept(event):
        event.app.exit(result=buf.text)

    @kb.add("tab")
    def _complete(event):
        if buf.suggestion:
            buf.insert_text(buf.suggestion.text)

    @kb.add("c-c")
    def _clear_line(event):
        event.app.exit(result="")  # one Ctrl+C too many after stopping a turn must not close the program

    @kb.add("c-d")
    def _abort(event):
        event.app.exit(result=None)

    input_win = _Window(
        _BufferControl(buffer=buf, input_processors=[_AppendAutoSuggestion()]),
        height=1,
        get_line_prefix=lambda *_: prefix,
    )
    box = _HSplit([
        _Window(_FTControl(lambda: _ANSI(_BORDER)), height=1),
        input_win,
        _Window(_FTControl(lambda: _ANSI(_BORDER)), height=1),
        _Window(_FTControl(lambda: _ANSI(_render_ctx_bar(live=False))), height=1),
    ])
    app = _Application(
        layout=_Layout(box, focused_element=input_win),
        key_bindings=_merge_kb([_load_kb(), kb]),
        full_screen=False,
        # Erase the whole box on submit so only the agent's answer is left in the
        # scrollback — the next turn draws a fresh box with updated ctx. (No stale
        # question/border/ctx accumulating above each answer.)
        erase_when_done=True,
    )

    result = app.run()
    if result is None:
        return "exit"
    return result.strip()
