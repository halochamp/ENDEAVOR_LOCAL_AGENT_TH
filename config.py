# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""config.py — ENDEAVOR_AGENT_V2 configuration

Models served by
mlx_vlm.server @ :8085. Each model has one or more slots in model_slots.json:
default: TheCluster/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-MLX-mxfp4 (AR)
high-quality VLM: froggeric/Qwen3.6-35B-A3B-Uncensored-Heretic-MLX-4bit (AR, SSD Stream)
next generation VLM: mlx-community/Qwen4-35B-A3B-4bit (AR, SSD Stream; mlx-vlm 0.8.4 env)
สลับด้วย shared runtime config หรือ env var — ไม่ต้องแก้ code
"""
from __future__ import annotations
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import model_slots
from model_registry import REGISTRY, get_model_spec

# Auto-load .env from project root (silent if not found; shell exports take priority)
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

# ── Model + backend ───────────────────────────────────────────────────────
def _conda_env_python(name: str) -> str:
    """Python of a sibling conda env (same envs/ directory as this interpreter)."""
    envs_dir = os.path.dirname(os.path.abspath(sys.prefix))
    return os.path.join(envs_dir, name, "bin", "python")


_DEFAULT_SERVER_PORT = 8085
_SHARED_MAX_TEST_PORT = 8085
_DEFAULT_URL = f"http://localhost:{_DEFAULT_SERVER_PORT}/v1"
_DEFAULT_MODEL_SPEC = REGISTRY.role("default")
_HIGH_QUALITY_MODEL_SPEC = REGISTRY.role("high_quality")
_NEXT_GENERATION_MODEL_SPEC = REGISTRY.role("next_generation")
DEFAULT_MODEL = REGISTRY.default_model
HIGH_QUALITY_MODEL = _HIGH_QUALITY_MODEL_SPEC.repo_id
NEXT_GENERATION_MODEL = _NEXT_GENERATION_MODEL_SPEC.repo_id
LOW_RAM_WARNING_BYTES = int((_HIGH_QUALITY_MODEL_SPEC.ram_warning_below_gib or 0) * 1024**3)
SERVER_MODES = ("standalone", "shared_max")
SERVER_MODE_LABELS = {
    "standalone": "Standalone · managed locally",
    "shared_max": "External server · read-only",
}

# Explicit MLX_BASE_URL + V2_MODEL remains a development/custom-backend override.
# Without that override, Agent TH owns the local endpoint and may move its
# standalone port at runtime. The special shared_max mode is read-only and
# points at the configured MAX test-server port (default :8085).
_MLX_BASE_URL_OVERRIDE = os.getenv("MLX_BASE_URL", "").strip()
MLX_BASE_URL = _MLX_BASE_URL_OVERRIDE or _DEFAULT_URL
_model_env = os.getenv("V2_MODEL")
MODEL = _model_env if (_model_env and _MLX_BASE_URL_OVERRIDE) else DEFAULT_MODEL
if _MLX_BASE_URL_OVERRIDE and not _model_env:
    import sys
    print(
        f"[config] WARNING: MLX_BASE_URL overridden to {MLX_BASE_URL} but V2_MODEL is not set — "
        f"requesting default model '{DEFAULT_MODEL}' from this non-default server.",
        file=sys.stderr,
    )
API_KEY      = os.getenv("MLX_API_KEY",  "x")  # mlx_vlm.server ใช้ --api-key ได้ แต่ ChatOpenAI ต้องมี non-empty

# APC is namespaced at the OpenAI-compatible request boundary. The main
# conversation has one stable tenant; helper calls use a separate tenant so a
# summarizer/planner cannot evict the interactive exact-prefix entries.
APC_TENANT = os.getenv("V2_APC_TENANT", "endeavor-th-main")
APC_BACKGROUND_TENANT = os.getenv("V2_APC_BACKGROUND_TENANT", "endeavor-th-background")

# ── Runtime model + generation ────────────────────────────────────────────
# Agent TH owns its standalone model-server lifecycle. A special read-only
# shared-test mode may attach to Agent MAX VLM's current test server (default
# :8085) without taking process/model ownership from MAX VLM.
MODEL_CHOICES = tuple(spec.repo_id for spec in REGISTRY.selectable_models)
MODEL_LABELS = {spec.repo_id: spec.label for spec in REGISTRY.selectable_models}
# A slot is one way of serving a model (AR, SSD Stream). The owner picks
# a slot; ``model`` stays the slot's target repo for everything that keys on it.
_SLOT_REGISTRY = model_slots.REGISTRY
SLOT_CHOICES = tuple(
    slot.slot_id for slot in _SLOT_REGISTRY.slots
    if slot.selectable and slot.model in MODEL_CHOICES
)
SLOT_LABELS = {slot_id: _SLOT_REGISTRY.get(slot_id).label for slot_id in SLOT_CHOICES}
DEFAULT_SLOT_ID = _SLOT_REGISTRY.default_slot_id


def _default_slot_id_for(model: str) -> str | None:
    """The plain AR slot of a model repo, or None for a repo without slots."""
    try:
        slot = model_slots.get_slot_for_model(model)
    except model_slots.ModelSlotError:
        return None
    return slot.slot_id if slot.slot_id in SLOT_CHOICES else None


def resolve_model_choice(value: str) -> tuple[str, str | None]:
    """Map a UI/CLI choice (a slot id, or a model repo for older clients) to (model, slot_id)."""
    value = str(value or "").strip()
    if value in SLOT_CHOICES:
        return _SLOT_REGISTRY.get(value).model, value
    if value in MODEL_CHOICES:
        return value, _default_slot_id_for(value)
    if _LOCKED_MODEL and value == _LOCKED_MODEL:
        return value, _default_slot_id_for(value)
    raise ValueError(f"unsupported model: {value}")


# Model servers run in their own python envs. ``mlx_vlm07`` is the mlx-vlm 0.7
# env Agent TH has always used (V2_MODEL_SERVER_PYTHON, else this interpreter);
# ``mlx_vlm084`` is the mlx-vlm 0.8.4 env Qwen4 needs (V2_MLX_VLM084_SERVER_PYTHON,
# else a sibling conda env named mlx_vlm084). V2_SERVER_ENV_<NAME>=/path/to/python
# adds or overrides any env by name.
def server_env_pythons() -> dict[str, str]:
    envs = {
        "mlx_vlm07": os.getenv("V2_MODEL_SERVER_PYTHON", "").strip() or sys.executable,
        "mlx_vlm084": os.getenv("V2_MLX_VLM084_SERVER_PYTHON", "").strip() or _conda_env_python("mlx_vlm084"),
    }
    prefix = "V2_SERVER_ENV_"
    for key, value in os.environ.items():
        if key.startswith(prefix) and value.strip():
            envs[key[len(prefix):].lower()] = value.strip()
    return envs


def server_env_python(name: str) -> str:
    """Interpreter of the named server env; ``KeyError`` for a name that is not configured."""
    return server_env_pythons()[name]

TEMPERATURE     = float(os.getenv("V2_TEMPERATURE",     "0.1"))
MAX_TOKENS      = int(os.getenv("V2_MAX_TOKENS",        "16384"))  # Shared ceiling for thinking + response; 16384 leaves long-answer headroom even at Max thinking budget.
# mlx_vlm.server accepts thinking_budget as a top-level request field.
THINKING_BUDGET = int(os.getenv("V2_THINKING_BUDGET",   "1024"))
# Older .env files can still explicitly request the retired xhigh=1536.
if THINKING_BUDGET == 1536:
    THINKING_BUDGET = 2048
THINKING_BUDGET_LEVELS = (
    ("Low", 256),
    ("Medium", 512),
    ("High", 1024),
    ("xhigh", 2048),
    ("Max", 4096),
)
_THINKING_BUDGET_VALUES = frozenset(value for _label, value in THINKING_BUDGET_LEVELS)
# Reasoning level name (slot ``runtime.reasoning_efforts``) -> label of the matching budget above.
_EFFORT_LABELS = {"low": "Low", "medium": "Medium", "high": "High", "xhigh": "xhigh", "max": "Max"}
# Versioned owner state distinguishes old Max=2048 from new xhigh=2048.
_THINKING_PRESET_VERSION = 2
_LEGACY_THINKING_BUDGETS = {1536: 2048, 2048: 4096}
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_runtime_settings_override = os.getenv("V2_RUNTIME_SETTINGS_PATH", "").strip()
_RUNTIME_SETTINGS_PATH = (
    _runtime_settings_override
    if os.path.isabs(_runtime_settings_override)
    else os.path.join(_PROJECT_DIR, _runtime_settings_override)
    if _runtime_settings_override
    else os.path.join(_PROJECT_DIR, "workspace", "runtime_settings.json")
)
_runtime_settings_lock = threading.Lock()
_ENV_MODEL_LOCKED = bool(_model_env and _MLX_BASE_URL_OVERRIDE)
_LOCKED_MODEL = MODEL if _ENV_MODEL_LOCKED else ""
_current_model = _LOCKED_MODEL or MODEL
_current_standalone_model = _current_model
_current_slot_id: str | None = DEFAULT_SLOT_ID if _current_model == DEFAULT_MODEL else _default_slot_id_for(_current_model)
_current_standalone_slot_id: str | None = _current_slot_id
_current_thinking_budget = THINKING_BUDGET
_current_server_mode = "standalone"
_current_server_port = _DEFAULT_SERVER_PORT


def physical_memory_bytes() -> int:
    """Best-effort physical RAM size for user-facing large-model warnings."""
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total = pages * page_size
        if total > 0:
            return total
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return 0


def high_quality_model_warning_required(model: str, *, ram_bytes: int | None = None) -> bool:
    """Warn (never block) when the selected registry model declares a RAM floor.

    ``model`` may be a model repo or a slot id. An SSD Stream slot reads its
    experts from disk, so it is the low-RAM route and never warns.
    """
    try:
        repo, slot_id = resolve_model_choice(model)
    except ValueError:
        return False
    if slot_id is not None and _SLOT_REGISTRY.get(slot_id).expert_streaming:
        return False
    try:
        warning_gib = get_model_spec(repo).ram_warning_below_gib
    except ValueError:
        return False
    if warning_gib is None:
        return False
    total = physical_memory_bytes() if ram_bytes is None else int(ram_bytes)
    return 0 < total < int(warning_gib) * 1024**3


def _validate_server_port(server_port: int) -> int:
    port = int(server_port)
    if not 1024 <= port <= 65535:
        raise ValueError(f"unsupported model server port: {port}")
    return port


def _runtime_payload(
    model: str,
    thinking_budget: int,
    server_mode: str,
    server_port: int,
    standalone_model: str,
    *,
    slot_id: str | None = None,
    standalone_slot_id: str | None = None,
) -> dict:
    return {
        "owner": "agent_th",
        "model": model,
        "slot_id": slot_id,
        "standalone_model": standalone_model,
        "standalone_slot_id": standalone_slot_id,
        "thinking_budget": int(thinking_budget),
        "thinking_preset_version": _THINKING_PRESET_VERSION,
        "server_mode": str(server_mode),
        "server_port": int(server_port),
    }


def _validate_runtime_values(model: str, thinking_budget: int, server_mode: str, server_port: int) -> None:
    if _LOCKED_MODEL and model != _LOCKED_MODEL:
        raise ValueError(f"model is locked by environment override: {_LOCKED_MODEL}")
    if not _LOCKED_MODEL and model not in MODEL_CHOICES:
        raise ValueError(f"unsupported model: {model}")
    if int(thinking_budget) not in _THINKING_BUDGET_VALUES:
        raise ValueError(f"unsupported thinking budget: {thinking_budget}")
    if str(server_mode) not in SERVER_MODES:
        raise ValueError(f"unsupported server mode: {server_mode}")
    _validate_server_port(server_port)


def _read_runtime_settings_file() -> dict | None:
    try:
        with open(_RUNTIME_SETTINGS_PATH, encoding="utf-8") as f:
            payload = json.load(f)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("owner") != "agent_th":
        return None
    model = payload.get("model")
    standalone_model = payload.get("standalone_model", model)
    try:
        budget = int(payload.get("thinking_budget"))
        preset_version = int(payload.get("thinking_preset_version", 1))
        if preset_version not in (1, _THINKING_PRESET_VERSION):
            raise ValueError("unsupported thinking preset version")
        if preset_version == 1:
            budget = _LEGACY_THINKING_BUDGETS.get(budget, budget)
        mode = str(payload.get("server_mode") or "standalone")
        port = _validate_server_port(payload.get("server_port", _DEFAULT_SERVER_PORT))
        _validate_runtime_values(model, budget, mode, port)
        if standalone_model not in MODEL_CHOICES:
            raise ValueError("invalid standalone model")
        # Files written before slots existed carry only the model: use its AR slot.
        slot_id = _stored_slot_id(payload.get("slot_id"), model)
        standalone_slot_id = _stored_slot_id(payload.get("standalone_slot_id"), standalone_model)
        if mode == "standalone":
            budget = fit_thinking_budget(budget, slot_id)
    except (TypeError, ValueError):
        return None
    return _runtime_payload(
        model, budget, mode, port, standalone_model,
        slot_id=slot_id, standalone_slot_id=standalone_slot_id,
    )


def _stored_slot_id(value, model: str) -> str | None:
    if value is None:
        return _default_slot_id_for(model)
    value = str(value)
    if value not in SLOT_CHOICES or _SLOT_REGISTRY.get(value).model != model:
        raise ValueError("slot does not belong to model")
    return value


def get_persisted_runtime_settings() -> dict | None:
    """Return validated persisted owner settings without changing live state."""
    return _read_runtime_settings_file()


def refresh_runtime_settings_from_file() -> bool:
    global _current_model, _current_standalone_model, _current_thinking_budget, _current_server_mode, _current_server_port, MLX_BASE_URL
    global _current_slot_id, _current_standalone_slot_id
    if _MLX_BASE_URL_OVERRIDE:
        return False
    payload = _read_runtime_settings_file()
    if payload is None:
        return False
    model = _LOCKED_MODEL or payload["model"]
    slot_id = payload["slot_id"] if model == payload["model"] else _default_slot_id_for(model)
    changed = (
        model != _current_model
        or slot_id != _current_slot_id
        or payload["standalone_slot_id"] != _current_standalone_slot_id
        or payload["thinking_budget"] != _current_thinking_budget
        or payload["standalone_model"] != _current_standalone_model
        or payload["server_mode"] != _current_server_mode
        or payload["server_port"] != _current_server_port
    )
    _current_model = model
    _current_slot_id = slot_id
    _current_standalone_model = payload["standalone_model"]
    _current_standalone_slot_id = payload["standalone_slot_id"]
    _current_thinking_budget = payload["thinking_budget"]
    _current_server_mode = payload["server_mode"]
    _current_server_port = payload["server_port"]
    MLX_BASE_URL = get_mlx_base_url()
    return changed


def get_model() -> str:
    return _current_model


def get_slot_id() -> str | None:
    """Selected slot (how the model is served); None when the slot is not known."""
    return _current_slot_id


def get_slot() -> "model_slots.ModelSlot | None":
    slot_id = get_slot_id()
    if slot_id is None:
        return None
    try:
        return model_slots.get_slot(slot_id)
    except model_slots.ModelSlotError:
        return None


def adopt_shared_model(model: str) -> bool:
    """Use the model observed on the read-only shared MAX server for this process.

    This is intentionally transient: switching back to standalone persists an
    explicit owner selection through ``set_runtime_settings``. Agent TH cannot
    see how the external server serves the model, so the slot is unknown.
    """
    global _current_model, _current_slot_id
    model = str(model or "").strip()
    if model not in MODEL_CHOICES:
        raise ValueError(f"unsupported external server model: {model}")
    changed = model != _current_model
    _current_model = model
    _current_slot_id = None
    return changed


def get_standalone_model() -> str:
    return _current_standalone_model


def get_standalone_slot_id() -> str | None:
    return _current_standalone_slot_id


def get_model_label(model: str | None = None) -> str:
    value = model or get_slot_id() or get_model()
    if value in SLOT_LABELS:
        return SLOT_LABELS[value]
    return MODEL_LABELS.get(value, value.split("/")[-1])


def get_repetition_penalty() -> float:
    """Repetition penalty for the selected slot, resolved per call.

    An explicit ``V2_REPETITION_PENALTY`` wins, then the slot's
    ``runtime.repetition_penalty``, then ``REPETITION_PENALTY``. Qwen3.6
    Uncensored writes malformed tool calls at 1.08 or more, so its slots carry
    1.05; Qwen4 carries 1.0.
    """
    if _REPETITION_PENALTY_ENV:
        return REPETITION_PENALTY
    slot = get_slot()
    if slot is None:
        try:
            slot = model_slots.get_slot_for_model(get_model())
        except model_slots.ModelSlotError:
            return REPETITION_PENALTY
    value = slot.runtime.get("repetition_penalty")
    return float(value) if value is not None else REPETITION_PENALTY


def compact_on_base_prefix_enabled() -> bool:
    """True when the selected slot summarizes on the agent's own prefix (slow prefill, e.g. SSD Stream)."""
    if get_server_mode() != "standalone":
        return False
    slot = get_slot()
    return bool(slot is not None and slot.runtime.get("compact_on_base_prefix") is True)


def get_server_mode() -> str:
    return str(_current_server_mode)


def get_server_port() -> int:
    return int(_current_server_port)


def get_mlx_base_url() -> str:
    if _MLX_BASE_URL_OVERRIDE:
        return _MLX_BASE_URL_OVERRIDE
    return f"http://localhost:{get_server_port()}/v1"


def get_thinking_budget() -> int:
    return _current_thinking_budget


def _slot_efforts(slot_id: str | None) -> list[str]:
    """The level names a slot's model knows, or [] for a model steered by the token budget alone."""
    if slot_id is None:
        return []
    try:
        return list(model_slots.get_slot(slot_id).runtime.get("reasoning_efforts") or [])
    except model_slots.ModelSlotError:
        return []


def get_thinking_levels(slot_id: str | None = None) -> tuple[tuple[str, int], ...]:
    """(label, budget) choices of a slot (default: the selected one); Qwen4 has only Low / High / xhigh."""
    labels = {_EFFORT_LABELS[effort] for effort in _slot_efforts(slot_id or get_slot_id()) if effort != "off"}
    return tuple(level for level in THINKING_BUDGET_LEVELS if not labels or level[0] in labels)


def fit_thinking_budget(thinking_budget: int, slot_id: str | None = None) -> int:
    """A known budget the slot has no level for becomes the next level up (Medium -> High), or its highest (Max -> xhigh)."""
    values = [value for _label, value in get_thinking_levels(slot_id)]
    if thinking_budget in values or thinking_budget not in _THINKING_BUDGET_VALUES:
        return thinking_budget
    return next((value for value in values if value > thinking_budget), values[-1])


def get_reasoning_effort() -> str | None:
    """The level name to send for the selected slot, None when its model has no such setting.

    Where a model has levels, the level is text at the START of its prompt: another level is another cached prefix."""
    if not _slot_efforts(get_slot_id()):
        return None
    label = get_thinking_budget_label(fit_thinking_budget(get_thinking_budget()))
    return next((effort for effort, name in _EFFORT_LABELS.items() if name == label), None)


def get_thinking_budget_label(thinking_budget: int | None = None) -> str:
    value = get_thinking_budget() if thinking_budget is None else int(thinking_budget)
    for label, candidate in THINKING_BUDGET_LEVELS:
        if candidate == value:
            return label
    return str(value)


def get_thinking_text() -> str:
    """The current choice for people: "High" where the model takes the level by name, else "High · 1024" (tokens)."""
    label = get_thinking_budget_label()
    return label if get_reasoning_effort() else f"{label} · {get_thinking_budget()}"


def get_runtime_settings() -> dict:
    # Options are slots: ``value`` is the slot id the owner picks and ``model``
    # its target repo (download state and RAM notes key on the repo).
    if _LOCKED_MODEL:
        model_options = [{
            "value": _LOCKED_MODEL,
            "label": f"Env · {MODEL_LABELS.get(_LOCKED_MODEL, _LOCKED_MODEL)}",
            "model": _LOCKED_MODEL,
        }]
    elif get_server_mode() == "shared_max":
        model_options = [{
            "value": get_model(),
            "label": f"External · {MODEL_LABELS.get(get_model(), get_model())}",
            "model": get_model(),
        }]
    else:
        model_options = [
            {"value": slot_id, "label": SLOT_LABELS[slot_id], "model": _SLOT_REGISTRY.get(slot_id).model}
            for slot_id in SLOT_CHOICES
        ]
    return {
        "model": get_model(),
        "slot_id": get_slot_id(),
        "selected": get_slot_id() or get_model(),
        "standalone_model": get_standalone_model(),
        "standalone_slot_id": get_standalone_slot_id(),
        "thinking_budget": get_thinking_budget(),
        "server_mode": get_server_mode(),
        "server_port": get_server_port(),
        "shared_server": get_server_mode() == "shared_max",
        "model_locked": bool(_LOCKED_MODEL) or get_server_mode() == "shared_max",
        "runtime_locked": bool(_MLX_BASE_URL_OVERRIDE),
        "model_options": model_options,
        "server_mode_options": [
            {"value": mode, "label": SERVER_MODE_LABELS[mode]}
            for mode in SERVER_MODES
        ],
        "thinking_options": [
            # named: the model gets the level by name (Qwen4), so the menus show the name without a token number
            {"label": label, "value": value, **({"named": True} if _slot_efforts(get_slot_id()) else {})}
            for label, value in get_thinking_levels()
        ],
    }


def set_runtime_settings(
    *,
    model: str,
    thinking_budget: int,
    server_mode: str | None = None,
    server_port: int | None = None,
) -> dict:
    """Persist Agent TH model/budget/server-mode/port atomically.

    ``model`` is a slot id, or a model repo (which selects that model's AR slot).
    """
    global _current_model, _current_standalone_model, _current_thinking_budget, _current_server_mode, _current_server_port, MLX_BASE_URL
    global _current_slot_id, _current_standalone_slot_id
    if _MLX_BASE_URL_OVERRIDE:
        raise ValueError("runtime UI selection is disabled when MLX_BASE_URL is overridden")
    model, slot_id = resolve_model_choice(model)
    thinking_budget = int(thinking_budget)
    server_mode = get_server_mode() if server_mode is None else str(server_mode or "").strip()
    server_port = get_server_port() if server_port is None else _validate_server_port(server_port)
    _validate_runtime_values(model, thinking_budget, server_mode, server_port)
    if server_mode == "standalone":
        thinking_budget = fit_thinking_budget(thinking_budget, slot_id)
    with _runtime_settings_lock:
        old_model = _current_model
        old_slot_id = _current_slot_id
        old_budget = _current_thinking_budget
        old_mode = _current_server_mode
        old_port = _current_server_port
        if server_mode == "standalone":
            standalone_model, standalone_slot_id = model, slot_id
        else:
            standalone_model, standalone_slot_id = _current_standalone_model, _current_standalone_slot_id
        payload = _runtime_payload(
            model, thinking_budget, server_mode, server_port, standalone_model,
            slot_id=slot_id, standalone_slot_id=standalone_slot_id,
        )
        state_dir = os.path.dirname(_RUNTIME_SETTINGS_PATH)
        os.makedirs(state_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".runtime_settings.", suffix=".tmp", dir=state_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, sort_keys=True)
            os.replace(tmp_path, _RUNTIME_SETTINGS_PATH)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        _current_model = model
        _current_slot_id = slot_id
        _current_standalone_model = standalone_model
        _current_standalone_slot_id = standalone_slot_id
        _current_thinking_budget = thinking_budget
        _current_server_mode = server_mode
        _current_server_port = server_port
        MLX_BASE_URL = get_mlx_base_url()
    return {
        # A new slot of the same model (e.g. AR -> SSD Stream) restarts the server too.
        "model_changed": model != old_model or slot_id != old_slot_id,
        "thinking_budget_changed": thinking_budget != old_budget,
        "server_mode_changed": server_mode != old_mode,
        "server_port_changed": server_port != old_port,
        **get_runtime_settings(),
    }


refresh_runtime_settings_from_file()
# Penalises repeated tokens over a 20-token window — breaks thinking loops at root cause.
# 1.1: raised from 1.05 — disrupts repetitive thinking loops faster without corrupting tool JSON.
# 0.0 = disabled (server default). Lower to 1.02 if JSON breaks.
REPETITION_PENALTY = float(os.getenv("V2_REPETITION_PENALTY", "1.1"))
_REPETITION_PENALTY_ENV = os.getenv("V2_REPETITION_PENALTY") is not None

# Single-node design: 1 loop ครอบ create_plan + N steps × ~3 tool calls + synthesis
# 4-step research ≈ 1 + 12 + 1 ≈ 14, ใส่ headroom เป็น 50 (advisor Q5)
RECURSION_LIMIT = int(os.getenv("V2_RECURSION_LIMIT", "60"))

# Context window: real tokens (system prompt + tool schemas + conversation) counted by context_budget.py. A model or Mac with
# too little RAM for that conversation gets a lower ceiling; past the ceiling the oldest messages leave the window.
# ปรับได้: export V2_CONTEXT_MAX_TOKENS=64000
CONTEXT_MAX_TOKENS = int(os.getenv("V2_CONTEXT_MAX_TOKENS", "128000"))
# One pasted message larger than this is refused by the desktop server before it reaches the model.
MESSAGE_MAX_CHARS = int(os.getenv("V2_MESSAGE_MAX_CHARS", "200000"))

# ── Web cache + summarization ─────────────────────────────────────────────
# Process-level in-memory cache for web tool outputs (web_search / browse_url /
# browser_use). Raw bodies are stored once; messages only carry compact
# deterministic evidence (no inner LLM summarizer). recall_web(url) returns the
# deeper raw content.
WEB_CACHE_MAX_ENTRIES   = int(os.getenv("V2_WEB_CACHE_MAX_ENTRIES",   "50"))
WEB_CACHE_MAX_BYTES     = int(os.getenv("V2_WEB_CACHE_MAX_BYTES",     "3000000"))
WEB_CACHE_PER_ENTRY_MAX = int(os.getenv("V2_WEB_CACHE_PER_ENTRY_MAX", "50000"))
SUMMARY_MAX_CHARS       = int(os.getenv("V2_SUMMARY_MAX_CHARS",       "800"))
# Used only by workflows that still explicitly summarize (not the core
# web_search/browse_url evidence path).
SUMMARY_SKIP_LLM_BELOW  = int(os.getenv("V2_SUMMARY_SKIP_LLM_BELOW",  "1500"))
RECALL_WEB_MAX_CHARS    = int(os.getenv("V2_RECALL_WEB_MAX_CHARS",    "20000"))

# ── Web tool limits ───────────────────────────────────────────────────────
BROWSE_URL_MAX_CHARS     = int(os.getenv("V2_BROWSE_URL_MAX_CHARS",     "20000"))
# Direct extracts below this are often JS shells. web_search may still return
# them as evidence, but must not poison the shared raw cache that recall/browse
# rely on for a later deeper fetch.
WEB_DEEP_CACHE_MIN_CHARS = int(os.getenv("V2_WEB_DEEP_CACHE_MIN_CHARS", "800"))
# Deterministic evidence caps: one-page reads can keep more context; an 8-URL
# batch uses a smaller per-source cap to keep the combined tool result compact.
WEB_EVIDENCE_MAX_CHARS = int(os.getenv("V2_WEB_EVIDENCE_MAX_CHARS", "2200"))
BATCH_BROWSE_EVIDENCE_MAX_CHARS = int(os.getenv("V2_BATCH_BROWSE_EVIDENCE_MAX_CHARS", "1800"))
# Live market facts (e.g. stock quotes) must not inherit the ordinary 30-minute
# raw-cache TTL; keep a short per-query reuse window for them.
WEB_LIVE_CACHE_TTL_SECONDS = int(os.getenv("V2_WEB_LIVE_CACHE_TTL_SECONDS", "30"))
BROWSER_USE_MAX_CHARS    = int(os.getenv("V2_BROWSER_USE_MAX_CHARS",    "8000"))
WEB_SEARCH_MAX_RESULTS   = int(os.getenv("V2_WEB_SEARCH_MAX_RESULTS",   "10"))
WEB_SEARCH_FETCH_TOP     = int(os.getenv("V2_WEB_SEARCH_FETCH_TOP",     "4"))
WEB_SEARCH_MAX_CHARS_URL = int(os.getenv("V2_WEB_SEARCH_MAX_CHARS_URL", "1500"))
WEB_SEARCH_FETCH_TIMEOUT = int(os.getenv("V2_WEB_SEARCH_FETCH_TIMEOUT", "6"))
BATCH_BROWSE_MAX_WORKERS = int(os.getenv("V2_BATCH_BROWSE_MAX_WORKERS", "2"))
BATCH_BROWSE_MAX_URLS    = int(os.getenv("V2_BATCH_BROWSE_MAX_URLS",    "8"))
SUMMARY_MAX_TOKENS       = int(os.getenv("V2_SUMMARY_MAX_TOKENS",       "1024"))
SUMMARY_BATCH_MAX_TOKENS = int(os.getenv("V2_SUMMARY_BATCH_MAX_TOKENS", "3072"))
FETCH_SITEMAP_MAX_URLS   = int(os.getenv("V2_FETCH_SITEMAP_MAX_URLS",   "200"))
FETCH_SITEMAP_SHOWN      = int(os.getenv("V2_FETCH_SITEMAP_SHOWN",      "30"))  # URLs shown to the model per call
SCRAPE_TABLE_MAX_CHARS   = int(os.getenv("V2_SCRAPE_TABLE_MAX_CHARS",   "10000"))

# ── File + loop tool limits ───────────────────────────────────────────────
READ_FILE_MAX_CHARS                = int(os.getenv("V2_READ_FILE_MAX_CHARS",                "10000"))
READ_FILE_MAX_BYTES                = int(os.getenv("V2_READ_FILE_MAX_BYTES",                str(50 * 1024 * 1024)))
READ_FILE_AUDIO_VIDEO_MAX_BYTES        = int(os.getenv("V2_READ_FILE_AUDIO_VIDEO_MAX_BYTES",        str(500 * 1024 * 1024)))
READ_FILE_AUDIO_VIDEO_MAX_DURATION_SEC = int(os.getenv("V2_READ_FILE_AUDIO_VIDEO_MAX_DURATION_SEC", str(90 * 60)))
READ_FILE_BATCH_MAX_FILES          = int(os.getenv("V2_READ_FILE_BATCH_MAX_FILES",          "4"))
READ_FILE_BATCH_MAX_CHARS          = int(os.getenv("V2_READ_FILE_BATCH_MAX_CHARS",          "20000"))
TOOL_LOOP_DDG_MAX_RESULTS          = int(os.getenv("V2_TOOL_LOOP_DDG_MAX_RESULTS",          "8"))
TOOL_LOOP_READ_MAX_CHARS           = int(os.getenv("V2_TOOL_LOOP_READ_MAX_CHARS",           "6000"))
TOOL_LOOP_READ_SUMMARIZE_THRESHOLD = int(os.getenv("V2_TOOL_LOOP_READ_SUMMARIZE_THRESHOLD", "3000"))
TOOL_LOOP_BASH_MAX_CHARS           = int(os.getenv("V2_TOOL_LOOP_BASH_MAX_CHARS",           "2000"))
TOOL_LOOP_BASH_TIMEOUT             = int(os.getenv("V2_TOOL_LOOP_BASH_TIMEOUT",             "30"))

# ── Agent server ──────────────────────────────────────────────────────────
SERVER_PORT   = int(os.getenv("AGENT_SERVER_PORT",   "8765"))
AUTH_DISABLED = os.getenv("AGENT_AUTH_DISABLED") == "1"

# ── Workspace ─────────────────────────────────────────────────────────────
WORKSPACE = os.getenv("V2_WORKSPACE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace"))
os.makedirs(WORKSPACE, exist_ok=True)

# Direct Electron PDF -> Text panel. Runtime-private staging stays under the
# ignored workspace while user-facing .txt output lives in workspace/pdf_to_text.
def _pdf_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))

# Settings -> OCR: the optional OpenThai engine's model files (scripts/install_openthai_ocr.py puts them here).
OPENTHAI_OCR_DIR = os.getenv("V2_OPENTHAI_OCR_DIR", os.path.expanduser("~/Models/OpenThai2.1-OCR-Text"))
PDF_TO_TEXT_PRIVATE_DIR = os.path.join(WORKSPACE, ".pdf_to_text")
PDF_TO_TEXT_DB = os.path.join(PDF_TO_TEXT_PRIVATE_DIR, "pdf_to_text.sqlite3")
PDF_TO_TEXT_OUTPUT_DIR = os.path.join(WORKSPACE, "pdf_to_md")
PDF_TO_TEXT_MAX_BYTES = 250 * 1024 * 1024
PDF_TO_TEXT_OCR_DPI = _pdf_env_int("V2_PDF_OCR_DPI", 180, 120, 300)
PDF_TO_TEXT_OCR_MAX_PIXELS = 20_000_000
PDF_TO_TEXT_NATIVE_MIN_CHARS = _pdf_env_int("V2_PDF_NATIVE_MIN_CHARS", 40, 0, 500)

# Direct Electron Translate panel. Translation uses the selected model in no-think
# mode and writes user-facing Markdown into the workspace; resumable checkpoints and
# uploads stay in the ignored private directory.
TRANSLATE_PRIVATE_DIR = os.path.join(WORKSPACE, ".translate")
TRANSLATE_OUTPUT_DIR = os.path.join(WORKSPACE, "translate")
TRANSLATE_MAX_BYTES = _pdf_env_int("V2_TRANSLATE_MAX_BYTES", 250 * 1024 * 1024, 1 * 1024 * 1024, 1024 * 1024 * 1024)
TRANSLATE_LLM_BLOCK_CHARS = _pdf_env_int("V2_TRANSLATE_BLOCK_CHARS", 5500, 1000, 14000)
TRANSLATE_LLM_BATCH_BLOCKS = _pdf_env_int("V2_TRANSLATE_BATCH_BLOCKS", 3, 1, 8)
TRANSLATE_LLM_MAX_TOKENS = _pdf_env_int("V2_TRANSLATE_MAX_TOKENS", 8192, 512, 16384)
TRANSLATE_LLM_TIMEOUT_SECONDS = _pdf_env_int("V2_TRANSLATE_LLM_TIMEOUT", 180, 10, 600)
TRANSLATE_CACHE_MAX_AGE_SECONDS = _pdf_env_int("V2_TRANSLATE_CACHE_MAX_AGE", 7 * 86400, 3600, 30 * 86400)
os.makedirs(TRANSLATE_PRIVATE_DIR, exist_ok=True)
# PDF to MD sends one page at a time with its image (longest side below) and extracted text.
PDF_TO_TEXT_VISION_MAX_SIDE = _pdf_env_int("V2_PDF_VISION_MAX_SIDE", 1536, 768, 2048)
PDF_TO_TEXT_LLM_TIMEOUT_SECONDS = _pdf_env_int("V2_PDF_LLM_TIMEOUT", 240, 10, 300)
PDF_TO_TEXT_CACHE_MAX_AGE_SECONDS = _pdf_env_int("V2_PDF_CACHE_MAX_AGE", 86400, 3600, 604800)

# ── Text to Speech panel ──────────────────────────────────────────────────
# A .txt/.md file is read aloud by OmniVoice (k2-fsa, CC-BY-NC: personal / non-commercial use only) in its own conda env and
# worker process.  Nothing is downloaded: install the env and the weights yourself (README, "Text to Speech").  Staging lives
# in the ignored workspace; finished audio lives in workspace/text_to_speech; voices are folders under
# workspace/text_to_speech/voices/<id>/ with ref_voice.wav (mono, 2-8 s) + ref_voice.txt (its exact words) [+ voice.json].
TTS_PRIVATE_DIR = os.path.join(WORKSPACE, ".text_to_speech")
TTS_OUTPUT_DIR = os.path.join(WORKSPACE, "text_to_speech")
TTS_VOICES_DIR = os.path.join(TTS_OUTPUT_DIR, "voices")
TTS_MAX_BYTES = _pdf_env_int("V2_TTS_MAX_BYTES", 8 * 1024 * 1024, 1024, 64 * 1024 * 1024)
TTS_CACHE_MAX_AGE_SECONDS = _pdf_env_int("V2_TTS_CACHE_MAX_AGE", 7 * 86400, 3600, 30 * 86400)
TTS_OMNIVOICE_PYTHON = os.getenv("V2_TTS_OMNIVOICE_PYTHON", _conda_env_python("omnivoice"))
TTS_OMNIVOICE_DIR = os.getenv("V2_TTS_OMNIVOICE_DIR", os.path.expanduser("~/Models/OmniVoice"))
os.makedirs(TTS_PRIVATE_DIR, exist_ok=True)

# ── MCP client ─────────────────────────────────────────────────────────────
# Developer-provisioned servers are optional and empty by default in this public
# release. Users can register Streamable HTTP or guarded local stdio servers at
# runtime through mcp_add_server; those entries live under workspace/tool_mcp/.
MCP_SERVERS: dict[str, dict] = {}
MCP_MAX_CHARS = int(os.getenv("V2_MCP_MAX_CHARS", "4000"))
MCP_TIMEOUT   = int(os.getenv("V2_MCP_TIMEOUT",   "60"))

# ── Activity logging ───────────────────────────────────────────────────────
LOG_DIR         = os.getenv("V2_LOG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"))
LOG_MAX_ENTRIES = int(os.getenv("V2_LOG_MAX_ENTRIES", "5000"))
os.makedirs(LOG_DIR, exist_ok=True)
