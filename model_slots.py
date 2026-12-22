"""Typed, fail-closed model-slot registry (forked from Agent MAX VLM).

A slot pins the exact Hugging Face commit (`revision`) of one model and says how it is served: all of it in RAM
(AR), or its experts read from SSD (``runtime.expert_streaming``). Agent TH selects a slot, and
``scripts/run_mlx_server_owned.py --slot`` turns that slot into the server's settings. `preflight_slot` proves the pinned
commit is fully downloaded before the Model page calls it installed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

REGISTRY_PATH = Path(__file__).with_name("model_slots.json")
SCHEMA_VERSION = 2
_HEX40 = set("0123456789abcdef")
# Server stack. ``mlx_vlm`` is the patched ``mlx_vlm.server`` and the only engine.
DEFAULT_SERVER_ENGINE = "mlx_vlm"
SERVER_ENGINES = frozenset({DEFAULT_SERVER_ENGINE})
# Python envs the model servers run in (name -> interpreter lives in config.server_env_python). A slot picks its own
# with runtime.server_env (Qwen4 needs mlx-vlm 0.8.4, so it runs in ``mlx_vlm084``); without it the engine's default
# env is used.
DEFAULT_ENV_FOR_ENGINE = {DEFAULT_SERVER_ENGINE: "mlx_vlm07"}
_ENV_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,39}")
# Agent MAX VLM keys that Agent TH does not serve: the read-ahead of the GPU expert resolve, and MAX's own way to pin and
# share the system prompt cache (Agent TH keys that file by model, so its slots share it without a setting).
_UNSUPPORTED_RUNTIME_KEYS = (
    "expert_prefetch", "apc_pin_base_prefix", "apc_base_prefix_share", "base_prefix_max_seconds",
)
# Reasoning level names a chat template may know. A leading "off" = thinking can really be switched off.
REASONING_EFFORTS = ("off", "low", "medium", "high", "xhigh", "max")
_NATIVE_APC_TEMPLATE_POLICIES = frozenset({
    "qwen36_heretic_tool_call",
    "qwen35_tool_call",
    "qwen3_tool_call",
    "qwen4_native",
})


class ModelSlotError(ValueError):
    """Raised when a slot registry or selection is unsafe to use."""


@dataclass(frozen=True)
class TargetSpec:
    repo_id: str
    revision: str


@dataclass(frozen=True)
class ModelSlot:
    slot_id: str
    label: str
    selectable: bool
    target: TargetSpec
    runtime: Mapping[str, Any]
    digest: str

    @property
    def model(self) -> str:
        return self.target.repo_id

    @property
    def server_engine(self) -> str:
        """Which model-server stack serves this slot (``mlx_vlm`` unless the slot says otherwise)."""
        return str(self.runtime.get("server_engine") or DEFAULT_SERVER_ENGINE)

    @property
    def server_env(self) -> str:
        """Name of the python env this slot's server runs in (see ``DEFAULT_ENV_FOR_ENGINE``)."""
        return str(self.runtime.get("server_env") or DEFAULT_ENV_FOR_ENGINE[self.server_engine])

    @property
    def expert_streaming(self) -> bool:
        """True for an SSD Stream slot: MoE experts are read from SSD instead of being held in RAM."""
        return self.runtime.get("expert_streaming") is True


@dataclass(frozen=True)
class ModelSlotRegistry:
    schema_version: int
    default_slot_id: str
    legacy_model_defaults: Mapping[str, str]
    slots: tuple[ModelSlot, ...]

    @property
    def by_id(self) -> dict[str, ModelSlot]:
        return {slot.slot_id: slot for slot in self.slots}

    def get(self, slot_id: str) -> ModelSlot:
        try:
            return self.by_id[str(slot_id)]
        except (KeyError, TypeError):
            raise ModelSlotError(f"unknown model slot: {slot_id!r}") from None

    def for_model(self, model: str) -> ModelSlot:
        model = str(model or "")
        slot_id = self.legacy_model_defaults.get(model)
        if slot_id is None:
            matches = [slot for slot in self.slots if slot.model == model]
            if len(matches) != 1:
                raise ModelSlotError(f"unknown or ambiguous legacy model: {model!r}")
            return matches[0]
        return self.get(slot_id)

    def resolve(self, *, slot_id: str | None = None, model: str | None = None) -> ModelSlot:
        if slot_id is not None and model is not None:
            slot = self.get(slot_id)
            # The model field is only a compatibility target mirror.  It must
            # agree with the authoritative slot target, but legacy defaults
            # cannot disambiguate two slots sharing that target.
            if slot.model != str(model or ""):
                raise ModelSlotError("conflicting slot_id and model")
            return slot
        if slot_id is not None:
            return self.get(slot_id)
        if model is not None:
            return self.for_model(model)
        return self.get(self.default_slot_id)


def _canonical_slot_data(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {key: raw[key] for key in (
        "slot_id", "label", "selectable", "target", "runtime"
    )}


def slot_digest(raw: Mapping[str, Any]) -> str:
    encoded = json.dumps(_canonical_slot_data(raw), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelSlotError(f"{field} must be a non-empty string")
    return value


def _require_revision(value: Any, field: str) -> str:
    value = _require_text(value, field).lower()
    if len(value) != 40 or any(char not in _HEX40 for char in value):
        raise ModelSlotError(f"{field} must be an immutable 40-character revision")
    return value


def _parse_slot(raw: Any) -> ModelSlot:
    if not isinstance(raw, dict):
        raise ModelSlotError("each slot must be an object")
    slot_id = _require_text(raw.get("slot_id"), "slot_id")
    label = _require_text(raw.get("label"), f"{slot_id}.label")
    if not isinstance(raw.get("selectable"), bool):
        raise ModelSlotError(f"{slot_id}.selectable must be boolean")
    target_raw = raw.get("target")
    if not isinstance(target_raw, dict):
        raise ModelSlotError(f"{slot_id}.target must be an object")
    target = TargetSpec(_require_text(target_raw.get("repo_id"), f"{slot_id}.target.repo_id"),
                        _require_revision(target_raw.get("revision"), f"{slot_id}.target.revision"))
    runtime = raw.get("runtime")
    if not isinstance(runtime, dict):
        raise ModelSlotError(f"{slot_id}.runtime must be an object")
    penalty = runtime.get("repetition_penalty")
    if penalty is not None and (
        type(penalty) not in (int, float) or not 1.0 <= penalty <= 2.0
    ):
        raise ModelSlotError(f"{slot_id}.runtime.repetition_penalty must be a number in 1.0..2.0")
    engine = runtime.get("server_engine", DEFAULT_SERVER_ENGINE)
    if engine not in SERVER_ENGINES:
        raise ModelSlotError(f"{slot_id}.runtime.server_engine is invalid: {engine!r}")
    env_name = runtime.get("server_env")
    if env_name is not None and (not isinstance(env_name, str) or not _ENV_NAME_RE.fullmatch(env_name)):
        raise ModelSlotError(f"{slot_id}.runtime.server_env must be a lowercase env name like 'mlx_vlm07'")
    stray = sorted(key for key in _UNSUPPORTED_RUNTIME_KEYS if key in runtime)
    if stray:
        raise ModelSlotError(f"{slot_id}.runtime.{stray[0]} is not supported by Agent TH")
    # The memory flags are launcher features that need the launcher's native APC.
    flags_ok = runtime.get("apc") == "native"
    step = runtime.get("prefill_step_size")
    if step is not None and (type(step) is not int or not 64 <= step <= 8192 or not flags_ok):
        raise ModelSlotError(f"{slot_id}.runtime.prefill_step_size must be an integer 64..8192 on a native APC slot")
    for memory_flag in ("vision_offload", "block_unused_libs"):
        flag = runtime.get(memory_flag)
        if flag is not None and (type(flag) is not bool or not flags_ok):
            raise ModelSlotError(f"{slot_id}.runtime.{memory_flag} must be a boolean on a native APC slot")
    for bool_key in ("thai_head", "keep_tool_schema_order", "ple_external", "qwen4_unfold_norms"):
        value = runtime.get(bool_key)
        if value is not None and type(value) is not bool:
            raise ModelSlotError(f"{slot_id}.runtime.{bool_key} must be a boolean")
    limit = runtime.get("cache_limit_bytes")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ModelSlotError(f"{slot_id}.runtime.cache_limit_bytes must be a non-negative integer")
    expert_streaming = runtime.get("expert_streaming")
    if expert_streaming is not None and type(expert_streaming) is not bool:
        raise ModelSlotError(f"{slot_id}.runtime.expert_streaming must be a boolean")
    ple_prefetch = runtime.get("ple_prefetch")
    if ple_prefetch is not None:
        # Reads the PLE rows of a token in parallel (scripts/ple_row_prefetch_patch.py): only meaningful with the
        # external PLE store.
        if type(ple_prefetch) is not bool:
            raise ModelSlotError(f"{slot_id}.runtime.ple_prefetch must be a boolean")
        if ple_prefetch and runtime.get("ple_external") is not True:
            raise ModelSlotError(f"{slot_id}.runtime.ple_prefetch requires ple_external=true")
    expert_slots = runtime.get("expert_slots")
    if expert_slots is not None:
        if not expert_streaming:
            raise ModelSlotError(f"{slot_id}.runtime.expert_slots requires expert_streaming=true")
        if type(expert_slots) is not int or not 8 <= expert_slots <= 192:
            raise ModelSlotError(f"{slot_id}.runtime.expert_slots must be an integer 8..192")
    profile = runtime.get("expert_slots_profile")
    if profile is not None:
        # Per-layer pool sizes at the same total RAM. The launcher checks the length against the model's MoE layer
        # count; ``expert_slots`` then names the rounded mean.
        if not expert_streaming:
            raise ModelSlotError(f"{slot_id}.runtime.expert_slots_profile requires expert_streaming=true")
        if (not isinstance(profile, list) or not profile
                or any(type(n) is not int or not 8 <= n <= 512 for n in profile)):
            raise ModelSlotError(f"{slot_id}.runtime.expert_slots_profile must be a non-empty list of integers 8..512")
        if expert_slots is None or expert_slots != round(sum(profile) / len(profile)):
            raise ModelSlotError(f"{slot_id}.runtime.expert_slots must equal the rounded mean of expert_slots_profile")
    active = expert_slots if expert_slots is not None else 32
    idle_slots = runtime.get("expert_idle_slots")
    if idle_slots is not None:
        if not expert_streaming:
            raise ModelSlotError(f"{slot_id}.runtime.expert_idle_slots requires expert_streaming=true")
        if type(idle_slots) is not int or not 8 <= idle_slots <= active:
            raise ModelSlotError(f"{slot_id}.runtime.expert_idle_slots must be an integer 8..expert_slots")
    prefill_slots = runtime.get("expert_prefill_slots")
    if prefill_slots is not None:
        if expert_streaming is not True:
            raise ModelSlotError(f"{slot_id}.runtime.expert_prefill_slots requires expert_streaming=true")
        if type(prefill_slots) is not int or not 8 <= prefill_slots <= active:
            raise ModelSlotError(f"{slot_id}.runtime.expert_prefill_slots must be an integer 8..expert_slots")
    prefill_min = runtime.get("expert_prefill_min_tokens")
    if prefill_min is not None:
        if prefill_slots is None:
            raise ModelSlotError(f"{slot_id}.runtime.expert_prefill_min_tokens requires expert_prefill_slots")
        if type(prefill_min) is not int or not 1024 <= prefill_min <= 262144:
            raise ModelSlotError(f"{slot_id}.runtime.expert_prefill_min_tokens must be an integer 1024..262144")
    idle_s = runtime.get("expert_idle_s")
    if idle_s is not None:
        if idle_slots is None:
            raise ModelSlotError(f"{slot_id}.runtime.expert_idle_s requires expert_idle_slots")
        if type(idle_s) is not int or not 60 <= idle_s <= 86400:
            raise ModelSlotError(f"{slot_id}.runtime.expert_idle_s must be an integer 60..86400 seconds")
    async_eval = runtime.get("expert_async_eval")
    if async_eval is not None and (type(async_eval) is not bool or not expert_streaming):
        raise ModelSlotError(f"{slot_id}.runtime.expert_async_eval must be a boolean on an expert-streaming slot")
    for speed_flag in ("expert_gpu_resolve", "expert_prefill_reuse"):
        flag = runtime.get(speed_flag)
        if flag is not None and (type(flag) is not bool or not expert_streaming):
            raise ModelSlotError(f"{slot_id}.runtime.{speed_flag} must be a boolean on an expert-streaming slot")
    base_disk = runtime.get("apc_base_prefix_disk")
    if base_disk is not None and (type(base_disk) is not bool or not flags_ok):
        raise ModelSlotError(f"{slot_id}.runtime.apc_base_prefix_disk must be a boolean on a native APC slot")
    efforts = runtime.get("reasoning_efforts")
    if efforts is not None and (
        not isinstance(efforts, list) or efforts[:1] != ["off"] or len(efforts) < 2
        or any(effort not in REASONING_EFFORTS for effort in efforts)
        or efforts != sorted(set(efforts), key=REASONING_EFFORTS.index)
    ):
        raise ModelSlotError(
            f"{slot_id}.runtime.reasoning_efforts must start with 'off' and list distinct levels in the order {REASONING_EFFORTS}"
        )
    compact_base = runtime.get("compact_on_base_prefix")
    if compact_base is not None and (type(compact_base) is not bool or runtime.get("apc") != "native"):
        raise ModelSlotError(f"{slot_id}.runtime.compact_on_base_prefix must be a boolean on a native APC slot")
    if runtime.get("apc") == "native":
        if runtime.get("apc_enabled") is not True:
            raise ModelSlotError(
                f"{slot_id} native AR requires runtime.apc_enabled=true"
            )
        entries = runtime.get("apc_exact_cache_entries")
        if entries != 2:
            raise ModelSlotError(
                f"{slot_id} native AR requires runtime.apc_exact_cache_entries=2"
            )
        memory_gb = runtime.get("apc_memory_max_gb")
        if memory_gb is not None and (type(memory_gb) not in (int, float) or memory_gb <= 0):
            raise ModelSlotError(f"{slot_id}.runtime.apc_memory_max_gb must be a positive number")
        template_policy = runtime.get("apc_template_policy")
        if template_policy not in _NATIVE_APC_TEMPLATE_POLICIES:
            raise ModelSlotError(
                f"{slot_id}.runtime.apc_template_policy must be one of "
                f"{sorted(_NATIVE_APC_TEMPLATE_POLICIES)!r}"
            )
    digest = slot_digest(raw)
    return ModelSlot(slot_id, label, raw["selectable"], target, dict(runtime), digest)


def validate_registry(payload: Any) -> ModelSlotRegistry:
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ModelSlotError("model-slot registry must use schema_version=2")
    default = _require_text(payload.get("default_slot_id"), "default_slot_id")
    legacy = payload.get("legacy_model_defaults")
    raw_slots = payload.get("slots")
    if not isinstance(legacy, dict) or not isinstance(raw_slots, list) or not raw_slots:
        raise ModelSlotError("registry requires legacy_model_defaults and slots")
    slots = tuple(_parse_slot(raw) for raw in raw_slots)
    ids = [slot.slot_id for slot in slots]
    if len(ids) != len(set(ids)):
        raise ModelSlotError("slot_id values must be unique")
    by_id = {slot.slot_id: slot for slot in slots}
    if default not in by_id:
        raise ModelSlotError("default_slot_id is unknown")
    pairs: set[tuple[str, str, bool]] = set()
    for slot in slots:
        pair = (slot.target.repo_id, slot.target.revision, slot.expert_streaming)
        if pair in pairs:
            raise ModelSlotError(f"two slots serve the same model the same way: {pair}")
        pairs.add(pair)
    for model, mapped_id in legacy.items():
        _require_text(model, "legacy model")
        if mapped_id not in by_id or by_id[mapped_id].model != model:
            raise ModelSlotError(f"invalid legacy mapping for {model!r}")
    return ModelSlotRegistry(SCHEMA_VERSION, default, dict(legacy), slots)


def load_registry(path: str | os.PathLike[str] | None = None) -> ModelSlotRegistry:
    registry_path = Path(path) if path is not None else REGISTRY_PATH
    try:
        with registry_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelSlotError(f"cannot load model-slot registry: {registry_path}") from exc
    return validate_registry(payload)


def _registry_mtime() -> int | None:
    try:
        return REGISTRY_PATH.stat().st_mtime_ns
    except OSError:
        return None


REGISTRY = load_registry()
DEFAULT_SLOT = REGISTRY.get(REGISTRY.default_slot_id)
_REGISTRY_MTIME = _registry_mtime()
_REGISTRY_LOCK = threading.Lock()


def current_registry() -> ModelSlotRegistry:
    """Current registry; reloaded when model_slots.json changes on disk.

    Long-lived owners (agent_server's watchdog) used to keep the import-time
    registry, so after a runtime edit they relaunched the model server with a
    stale slot digest that the fresh launcher rejected, in a loop. An invalid
    edit keeps the last good registry.
    """
    global REGISTRY, DEFAULT_SLOT, _REGISTRY_MTIME
    mtime = _registry_mtime()
    if mtime == _REGISTRY_MTIME:
        return REGISTRY
    with _REGISTRY_LOCK:
        if mtime != _REGISTRY_MTIME:
            try:
                registry = load_registry()
                default = registry.get(registry.default_slot_id)
            except ModelSlotError:
                return REGISTRY
            REGISTRY, DEFAULT_SLOT, _REGISTRY_MTIME = registry, default, mtime
    return REGISTRY


def get_slot(slot_id: str) -> ModelSlot:
    return current_registry().get(slot_id)


def get_slot_for_model(model: str) -> ModelSlot:
    return current_registry().for_model(model)


def resolve_slot(*, slot_id: str | None = None, model: str | None = None) -> ModelSlot:
    return current_registry().resolve(slot_id=slot_id, model=model)


def _default_hf_cache_root() -> Path:
    configured = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if configured:
        return Path(configured).expanduser()
    configured = os.environ.get("HF_HOME")
    if configured:
        return Path(configured).expanduser() / "hub"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "huggingface" / "hub"


def _repo_cache_dir(cache_root: Path, repo_id: str) -> Path:
    # This is the cache naming contract used by Hugging Face Hub for ordinary
    # model repositories.  The registry still stores repo IDs, never paths.
    return cache_root / f"models--{repo_id.replace('/', '--')}"


def _snapshot_for(
    cache_root: Path, repo_id: str, revision: str, *, role: str, slot_id: str,
) -> Path:
    repo_dir = _repo_cache_dir(cache_root, repo_id)
    snapshot = repo_dir / "snapshots" / revision
    if not snapshot.is_dir():
        raise ModelSlotError(
            f"{role} snapshot missing for {slot_id}: {repo_id}@{revision}"
        )
    main_ref = repo_dir / "refs" / "main"
    # ``hf download --revision <commit>`` may materialize the exact commit
    # snapshot without creating ``refs/main``. The commit-named snapshot is
    # authoritative for an explicitly pinned revision; when a main ref is
    # present, still require it to agree and fail closed on a mismatch.
    if main_ref.exists() or main_ref.is_symlink():
        if not main_ref.is_file():
            raise ModelSlotError(f"{role} main ref unreadable for {slot_id}: {main_ref}")
        try:
            referenced = main_ref.read_text(encoding="utf-8").strip().lower()
        except OSError:
            raise ModelSlotError(f"{role} main ref unreadable for {slot_id}: {main_ref}") from None
        if referenced != revision:
            raise ModelSlotError(
                f"{role} revision is not the pinned main ref for {slot_id}: {referenced!r}"
            )
    incomplete = list(snapshot.rglob("*.incomplete"))
    if incomplete:
        raise ModelSlotError(
            f"{role} snapshot contains incomplete payload: {incomplete[0].name}"
        )
    return snapshot


def _read_json(path: Path, *, role: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise ModelSlotError(f"{role} has invalid JSON: {path}") from None
    if not isinstance(payload, dict):
        raise ModelSlotError(f"{role} must be a JSON object: {path}")
    return payload


def _require_snapshot_file(snapshot: Path, filename: str, *, role: str) -> Path:
    path = snapshot / filename
    if not path.is_file():
        raise ModelSlotError(f"{role} snapshot missing {filename}: {snapshot}")
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        raise ModelSlotError(f"{role} snapshot has an unreadable {filename}: {snapshot}") from None
    if resolved.name.endswith(".incomplete"):
        raise ModelSlotError(f"{role} snapshot points {filename} at incomplete payload")
    return path


def _required_weight_files(snapshot: Path) -> set[str]:
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        try:
            payload = json.loads(index.read_text(encoding="utf-8"))
            weight_map = payload.get("weight_map")
        except (OSError, json.JSONDecodeError, AttributeError):
            raise ModelSlotError(f"invalid weight index: {index}") from None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ModelSlotError(f"weight index has no weight_map: {index}")
        names = {str(name) for name in weight_map.values()}
        if any(
            not name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or not name.endswith(".safetensors")
            for name in names
        ):
            raise ModelSlotError(f"weight index contains an unsafe filename: {index}")
        return names
    weights = {path.name for path in snapshot.glob("*.safetensors")}
    if not weights:
        raise ModelSlotError(f"no safetensors weights in snapshot: {snapshot}")
    return weights


def preflight_target(slot: ModelSlot, *, cache_root: str | os.PathLike[str] | None = None) -> Path:
    """Verify a pinned local target snapshot before lifecycle ownership changes."""
    root = Path(cache_root).expanduser() if cache_root is not None else _default_hf_cache_root()
    snapshot = _snapshot_for(
        root, slot.target.repo_id, slot.target.revision,
        role="target", slot_id=slot.slot_id,
    )
    _require_snapshot_file(snapshot, "config.json", role="target")
    _require_snapshot_file(snapshot, "tokenizer_config.json", role="target")
    _require_snapshot_file(snapshot, "tokenizer.json", role="target")
    required = _required_weight_files(snapshot)
    missing = sorted(name for name in required if not (snapshot / name).is_file())
    if missing:
        raise ModelSlotError(f"target snapshot missing indexed weights: {missing[0]}")
    for name in sorted(required):
        _require_snapshot_file(snapshot, name, role="target")
    _read_json(snapshot / "config.json", role="target config.json")
    return snapshot


def preflight_slot(slot: ModelSlot, *, cache_root: str | os.PathLike[str] | None = None) -> Path:
    """Verify every local artifact required by a slot before lifecycle changes."""
    root = Path(cache_root).expanduser() if cache_root is not None else _default_hf_cache_root()
    target = preflight_target(slot, cache_root=root)
    return target
