"""Slot launch for Agent TH's owned ``mlx_vlm.server`` (ported from Agent MAX VLM's launcher).

``scripts/run_mlx_server_owned.py --slot <id> --slot-digest <digest>`` hands the
launch to ``launch()`` below. One model slot in ``model_slots.json`` is the only
source of truth: this module turns it into mlx-vlm's native settings (drafter,
block size, APC, cache limit) and installs the project patches the slot asks for:

- the APC salt/self-check/disk policy and the Qwen tool-call template policy
  (Agent TH's own fail-closed versions, applied by the caller);
- the DFlash thinking-budget bridge (upstream refuses ``thinking_budget`` with a drafter)
  and the fail-closed drafter gate;
- the Qwen3.5 single-row cache fix and the reasoning-free final tool-call parse;
- memory features: vision tower offload, blocking unused libraries, MLX cache limit;
- SSD Stream (``runtime.expert_streaming``): MoE experts read from SSD into a per-layer
  LRU pool (``qwen4_expert_stream.py``), CPU path only;
- Qwen4 on mlx-vlm 0.8.4: checkpoint key mapping, external PLE tables read from SSD,
  the Thai output-head repair and the tool-schema order fix.

Speculative decoding, its rollback, prefix caching and image requests all run on
mlx-vlm's native path.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import threading
import time
import re
import sys
from pathlib import Path
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPTS_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from model_slots import ModelSlot, ModelSlotError, preflight_draft, preflight_slot, resolve_slot

_DRAFT_ENV_VARS = ("MLX_VLM_DRAFT_MODEL", "MLX_VLM_DRAFT_KIND", "MLX_VLM_DRAFT_BLOCK_SIZE", "APC_MEMORY_MAX_GB")
_LAUNCHER_OPTIONS = {"--slot", "--slot-digest"}
_SPECULATIVE_OPTIONS = {
    "--draft-model", "--draft-kind", "--draft-block-size", "--kv-bits",
    "--kv-group-size", "--quantized-kv-start", "--kv-quant-scheme",
}


class SpeculativeConfigError(ValueError):
    """A configuration error that must be visible at launcher startup."""


@dataclass(frozen=True)
class SpeculativeConfig:
    """The resolved serving route for one slot."""

    enabled: bool
    engine: str
    draft_model: str | None
    draft_kind: str | None
    draft_block_size: int | None
    apc_enabled: bool | None
    apc_exact_cache_entries: int | None
    cache_limit_bytes: int | None
    template_policy: str | None
    prefill_floor_tps: float | None
    source: str
    rollback_mode: str = "native"
    kv_bits: float | None = None
    apc_memory_max_gb: float | None = None
    draft_min_block_size: int | None = None
    vision_offload: bool = False
    block_unused_libs: bool = False
    prefill_step_size: int | None = None


def _option_value(argv: Sequence[str], option: str) -> str | None:
    value = None
    for index, arg in enumerate(argv):
        if arg.startswith(f"{option}="):
            value = arg.split("=", 1)[1]
        elif arg == option and index + 1 < len(argv):
            value = argv[index + 1]
    return value


def _strip_options(argv: Sequence[str], options: set[str]) -> list[str]:
    result: list[str] = []
    skip_value = False
    for arg in argv:
        if skip_value:
            skip_value = False
            continue
        if arg.split("=", 1)[0] in options:
            skip_value = "=" not in arg
            continue
        result.append(arg)
    return result


def _runtime_int(slot: ModelSlot, key: str, *, positive: bool) -> int | None:
    value = slot.runtime.get(key)
    if value is None:
        return None
    if type(value) is not int or value < (1 if positive else 0):
        raise SpeculativeConfigError(f"{slot.slot_id}.runtime.{key} is invalid")
    return value


def _apc_policy(slot: ModelSlot) -> tuple[bool | None, int | None]:
    """Translate the slot's declarative APC policy into mlx-vlm settings."""
    mode = slot.runtime.get("apc")
    if mode == "disabled_until_verified":
        return False, 0
    explicit = slot.runtime.get("apc_enabled")
    if explicit is not None and type(explicit) is not bool:
        raise SpeculativeConfigError(f"{slot.slot_id}.runtime.apc_enabled must be boolean")
    if explicit is False:
        return False, 0
    entries = _runtime_int(slot, "apc_exact_cache_entries", positive=True)
    if mode == "native" and (explicit is not True or entries is None):
        raise SpeculativeConfigError(f"{slot.slot_id} native APC requires apc_enabled and exact entries")
    return explicit, entries


def slot_config(slot: ModelSlot) -> SpeculativeConfig:
    """Resolve one selectable registry slot into native mlx-vlm settings."""
    if slot.server_engine != "mlx_vlm":
        raise SpeculativeConfigError(
            f"{slot.slot_id} is served by engine {slot.server_engine!r}, not by this mlx-vlm launcher"
        )
    apc_enabled, apc_entries = _apc_policy(slot)
    common = dict(
        apc_enabled=apc_enabled,
        apc_exact_cache_entries=apc_entries,
        cache_limit_bytes=_runtime_int(slot, "cache_limit_bytes", positive=False),
        template_policy=slot.runtime.get("apc_template_policy"),
        prefill_floor_tps=slot.runtime.get("prefill_floor_tps"),
        apc_memory_max_gb=slot.runtime.get("apc_memory_max_gb"),
        vision_offload=slot.runtime.get("vision_offload") is True,
        block_unused_libs=slot.runtime.get("block_unused_libs") is True,
        prefill_step_size=_runtime_int(slot, "prefill_step_size", positive=True),
        source=f"slot:{slot.slot_id}",
    )
    if slot.draft is None:
        return SpeculativeConfig(enabled=False, engine="off", draft_model=None, draft_kind=None,
                                 draft_block_size=None, **common)
    if slot.dflash_backend is None:
        raise SpeculativeConfigError(f"{slot.slot_id}: only DFlash drafters are served natively")
    try:
        draft_snapshot = preflight_draft(slot)
    except ModelSlotError as exc:
        raise SpeculativeConfigError(str(exc)) from None
    return SpeculativeConfig(
        enabled=True,
        engine=slot.draft.engine,
        draft_model=str(draft_snapshot),
        # mlx-vlm loads DFlash and DFlash2 drafters under its single "dflash" kind.
        draft_kind="dflash",
        draft_block_size=slot.draft.block_size,
        draft_min_block_size=_runtime_int(slot, "draft_min_block_size", positive=True),
        **common,
    )


def resolve_launch(argv: Sequence[str]) -> tuple[SpeculativeConfig, ModelSlot | None, Path | None, list[str]]:
    """Validate the requested slot and return (config, slot, target snapshot, server argv)."""
    slot_id = _option_value(argv, "--slot")
    digest = _option_value(argv, "--slot-digest")
    model = _option_value(argv, "--model")
    server_argv = _strip_options(_strip_options(argv, _LAUNCHER_OPTIONS), _SPECULATIVE_OPTIONS)
    if slot_id is None:
        if digest is not None:
            raise SpeculativeConfigError("--slot-digest requires --slot")
        off = SpeculativeConfig(enabled=False, engine="off", draft_model=None, draft_kind=None,
                                draft_block_size=None, apc_enabled=None, apc_exact_cache_entries=None,
                                cache_limit_bytes=None, template_policy=None, prefill_floor_tps=None,
                                source="unregistered")
        return off, None, None, server_argv
    try:
        slot = resolve_slot(slot_id=slot_id)
    except ModelSlotError as exc:
        raise SpeculativeConfigError(str(exc)) from None
    if model and model.strip() != slot.model:
        raise SpeculativeConfigError("conflicting slot_id and model target")
    if not slot.selectable:
        raise SpeculativeConfigError(f"model slot is not selectable: {slot.slot_id}")
    if digest is not None and digest != slot.digest:
        raise SpeculativeConfigError("slot digest does not match registry")
    try:
        target_snapshot = preflight_slot(slot)
    except ModelSlotError as exc:
        raise SpeculativeConfigError(str(exc)) from None
    if not model:
        server_argv += ["--model", slot.model]
    return slot_config(slot), slot, target_snapshot, server_argv


def apply_environment(config: SpeculativeConfig) -> None:
    """Make the slot the only source of drafter/APC settings for this process."""
    for name in _DRAFT_ENV_VARS:
        os.environ.pop(name, None)
    if config.enabled:
        os.environ["MLX_VLM_DRAFT_MODEL"] = str(config.draft_model)
        os.environ["MLX_VLM_DRAFT_KIND"] = str(config.draft_kind)
        os.environ["MLX_VLM_DRAFT_BLOCK_SIZE"] = str(config.draft_block_size)
    if config.apc_enabled is not None:
        os.environ["APC_ENABLED"] = "1" if config.apc_enabled else "0"
    if config.apc_exact_cache_entries is not None:
        os.environ["APC_EXACT_CACHE_ENTRIES"] = str(config.apc_exact_cache_entries)
    if config.apc_memory_max_gb is not None:
        os.environ["APC_MEMORY_MAX_GB"] = str(config.apc_memory_max_gb)
    # scripts/ram_limit.py already keeps 4 GiB of the Mac free: mlx-vlm's own reserve on top would refuse a long
    # conversation its snapshot for nothing.
    os.environ["APC_MEMORY_RESERVE_GB"] = "0.5"
    if config.prefill_step_size is not None:
        os.environ["PREFILL_STEP_SIZE"] = str(config.prefill_step_size)  # read by mlx_vlm at generator init
    if config.cache_limit_bytes is not None:
        import mlx.core as mx

        previous = mx.set_cache_limit(config.cache_limit_bytes)
        print(f"endeavor_speculative: mlx_cache_limit bytes={config.cache_limit_bytes} "
              f"previous_bytes={previous}", flush=True)


# transformers pulls these in through optional code paths the MLX server never runs
# (sklearn via generation.candidate_generator, pandas via sklearn, torch via image/video
# helpers). Measured 2026-12-03 on the 9B Uncensored: -364 MB RSS, picture inputs
# bit-identical with and without them. Not for video input (its processor needs torch).
_UNUSED_LIBS = ("sklearn", "pandas", "torch")


def block_unused_libs() -> list[str]:
    """Make the optional libraries unimportable BEFORE mlx_vlm/transformers are imported."""
    already = [name for name in _UNUSED_LIBS if sys.modules.get(name) is not None]
    for name in _UNUSED_LIBS:
        sys.modules.setdefault(name, None)  # find_spec() -> None, import -> ImportError
    print(f"endeavor_unused_libs: blocked={','.join(n for n in _UNUSED_LIBS if n not in already)} "
          f"already_loaded={','.join(already) or '-'}", flush=True)
    return already


def _require(installed: bool, what: str) -> None:
    if not installed:
        raise SpeculativeConfigError(f"{what} could not be installed")


def _install_drafter_gate(min_block_size: int | None = None) -> None:
    """Fail closed when the slot's drafter does not load (upstream falls back to AR).

    ``min_block_size`` becomes the drafter's first and smallest verify width;
    upstream's adaptive depth then moves between it and the slot's ceiling.
    """
    from mlx_vlm.server.generation import ResponseGenerator

    original = getattr(ResponseGenerator._initialize_model, "_endeavor_original",
                       ResponseGenerator._initialize_model)

    def initialize_model(self):
        original(self)
        drafter = getattr(self, "draft_model", None)
        if os.environ.get("MLX_VLM_DRAFT_MODEL") and drafter is None:
            raise RuntimeError("slot drafter failed to load; refusing silent native-AR fallback")
        if drafter is not None and min_block_size is not None:
            drafter.dflash_initial_block_size = min_block_size
            drafter.dflash_min_block_size = min_block_size
            print(f"endeavor_speculative: draft_min_block_size={min_block_size} applied", flush=True)

    initialize_model._endeavor_drafter_gate = True
    initialize_model._endeavor_original = original
    ResponseGenerator._initialize_model = initialize_model


def apply_patches(config: SpeculativeConfig, slot: ModelSlot, target_snapshot: Path) -> None:
    """Install what the slot asks for, after Agent TH's own APC patches (``apply_apc_patches``)."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))   # helpers import each other by bare name (qwen4_thai_head, ...)
    from scripts import qwen35_single_row_cache_patch, ram_limit, tool_call_reasoning_patch

    _require(qwen35_single_row_cache_patch.apply(), "Qwen3.5 single-row zero-copy BatchKVCache patch")
    # Final tool-call parse reads the answer only, like the streamed one.
    _require(tool_call_reasoning_patch.apply(), "reasoning-free final tool-call parse")
    if "qwen4" in slot.target.repo_id.lower():
        from scripts import qwen4_qsa_zero_copy_patch

        _require(qwen4_qsa_zero_copy_patch.apply(), "Qwen4 zero-copy sparse attention decode")
    if config.enabled:
        from scripts import speculative_thinking_budget

        _require(speculative_thinking_budget.apply(), "DFlash thinking-budget bridge")
        _install_drafter_gate(config.draft_min_block_size)
        if "qwen4" in slot.target.repo_id.lower():
            _require(install_qwen4_speculative_capture(), "Qwen4 speculative layer-capture fix")
            if slot.draft is not None and slot.draft.engine == "mlx_vlm_dflash2":
                _require(install_dflash2_causal_blocks(), "DFlash2 causal draft blocks")
    if config.vision_offload:
        from scripts import vision_offload_patch

        _require(vision_offload_patch.install(key=f"{slot.target.repo_id}@{slot.target.revision}"),
                 "vision tower offload")
    runtime = slot.runtime
    if runtime.get("expert_streaming"):
        _install_expert_streaming_patch(
            int(runtime.get("expert_slots", 64)),
            idle_slots=runtime.get("expert_idle_slots"),
            idle_s=float(runtime.get("expert_idle_s", 1800)),
            async_decode=runtime.get("expert_async_eval") is not False,
            slot_profile=runtime.get("expert_slots_profile"),
            prefill_slots=runtime.get("expert_prefill_slots"),
            prefill_min_tokens=int(runtime.get("expert_prefill_min_tokens", 8192)),
            ple_external=bool(runtime.get("ple_external")),
            guard=FullLoadGuard().start(),
        )
    if runtime.get("ple_external"):
        # Parallel pread of the PLE rows of each decoded token (lossless). Slot flag ``ple_prefetch``; the env var
        # overrides it: ENDEAVOR_PLE_PREFETCH=0 off, =1 on, =measure only times the original read.
        ple_mode = os.environ.get("ENDEAVOR_PLE_PREFETCH", "").strip().lower()
        if ple_mode not in ("0", "1", "measure"):
            ple_mode = "1" if runtime.get("ple_prefetch") is True else "0"
        if ple_mode != "0":
            from scripts import ple_row_prefetch_patch

            _require(ple_row_prefetch_patch.apply(prefetch=ple_mode == "1"), "PLE row prefetch")
    if runtime.get("keep_tool_schema_order"):
        _require(install_keep_tool_schema_order(), "tool schema order kept as sent")
    if runtime.get("qwen4_unfold_norms") is True:
        _require(install_qwen4_key_mapping(force_unfold_norms=True), "Qwen4 folded-norm unfold")
    if runtime.get("thai_head") or (runtime.get("ple_external") and not runtime.get("expert_streaming")):
        _install_qwen4_load_patch(
            ple_external=bool(runtime.get("ple_external")) and not runtime.get("expert_streaming"),
            thai_head=bool(runtime.get("thai_head")),
        )
    ram_limit.apply()   # last: it wraps the prompt cache's admission check as the patches above left it


def _pad_external_ple_rows(ple_storage) -> None:
    """The model sizes its PLE table up to a multiple of ``make_ngram_vocab_size_divisible_by`` (512 in this config),
    while this checkpoint's 16 head tables add up to the real total only (160,003,086 vs 160,003,584 rows; the per-head
    sizes are identical to the model's). The extra rows are
    padding after the last head that no lookup indexes (ids are ``offset + hash % head_size``), so the reader reports
    the padded count the model checks for; a read inside the padding still fails (no shard owns it)."""
    reader = ple_storage.QuantizedMMapNGramEmbedding
    if getattr(reader.__init__, "_endeavor_pad_rows", False):
        return
    original = reader.__init__

    def padded_init(self, manifest_path, *args, **kwargs):
        original(self, manifest_path, *args, **kwargs)
        try:
            text = json.loads((Path(manifest_path).parent / "config.json").read_text())["text_config"]
            divisor = int(text.get("make_ngram_vocab_size_divisible_by", 128))
        except (OSError, KeyError, ValueError):
            return
        self.padding_rows = -self.row_count % divisor
        self.row_count += self.padding_rows

    padded_init._endeavor_pad_rows = True
    reader.__init__ = padded_init


def _ple_shard_index(prefix: str) -> int:
    tail = prefix.rsplit(".", 1)[1]
    if tail.startswith("shard_"):
        tail = tail[len("shard_"):]
    return int(tail)


def _build_shard_prefixed_ple_manifest(ple_storage, model_path, output_path, *, cache_rows=0):
    """Same manifest format as upstream ``build_quantized_ple_manifest``, but accepts ``shard_<N>`` shard names
    (used by TensorFold's 3-bit oQ3 checkpoint) in addition to numeric suffixes."""
    import struct

    model_path = Path(model_path).resolve()
    output_path = Path(output_path).resolve()
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    config = json.loads((model_path / "config.json").read_text())
    weight_map = index["weight_map"]
    prefixes = {key.rsplit(".", 1)[0] for key in weight_map if ple_storage.PLE_MARKER in key}
    if not prefixes:
        raise ValueError("checkpoint contains no Qwen4-Exp PLE shards")

    headers = {}

    def tensor_descriptor(key):
        file_name = weight_map[key]
        if file_name not in headers:
            with (model_path / file_name).open("rb") as stream:
                header_size = struct.unpack("<Q", stream.read(8))[0]
                headers[file_name] = (
                    8 + header_size,
                    json.loads(stream.read(header_size)),
                )
        payload_start, header = headers[file_name]
        info = header[key]
        return {
            "file": file_name,
            "offset": payload_start + int(info["data_offsets"][0]),
            "dtype": info["dtype"],
            "shape": info["shape"],
        }

    shards = []
    row_start = 0
    manifest_quantization = None
    tensor_layout = None
    ordered_prefixes = sorted(prefixes, key=_ple_shard_index)
    for prefix in ordered_prefixes:
        quantization = config.get("quantization_config") or config.get("quantization", {})
        params = quantization.get(prefix, quantization)
        current_quantization = {key: params.get(key) for key in ("bits", "group_size", "mode")}
        current_layout = ple_storage._quantization_layout(current_quantization)
        if manifest_quantization is None:
            manifest_quantization = current_quantization
            tensor_layout = current_layout
        elif current_quantization != manifest_quantization:
            raise ValueError("all PLE shards must use the same quantization")
        tensors = {name: tensor_descriptor(f"{prefix}.{name}") for name, _dtype in tensor_layout}
        if any(tensors[name]["dtype"] != dtype for name, dtype in tensor_layout):
            raise ValueError(f"PLE tensor {prefix!r} has an invalid dtype layout")
        weight = tensors["weight"]
        bits = int(current_quantization["bits"])
        group_size = int(current_quantization["group_size"])
        alignment = ple_storage._row_alignment(current_quantization)
        if len(weight["shape"]) != 2 or int(weight["shape"][1]) * 32 % (bits * alignment):
            raise ValueError(
                f"PLE tensor {prefix!r} has an invalid shape layout: "
                f"expected 2D weights with row_width divisible by {alignment}"
            )
        row_count = int(weight["shape"][0])
        row_width = int(weight["shape"][1]) * 32 // bits
        groups = row_width // group_size
        if any(tensors[name]["shape"] != [row_count, groups] for name, _dtype in tensor_layout if name != "weight"):
            raise ValueError(f"PLE tensor {prefix!r} has an invalid shape layout")
        shards.append({"row_start": row_start, "row_count": row_count, **tensors})
        row_start += row_count
    packed_words = int(shards[0]["weight"]["shape"][1])
    manifest = {
        "version": ple_storage.QuantizedMMapNGramEmbedding.MANIFEST_VERSION,
        "source_root": os.path.relpath(model_path, output_path.parent),
        "layout": "safetensors_ranges",
        "row_width": packed_words * 32 // int(manifest_quantization["bits"]),
        "row_count": row_start,
        "quantization": manifest_quantization,
        "cache_rows": int(cache_rows),
        "shards": shards,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def external_ple_view(snapshot: Path) -> Path:
    """Hard-linked copy of ``snapshot`` whose quantized PLE tables are read row by row from SSD (mlx-vlm 0.8
    ``qwen4_exp`` ``ple_storage``): upstream only offloads float PLE, so a quantized checkpoint would otherwise
    load ~30 GiB of tables into RAM. Built once beside the HF ``snapshots/`` dir (0 extra disk); the snapshot
    itself is never changed. ``EXTERNAL_PLE.json`` is written last, so a view without it is rebuilt."""
    import shutil

    from mlx_vlm.models.qwen4_exp import ple_storage
    from mlx_vlm.models.qwen4_exp.ple_storage import prepare_external_ple_model

    # The mlx-community Qwen4 4-bit checkpoint quantizes its PLE tables 4-bit / group 64 (affine); upstream lists only
    # group 32. The reader takes the group size from the manifest, so registering the layout is enough (checked against
    # mx.dequantize).
    ple_storage._QUANTIZATION_LAYOUTS.setdefault((4, 64, "affine"), ple_storage._AFFINE_TENSORS)
    _pad_external_ple_rows(ple_storage)
    snapshot = Path(snapshot).resolve()
    view = snapshot.parent.parent / "endeavor_external_ple" / snapshot.name
    if (view / "EXTERNAL_PLE.json").is_file():
        return view
    if view.exists():
        shutil.rmtree(view)
    # Qwen3.8 checkpoints name the tables ``...ngram_embedding.shards.N.*``; the mlx-community Qwen4 4-bit one writes
    # ``...ngram_embedding.N.*`` and TensorFold's 3-bit oQ3 writes ``...ngram_embedding.shard_N.*`` (same tensors and
    # layout). Widen the upstream marker (and shard-index parser when ``shard_N`` is present) for that call only.
    keys = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    original_marker = ple_storage.PLE_MARKER
    original_builder = ple_storage.build_quantized_ple_manifest
    if not any(original_marker in key for key in keys):
        ple_storage.PLE_MARKER = ".ple.ple_embedding.ngram_embedding."
    if any(".ple.ple_embedding.ngram_embedding.shard_" in key for key in keys):
        ple_storage.build_quantized_ple_manifest = (
            lambda model_path, output_path, *, cache_rows=0: _build_shard_prefixed_ple_manifest(
                ple_storage, model_path, output_path, cache_rows=cache_rows
            )
        )
    try:
        prepare_external_ple_model(snapshot, view, cache_rows=0)
    except BaseException:
        shutil.rmtree(view, ignore_errors=True)
        raise
    finally:
        ple_storage.PLE_MARKER = original_marker
        ple_storage.build_quantized_ple_manifest = original_builder
    return view


FULL_LOAD_GUARD_BYTES = 24 * 2**30
FULL_LOAD_GUARD_EXIT = 3


class FullLoadGuard:
    """Fail closed if an expert-streaming slot starts loading the whole model into RAM.

    Streaming hangs on the ``load_model`` wrapper below. If a future mlx-vlm loads weights by another
    path, nothing installs the expert pool and ~100 GiB of experts would page in (swap storm, frozen Mac).
    Until streaming reports installed, MLX active memory must stay under ``limit_bytes`` (the lazy model
    is near 0 before install); past it the process exits with ``FULL_LOAD_GUARD_EXIT``. After install the
    experts are pool-backed, so the guard stops: KV cache and APC growth are not its business."""

    def __init__(self, limit_bytes: int = FULL_LOAD_GUARD_BYTES, *, active_bytes=None, exit_fn=None,
                 interval_s: float = 0.5):
        import threading

        self.limit_bytes = int(limit_bytes)
        self.installed = threading.Event()
        self.interval_s = interval_s
        self._active_bytes = active_bytes
        self._exit = exit_fn or os._exit

    def _active(self) -> int:
        if self._active_bytes is not None:
            return int(self._active_bytes())
        import mlx.core as mx

        return int(mx.get_active_memory())

    def check(self) -> bool:
        """True while safe; on a breach prints the reason and calls the exit function."""
        if self.installed.is_set():
            return True
        active = self._active()
        if active <= self.limit_bytes:
            return True
        print(
            f"endeavor_full_load_guard: {active / 2**30:.1f} GiB loaded before expert streaming was installed "
            f"(limit {self.limit_bytes / 2**30:.1f} GiB); refusing a full-model load and stopping this server",
            flush=True,
        )
        self._exit(FULL_LOAD_GUARD_EXIT)
        return False

    def start(self) -> "FullLoadGuard":
        import threading

        def watch():
            while not self.installed.is_set() and self.check():
                self.installed.wait(self.interval_s)

        threading.Thread(target=watch, name="endeavor-full-load-guard", daemon=True).start()
        return self


def install_dflash2_causal_blocks() -> bool:
    """Accept a DFlash2 drafter whose config says ``is_causal: true`` (mlx-vlm 0.8.4's validator refuses it).

    ``DFlashAttention`` reads ``config.is_causal`` and masks the draft block causally when it is true; only
    ``DFlash2Config.validate`` rejects it ("causal draft blocks are not currently supported"). The exalandru/Inco
    Qwen4 checkpoint declares ``is_causal: true`` while the Qwen3.8 27B one declares false, so the flag is kept as
    the checkpoint states it and only that one check is skipped."""
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config

    if getattr(DFlash2Config.validate, "_endeavor_causal_ok", False):
        return True
    original = DFlash2Config.validate

    def validate(self):
        causal, self.is_causal = self.is_causal, False
        try:
            original(self)
        finally:
            self.is_causal = causal

    validate._endeavor_causal_ok = True
    DFlash2Config.validate = validate
    print("endeavor_dflash2: causal draft blocks allowed", flush=True)
    return True


def install_qwen4_speculative_capture() -> bool:
    """Make DFlash/DFlash2 work on Qwen4 (mlx-vlm 0.8.4 ships the Qwen4 speculative verifier for MTP only).

    Two gaps, both closed here without touching site-packages:

    1. The one-token last prompt step goes through ``_batch_invariant_decode``, which ignores ``capture_layer_ids`` and
       returns the 4-stream pre-mixer state ([1, 1, 4 * hidden]); ``SpeculativePrefill.finish`` then fails to
       concatenate it with the (T, hidden) chunks and the request returns 500. While a call asks for layer captures that
       fast path is off for that call.
    2. ``speculative_verify=True`` with ``capture_layer_ids`` goes to the Qwen3.5 exact verifier, which reads
       ``layer.input_layernorm`` (Qwen4 layers have hyper-connections instead). It is replaced by Qwen4's own
       batch-invariant forward plus a capture of the mixed hidden state after each requested layer, under the standard
       cache transaction (``start_speculative_cache``: GDN layers keep their per-step states, the append-only caches
       are trimmed on commit), so rejected draft tokens roll back exactly like the MTP path does."""
    import mlx.core as mx
    from mlx_vlm.models.base import LanguageModelOutput
    from mlx_vlm.models.qwen4_exp import language as q4
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    cls = q4.LanguageModel
    if getattr(cls.__call__, "_endeavor_capture_fix", False):
        return True
    original_call = cls.__call__
    original_supports = cls._supports_batch_invariant_decode
    state = {"capture": False}

    class CapturingVerifier(type(q4._QWEN4_BATCH_INVARIANT_FORWARD)):
        def capture_model(self, model, inputs, cache, position_ids, capture_ids, sink):
            hidden = model.embed_tokens(inputs)
            hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
            fa_mask = q4._create_qwen3_5_attention_mask(hidden, cache[model.fa_idx])
            ssm_mask = q4._create_qwen3_5_ssm_mask(hidden, cache[model.ssm_idx])
            wanted = set(capture_ids)
            for index, (layer, layer_cache) in enumerate(zip(model.layers, cache)):
                hidden = self._layer(layer, hidden, inputs, ssm_mask if layer.is_linear else fa_mask,
                                     layer_cache, position_ids)
                mx.async_eval(hidden)
                if index in wanted:
                    sink.append(self._hyper_connection(model.hyper_connection_mixer, hidden))
            return hidden

    verifier = CapturingVerifier()

    def verify_with_capture(self, inputs, cache, capture_ids):
        batch, length = inputs.shape
        mx.async_eval([entry.state for entry in cache])  # lazy prefix-cache writes first (as the MTP verifier does)
        cache_offset = getattr(cache[self.model.fa_idx], "offset", 0)
        if isinstance(cache_offset, mx.array) and cache_offset.ndim > 0:
            offsets = cache_offset[:batch].astype(mx.int64)
        else:
            offsets = mx.full((batch,), int(cache_offset), dtype=mx.int64)
        if self._rope_deltas is not None:
            offsets = offsets + self._rope_deltas[:batch].reshape(-1).astype(mx.int64)
        position_ids = offsets[:, None] + mx.arange(length, dtype=mx.int64)[None]
        if self._position_ids is not None and self._position_ids.ndim == 3:
            position_ids = mx.broadcast_to(position_ids[None], (3, batch, length))
        transaction = start_speculative_cache(cache, length)
        try:
            sink: list = []
            hidden = verifier.capture_model(self.model, inputs, cache, position_ids, capture_ids, sink)
            logits = self.speculative_logits_from_hidden(hidden)  # mixes the 4 streams, then the (Thai-head) lm_head
            return LanguageModelOutput(logits=logits, hidden_states=sink, gdn_states=transaction, shared_kv_states={})
        except BaseException:
            transaction.abort()
            raise

    def supports(self):
        return (not state["capture"]) and original_supports(self)

    def call(self, *args, **kwargs):
        capture = kwargs.get("capture_layer_ids")
        if not capture:
            return original_call(self, *args, **kwargs)
        if kwargs.get("speculative_verify"):
            inputs = args[0] if args else kwargs["inputs"]
            return verify_with_capture(self, inputs, kwargs["cache"], list(capture))
        state["capture"] = True
        try:
            return original_call(self, *args, **kwargs)
        finally:
            state["capture"] = False

    call._endeavor_capture_fix = True
    cls._supports_batch_invariant_decode = supports
    cls.__call__ = call
    print("endeavor_qwen4_speculative: DFlash capture + verify installed", flush=True)
    return True


def _is_qwen4_checkpoint(snapshot: Path) -> bool:
    """True when ``snapshot/config.json`` names a Qwen4 model (a drafter or any other checkpoint is left alone)."""
    try:
        cfg = json.loads((snapshot / "config.json").read_text())
    except (OSError, ValueError):
        return True  # unreadable: keep the old behaviour (the target path always has a config)
    if str(cfg.get("model_type") or "").endswith("_mtp"):
        return False  # an MTP head copies the target's text_config (model_type qwen4_moe_text) but is not the target
    kinds = [cfg.get("model_type"), (cfg.get("text_config") or {}).get("model_type")]
    return any(isinstance(k, str) and k.startswith("qwen4") for k in kinds)


def _install_qwen4_load_patch(*, ple_external: bool, thai_head: bool) -> None:
    """Qwen4 on mlx-vlm without expert streaming (Low RAM: experts resident, PLE tables on SSD, Thai repair).

    Wraps ``mlx_vlm.utils.load_model`` (outside any expert-streaming wrapper, which keeps doing its own external PLE):
    ``ple_external`` loads from the hard-linked view whose quantized n-gram PLE tables are read row by row from SSD
    (~10.7 GiB not resident); ``thai_head`` wraps ``lm_head`` with the rank-3 repair that removes stray Chinese/foreign
    script from Thai answers (``qwen4_thai_head.py``, measured 17/20 leaky answers -> 0/20 on the mlx-lm launcher)."""
    import mlx_vlm.utils as vlm_utils

    previous = vlm_utils.load_model
    if getattr(previous, "_endeavor_qwen4_load", False):
        return
    install_qwen4_linear_patch_embed()
    install_qwen4_key_mapping()

    def patched_load_model(model_path, lazy=False, **kwargs):
        # mlx-vlm calls this for the speculative drafter too (DFlash2 checkpoint, model_type qwen3): only the Qwen4
        # target gets the SSD-backed PLE view and the Thai head.
        if not _is_qwen4_checkpoint(Path(model_path)):
            return previous(model_path, lazy=lazy, **kwargs)
        if ple_external:
            model_path = external_ple_view(Path(model_path))
            print(f"endeavor_external_ple: loading weights from {model_path}", flush=True)
        model = previous(model_path, lazy=lazy, **kwargs)
        if thai_head:
            _install_thai_head(model)
        return model

    patched_load_model._endeavor_qwen4_load = True
    vlm_utils.load_model = patched_load_model


# Norms the mlx-lm converter holds as ``1 + w`` (mlx_lm qwen4_exp checkpoint._FOLD_ONE); mlx-vlm applies ``1 + w``
# itself, so those checkpoints must be unfolded or every one of these norms is off by one (garbage output).
_QWEN4_FOLDED_NORMS = (
    "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
    "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
)


def qwen4_unfold_norms(weights: dict) -> dict:
    return {key: (value - 1.0 if key.endswith(_QWEN4_FOLDED_NORMS) else value) for key, value in weights.items()}


def install_keep_tool_schema_order() -> bool:
    """Render tool schemas in the order the client sent them.

    mlx-vlm sorts every tool schema's keys alphabetically before the chat template (so equivalent schemas share one APC
    prefix). That moves ``"description"`` ahead of ``"name"`` and drops the ``"type": "function"`` lead the model was trained
    on; Qwen4 then invented an ``awake`` action ("register") on 3/3 tries where the unsorted layout passed 3/3. Our
    client sends one fixed schema order, so nothing is lost for the cache. The single call site looks the function up by
    name at call time."""
    from mlx_vlm import prompt_utils

    current = getattr(prompt_utils, "_sort_tool_schema_keys", None)
    if not callable(current):
        return False
    if getattr(current, "_endeavor_keep_order", False):
        return True

    def keep_order(value):
        return value

    keep_order._endeavor_keep_order = True
    keep_order._endeavor_original = current
    prompt_utils._sort_tool_schema_keys = keep_order
    return True


def qwen4_text_style_keys(weights: dict) -> dict:
    """Map mlx-lm style names to the multimodal names mlx-vlm's sanitize expects.

    The mlx-community Qwen4 4-bit checkpoint is named ``model.layers.N…`` / ``model.embed_tokens`` /
    ``model.hyper_connection_mixer`` / ``model.vision_tower.…`` / ``lm_head``; mlx-vlm remaps ``model.*`` only for a
    config without ``text_config`` (this one has it), so it would reject all 2,553 parameters. ``model.X`` becomes
    ``model.language_model.X`` and ``model.vision_tower`` becomes ``model.visual``; upstream ``sanitize_key`` then does
    the rest (``lm_head`` already maps). Checkpoints already in the multimodal naming are returned unchanged."""
    if not any(key.startswith("model.layers.") for key in weights):
        return weights
    mapped = {}
    for key, value in weights.items():
        if key.startswith("model.vision_tower."):
            key = "model.visual." + key[len("model.vision_tower."):]
        elif key.startswith("model.") and not key.startswith(("model.language_model.", "model.visual.")):
            key = "model.language_model." + key[len("model."):]
        mapped[key] = value
    if len(mapped) != len(weights):
        raise SpeculativeConfigError("Qwen4 key mapping collided two checkpoint tensors")
    return mapped


_HC_DOWN = re.compile(r"^(?P<prefix>.*\.(?:attn|mlp)_hyper_connection)\.input_mix_weight_down\.(?P<part>weight|scales|biases)$")


def qwen4_split_block_inject(weights: dict, lowrank: int, hc_count: int) -> dict:
    """The mlx-lm layout fuses each layer hyper-connection's ``block_inject_weight`` (hc_count rows) after the
    ``hc_lowrank`` rows of ``input_mix_weight_down`` (``[down; inject]``, 256+4=260 rows); mlx-vlm keeps them as two
    Linears. Rows are independent output channels, so the 4-bit weight, scales and biases split by rows exactly (no
    requantization). The final ``hyper_connection_mixer`` has no inject and is not touched."""
    out = {}
    for key, value in weights.items():
        match = _HC_DOWN.match(key)
        if match is None or getattr(value, "ndim", 0) != 2 or value.shape[0] != lowrank + hc_count:
            out[key] = value
            continue
        out[key] = value[:lowrank]
        out[f"{match['prefix']}.block_inject_weight.{match['part']}"] = value[lowrank:]
    return out


_QWEN4_PLE_CONSTANTS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")


def install_qwen4_key_mapping(*, force_unfold_norms: bool = False) -> bool:
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    original = Model.sanitize
    if getattr(original, "_endeavor_qwen4_keys", False):
        if force_unfold_norms:
            original._endeavor_force_unfold_norms = True
        return True

    def sanitize(self, weights):
        text = getattr(self.config, "text_config", self.config)
        mlx_lm_layout = any(key.startswith("model.layers.") for key in weights)
        weights = qwen4_split_block_inject(qwen4_text_style_keys(weights), int(text.hc_lowrank), int(text.hc_count))
        if mlx_lm_layout or getattr(sanitize, "_endeavor_force_unfold_norms", False):
            weights = qwen4_unfold_norms(weights)
        sanitized = original(self, weights)
        # The n-gram hash constants are derived, not trained: the mlx-lm layout omits them, mlx-vlm's loader insists on
        # them. The model computed them in __init__ from the same config (seed 1234, vocab 248,320; multipliers equal to
        # the mlx-lm side), so hand those back.
        for index, layer in enumerate(self.language_model.layers):
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            for name in _QWEN4_PLE_CONSTANTS:
                key = f"language_model.model.layers.{index}.ple.ple_embedding.{name}"
                if key not in sanitized:
                    sanitized[key] = getattr(ple.ple_embedding, name)
        return sanitized

    sanitize._endeavor_qwen4_keys = True
    sanitize._endeavor_force_unfold_norms = force_unfold_norms
    Model.sanitize = sanitize
    return True


def install_qwen4_linear_patch_embed() -> bool:
    """mlx-community's Qwen4 checkpoint stores the vision ``patch_embed.proj.weight`` as the flattened linear
    ``[out, C*T*H*W]`` (the mlx-lm layout); mlx-vlm's Conv3d wants MLX ``[out, T, H, W, C]``. The model's own forward
    flattens that conv weight in (C, T, H, W) order, so reshape and transpose back (a 2-D weight only; anything else
    goes to the upstream sanitize unchanged)."""
    from mlx_vlm.models.qwen4_exp.vision import VisionModel

    original = VisionModel.sanitize
    if getattr(original, "_endeavor_linear_patch_embed", False):
        return True

    def sanitize(self, weights):
        cfg = self.config
        channels, temporal, patch = cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size
        fixed = {}
        for key, value in weights.items():
            if "patch_embed.proj.weight" in key and getattr(value, "ndim", 0) == 2:
                if value.shape[1] != channels * temporal * patch * patch:
                    raise SpeculativeConfigError(
                        f"vision patch_embed weight {tuple(value.shape)} does not match C*T*H*W="
                        f"{channels * temporal * patch * patch}"
                    )
                value = value.reshape(value.shape[0], channels, temporal, patch, patch).transpose(0, 2, 3, 4, 1)
            fixed[key] = value
        return original(self, fixed)

    sanitize._endeavor_linear_patch_embed = True
    VisionModel.sanitize = sanitize
    return True


def _install_thai_head(model) -> None:
    import qwen4_thai_head as th

    language = getattr(model, "language_model", model)
    A, B, meta = th.load_artifact()
    vocab = int(language.lm_head.weight.shape[0])
    if B.shape[0] != vocab:
        raise SpeculativeConfigError(f"thai_head artifact has {B.shape[0]} rows but lm_head has {vocab}: rebuild it")
    language.lm_head = th.make_head(language.lm_head, A, B)
    print(f"endeavor_qwen4: thai_head {meta['version']} installed (rank 3, vocab {vocab})", flush=True)


def _start_expert_stats_printer(handle) -> None:
    """Opt-in observability: ``ENDEAVOR_EXPERT_STATS_S=<seconds>`` logs the expert pool's hit rate and SSD bytes read."""
    try:
        every = float(os.environ.get("ENDEAVOR_EXPERT_STATS_S", "0") or 0)
    except ValueError:
        return
    if every <= 0:
        return

    def loop():
        last = (0, 0, 0)
        while True:
            time.sleep(every)
            st = handle.stats()
            cur = (st["hits"], st["misses"], st["bytes_read"])
            dh, dm, db = (cur[i] - last[i] for i in range(3))
            last = cur
            if dh + dm:
                print(f"endeavor_expert_stream: stats window hit_rate={dh / (dh + dm):.3f} misses={dm} "
                      f"ssd_read={db / 2**30:.2f}GiB slots={st['current_slots']}", flush=True)

    threading.Thread(target=loop, name="expert-stream-stats", daemon=True).start()


def _install_expert_streaming_patch(slots: int, *, idle_slots: int | None = None, idle_s: float = 1800.0,
                                    ple_external: bool = False, guard: "FullLoadGuard | None" = None,
                                    async_decode: bool = True, slot_profile: list[int] | None = None,
                                    prefill_slots: int | None = None, prefill_min_tokens: int = 8192) -> None:
    """Wrap ``mlx_vlm.utils.load_model`` so MoE experts (and, with ``ple_external``, quantized PLE tables) stream
    from SSD instead of loading into RAM. ``guard`` (started by the caller) is released once streaming is in."""
    import mlx.core as mx
    import mlx_vlm.utils as vlm_utils
    from scripts import qwen4_expert_stream as qes, ram_limit

    original = getattr(vlm_utils.load_model, "_endeavor_expert_stream_original", vlm_utils.load_model)

    def patched_load_model(model_path, lazy=False, **kwargs):
        if ple_external:
            model_path = external_ple_view(Path(model_path))
            print(f"endeavor_external_ple: loading weights from {model_path}", flush=True)
        model = original(model_path, lazy=True, **kwargs)
        handle = qes.install_expert_streaming(model, Path(model_path), slots=slots, idle_slots=idle_slots, idle_s=idle_s,
                                           async_decode=async_decode, slot_profile=slot_profile,
                                           prefill_slots=prefill_slots, prefill_min_tokens=prefill_min_tokens)
        if guard is not None:
            guard.check()        # still lazy here: anything big already means a bypassed path
            guard.installed.set()
        _start_expert_stats_printer(handle)
        ram_limit.watch_engine(handle.state)
        if not lazy:
            mx.eval(model.parameters())
        print(
            f"endeavor_expert_stream: installed slots={handle.slots} "
            f"pool={handle.pool_bytes / 2**30:.2f}GiB native={handle.native} "
            f"active={mx.get_active_memory() / 2**30:.2f}GiB",
            flush=True,
        )
        return model

    patched_load_model._endeavor_expert_stream_original = original
    vlm_utils.load_model = patched_load_model


_MIN_OPEN_FILES = 8192


def raise_open_file_limit(minimum: int = _MIN_OPEN_FILES) -> int:
    """Lift the soft RLIMIT_NOFILE to ``minimum`` (never above the hard limit); returns the soft limit now in force.

    A server started by launchd or by the app gets macOS's default soft limit of 256. The SSD expert streamer (one
    handle per weight shard plus I/O worker threads) can go past it, and every request then dies with
    "OSError: Too many open files". A shell has a much larger limit, so this only shows outside a terminal."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = minimum if hard == resource.RLIM_INFINITY else min(minimum, hard)
        if soft == resource.RLIM_INFINITY or soft >= want:
            return soft
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        return want
    except Exception as exc:   # a lower limit is a degraded start, not a reason to refuse to serve
        print(f"endeavor_speculative: could not raise the open-file limit ({type(exc).__name__})", file=sys.stderr, flush=True)
        return -1


def launch(argv: list[str], *, apply_apc_patches, install_owner_model_gate) -> None:
    """Serve the slot named by ``--slot``: resolve it, set the process environment, patch mlx-vlm, run the server.

    ``apply_apc_patches(policy, target_snapshot, apc_enabled)`` and ``install_owner_model_gate(model)`` come from
    ``run_mlx_server_owned.py`` so the slot path and the plain path share Agent TH's fail-closed APC seams."""
    config, slot, target_snapshot, server_argv = resolve_launch(argv[1:])
    if slot is None or target_snapshot is None:
        raise SpeculativeConfigError("--slot is required for a slot launch")
    if config.prefill_step_size is not None:
        # The server CLI writes PREFILL_STEP_SIZE from this option (default 2048) AFTER our environment is set,
        # so an env-only setting would be silently overridden.
        server_argv = _strip_options(server_argv, {"--prefill-step-size"}) + [
            "--prefill-step-size", str(config.prefill_step_size)]
    argv[:] = [argv[0], *server_argv]
    sys.argv[:] = argv
    apply_environment(config)
    if config.block_unused_libs:
        block_unused_libs()   # before mlx_vlm (and transformers) are imported

    from scripts import apc_disk_policy

    # Conversation-derived APC snapshots stay in memory: switch the SSD tier off before mlx_vlm reads it.
    apc_disk_policy.apply()
    owner_model = _option_value(server_argv, "--model") or slot.model
    install_owner_model_gate(owner_model)
    apply_apc_patches(config.template_policy, target_snapshot, bool(config.apc_enabled))
    apply_patches(config, slot, target_snapshot)
    print(
        f"endeavor_speculative: slot={slot.slot_id} engine={config.engine} enabled={str(config.enabled).lower()} "
        f"target={owner_model} draft_kind={config.draft_kind} draft_block_size={config.draft_block_size} "
        f"draft_min_block_size={config.draft_min_block_size} apc_enabled={config.apc_enabled} "
        f"apc_exact_cache_entries={config.apc_exact_cache_entries} apc_memory_max_gb={config.apc_memory_max_gb} "
        f"prefill_step_size={config.prefill_step_size} vision_offload={str(config.vision_offload).lower()} "
        f"block_unused_libs={str(config.block_unused_libs).lower()} "
        f"expert_streaming={str(bool(slot.runtime.get('expert_streaming'))).lower()} "
        f"template_policy={config.template_policy}",
        flush=True,
    )

    from mlx_vlm.server import main as server_main

    server_main()
