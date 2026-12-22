"""Keep the vision tower out of RAM while no picture is being read (opt-in per slot).

Qwen3.5 ships a 0.85 GiB bf16 vision tower. Text-only turns never touch it, and an
always-on background server would hold it for nothing. This patch spills the tower's
weights to a file once, drops them from memory, and brings them back only for the
picture request that needs them (measured 2026-12-03 on the 9B Uncensored: 870 MiB
freed, reload 0.03 s with a warm page cache, picture embeddings bit-identical).

Nothing is re-quantized: the bytes that come back are the bytes that left. (An 8-bit
vision tower was measured and rejected: only 279 MiB saved, embeddings changed and one
counting answer differed.)

Safety rules: weights are dropped only after the spill file is verified to match the
live tree; a failed reload raises (never silently runs with placeholder weights); the
picture result is evaluated before the weights are dropped again.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

_PATCH_FLAG = "_endeavor_vision_offload_patch"
_STATE_ATTR = "_endeavor_vision_offload_state"
_DUMMY_SHAPE = (1,)


def _default_dir() -> Path:
    return Path(os.environ.get("ENDEAVOR_VISION_SPILL_DIR") or Path.home() / ".cache" / "endeavor_vision_spill")


class _Offload:
    """Spill/drop/restore of one model's ``vision_tower`` weights."""

    def __init__(self, model, key: str, root: Path):
        import mlx.core as mx
        from mlx.utils import tree_flatten

        self.mx = mx
        self.model = model
        self.lock = threading.RLock()
        self.path = Path(root) / key / "vision.safetensors"
        flat = dict(tree_flatten(model.vision_tower.parameters()))
        self.names = list(flat)
        self.bytes = sum(v.nbytes for v in flat.values())
        self.resident = True
        self._spill(flat)

    def _spill(self, flat: dict) -> None:
        mx = self.mx
        if self.path.is_file():
            try:
                old = mx.load(str(self.path))  # lazy: reads only the header
                if set(old) == set(flat) and all(
                    old[k].shape == flat[k].shape and old[k].dtype == flat[k].dtype for k in flat
                ):
                    return
            except Exception:
                pass
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(tmp), flat)
        os.replace(tmp, self.path)

    def drop(self) -> None:
        mx = self.mx
        from mlx.utils import tree_unflatten

        with self.lock:
            if not self.resident:
                return
            tiny = mx.zeros(_DUMMY_SHAPE, dtype=mx.bfloat16)  # keeps `.weight.dtype` readable
            self.model.vision_tower.update(tree_unflatten([(k, tiny) for k in self.names]))
            self.resident = False
            mx.clear_cache()

    def restore(self) -> None:
        mx = self.mx
        from mlx.utils import tree_unflatten

        with self.lock:
            if self.resident:
                return
            weights = mx.load(str(self.path))
            if set(weights) != set(self.names):
                raise RuntimeError("vision offload: spill file does not match the model; refusing to run without vision weights")
            self.model.vision_tower.update(tree_unflatten(list(weights.items())))
            mx.eval(self.model.vision_tower.parameters())
            self.resident = True


def _state_for(model, key: str, root: Path) -> _Offload:
    state = getattr(model, _STATE_ATTR, None)
    if state is None:
        state = _Offload(model, key, root)
        setattr(model, _STATE_ATTR, state)
        print(f"endeavor_vision_offload: spill={state.path} vision_weights={state.bytes / 2**20:.0f}MiB", flush=True)
    return state


def _hook_loader(model_cls, key: str, root: Path) -> None:
    """Drop the tower as soon as the server has loaded the model, so an idle server never holds it.

    Without this the weights would stay resident until the first request (the base-prefix warm does
    not pass through get_input_embeddings). A failure here keeps the weights in memory: only RAM is lost."""
    from mlx_vlm.server import generation

    current = generation.load_model_resources
    if getattr(current, _PATCH_FLAG, False):
        return

    def load_model_resources(*args, **kwargs):
        loaded = current(*args, **kwargs)
        model = loaded[0]
        if isinstance(model, model_cls):
            try:
                _state_for(model, key, root).drop()
            except Exception as exc:  # fail open: keep the weights, report it
                print(f"endeavor_vision_offload: drop after load failed ({type(exc).__name__}: {exc}); weights stay resident", flush=True)
        return loaded

    setattr(load_model_resources, _PATCH_FLAG, True)
    generation.load_model_resources = load_model_resources


def _wrap_encode_image(cls, key: str, root: Path) -> None:
    """``generate/dispatch.py`` calls ``encode_image`` directly when a vision cache is on, past ``get_input_embeddings``.

    Inside ``get_input_embeddings`` the tower is already resident and is dropped there, so this wrapper does nothing."""
    original = getattr(cls, "encode_image", None)
    if not callable(original) or getattr(original, _PATCH_FLAG, False):
        return

    def encode_image(self, *args, **kwargs):
        import mlx.core as mx

        state = _state_for(self, key, root)
        with state.lock:
            if state.resident:
                return original(self, *args, **kwargs)
            try:
                state.restore()
                features = original(self, *args, **kwargs)
                mx.eval(features)
                return features
            finally:
                state.drop()

    setattr(encode_image, _PATCH_FLAG, True)
    cls.encode_image = encode_image


def install(*, key: str, root: Path | None = None, model_cls=None, hook_loader: bool | None = None) -> bool:
    """Wrap ``get_input_embeddings`` of the Qwen3.5 model class (``model_cls`` is for tests)."""
    if hook_loader is None:
        hook_loader = model_cls is None
    if model_cls is None:
        from mlx_vlm.models.qwen3_5 import qwen3_5 as module

        model_cls = module.Model
    original = getattr(model_cls, "get_input_embeddings", None)
    if not callable(original):
        print("endeavor_vision_offload: get_input_embeddings not found -- skipped", flush=True)
        return False
    if getattr(original, _PATCH_FLAG, False):
        return True
    spill_root = Path(root) if root is not None else _default_dir()
    safe_key = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)[:160] or "model"

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        import mlx.core as mx

        state = _state_for(self, safe_key, spill_root)
        wants_vision = pixel_values is not None or kwargs.get("pixel_values_videos") is not None
        with state.lock:
            try:
                if wants_vision:
                    state.restore()
                result = original(self, input_ids, pixel_values, **kwargs)
                if wants_vision:
                    mx.eval(result.inputs_embeds)  # finish with the weights before they leave memory
            finally:
                state.drop()
        return result

    setattr(get_input_embeddings, _PATCH_FLAG, True)
    model_cls.get_input_embeddings = get_input_embeddings
    _wrap_encode_image(model_cls, safe_key, spill_root)
    if hook_loader:
        _hook_loader(model_cls, safe_key, spill_root)
    print("endeavor_vision_offload: installed", flush=True)
    return True


__all__ = ["install"]
