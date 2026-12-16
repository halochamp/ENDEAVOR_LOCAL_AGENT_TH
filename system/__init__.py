"""Per-model main system prompts for Agent TH.

Each model has its own file here (``system/<model>.py`` with a ``SYSTEM`` string). They started
as identical copies of the former single ``system_prompt.py`` and are tuned per model over time.
``react.build_react_agent`` asks ``system_prompt_for(config.get_model())`` every time the graph
is built, and a model switch rebuilds the graph, so the new model's prompt is used right after a
switch.

Keyed by the model repo. A model without an entry falls back to the default model's prompt and
logs a warning; ``tests/test_system_prompts.py`` fails if any model in ``model_slots.json`` has
no entry.
"""
from __future__ import annotations

import hashlib
import importlib
import logging
import sys
from importlib import import_module

log = logging.getLogger(__name__)

MODEL_PROMPT_MODULES = {
    "TheCluster/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-MLX-mxfp4": "qwen35_9b_uncensored",
    "mlx-community/Qwen3.8-27B-4bit": "qwen38_27b",
    "froggeric/Qwen3.6-35B-A3B-Uncensored-Heretic-MLX-4bit": "qwen36_35b_heretic",
    "mlx-community/Qwen4-35B-A3B-4bit": "qwen4_35b",
}
# model_slots.json's default slot (qwen35-9b-uncensored-ar).
DEFAULT_MODULE = "qwen35_9b_uncensored"


def module_name_for(model: str | None) -> str:
    name = MODEL_PROMPT_MODULES.get(str(model or ""))
    if name is None:
        if model:
            log.warning("system prompt: no per-model file for %r; using %s", model, DEFAULT_MODULE)
        return DEFAULT_MODULE
    return name


def system_prompt_for(model: str | None = None) -> str:
    """The SYSTEM text for one model repo."""
    return import_module(f"{__name__}.{module_name_for(model)}").SYSTEM


def reload_prompts() -> list[str]:
    """Re-read every already-imported ``system/<model>.py`` from disk.

    Python caches an imported module, so an edit to a prompt file is invisible to a running Agent
    until it restarts. The Agent calls this when the model changes, right before it rebuilds the
    graph, so the prompt it uses is the file's current text. Not called for a thinking-budget-only
    change.
    """
    reloaded = []
    for name in sorted(set(MODEL_PROMPT_MODULES.values())):
        module = sys.modules.get(f"{__name__}.{name}")
        if module is not None:
            importlib.reload(module)
            reloaded.append(name)
    return reloaded


def prompt_info_for(model: str | None = None) -> dict:
    """Small, non-secret identity of the prompt a model uses (shown after a switch)."""
    name = module_name_for(model)
    text = system_prompt_for(model)
    return {"file": f"system/{name}.py", "chars": len(text),
            "sha12": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]}


__all__ = ["DEFAULT_MODULE", "MODEL_PROMPT_MODULES", "module_name_for", "prompt_info_for",
           "reload_prompts", "system_prompt_for"]
