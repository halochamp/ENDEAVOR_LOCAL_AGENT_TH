"""Final tool-call parsing must not read calls the model only wrote while thinking.

mlx-vlm 0.7 streams tool calls from the answer text only (reasoning is split off
first), but at the end of the stream it re-parses ``full_output``, the raw text
WITH the reasoning. A ``<tool_call>`` the model drafts inside its thinking then:

* shifts the final list against the streamed one, so ``ToolCallDeltaState.finish``
  raises "Streamed tool arguments do not match the completed call." and the whole
  request fails (production 2026-12-03, 9B Uncensored, 3,012-token step at 36.6k
  context), or
* when the answer itself has no call, comes back as a real tool call the agent
  runs although the model never made it.

This wrapper removes the reasoning before the model's parser sees the text, the
same split the streaming side uses: closed ``<think>…</think>`` blocks, then
everything up to the first unmatched ``</think>`` (the prompt opened the block).
Text without a ``</think>`` is passed through unchanged.
"""
from __future__ import annotations

import re
from functools import wraps

_THINK_START = "<think>"
_THINK_END = "</think>"
_CLOSED_BLOCK = re.compile(re.escape(_THINK_START) + r".*?" + re.escape(_THINK_END), re.DOTALL)
_PATCH_FLAG = "_endeavor_reasoning_free_tool_parse"
_MODULES = ("mlx_vlm.server.openai", "mlx_vlm.server.anthropic", "mlx_vlm.server.responses_state")


def strip_reasoning(text):
    if not isinstance(text, str) or _THINK_END not in text:
        return text
    text = _CLOSED_BLOCK.sub("", text)
    end = text.find(_THINK_END)
    if end >= 0:
        text = text[end + len(_THINK_END):]
    return text


def _upstream_strips_reasoning() -> bool:
    """mlx-vlm 0.8+ parses the final calls from the reasoning-free content itself
    (``responses_state.parse_assistant_tool_calls`` feeds ``ThinkingStreamState`` first)."""
    import importlib

    try:
        module = importlib.import_module("mlx_vlm.server.responses_state")
    except Exception:
        return False
    return callable(getattr(module, "parse_assistant_tool_calls", None))


def apply() -> bool:
    import importlib

    if _upstream_strips_reasoning():
        print("endeavor_tool_call_reasoning: upstream parses reasoning-free content; not needed", flush=True)
        return True
    patched = 0
    for name in _MODULES:
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        original = getattr(module, "process_tool_calls", None)
        if not callable(original):
            continue
        if getattr(original, _PATCH_FLAG, False):
            patched += 1
            continue

        def make(original):
            @wraps(original)
            def process_tool_calls(model_output, tool_module, tools):
                return original(strip_reasoning(model_output), tool_module, tools)

            setattr(process_tool_calls, _PATCH_FLAG, True)
            return process_tool_calls

        module.process_tool_calls = make(original)
        patched += 1
    ok = patched > 0 and getattr(
        getattr(importlib.import_module("mlx_vlm.server.openai"), "process_tool_calls", None),
        _PATCH_FLAG, False,
    )
    print(f"endeavor_tool_call_reasoning: patched_modules={patched} ok={ok}", flush=True)
    return bool(ok)


__all__ = ["apply", "strip_reasoning"]
