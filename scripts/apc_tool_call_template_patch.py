"""Keep Qwen tool-call history byte-stable across conversation turns.

Qwen3.6's chat template preserves the <think>...</think> wrapper only for
assistant messages that occur after the most recent user message. A live
assistant tool-call therefore includes an empty thinking wrapper, while the
same tool-call is rendered without that wrapper after a new user message is
appended on the next turn. That position-dependent rewrite breaks exact APC
prefix matching even though the persisted LangChain messages are unchanged.

This runtime patch changes only assistant messages that contain tool_calls:
their thinking wrapper is preserved regardless of whether the tool-call is in
the current turn or historical context. Normal assistant messages keep the
upstream behavior, so ordinary history does not gain extra thinking tokens.

The Hugging Face snapshot is never modified on disk. The launcher validates
the pinned snapshot's template and installs this in-memory patch before
mlx_vlm.server imports its request handlers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_QWEN36_GENERATION_PROMPT_ANCHOR = (
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}"
)
_QWEN36_REQUIRED_TOOL_CHOICE_MARKER = (
    "{# _endeavor_qwen36_required_tool_choice_patch #}"
)
_QWEN36_REQUIRED_TOOL_CHOICE_PATCH = (
    _QWEN36_REQUIRED_TOOL_CHOICE_MARKER
    + "\n{%- if add_generation_prompt and tool_choice is defined "
    "and tool_choice is mapping and tool_choice.get('type') == 'function' "
    "and tool_choice.get('function') is mapping "
    "and tool_choice['function'].get('name') is string "
    "and tool_choice['function']['name']|length > 0 %}\n"
    "    {{- '[REQUIRED TOOL] Your next action MUST be a call to ' "
    "~ (tool_choice['function']['name'] | tojson) "
    "~ '. Emit that tool call only; do not answer in prose/code.\\n' }}\n"
    "{%- endif %}\n"
)
_NATIVE_STABLE_CONDITION = (
    "preserve_thinking is undefined or preserve_thinking is true "
    "or loop.index0 > ns.last_query_index"
)
_NATIVE_PATCH_MARKER = "_endeavor_native_preserve_thinking_apc_patch"
_QWEN38_DFLASH2_PATCH_MARKER = "_endeavor_qwen38_dflash2_tool_choice_apc_patch"
_QWEN38_GENERATION_PROMPT_ANCHOR = _QWEN36_GENERATION_PROMPT_ANCHOR
_QWEN38_REQUIRED_TOOL_CHOICE_MARKER = (
    "{# _endeavor_qwen38_dflash2_required_tool_choice_patch #}"
)
_QWEN38_REQUIRED_TOOL_CHOICE_PATCH = (
    _QWEN38_REQUIRED_TOOL_CHOICE_MARKER
    + "\n{%- if add_generation_prompt and tool_choice is defined "
    "and tool_choice is mapping and tool_choice.get('type') == 'function' "
    "and tool_choice.get('function') is mapping "
    "and tool_choice['function'].get('name') is string "
    "and tool_choice['function']['name']|length > 0 %}\n"
    "    {{- '[REQUIRED TOOL] Your next action MUST be a call to ' "
    "~ (tool_choice['function']['name'] | tojson) "
    "~ '. Emit that tool call only; do not answer in prose/code.\\n' }}\n"
    "{%- endif %}\n"
)
_POSITION_UPSTREAM_TAG = "{%- if loop.index0 > ns.last_query_index %}"
_POSITION_PATCHED_TAG = (
    "{%- if loop.index0 > ns.last_query_index "
    "or (message.tool_calls is defined and message.tool_calls) %}"
)
_QWEN35_TOOL_PREDICATE = (
    "message.tool_calls and message.tool_calls is iterable "
    "and message.tool_calls is not mapping"
)
_QWEN35_PATCH_MARKER = "_endeavor_qwen35_tool_call_thinking_apc_patch"
_QWEN3_NESTED_UPSTREAM_TAG = (
    "{%- if loop.last or (not loop.last and reasoning_content) %}"
)
_QWEN3_NESTED_PATCHED_TAG = (
    "{%- if loop.last or (not loop.last and reasoning_content) "
    "or (message.tool_calls is defined and message.tool_calls) %}"
)
_QWEN3_TOOL_TAG = "{%- if message.tool_calls %}"
_QWEN3_PATCH_MARKER = "_endeavor_qwen3_tool_call_thinking_apc_patch"
_HERETIC_UPSTREAM_CONDITION = (
    "{%- elif ns_flags.enable_thinking and (preserve_thinking is undefined "
    "or preserve_thinking is true) and reasoning_content|length > 0 %}"
)
_HERETIC_PATCHED_CONDITION = (
    "{%- elif (ns_flags.enable_thinking and (preserve_thinking is undefined "
    "or preserve_thinking is true) and reasoning_content|length > 0) "
    "or (" + _QWEN35_TOOL_PREDICATE + ") %}"
)
_HERETIC_PATCH_MARKER = "_endeavor_qwen36_heretic_tool_call_thinking_apc_patch"
SUPPORTED_TEMPLATE_POLICIES = frozenset({
    "qwen36_heretic_tool_call",
    "qwen35_tool_call",
    "qwen3_tool_call",
    "native_preserve",
    "qwen38_dflash2_tool_choice",
    "qwen4_native",
})


class TemplatePatchError(RuntimeError):
    """The pinned Qwen template no longer matches the verified patch seam."""


def patch_qwen36_heretic_template_text(template: str) -> str:
    """Patch the froggeric Qwen3.6 Heretic template's APC seam.

    Its history branch shows a thinking block only after the last user query or
    when reasoning text exists, so an empty-thinking tool-call turn changes
    bytes once the next user message arrives. Admit tool-call turns in the
    second branch and
    add the same late request-local named-tool-choice prefix.
    """
    if not isinstance(template, str) or not template:
        raise TemplatePatchError("chat template is missing or not a string")

    upstream_count = template.count(_HERETIC_UPSTREAM_CONDITION)
    patched_count = template.count(_HERETIC_PATCHED_CONDITION)
    patch_marker_count = template.count(_QWEN36_REQUIRED_TOOL_CHOICE_MARKER)
    patch_count = template.count(_QWEN36_REQUIRED_TOOL_CHOICE_PATCH)
    anchor_count = template.count(_QWEN36_GENERATION_PROMPT_ANCHOR)

    if (
        upstream_count == 0
        and patched_count == patch_marker_count == patch_count == anchor_count == 1
    ):
        return template
    if patched_count or patch_marker_count or patch_count:
        raise TemplatePatchError(
            "Qwen3.6 Heretic template contains an incomplete or duplicated tool-call patch"
        )
    if upstream_count != 1:
        raise TemplatePatchError(
            "expected exactly one Heretic preserve-thinking branch; "
            f"found {upstream_count}"
        )
    if anchor_count != 1:
        raise TemplatePatchError(
            "expected exactly one Qwen3.6 final generation assistant anchor; "
            f"found {anchor_count}"
        )
    patched = template.replace(_HERETIC_UPSTREAM_CONDITION, _HERETIC_PATCHED_CONDITION, 1)
    return patched.replace(
        _QWEN36_GENERATION_PROMPT_ANCHOR,
        _QWEN36_REQUIRED_TOOL_CHOICE_PATCH + _QWEN36_GENERATION_PROMPT_ANCHOR,
        1,
    )


def _patch_position_outer(template: str) -> str:
    if _POSITION_PATCHED_TAG in template:
        return template
    count = template.count(_POSITION_UPSTREAM_TAG)
    if count != 1:
        raise TemplatePatchError(
            "expected exactly one position-dependent Qwen thinking condition; "
            f"found {count}"
        )
    return template.replace(_POSITION_UPSTREAM_TAG, _POSITION_PATCHED_TAG, 1)


def patch_qwen35_template_text(template: str) -> str:
    """Stabilize the verified Qwen3.5 tool-call history shape."""
    if not isinstance(template, str) or not template:
        raise TemplatePatchError("chat template is missing or not a string")
    if template.count(_QWEN35_TOOL_PREDICATE) != 1:
        raise TemplatePatchError("Qwen3.5 tool-call rendering predicate is missing")
    if (
        _QWEN3_NESTED_UPSTREAM_TAG in template
        or _QWEN3_NESTED_PATCHED_TAG in template
    ):
        raise TemplatePatchError("Qwen3 nested thinking guard is not a Qwen3.5 template")
    return _patch_position_outer(template)


def patch_qwen3_template_text(template: str) -> str:
    """Stabilize the verified Qwen3 tool-call history shape.

    Qwen3 adds an inner loop.last/reasoning_content guard after the
    position-dependent branch. Both guards must admit tool-call messages or an
    empty-thinking tool call still changes serialization in historical context.
    """
    if not isinstance(template, str) or not template:
        raise TemplatePatchError("chat template is missing or not a string")
    if template.count(_QWEN3_TOOL_TAG) != 1:
        raise TemplatePatchError("Qwen3 tool-call rendering predicate is missing")
    patched = _patch_position_outer(template)
    if _QWEN3_NESTED_PATCHED_TAG in patched:
        if patched.count(_QWEN3_NESTED_PATCHED_TAG) != 1:
            raise TemplatePatchError("unexpected number of patched Qwen3 nested guards")
        return patched
    count = patched.count(_QWEN3_NESTED_UPSTREAM_TAG)
    if count != 1:
        raise TemplatePatchError(
            "expected exactly one Qwen3 nested thinking condition; "
            f"found {count}"
        )
    return patched.replace(
        _QWEN3_NESTED_UPSTREAM_TAG,
        _QWEN3_NESTED_PATCHED_TAG,
        1,
    )


def validate_native_template_text(template: str) -> bool:
    """Validate Qwen3.8's native cross-turn thinking-preservation contract."""
    if not isinstance(template, str) or not template:
        raise TemplatePatchError("chat template is missing or not a string")
    if template.count(_NATIVE_STABLE_CONDITION) != 1:
        raise TemplatePatchError(
            "expected exactly one native preserve-thinking condition for Qwen3.8"
        )
    tool_predicate = (
        "message.tool_calls and message.tool_calls is iterable "
        "and message.tool_calls is not mapping"
    )
    if tool_predicate not in template:
        raise TemplatePatchError("Qwen3.8 tool-call rendering predicate is missing")
    return True


def patch_qwen38_dflash2_template_text(template: str) -> str:
    """Add a late, request-local named-tool hint for Qwen3.8 DFlash2 only.

    DFlash2's paired exact-prefix cache can reuse history only when the named
    tool does not rewrite the beginning of the request. The caller-side
    DFlash2 request patch keeps tool schemas and messages stable; this suffix
    communicates the specific choice immediately before generation. With no
    specific choice, the rendered native template remains byte-identical.
    """
    if not isinstance(template, str) or not template:
        raise TemplatePatchError("chat template is missing or not a string")
    validate_native_template_text(template)

    marker_count = template.count(_QWEN38_REQUIRED_TOOL_CHOICE_MARKER)
    patch_count = template.count(_QWEN38_REQUIRED_TOOL_CHOICE_PATCH)
    anchor_count = template.count(_QWEN38_GENERATION_PROMPT_ANCHOR)
    if marker_count == patch_count == 1 and anchor_count == 1:
        return template
    if marker_count or patch_count:
        raise TemplatePatchError(
            "Qwen3.8 DFlash2 template contains an incomplete or duplicated "
            "named-tool patch"
        )
    if anchor_count != 1:
        raise TemplatePatchError(
            "expected exactly one Qwen3.8 final generation assistant anchor; "
            f"found {anchor_count}"
        )
    return template.replace(
        _QWEN38_GENERATION_PROMPT_ANCHOR,
        _QWEN38_REQUIRED_TOOL_CHOICE_PATCH + _QWEN38_GENERATION_PROMPT_ANCHOR,
        1,
    )


def _processor_template(processor: Any) -> str | None:
    direct = getattr(processor, "chat_template", None)
    if isinstance(direct, str) and direct:
        return direct
    tokenizer = getattr(processor, "tokenizer", None)
    nested = getattr(tokenizer, "chat_template", None)
    if isinstance(nested, str) and nested:
        return nested
    return None


def _read_snapshot_template(target_snapshot: str | Path | None) -> str:
    if target_snapshot is None:
        raise TemplatePatchError("target snapshot is required")
    root = Path(target_snapshot)
    path = root / "chat_template.jinja"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        pass

    tokenizer_config = root / "tokenizer_config.json"
    try:
        payload = json.loads(tokenizer_config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TemplatePatchError(f"cannot read pinned chat template: {exc}") from exc
    template = payload.get("chat_template")
    if not isinstance(template, str) or not template:
        raise TemplatePatchError("pinned tokenizer_config.json has no string chat_template")
    return template


def apply_native_preserve(target_snapshot: str | Path | None) -> bool:
    """Lock Qwen3.8's already-native stable thinking-history behavior.

    Qwen3.8 currently preserves historical assistant thinking wrappers whenever
    ``preserve_thinking`` is absent.  Explicitly supply ``True`` so an upstream
    default change cannot silently break Qwen3.8 exact-prefix reuse.
    """
    try:
        validate_native_template_text(_read_snapshot_template(target_snapshot))
    except TemplatePatchError as exc:
        print(
            "endeavor_apc_tool_template: Qwen3.8 native template validation failed: "
            f"{exc}",
            flush=True,
        )
        return False

    return _install_preserve_lock(
        "Qwen3.8 native thinking-history preservation locked for exact APC reuse"
    )


def _install_preserve_lock(message: str) -> bool:
    try:
        from mlx_vlm import prompt_utils
    except Exception as exc:
        print(
            "endeavor_apc_tool_template: mlx_vlm.prompt_utils unavailable: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return False

    current = getattr(prompt_utils, "get_chat_template", None)
    if not callable(current):
        print("endeavor_apc_tool_template: get_chat_template seam unavailable", flush=True)
        return False
    if getattr(current, _NATIVE_PATCH_MARKER, False):
        return True

    original = current

    def patched_native_get_chat_template(
        processor,
        messages,
        add_generation_prompt,
        tokenize=False,
        **kwargs,
    ):
        kwargs.setdefault("preserve_thinking", True)
        return original(
            processor,
            messages,
            add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    setattr(patched_native_get_chat_template, _NATIVE_PATCH_MARKER, True)
    setattr(patched_native_get_chat_template, "_endeavor_original", original)
    prompt_utils.get_chat_template = patched_native_get_chat_template
    print(f"endeavor_apc_tool_template: {message}", flush=True)
    return True


_QWEN4_PRESERVE_DEFAULT = "preserve_thinking | default(true)"
_QWEN4_LAST_USER_RULE = "reasoning survives only on and after the last user turn"


def validate_qwen4_template_text(template: str) -> None:
    """Qwen4's template keeps earlier turns' reasoning by default (``preserve_thinking`` defaults to true), so APC
    prefixes are stable without rewriting it.  Fail closed if upstream changes that default or its structure."""
    if template.count(_QWEN4_PRESERVE_DEFAULT) != 1:
        raise TemplatePatchError("expected exactly one 'preserve_thinking | default(true)' in the Qwen4 template")
    if "'reasoning_content' in message" not in template or _QWEN4_LAST_USER_RULE not in template:
        raise TemplatePatchError("Qwen4 template no longer renders earlier-turn reasoning as expected")


def apply_qwen4_native(target_snapshot: str | Path | None) -> bool:
    """Qwen4 on mlx-vlm: validate the pinned template, then lock ``preserve_thinking=True`` like Qwen3.8 does."""
    try:
        validate_qwen4_template_text(_read_snapshot_template(target_snapshot))
    except TemplatePatchError as exc:
        print(f"endeavor_apc_tool_template: Qwen4 native template validation failed: {exc}", flush=True)
        return False
    return _install_preserve_lock("Qwen4 native thinking-history preservation locked for exact APC reuse")


def apply_qwen38_dflash2_tool_choice(target_snapshot: str | Path | None) -> bool:
    """Install Qwen3.8 thinking preservation plus DFlash2's late tool hint."""
    try:
        patch_qwen38_dflash2_template_text(_read_snapshot_template(target_snapshot))
    except TemplatePatchError as exc:
        print(
            "endeavor_apc_tool_template: Qwen3.8 DFlash2 template validation failed: "
            f"{exc}",
            flush=True,
        )
        return False

    try:
        from mlx_vlm import prompt_utils
    except Exception as exc:
        print(
            "endeavor_apc_tool_template: mlx_vlm.prompt_utils unavailable: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return False

    current = getattr(prompt_utils, "get_chat_template", None)
    if not callable(current):
        print("endeavor_apc_tool_template: get_chat_template seam unavailable", flush=True)
        return False
    if getattr(current, _QWEN38_DFLASH2_PATCH_MARKER, False):
        return True

    original = current

    def patched_qwen38_dflash2_get_chat_template(
        processor,
        messages,
        add_generation_prompt,
        tokenize=False,
        **kwargs,
    ):
        # The OpenAI path uses the owner's native processor template. Keep an
        # explicit caller template untouched, as upstream does.
        if kwargs.get("chat_template") is None:
            template = _processor_template(processor)
            if template is None:
                raise TemplatePatchError(
                    "owner processor exposes no string chat template"
                )
            kwargs["chat_template"] = patch_qwen38_dflash2_template_text(template)
        kwargs.setdefault("preserve_thinking", True)
        return original(
            processor,
            messages,
            add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    setattr(patched_qwen38_dflash2_get_chat_template, _QWEN38_DFLASH2_PATCH_MARKER, True)
    setattr(patched_qwen38_dflash2_get_chat_template, "_endeavor_original", original)
    prompt_utils.get_chat_template = patched_qwen38_dflash2_get_chat_template
    print(
        "endeavor_apc_tool_template: Qwen3.8 DFlash2 keeps tool choice request-local",
        flush=True,
    )
    return True


def _apply_rewriter_policy(
    target_snapshot: str | Path | None,
    *,
    policy_name: str,
    marker: str,
    patcher,
) -> bool:
    """Install one validated in-memory chat-template rewriter."""
    try:
        patcher(_read_snapshot_template(target_snapshot))
    except TemplatePatchError as exc:
        print(
            f"endeavor_apc_tool_template: {policy_name} template validation failed: {exc}",
            flush=True,
        )
        return False

    try:
        from mlx_vlm import prompt_utils
    except Exception as exc:
        print(
            "endeavor_apc_tool_template: mlx_vlm.prompt_utils unavailable: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return False

    current = getattr(prompt_utils, "get_chat_template", None)
    if not callable(current):
        print("endeavor_apc_tool_template: get_chat_template seam unavailable", flush=True)
        return False
    if getattr(current, marker, False):
        return True

    original = current

    def patched_get_chat_template(
        processor,
        messages,
        add_generation_prompt,
        tokenize=False,
        **kwargs,
    ):
        if kwargs.get("chat_template") is None:
            template = _processor_template(processor)
            if template is None:
                raise TemplatePatchError(
                    "owner processor exposes no string chat template"
                )
            kwargs["chat_template"] = patcher(template)
        return original(
            processor,
            messages,
            add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    setattr(patched_get_chat_template, marker, True)
    setattr(patched_get_chat_template, "_endeavor_original", original)
    prompt_utils.get_chat_template = patched_get_chat_template
    print(
        f"endeavor_apc_tool_template: {policy_name} tool-call history made cross-turn stable",
        flush=True,
    )
    return True


def apply_qwen35_tool_call(target_snapshot: str | Path | None) -> bool:
    return _apply_rewriter_policy(
        target_snapshot,
        policy_name="Qwen3.5",
        marker=_QWEN35_PATCH_MARKER,
        patcher=patch_qwen35_template_text,
    )


def apply_qwen3_tool_call(target_snapshot: str | Path | None) -> bool:
    return _apply_rewriter_policy(
        target_snapshot,
        policy_name="Qwen3",
        marker=_QWEN3_PATCH_MARKER,
        patcher=patch_qwen3_template_text,
    )


def apply_qwen36_heretic_tool_call(target_snapshot: str | Path | None) -> bool:
    return _apply_rewriter_policy(
        target_snapshot,
        policy_name="Qwen3.6 Heretic",
        marker=_HERETIC_PATCH_MARKER,
        patcher=patch_qwen36_heretic_template_text,
    )


def apply_policy(policy: str, target_snapshot: str | Path | None) -> bool:
    """Apply one declarative APC template policy (native AR or native DFlash)."""
    policy = str(policy or "").strip()
    if policy == "qwen36_heretic_tool_call":
        return apply_qwen36_heretic_tool_call(target_snapshot)
    if policy == "qwen35_tool_call":
        return apply_qwen35_tool_call(target_snapshot)
    if policy == "qwen3_tool_call":
        return apply_qwen3_tool_call(target_snapshot)
    if policy == "native_preserve":
        return apply_native_preserve(target_snapshot)
    if policy == "qwen4_native":
        return apply_qwen4_native(target_snapshot)
    if policy == "qwen38_dflash2_tool_choice":
        return apply_qwen38_dflash2_tool_choice(target_snapshot)
    print(
        f"endeavor_apc_tool_template: unsupported APC template policy {policy!r}",
        flush=True,
    )
    return False


__all__ = [
    "SUPPORTED_TEMPLATE_POLICIES",
    "TemplatePatchError",
    "apply_native_preserve",
    "apply_qwen38_dflash2_tool_choice",
    "apply_policy",
    "apply_qwen35_tool_call",
    "apply_qwen36_heretic_tool_call",
    "apply_qwen3_tool_call",
    "patch_qwen35_template_text",
    "patch_qwen36_heretic_template_text",
    "patch_qwen3_template_text",
    "patch_qwen38_dflash2_template_text",
    "validate_native_template_text",
]
