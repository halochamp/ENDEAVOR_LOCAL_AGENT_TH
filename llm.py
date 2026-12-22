# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""llm.py — ChatOpenAI factory ชี้ไปที่ mlx_vlm.server

mlx-vlm exposes Qwen3 thinking controls as top-level OpenAI-compatible request
fields; its reasoning stream is kept separate from the user-facing content.
"""
from __future__ import annotations
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI as _ChatOpenAI

from config import (
    API_KEY, TEMPERATURE, MAX_TOKENS, REPETITION_PENALTY,
    APC_TENANT, APC_BACKGROUND_TENANT,
    get_model, get_reasoning_effort, get_thinking_budget, get_mlx_base_url,
)


_DEFAULT_EXTRA_BODY = {
    "enable_thinking": True,
    "repetition_penalty": REPETITION_PENALTY,  # top-level body field in mlx_vlm
}


# A long prompt that misses the prompt cache is silent while it is read (a slow model reads ~200 tokens/s: 100k tokens take 8
# minutes). The client's default of 10 minutes would give up and send the same request again.
_TIMEOUT = httpx.Timeout(1800.0, connect=10.0)


class ThinkingChunk(ChatGenerationChunk):
    """A streamed piece of the model's thinking: empty for LangChain, but the speed and context meters count it."""


class ChatOpenAI(_ChatOpenAI):
    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        """langchain-openai drops the server's thinking text. Only mark the chunk: the text must not reach the history."""
        result = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        delta = ((chunk.get("choices") or [{}])[0] or {}).get("delta") or {}
        if type(result) is ChatGenerationChunk and (delta.get("reasoning") or delta.get("reasoning_content")):
            return ThinkingChunk(message=result.message, generation_info=result.generation_info)
        return result


def _has_image_blocks(messages: list) -> bool:
    for message in messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        if any(
            isinstance(block, dict) and block.get("type") in {"image_url", "image"}
            for block in content
        ):
            return True
    return False


def _replace_image_blocks(messages: list, fallback_text: str) -> list:
    """Remove image blocks while preserving the original human question."""
    cleaned: list[Any] = []
    image_indexes: list[int] = []
    human_image_indexes: list[int] = []
    for index, message in enumerate(messages):
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            cleaned.append(message)
            continue
        blocks = [
            block for block in content
            if not (isinstance(block, dict) and block.get("type") in {"image_url", "image"})
        ]
        if len(blocks) != len(content):
            image_indexes.append(index)
            if getattr(message, "type", "") == "human":
                human_image_indexes.append(index)
        cleaned.append((message, blocks))

    if not image_indexes:
        return list(messages)
    target = (human_image_indexes or image_indexes)[-1]
    rebuilt: list[Any] = []
    for index, item in enumerate(cleaned):
        if not isinstance(item, tuple):
            rebuilt.append(item)
            continue
        message, blocks = item
        if index == target:
            blocks = list(blocks) + [{"type": "text", "text": fallback_text}]
        try:
            rebuilt.append(message.model_copy(update={"content": blocks}))
        except AttributeError:
            rebuilt.append(type(message)(content=blocks))
    return rebuilt


def _text_only_fallback_text() -> str:
    """Collect OCR for all active read-image originals in stable source order."""
    sections: list[str] = [
        "[TEXT-ONLY IMAGE FALLBACK]",
        "The configured model rejected image input. Use the full OCR below; "
        "do not invent visual facts that OCR does not contain.",
    ]
    try:
        from tools.read_image import active_turn_image_sources, full_ocr_for_text_only

        sources = active_turn_image_sources()
    except Exception:
        sources = []
        full_ocr_for_text_only = None
    if not sources or full_ocr_for_text_only is None:
        sections.append(
            "[no retained image source was available for OCR — this text-only model "
            "cannot understand the rejected image pixels]"
        )
        return "\n".join(sections)

    for index, (source, path) in enumerate(sources, 1):
        try:
            ocr = full_ocr_for_text_only(path, source)
        except Exception as error:
            ocr = (
                f"[OCR unavailable for image {index}: {type(error).__name__}; "
                "do not infer its visual contents]"
            )
        sections.append(f"[IMAGE {index} — source: {str(source)[:160]}]\n{ocr}")
    return "\n\n".join(sections)


def _invalidate_transient_images() -> None:
    try:
        from tools.read_image import invalidate_published_images

        invalidate_published_images()
    except Exception:
        pass
    try:
        from tools.computer_use import invalidate_computer_images

        invalidate_computer_images()
    except Exception:
        pass


def _recover_without_images(messages: list) -> list:
    fallback_text = _text_only_fallback_text()
    retry_messages = _replace_image_blocks(messages, fallback_text)
    _invalidate_transient_images()
    return retry_messages


class VisionFallbackChatOpenAI(ChatOpenAI):
    """ChatOpenAI with one same-call OCR recovery for rejected image input."""

    def _capability_args(self) -> tuple[str | None, str | None]:
        return (
            getattr(self, "openai_api_base", None),
            getattr(self, "model_name", None),
        )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        has_images = _has_image_blocks(messages)
        try:
            result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except Exception as error:
            from tools._vision_capability import is_unsupported_image_error, mark_text_only

            if not has_images or not is_unsupported_image_error(error):
                raise
            mark_text_only(*self._capability_args())
            return super()._generate(
                _recover_without_images(list(messages)),
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )
        return result

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        has_images = _has_image_blocks(messages)
        try:
            result = await super()._agenerate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        except Exception as error:
            from tools._vision_capability import is_unsupported_image_error, mark_text_only

            if not has_images or not is_unsupported_image_error(error):
                raise
            mark_text_only(*self._capability_args())
            return await super()._agenerate(
                _recover_without_images(list(messages)),
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )
        return result

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        messages = args[0] if args else kwargs.get("messages", [])
        has_images = _has_image_blocks(messages)
        yielded = False
        try:
            for chunk in super()._stream(*args, **kwargs):
                yielded = True
                yield chunk
        except Exception as error:
            from tools._vision_capability import is_unsupported_image_error, mark_text_only

            if yielded or not has_images or not is_unsupported_image_error(error):
                raise
            mark_text_only(*self._capability_args())
            retry_args = (_recover_without_images(list(messages)), *args[1:])
            for chunk in super()._stream(*retry_args, **kwargs):
                yield chunk
            return
    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        messages = args[0] if args else kwargs.get("messages", [])
        has_images = _has_image_blocks(messages)
        yielded = False
        try:
            async for chunk in super()._astream(*args, **kwargs):
                yielded = True
                yield chunk
        except Exception as error:
            from tools._vision_capability import is_unsupported_image_error, mark_text_only

            if yielded or not has_images or not is_unsupported_image_error(error):
                raise
            mark_text_only(*self._capability_args())
            retry_args = (_recover_without_images(list(messages)), *args[1:])
            async for chunk in super()._astream(*retry_args, **kwargs):
                yield chunk
            return

def build_llm(
    *,
    apc_cache: bool = True,
    thinking_budget_override: int | None = None,
    **overrides,
) -> ChatOpenAI:
    """สร้าง ChatOpenAI client สำหรับ mlx_vlm.server (OpenAI-compatible).

    overrides: override param ใดก็ได้ (เช่น temperature, extra_body สำหรับ thinking)
    extra_body ถูก merge กับ _DEFAULT_EXTRA_BODY เพื่อไม่ให้ caller ที่ override
    แค่ enable_thinking ทำ repetition_penalty หายไป

    ``thinking_budget_override`` is a helper-only exception for a bounded
    auxiliary role (empty-answer recovery) whose reasoning budget must stay
    independent of the Settings-selected primary budget. Ordinary callers leave
    it unset.
    """
    vision_fallback = overrides.pop("vision_fallback", True)
    caller_headers = dict(overrides.pop("default_headers", {}) or {})
    params = dict(
        base_url=get_mlx_base_url(),
        api_key=API_KEY,
        model=get_model(),
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        streaming=True,   # enable token-by-token streaming สำหรับ LangGraph "messages" mode
        stream_usage=True,  # the server's own token counts at the end of the stream (context_budget.note_usage)
        timeout=_TIMEOUT,
    )
    override_extra_body = overrides.pop("extra_body", {})
    params.update(overrides)

    extra_body = {**_DEFAULT_EXTRA_BODY, **override_extra_body}
    # langchain-openai renames ``max_tokens`` to ``max_completion_tokens`` before
    # sending a chat-completions request, but mlx_vlm.server only reads the legacy
    # top-level ``max_tokens`` field. Its request model accepts unknown extras, so the
    # renamed field is silently ignored and every request falls back to the server
    # default of 2048 tokens (long answers/thinking were cut mid-way). OpenAI's
    # ``extra_body`` merges this recognised field into the top-level JSON body.
    requested_max_tokens = params.get("max_tokens")
    if requested_max_tokens is not None:
        extra_body["max_tokens"] = requested_max_tokens
    if thinking_budget_override is not None:
        thinking_budget_override = int(thinking_budget_override)
        if thinking_budget_override <= 0:
            raise ValueError("thinking_budget_override must be > 0")
    if extra_body.get("enable_thinking") is False:
        extra_body.pop("thinking_budget", None)
    else:
        # The Settings tab owns the numeric budget for every thinking-enabled
        # TH client. Callers may disable thinking; only a bounded helper may opt
        # into a fixed budget through the named argument above.
        extra_body["thinking_budget"] = (
            thinking_budget_override
            if thinking_budget_override is not None
            else get_thinking_budget()
        )
        # A model with named levels reads the level at the start of its prompt. Helpers with a smaller budget still send the
        # agent's own level: another one would change those bytes and lose the cached conversation.
        effort = get_reasoning_effort()
        if effort is not None:
            extra_body.setdefault("reasoning_effort", effort)
    params["extra_body"] = extra_body
    caller_headers["X-APC-Tenant"] = APC_TENANT if apc_cache else APC_BACKGROUND_TENANT
    params["default_headers"] = caller_headers
    client_type = VisionFallbackChatOpenAI if vision_fallback else ChatOpenAI
    return client_type(**params)
