# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""tok/s of the running answer, thinking included: one meter for the Agent server (desktop UI) and the CLI."""
from __future__ import annotations

import threading
import time
from collections import deque

from llm import ThinkingChunk

RATE_WINDOW_SECONDS = 2.0
token_times: deque[float] = deque()
active_runs: set[str] = set()
token_lock = threading.Lock()
_thinking = False   # the newest token was thinking


def run_start(run_id) -> None:
    key = str(run_id or "default")
    with token_lock:
        # Do not clear recent samples here. One Agent turn can launch several
        # back-to-back LLM runs (main answer, validation, continuation, etc.).
        # A real rolling meter spans those run boundaries and expires samples
        # only by timestamp, never merely because a new run started.
        active_runs.add(key)


def run_end(run_id) -> None:
    with token_lock:
        active_runs.discard(str(run_id or "default"))


def run_cleanup(run_ids) -> None:
    with token_lock:
        for run_id in run_ids:
            active_runs.discard(str(run_id or "default"))


def mark_token(now: float | None = None, *, thinking: bool = False) -> None:
    global _thinking
    _thinking = thinking
    stamp = time.monotonic() if now is None else float(now)
    cutoff = stamp - RATE_WINDOW_SECONDS
    with token_lock:
        token_times.append(stamp)
        while token_times and token_times[0] < cutoff:
            token_times.popleft()


def is_thinking() -> bool:
    return _thinking


def tokens_per_second(now: float | None = None) -> float:
    """Actual streamed generation callbacks over the observed rolling interval.

    The meter is model-agnostic: no model ID or tokenizer is assumed. It counts
    generation callbacks from the active local LLM, including reasoning and
    tool-call chunks when those callbacks carry generation payload. Before the
    two-second window fills, divide by the interval actually observed so short
    generations are not systematically understated.
    """
    stamp = time.monotonic() if now is None else float(now)
    cutoff = stamp - RATE_WINDOW_SECONDS
    with token_lock:
        while token_times and token_times[0] < cutoff:
            token_times.popleft()
        if not token_times:
            return 0.0
        observed_seconds = min(RATE_WINDOW_SECONDS, max(0.0, stamp - token_times[0]))
        if observed_seconds <= 0.0:
            return 0.0
        return len(token_times) / max(0.25, observed_seconds)   # the first tokens can arrive microseconds apart


def has_payload(token: str, kwargs: dict) -> bool:
    """True when an on_llm_new_token call carries generated text, thinking or a tool call."""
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


def note(token: str, kwargs: dict) -> None:
    """One on_llm_new_token call: speed and the live context count."""
    if has_payload(token, kwargs):
        import context_budget
        mark_token(thinking=isinstance(kwargs.get("chunk"), ThinkingChunk))
        context_budget.note_generated()
