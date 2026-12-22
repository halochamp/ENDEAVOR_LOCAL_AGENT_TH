# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""graph.py — single-node orchestration

START → react (main agent คุมเอง: ถ้าซับซ้อน → เรียก create_plan tool → ทำ steps → รวมคำตอบ) → END

ไม่มี planner_node / execute_node / synthesize_node แยกอีกต่อไป — main agent
เห็น full history + ทุก tool result ใน loop เดียว แล้วตัดสินใจเอง
"""
from __future__ import annotations
import logging
import os
import re
from typing import Annotated, TypedDict
from urllib.parse import urlparse

import uuid

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
import context_budget
import user_settings
from context_budget import ctx_stats
from react import (
    build_react_agent,
    get_system_prompt,
    make_ctx_note,
    prepare_turn_vision_messages,
    render_active_prompt,
    render_turn_notes,
    suspend_vision_publication,
    turn_notes,
    with_turn_notes,
)
import tool_claim_guard
from llm import build_llm
from config import RECURSION_LIMIT
from planner import plan as _plan
from tools.create_plan import format_plan as _format_plan
from tools._progress import phase as _phase, emit_plan as _emit_plan
from runtime_common import (
    PINNED_FILE_MAX as _PINNED_FILE_MAX,
    PINNED_IMAGE_EXTS as _PINNED_IMAGE_EXTS,
)

log = logging.getLogger(__name__)

# {query} = current turn's user message — anchors the retry so the model answers
# THIS question, not whatever topic dominates earlier turns' tool/search results
# (a turn with no tool calls has nothing to "cite", so without this anchor the model
# drifts to summarizing a previous turn's research instead).
_SYNTH_RETRY_PROMPT = (
    "กรุณาเขียนคำตอบสุดท้ายภาษาไทยให้ผู้ใช้โดยตรง สำหรับคำถามล่าสุดนี้เท่านั้น:\n"
    "\"{query}\"\n"
    "หากมีผลค้นหาที่เกี่ยวข้องกับคำถามนี้ ให้ระบุข้อเท็จจริงและตัวเลขจากผลนั้น "
    "อย่าพูดว่า 'ดูข้างบน' และอย่าตอบคำถามอื่นที่ไม่ใช่คำถามนี้"
)
# Forked from Agent MAX VLM: an empty final answer is retried on the SAME
# request prefix as the main agent (same system prompt, same render, same tool
# schemas, same thinking switch) so the local server's prompt cache is reused
# instead of a cold prefill. The model must answer from evidence already in
# context, without another tool round.
_TRUNCATED_EMPTY_RECOVERY_PROMPT = (
    _SYNTH_RETRY_PROMPT
    + "\nรอบก่อนใช้ generation budget หมดก่อนเริ่มคำตอบสุดท้าย ตอนนี้ใช้หลักฐานที่มีอยู่แล้วและตอบทันที "
      "ห้ามเรียกเครื่องมือเพิ่ม ห้ามเริ่ม reasoning รอบใหม่ และส่งเฉพาะคำตอบสุดท้ายที่กระชับแต่ครบถ้วน"
)
_EMPTY_STOP_RECOVERY_PROMPT = (
    _SYNTH_RETRY_PROMPT
    + "\nรอบก่อนจบโดยไม่มีคำตอบสุดท้าย ตอนนี้ใช้หลักฐานที่มีอยู่แล้วและตอบทันที "
      "ห้ามเรียกเครื่องมือเพิ่ม ห้ามเริ่ม reasoning รอบใหม่ และส่งเฉพาะคำตอบสุดท้าย "
      "หากมีไฟล์หรืองานที่ยังแก้ไม่สำเร็จตามผล tool ให้รายงานตามจริงว่าส่วนไหนเสร็จแล้วและส่วนไหนยังค้าง "
      "ห้ามบอกว่าเสร็จแล้วถ้ายังไม่ได้แก้จริง"
)
_PRIMARY_RECOVERY_THINKING_BUDGET = 256

# ── Deterministic search/research intercept (mirrors ENDEAVOR_VISION _inject_intent_hint) ──
# Explicit research/search VERBS only — NOT bare "หา" (avoids matching "หาค่าเฉลี่ย" = compute).
# Negative lookahead excludes retrospective phrasing ("...ค้นหาที่ผ่านมา" = "past
# searches", a meta-question about history, not a new search request) so it doesn't
# wrongly inject _SEARCH_DIRECTIVE for meta-questions about earlier searches.
_SEARCH_VERB_RE = re.compile(
    r"(?:ทำวิจัย|วิจัย|ค้นหา|ค้นคว้า|สืบค้น|หาข้อมูล|หาข่าว|เช็คข้อมูล|ค้นจาก|หาจาก|search)"
    r"(?!\s*(?:ที่ผ่านมา|ก่อนหน้า))"
)

_SEARCH_DIRECTIVE = (
    "[SEARCH DIRECTIVE — deterministic intercept]\n"
    "ผู้ใช้สั่งให้ค้นหา/วิจัยอย่างชัดเจนใน turn นี้ → turn นี้ต้องดึงข้อมูลจากภายนอก "
    "ห้ามตอบจาก training เพียงอย่างเดียว แม้จะคิดว่ารู้คำตอบ หรือเพิ่งคุยหัวข้อนี้ไปแล้ว "
    "(ถ้าประโยคนี้ไม่ระบุหัวข้อ → ใช้หัวข้อล่าสุดในบทสนทนา; ไม่มีหัวข้อเลย → ถาม 1 คำถามว่าจะค้นเรื่องอะไร)\n"
    "เรื่องเดียว → web_search ตรงๆ\n"
    "ข้อยกเว้น (escape): directive นี้มาจาก keyword-match อัตโนมัติ อาจ inject ผิดได้ "
    "ถ้าข้อความผู้ใช้จริงๆ ไม่ใช่คำสั่งให้ค้นหา/วิจัยใหม่ (เช่น เป็นคำถาม meta เกี่ยวกับ tool "
    "หรือการสนทนา/การค้นหาที่ผ่านมา) → ถือว่า directive นี้ใช้ไม่ได้กับ turn นี้ "
    "ตอบคำถามจริงของผู้ใช้ตามปกติ ไม่ต้อง search"
)

# ── Deterministic awake-FIRED pin (unsupervised background turn) ─────────────
# A watcher firing sends the literal text "[AWAKE:<id>] ..." as the turn's own
# HumanMessage (awake_engine.py's _check()) — categorically different from a
# user typing a request above, and checked FIRST (before the search intercept)
# since nobody is watching this turn regardless of what else its content
# happens to match. This fork now ships tools/computer_use.py (forked
# 2026-08-16) — an unsupervised background turn gets a hard action-count
# ceiling and an absolute block on delete/remove-looking targets, enforced in
# tools/computer_use.py (set_computer_turn_scope), not left to model discipline.
_AWAKE_FIRED_PREFIX = "[AWAKE:"
_AWAKE_COMPUTER_ACTION_MAX = 5
_AWAKE_FIRED_SCOPE_DIRECTIVE = (
    "[AWAKE-FIRED SCOPE — deterministic intercept, no human watching this turn]\n"
    "Turn นี้มาจาก background watcher (ไฟล์/เวลา/หน้าจอ) — ไม่มี user เฝ้าหน้าจออยู่ ณ ขณะนี้\n"
    f"computer tool ใน turn นี้ถูกจำกัดไว้ที่ {_AWAKE_COMPUTER_ACTION_MAX} actions และ action ที่ดูเกี่ยวกับ "
    "delete/ลบ/remove/เอาออก/uninstall/format/wipe ถูกปฏิเสธเสมอ (ระบบจะ terminate สิทธิ์ computer ของ turn นี้ทันที "
    "ถ้าพยายามกด — ไม่ใช่แค่ error ให้ลองใหม่)\n"
    "ทำได้: action เดียว/สองสาม step ที่ชัดเจนไม่กำกวม (เช่น กดปุ่ม Allow/OK/Dismiss ของ dialog ที่ระบุไว้ใน task) "
    "แล้วรายงานผลกลับไปให้ user ทราบเสมอ\n"
    "ห้ามทำ: งานหลายขั้นตอน/หลาย dialog ต่อกัน, การกระทำที่ไม่แน่ใจผลลัพธ์, หรือ action ใดๆ ที่ทำลาย/ลบ/แก้ไขถาวร — "
    "กรณีเหล่านี้ให้ตอบ (ไม่เรียก computer เพิ่ม) อธิบายว่าพบอะไรและให้ user มาจัดการเอง"
)

# Same protection extended to ordinary, human-supervised turns (not just
# awake-fired ones): an ambiguous request ("จัดการโฟลเดอร์ Downloads ให้หน่อย")
# should never let computer casually reach a Delete/Trash-looking control just
# because the model interpreted "จัดการ" broadly. Mirrors _DESTRUCTIVE_MARKERS
# in tools/computer_use.py (kept as a separate literal here — that module's
# marker list is import-guarded for LLM-free unit tests and this check must
# stay a plain regex, no cross-import needed for a same-content check).
_DESTRUCTIVE_INTENT_RE = re.compile(
    # "เอา...ออก" ("take X out") is natural Thai for remove/uninstall — the
    # object noun sits BETWEEN เอา and ออก ("เอาแอปนี้ออกจากเครื่อง"), so a
    # literal "เอาออก" substring never matches real sentences; เอา.{0,20}ออก
    # bridges that gap without being so wide it swallows unrelated text.
    #
    # Bare "ลบ" needs the (?<![ผหก]) exclusion — Thai has no spaces, so \b
    # word-boundary matching does NOT work here. Plain substring matching
    # instead false-positives on ผลบวก ("sum", math), ผลบอล ("football
    # results"), หลบ ("dodge"), กลบ ("bury/cover") — common Thai words that
    # happen to contain "ลบ". Excluding the single character immediately
    # before "ลบ" (ผ/ห/ก) rules out all four without a real Thai
    # word-segmentation tokenizer. Known residual gap: "ลบ" is also the Thai
    # word for mathematical "minus/subtract" (e.g. "20 ลบ 5"), a genuine
    # polysemy no regex can resolve — low practical risk here since this only
    # relaxes an ADDITIONAL safety net (the awake-fired hard block is
    # unaffected either way).
    r"(?<![ผหก])ลบ|เอา.{0,20}ออก|ถังขยะ|ถอนการติดตั้ง|ลบล้าง|ล้างข้อมูล"
    r"|\bdelete\b|\bremove\b|\btrash\b|\buninstall\b|\berase\b|\bformat\b|\bwipe\b",
    re.IGNORECASE,
)


# Names of the tools bound in the running graph (set by build_graph): the code-enforced rows of tool_claim_guard
# apply only to a tool the agent really has this run.
_BOUND_TOOL_NAMES: set[str] = set()


def _discard_streamed_answer(config: RunnableConfig | None) -> None:
    """Tell the front end to drop an answer it already streamed, because the agent is about to replace it."""
    callbacks = (config or {}).get("callbacks")
    if callbacks is None:
        return
    handlers = callbacks if isinstance(callbacks, (list, tuple)) else (getattr(callbacks, "handlers", ()) or ())
    for handler in handlers:
        withdraw = getattr(handler, "on_superseded_answer", None)
        if callable(withdraw):
            withdraw()


def _last_final_ai(messages: list):
    """The last AI message that is an answer (not a tool call), or None."""
    return next((m for m in reversed(messages) if isinstance(m, AIMessage) and not (getattr(m, "tool_calls", None) or [])), None)


def _enforce_tool_claims(out: dict, trimmed: list, seeded: list, new_msgs: list, query: str,
                         config: RunnableConfig) -> tuple[dict, list, dict | None]:
    """Code-driven follow-up: the request needs a tool that never ran this turn and the answer claims its result.

    Withdraw that draft and resume the agent once with a message that names the tool; the resume message itself is not kept in
    the history.  Returns (out, new_msgs, rule that is STILL unbacked after the resume, else None); the caller appends the
    honest note for that rule."""
    attachments = bool(((config or {}).get("configurable") or {}).get("file_attachments"))
    rules = tool_claim_guard.rules_for(query, _BOUND_TOOL_NAMES, has_attachments=attachments)
    if not rules:
        return out, new_msgs, None
    evidence = [*seeded, *new_msgs]
    last_ai = _last_final_ai(new_msgs)
    content = str(last_ai.content or "").strip() if last_ai is not None else ""
    if last_ai is not None and (last_ai.response_metadata or {}).get("finish_reason") == "length":
        return out, new_msgs, None    # a cut-off answer is the truncation path's business, not a claim
    any_tool_ran = any(getattr(m, "tool_calls", None) for m in evidence)
    rule = tool_claim_guard.unbacked_claim(rules, evidence, content, empty_is_claim=any_tool_ran)
    if rule is None:
        return out, new_msgs, None
    log.warning("[tool-claim-guard] %s never ran but the answer claims it; resuming the agent once", rule["tool"])
    if last_ai is not None and content:
        _discard_streamed_answer(config)
    resume = context_budget.continue_note(tool_claim_guard.continue_message(rule))
    resumed = [m for m in out["messages"] if m is not last_ai] + [resume]
    out = _REACT.invoke({"messages": resumed}, config={**config, "recursion_limit": RECURSION_LIMIT})
    new_msgs = [m for m in out["messages"][len(trimmed):]
                if not (isinstance(m, HumanMessage) and m.content == resume.content)]
    final = _last_final_ai(new_msgs)
    still = tool_claim_guard.unbacked_claim([rule], [*seeded, *new_msgs], str(final.content or "") if final is not None else "")
    return out, new_msgs, still


def _with_directive(msgs: list, idx: int, directive: str) -> list:
    """The messages with a directive in front of message ``idx``, kept in its turn notes."""
    notes = turn_notes(msgs[idx]) or {}
    patched = list(msgs)
    patched[idx] = with_turn_notes(msgs[idx], f"{directive}\n\n{notes.get('before') or ''}", notes.get("after") or "")
    return patched


def _force_plan_or_directive(msgs: list) -> tuple[list, list]:
    """Deterministic research intercept — single path, no nudge-vs-nudge fallback.

    When the latest user turn is an explicit research/search command, the planner
    (the authority on simple/complex) decides:
      • complex → SEED create_plan in code: append AIMessage(tool_call) + ToolMessage(plan)
        so create_plan firing is code-GUARANTEED, not left to the non-deterministic model
        (a prompt nudge can be ignored on a bad roll; a seeded tool result cannot).
      • simple  → soft directive nudge (single-topic search → web_search direct).

    Returns (msgs_for_agent, seeded). `seeded` is the [AIMessage, ToolMessage] pair that
    MUST be persisted by the caller (react_node returns it) so the plan call appears in
    cross-turn history and the slice `out[len(trimmed):]` does not drop it.
    `seeded` is [] for the simple/no-match cases. A directive goes into the message's turn notes (react.with_turn_notes): it
    is persisted with the message, so the next turn's prompt starts with the same bytes.
    """
    if not msgs:
        return msgs, []
    idx = next((i for i in range(len(msgs) - 1, -1, -1)
                if isinstance(msgs[i], HumanMessage)), None)
    if idx is None:
        return msgs, []
    content = str(msgs[idx].content)

    # Awake-FIRED pin — checked before anything else: this turn's own content,
    # not a keyword match, proves nobody is watching the screen right now, so
    # the unsupervised-turn scope must apply regardless of what else the fired
    # task text happens to contain.
    if content.startswith(_AWAKE_FIRED_PREFIX):
        from tools.computer_use import set_computer_turn_scope
        set_computer_turn_scope(action_max=_AWAKE_COMPUTER_ACTION_MAX, block_destructive=True)
        log.info("[awake-fired-intercept] computer scoped to max=%d, destructive blocked", _AWAKE_COMPUTER_ACTION_MAX)
        return _with_directive(msgs, idx, _AWAKE_FIRED_SCOPE_DIRECTIVE), []

    # Chart pin: a chart request is a tool call (plot), stated in the turn itself.  BEFORE the search verbs so
    # "ค้นหาราคา BTC แล้ววาดกราฟ" keeps the chart rung (the directive allows web_search first when live data is asked for).
    if "plot" in _BOUND_TOOL_NAMES and tool_claim_guard.chart_directive_applies(content):
        log.info("[chart-intercept] chart directive injected (chars=%d)", len(content))
        return _with_directive(msgs, idx, tool_claim_guard.CHART_DIRECTIVE), []

    if content.startswith(("[CHART DIRECTIVE", "[SEARCH DIRECTIVE")) or not _SEARCH_VERB_RE.search(content):
        return msgs, []

    # research-verb detected → planner classifies simple vs complex
    try:
        result = _plan(content)
    except Exception as e:
        log.warning("[force-plan] planner failed (%s) → soft directive", e)
        result = {"mode": "simple"}

    if result.get("mode") == "complex" and result.get("plan"):
        plan_text = _format_plan(result["plan"])
        tcid = "forced_" + uuid.uuid4().hex[:8]
        ai = AIMessage(content="[planning]",
                       tool_calls=[{"name": "create_plan", "args": {"query": content}, "id": tcid}])
        tm = ToolMessage(content=plan_text, tool_call_id=tcid, name="create_plan")
        log.info("[force-plan] create_plan seeded (%d steps)", len(result["plan"]))
        _emit_plan(plan_text)  # fire before _REACT.invoke so plan appears before web tools in UI
        return list(msgs) + [ai, tm], [ai, tm]

    # simple research query → soft directive nudge
    log.info("[search-intercept] soft directive injected (simple, chars=%d)", len(content))
    return _with_directive(msgs, idx, _SEARCH_DIRECTIVE), []


class V2State(TypedDict):
    messages: Annotated[list, add_messages]  # cross-turn (outer MemorySaver)


_REACT = None  # set by build_graph
_SYNTH_LLM = None   # cached synthesis LLM (no-thinking, max_tokens=4096)
_PRIMARY_RECOVERY_LLM = None  # empty-answer recovery on the main agent's cached prefix
_PRIMARY_RECOVERY_THINKING = None
_COMPACT_LLM = None  # cached compact-summarizer LLM (no-thinking, max_tokens=250)
_COMPACT_BASE_LLM = None  # summarizer on the main agent's system+tools prefix (see _compact_base_request)


def invalidate_llm_cache() -> None:
    """Drop model-bound helper clients after runtime model/budget changes."""
    global _SYNTH_LLM, _COMPACT_LLM, _COMPACT_BASE_LLM, _PRIMARY_RECOVERY_LLM, _PRIMARY_RECOVERY_THINKING
    _SYNTH_LLM = None
    _COMPACT_LLM = None
    _COMPACT_BASE_LLM = None
    _PRIMARY_RECOVERY_LLM = None
    _PRIMARY_RECOVERY_THINKING = None

# Compaction policy forked from Agent MAX VLM.
# The trigger is the user's percentage of context_budget.max_tokens() (user_settings.compact_percent, chosen in the UI).
_COMPACT_RESET_GAP = 0.05  # cooldown หายเมื่อ context ลงต่ำกว่าจุดเริ่มย่อ 5%
_COMPACT_MIN_MSGS = 4     # ต้องมีอย่างน้อย 4 messages ถึงจะ compact
_COMPACT_STRIP_MAX_CHARS = 5000  # stripped H+A pairs ≤ this → skip LLM summarization
# A turn boundary is a usable cut only if it summarizes at least this share of
# the history. When one long tool loop dominates, the nearest boundary sits at
# its start (~10-15%): that compaction frees almost nothing, the cooldown never
# lifts, and the history grows to the ceiling where the sliding window moves the
# prompt prefix every step (a cold prefill each step).
_COMPACT_MIN_SUMMARIZED_SHARE = 0.30


def _message_text_content(message) -> str:
    """Plain text of a message whose content may be a list of blocks."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if not isinstance(block, dict) or block.get("type") in (None, "text")
        )
    return str(content or "")


def _drop_leading_tool_messages(msgs: list) -> list:
    """A trim/compaction front cut can land between an AIMessage(tool_calls)
    and its ToolMessage, leaving an orphan ToolMessage at the window start that
    the chat template rejects. Drop leading ToolMessages until the window starts
    on a clean boundary."""
    i = 0
    while i < len(msgs) and isinstance(msgs[i], ToolMessage):
        i += 1
    return msgs[i:] if i else msgs


def _compact_keep_share(current_tokens: int, trigger: float) -> float:
    """Share of the conversation a compaction keeps, so that the request ends halfway between the static part and the trigger.

    At the trigger that is half. A long turn overshoots it (compaction runs between turns); keeping half then would leave
    little room before the next compaction, and each one makes the server read the kept part again.
    """
    static = context_budget.static_tokens()
    room = trigger * context_budget.max_tokens() - static
    return min(0.5, max(0.1, room / 2 / max(1, current_tokens - static)))


def _find_turn_cut(msgs: list, keep_share: float = 0.5) -> int:
    """Return index to cut msgs[:index] for summarization, keeping ~``keep_share`` of total chars.

    Primary: cut just before a HumanMessage (turn boundary).
    Fallback: cut at message boundary if no turn cut is possible (e.g. single huge turn).
    Returns 0 if no suitable cut found.
    """
    if len(msgs) < 2:
        return 0

    total = sum(len(str(m.content)) for m in msgs)
    target = int(total * (1 - keep_share))

    # Collect (index, cumulative_chars_before) for each valid turn-boundary cut
    # that summarizes a real share of the history.
    cuts = []
    cumulative = 0
    for i, m in enumerate(msgs):
        if isinstance(m, HumanMessage) and i > 0 and cumulative >= total * _COMPACT_MIN_SUMMARIZED_SHARE:
            cuts.append((i, cumulative))
        cumulative += len(str(m.content))

    if cuts:
        # Pick the turn boundary whose chars_before is closest to target
        best_idx, _ = min(cuts, key=lambda c: abs(c[1] - target))
        if best_idx > 0:
            return best_idx

    # Fallback: cut at message boundary closest to the target (single huge turn).
    # Must not split a tool call/result pair: a cut landing on a ToolMessage
    # makes kept[0] an orphan ToolMessage that the chat template rejects.
    # Advance past ToolMessages to a clean boundary; if none exists before the
    # end, return 0 (skip compaction this turn — degrade, never raise).
    cumulative = 0
    for i, m in enumerate(msgs[:-1]):   # keep at least 1 message
        cumulative += len(str(m.content))
        if cumulative >= target:
            cut = i + 1
            while cut < len(msgs) and isinstance(msgs[cut], ToolMessage):
                cut += 1
            return cut if cut < len(msgs) else 0

    return 0


def _compact_base_request():
    """(system_text, tools) of the live agent's request when the active model
    summarizes ON the main prefix, else None.

    Enabled per model by ``config.compact_on_base_prefix_enabled()`` (slow
    prefill, e.g. SSD-streamed experts): the separate summarizer request (system
    prompt WITHOUT tool schemas) shares only a short prefix with the agent, so
    each heavy compaction cold-prefills the whole system block. Sending the
    identical system text + tools on the main cache tenant reuses it.
    """
    try:
        import config as _config
        enabled = getattr(_config, "compact_on_base_prefix_enabled", None)
        if enabled is None or enabled() is not True:
            return None
        import react as _react
        system = get_system_prompt()
        if not system:
            return None
        return system, (_react.active_tools() or None)
    except Exception:
        return None


_COMPACT_BASE_THINKING_BUDGET = 128  # reasoning allowed when the agent's own render is thinking-on


def _get_compact_base_llm(tools):
    """Summarizer on the agent's base prefix. It must send the SAME
    enable_thinking as the agent: with thinking on, the reasoning is capped by a
    small budget and the answer follows."""
    global _COMPACT_BASE_LLM
    try:
        import react as _react
        thinking = _react.active_static_thinking()
    except Exception:
        thinking = True
    if _COMPACT_BASE_LLM is None or getattr(_COMPACT_BASE_LLM, "_endeavor_thinking", None) != thinking:
        if thinking:
            built = build_llm(apc_cache=True, temperature=0.1,
                              max_tokens=_COMPACT_BASE_THINKING_BUDGET + 450,
                              extra_body={"enable_thinking": True},
                              thinking_budget_override=_COMPACT_BASE_THINKING_BUDGET)
        else:
            built = build_llm(apc_cache=True, temperature=0.1, max_tokens=250,
                              extra_body={"enable_thinking": False})
        try:
            object.__setattr__(built, "_endeavor_thinking", thinking)
        except Exception:
            pass
        _COMPACT_BASE_LLM = built
    return _COMPACT_BASE_LLM.bind_tools(tools) if tools else _COMPACT_BASE_LLM


def _get_compact_llm():
    global _COMPACT_LLM
    if _COMPACT_LLM is None:
        _COMPACT_LLM = build_llm(
            apc_cache=False,
            temperature=0.1,
            max_tokens=250,
            extra_body={"enable_thinking": False},
        )
    return _COMPACT_LLM


def _get_synth_llm():
    global _SYNTH_LLM
    if _SYNTH_LLM is None:
        _SYNTH_LLM = build_llm(
            apc_cache=False,
            temperature=0.1,
            max_tokens=4096,  # no-thinking → the whole budget is answer text
            extra_body={"enable_thinking": False},
        )
    return _SYNTH_LLM


def _get_primary_recovery_llm():
    """Empty-answer recovery LLM that keeps the main agent's request prefix.

    Forked from Agent MAX VLM:
    - Matches ``react.active_static_thinking()``: with thinking on it sends
      ``enable_thinking=True`` with a small fixed budget, because some chat
      templates render the thinking state into the system block and flipping it
      would share no cached prefix.
    - Uses the main APC tenant (``apc_cache=True``) so the cached main prefix is
      reused instead of a cold prefill.
    - Binds the exact active toolset so tool schemas stay byte-stable; any tool
      call in the reply is rejected by the caller.
    """
    global _PRIMARY_RECOVERY_LLM, _PRIMARY_RECOVERY_THINKING
    try:
        import react as _react
        thinking = _react.active_static_thinking()
        tools = _react.active_tools()
    except Exception:
        thinking, tools = True, []
    if _PRIMARY_RECOVERY_LLM is None or _PRIMARY_RECOVERY_THINKING != thinking:
        if thinking:
            llm = build_llm(
                apc_cache=True,
                temperature=0.1,
                max_tokens=4096,
                extra_body={"enable_thinking": True},
                thinking_budget_override=_PRIMARY_RECOVERY_THINKING_BUDGET,
            )
        else:
            llm = build_llm(
                apc_cache=True,
                temperature=0.1,
                max_tokens=4096,
                extra_body={"enable_thinking": False},
            )
        if tools:
            llm = llm.bind_tools(list(tools))
        _PRIMARY_RECOVERY_LLM = llm
        _PRIMARY_RECOVERY_THINKING = thinking
    return _PRIMARY_RECOVERY_LLM


def _strip_tool_messages(msgs: list) -> list:
    """Keep only HumanMessage + AIMessage-without-tool_calls with non-empty content.

    Drops ToolMessages and AIMessages that only carry tool_calls (no final text).
    Used by _compact_core to shrink msgs_to_sum before deciding whether to LLM-summarize.
    """
    return [
        m for m in msgs
        if isinstance(m, HumanMessage)
        or (
            isinstance(m, AIMessage)
            and not (getattr(m, "tool_calls", None) or [])
            and _message_text_content(m).strip()
        )
    ]


def _compact_core(msgs_to_sum: list) -> str:
    """Hybrid compaction: strip ToolMessages first, LLM-summarize only when stripped pairs still large.

    Fast path (stripped chars ≤ _COMPACT_STRIP_MAX_CHARS):
      Format H+A pairs directly — no LLM call.
    Heavy path (stripped chars > threshold):
      LLM summarize the stripped pairs (not the originals — avoids feeding tool JSON noise).
    """
    stripped = _strip_tool_messages(msgs_to_sum)
    stripped_chars = sum(len(_message_text_content(m)) for m in stripped)

    if stripped_chars <= _COMPACT_STRIP_MAX_CHARS:
        if not stripped:
            return f"({len(msgs_to_sum)} earlier messages — tool interactions only)"
        lines = []
        for m in stripped:
            role = "User" if isinstance(m, HumanMessage) else "Assistant"
            content = _message_text_content(m).strip()[:500]
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    # Heavy path: LLM summarize stripped H+A pairs
    return _summarize_for_compact(stripped)


def _summarize_for_compact(msgs: list) -> str:
    """LLM call to summarize old messages into a compact English digest (≤1000 chars)."""
    lines = []
    for m in msgs:
        role = type(m).__name__.replace("Message", "")
        content = _message_text_content(m).strip()
        if content:
            lines.append(f"{role}: {content[:300]}")

    if not lines:
        return f"({len(msgs)} earlier messages — no content)"

    task = (
        "TASK (one-off — ignore your usual role for this message): "
        "summarize the following conversation segment in English. "
        "Be concise. Preserve key decisions, requirements, unresolved issues, "
        "and exact identifiers/paths when important. "
        "Max 1000 characters total.\n\n" + "\n".join(lines)
    )
    # Summarizer output is internal state, never part of the user's answer:
    # an empty callbacks list keeps its tokens out of the UI stream.
    base = _compact_base_request()
    if base is not None:
        try:
            resp = _get_compact_base_llm(base[1]).invoke(
                [SystemMessage(content=base[0]), HumanMessage(content=task)], config={"callbacks": []})
            text = _message_text_content(resp).strip()
            if text and not (getattr(resp, "tool_calls", None) or []):
                return text[:1000]
            log.warning("[compact] base-prefix summary came back empty (tool call?); using the separate summarizer")
        except Exception as e:
            log.warning(f"[compact] base-prefix summary failed ({type(e).__name__}); using the separate summarizer")
    try:
        llm = _get_compact_llm()
        # Reuse the main agent's system prompt (not a dedicated "summarizer" persona) so this
        # call shares the cached [base_prompt] prefix instead of evicting it from the shared
        # mlx_vlm.server prompt cache — keeps the segment warm right before the post-compact turn
        # needs it (V2-PF03: a distinct system message here caused full ~19.6k cache-miss reprocess).
        resp = llm.invoke([
            SystemMessage(content=get_system_prompt()),
            HumanMessage(content=task),
        ], config={"callbacks": []})
        text = _message_text_content(resp).strip()
        return text[:1000] if text else f"({len(msgs)} earlier messages)"
    except Exception as e:
        log.warning(f"[compact] summarize failed: {e}")
        return f"({len(msgs)} earlier messages — summary unavailable)"


# Deterministic tool facts carried inside the single carryover summary
# (forked from Agent MAX VLM). Presentation only, never a second memory store.
_COMPACT_TOOL_MAX_CHARS = 1000
_COMPACT_TOOL_HEADER = '[Tool facts]'
_COMPACT_TOOL_META = '_compact_tool_facts_v1'


def _compact_fact_suffix(tools: list[str]) -> str:
    """One renderer for publication and exact trailing-suffix removal."""
    return ('\n\n' + _COMPACT_TOOL_HEADER + '\n' + '\n'.join('- ' + fact for fact in tools)) if tools else ''


def _compact_safe_fact(value) -> str:
    """Conservative allowlist input: whole short lines, no credentials/controls."""
    if not isinstance(value, str) or not value.strip() or len(value) > 320:
        return ''
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        return ''
    if re.search(r'\b[A-Z][A-Z0-9_]{2,}\s*=', value):
        return ''
    if re.search(r'https?://\S*[@?#]', value, re.I):
        return ''
    if re.search(r'(?i)(secret|password|passwd|credential|authorization|bearer|'
                 r'api[_ -]?key|access[_ -]?token|token\s*[:=]|private[_ -]?key|'
                 r'\bsk-[\w-]+|\bgh[pousr]_[\w]+|/\.ssh/|/\.env(?:\b|/)|'
                 r'\.agent_token|-----BEGIN)', value):
        return ''
    return value.strip()


def _compact_safe_url(value) -> str:
    value = _compact_safe_fact(value)
    try:
        parsed = urlparse(value)
    except ValueError:
        return ''
    # Omit (rather than rewrite) signed/query/credential URLs and non-web schemes.
    if parsed.scheme not in {'http', 'https'} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        return ''
    return value


def _compact_bound_tool_facts(lines: list[str]) -> list[str]:
    """Exact deduplication and bounded recency; no semantic key inference."""
    recent = {}
    for raw in lines:
        line = _compact_safe_fact(raw)
        if line:
            recent.pop(line, None)
            recent[line] = None
    kept, size = [], len(_COMPACT_TOOL_HEADER)
    for line in reversed(recent):
        cost = len(line) + 3  # newline + bullet
        if size + cost <= _COMPACT_TOOL_MAX_CHARS:
            kept.append(line)
            size += cost
    return list(reversed(kept))


def _compact_tool_facts(messages: list) -> list[str]:
    """Pair by unique call ID AND producer name; never mine file/stdout bodies."""
    pending, seen, facts = {}, set(), []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                ident = call.get('id')
                pending[ident] = call if ident and ident not in seen else None
                seen.add(ident)
        elif isinstance(message, ToolMessage):
            call = pending.pop(message.tool_call_id, None)
            if not call or message.name != call.get('name'):
                continue
            name, args = message.name, call.get('args') or {}
            if not isinstance(args, dict):
                continue
            artifact = message.artifact if isinstance(message.artifact, dict) else {}
            result = 'result error' if message.status == 'error' else 'result received'
            if name in {'read_file', 'read_image', 'edit'}:
                path = _compact_safe_fact(args.get('source' if name == 'read_image' else 'path'))
                if path.startswith(('http:', 'https:')):
                    path = _compact_safe_url(path)
                if path:
                    mode = args.get('mode') if name == 'edit' else None
                    operation = f'; mode={mode}' if isinstance(mode, str) and mode in {'create', 'append', 'replace', 'line', 'batch'} else ''
                    facts.append(f'{name} requested path={path}{operation}; {result}')
            elif name in {'bash', 'python_exec'}:
                if message.status == 'error':
                    facts.append(f'{name} result error')
                    continue
                code = artifact.get('exit_code')
                if type(code) is int and -255 <= code <= 255:
                    facts.append(f'{name} exit_code={code}')
            elif name in {'web_search', 'browse_url', 'recall_web'}:
                if message.status == 'error':
                    facts.append(f'{name} result error')
                    continue
                urls = [args.get('url')] + (args.get('urls') if isinstance(args.get('urls'), list) else [])
                for raw in urls[:4]:
                    url = _compact_safe_url(raw)
                    if url:
                        facts.append(f'{name} source: {url}')
    return _compact_bound_tool_facts(facts)


def _compact_fact_parts(messages: list) -> tuple[list, list[str]]:
    """Prose belongs to the summarizer; only project-owned tool metadata carries."""
    prose, tools = [], []
    for message in messages:
        text = message.content
        if isinstance(message, AIMessage) and message.additional_kwargs.get('_carryover'):
            raw = message.additional_kwargs.get(_COMPACT_TOOL_META)
            carried = _compact_bound_tool_facts(raw if isinstance(raw, list) else [])
            tools.extend(carried)
            suffix = _compact_fact_suffix(carried)
            if suffix and isinstance(text, str) and text.endswith(suffix):
                message = message.model_copy(update={'content': text[:-len(suffix)]})
        prose.append(message)
    tools.extend(_compact_tool_facts(messages))
    return prose, _compact_bound_tool_facts(tools)


def _build_compaction(msgs: list, cut_idx: int) -> tuple[list, list]:
    """Order-correct compaction primitive — single source for react_node (auto)
    and force_compact (manual /compact) so the two cannot drift.

    add_messages always APPENDS; the only way to land the summary *before* the
    kept tail in persisted state is to remove ALL messages and re-add
    [summary] + kept(new ids) in order. Removing only the summarized prefix and
    appending the summary leaves it AFTER the newer kept messages, scrambling
    the next turn's history.

    Returns (state_update, window):
      state_update — RemoveMessage(all) + [summary] + kept(new ids); feed to the
                     add_messages reducer (update_state, or a node return value).
      window       — [summary] + kept(new ids); the order-correct list to trim
                     for the current invoke.
    """
    prefix = msgs[:cut_idx]
    prose, tools = prefix, []
    try:
        prose, tools = _compact_fact_parts(prefix)
    except Exception:
        log.warning('[compact] deterministic facts unavailable')
    try:
        summary_text = _compact_core(prose)
    except Exception:
        log.warning('[compact] prose summary unavailable')
        summary_text = f"({cut_idx} earlier messages — summary unavailable)"
    summary_meta = {"_carryover": True, _COMPACT_TOOL_META: tools}
    # Tag carry-over messages so run_turn_core's final-answer scan (which sees
    # this node's whole flat "messages" return — summary + kept + this turn's
    # answer alike) can tell re-added old state apart from a genuinely new
    # answer. Without this, every compaction re-emits the kept tail's prior
    # answers as if they were fresh.
    summary_text += _compact_fact_suffix(tools)
    kept_tail = list(msgs[cut_idx:])
    if not any(isinstance(m, HumanMessage) for m in kept_tail):
        # The cut fell inside the current turn (one long tool loop): keep that
        # turn's request in the window, right after the summary, so the model
        # and every _last_human_content() reader still see it.
        last_human = next((m for m in reversed(msgs[:cut_idx]) if isinstance(m, HumanMessage)), None)
        if last_human is not None:
            kept_tail = [last_human] + kept_tail
    summary_msg = AIMessage(
        content=f"[Context summary — {cut_idx} earlier messages]\n{summary_text}",
        additional_kwargs=summary_meta,
    )
    all_removes = [RemoveMessage(id=m.id) for m in msgs if getattr(m, "id", None)]
    window = [summary_msg] + [
        m.model_copy(update={
            "id": str(uuid.uuid4()),
            "additional_kwargs": {**(m.additional_kwargs or {}), "_carryover": True},
        })
        for m in kept_tail
    ]
    return all_removes + window, window


def summarize_history(app, config: dict) -> dict:
    """Return stats + LLM-generated topic list for the loaded history thread.

    Returns:
        {
          "total": int,       # total messages in state
          "turns": int,       # human turns (= conversation rounds)
          "topics": str,      # short Thai bullet list of topics, or fallback text
        }
    """
    msgs = list((app.get_state(config).values or {}).get("messages", []))
    total = len(msgs)
    turns = sum(1 for m in msgs if isinstance(m, HumanMessage))

    if total == 0:
        return {"total": 0, "turns": 0, "topics": "(ยังไม่มี history)"}

    # Build condensed text from human messages only (≤60 chars each) for topic extraction
    human_lines = []
    for m in msgs:
        if isinstance(m, HumanMessage):
            text = (m.content or "").strip()[:60]
            if text:
                human_lines.append(f"- {text}")

    if not human_lines:
        return {"total": total, "turns": turns, "topics": "(ไม่สามารถดึงหัวข้อได้)"}

    prompt = (
        "จากรายการคำถาม/คำสั่งของ user ด้านล่าง "
        "สรุปเป็นหัวข้อหลัก 3-5 ข้อ (bullet สั้น ไม่เกิน 10 คำต่อข้อ) ใน**ภาษาไทย**:\n\n"
        + "\n".join(human_lines[:40])  # cap at 40 turns
        + "\n\nตอบเฉพาะ bullet list เท่านั้น ไม่ต้องอธิบายเพิ่ม"
    )
    try:
        llm = _get_compact_llm()
        resp = llm.invoke([HumanMessage(content=prompt)])
        topics = (resp.content or "").strip()[:500]
    except Exception as e:
        log.warning(f"[history] topic summary failed: {e}")
        topics = "(สรุปหัวข้อไม่ได้)"

    return {"total": total, "turns": turns, "topics": topics}


def force_compact(app, config: dict) -> dict:
    """Manual compaction — same logic as auto compact in react_node but bypasses pct gate.

    Returns {"cut": N, "before": tokens_before, "after": tokens_after}
    or {"error": reason} if compaction was not possible.
    """
    state = app.get_state(config)
    msgs = list(state.values.get("messages", []))

    if len(msgs) < _COMPACT_MIN_MSGS:
        return {"error": f"ต้องมีอย่างน้อย {_COMPACT_MIN_MSGS} messages (ปัจจุบัน {len(msgs)})"}

    cut_idx = _find_turn_cut(msgs)
    if cut_idx <= 0:
        return {"error": "ไม่พบ turn boundary ที่เหมาะสมสำหรับตัด"}

    before = context_budget.note_state(render_turn_notes(msgs))

    # Order-correct rebuild (remove ALL + re-add [summary] + kept) shared with
    # react_node's auto-compact so the two paths can't drift.
    state_update, _ = _build_compaction(msgs, cut_idx)
    app.update_state(config, {"messages": state_update})

    state_after  = app.get_state(config)
    msgs_after   = list(state_after.values.get("messages", []))
    after        = context_budget.note_state(render_turn_notes(msgs_after))

    ctx_stats["cooldown"] = True
    ctx_stats["compact_msg"] = cut_idx

    return {"cut": cut_idx, "before": before, "after": after}


_PINNED_DOC_BATCH_MAX = 4
_PIN_GENERIC_EN = {'the','a','an','this','that','file','files','document','documents','read','show','tell','summarize','summary','please','what','which','how','compare','all','pinned','pin'}


def _pinned_read_request(path: str, user_query: str) -> dict:
    request = {"path": path, "user_query": user_query}
    quoted = [next(v for v in groups if v) for groups in re.findall(r'"([^"\n]{2,80})"|“([^”\n]{2,80})”|\'([^\'\n]{2,80})\'', user_query)]
    file_exts = {'pdf','doc','docx','xls','xlsx','csv','txt','md','json','png','jpg','jpeg','gif','bmp','webp','heic','heif','tif','tiff'}
    terms = []
    for term in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.%/-]{1,39}", user_query):
        low = term.lower().strip('./-')
        suffix = low.rsplit('.', 1)[-1] if '.' in low else ''
        if len(low) < 2 or low in _PIN_GENERIC_EN or low in file_exts or suffix in file_exts:
            continue
        if any(ch.isdigit() for ch in term) or (term.isupper() and len(term) <= 12):
            terms.append(term)
    terms = list(dict.fromkeys(quoted + terms))[:8]
    if terms:
        request['contains_any'] = terms
        request['context_lines'] = 5
        ext = os.path.splitext(path)[1].lower()
        if ext in {'.pdf','.doc','.docx'}: request['doc_mode'] = 'section'
        elif ext in {'.xlsx','.xls'}: request['doc_mode'] = 'row'
    return request


def _pinned_file_blocks(result: str, paths: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    ok, failures, text = [], [], str(result or '')
    for idx, path in enumerate(paths):
        marker = f"[file:{path}]\n"; start = text.find(marker)
        if start < 0:
            failures.append({'path': path, 'reason': 'read_file ไม่คืนผลสำหรับไฟล์นี้'}); continue
        start += len(marker)
        nexts = [p for other in paths[idx+1:] if (p := text.find(f"[file:{other}]\n", start)) >= 0]
        body = text[start:min(nexts) if nexts else len(text)].lstrip()
        if body.startswith('[error]'): failures.append({'path': path, 'reason': body.splitlines()[0][:240]})
        else: ok.append(path)
    return ok, failures


def _pinned_image_blocks(result: str, paths: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    text = str(result or ''); ok, failures = [], []
    if len(paths) == 1 and not text.startswith('[image:1 '):
        return ([], [{'path': paths[0], 'reason': text.splitlines()[0][:240]}]) if text.lstrip().lower().startswith('[error]') else ([paths[0]], [])
    for i, path in enumerate(paths, 1):
        marker = f"[image:{i} {path}]\n"; start = text.find(marker)
        if start < 0: failures.append({'path': path, 'reason': 'read_image ไม่คืนผลสำหรับภาพนี้'}); continue
        start += len(marker); nxt = text.find(f"[image:{i+1} ", start) if i < len(paths) else len(text)
        body = text[start:nxt if nxt >= 0 else len(text)].lstrip().lower()
        if body.startswith('[error]') or 'direct vision deferred' in body: failures.append({'path': path, 'reason': body.splitlines()[0][:240]})
        else: ok.append(path)
    return ok, failures


def _seed_pinned_files(msgs: list, query: str, *, tool_config: RunnableConfig | None = None) -> tuple[list, list, dict]:
    cfg = dict(((tool_config or {}).get('configurable') or {}))
    paths = [str(p) for p in (cfg.get('pinned_files') or [])[:_PINNED_FILE_MAX] if str(p).strip()]
    raw_failures = [dict(x) for x in (cfg.get('pinned_failures') or []) if isinstance(x, dict)]
    user_query = str(cfg.get('pinned_user_query') or query or '').strip()
    status = {'requested': len(paths) + len(raw_failures), 'success': [], 'failures': raw_failures}
    if not paths: return msgs, [], status
    images = [p for p in paths if os.path.splitext(p)[1].lower() in _PINNED_IMAGE_EXTS]
    docs = [p for p in paths if p not in set(images)]
    seeded = []
    if docs:
        from tools.read_file import read_file
        for offset in range(0, len(docs), _PINNED_DOC_BATCH_MAX):
            batch = docs[offset:offset+_PINNED_DOC_BATCH_MAX]; reqs = [_pinned_read_request(p, user_query) for p in batch]
            args = {'requests': reqs}; _phase(f"📌 กำลังอ่านไฟล์ Pin {offset+1}-{offset+len(batch)}/{len(docs)}…")
            try: result = str(read_file.invoke(args, config=tool_config or {}))
            except Exception as exc: result = f"[error] pinned read_file failed: {exc}"
            ok, fails = ([], [{'path': p, 'reason': result.splitlines()[0][:240]} for p in batch]) if result.startswith('[error]') and '[file:' not in result else _pinned_file_blocks(result, batch)
            tcid = 'pinned_read_file_' + uuid.uuid4().hex[:8]
            seeded += [AIMessage(content='', tool_calls=[{'name':'read_file','args':args,'id':tcid}]), ToolMessage(content='[PINNED DOCUMENT EVIDENCE — current turn only]\n'+result, tool_call_id=tcid, name='read_file')]
            no_match = [str(x.get('path') or '') for x in fails if str(x.get('reason') or '').startswith('[error] no matches for ')]
            final_fails = [x for x in fails if str(x.get('path') or '') not in set(no_match)]; success = set(ok)
            if no_match:
                fb_args = {'requests': [{'path': p, 'user_query': user_query} for p in no_match]}
                try: fb = str(read_file.invoke(fb_args, config=tool_config or {}))
                except Exception as exc: fb = f"[error] pinned read_file fallback failed: {exc}"
                fb_ok, fb_fail = ([], [{'path':p,'reason':fb.splitlines()[0][:240]} for p in no_match]) if fb.startswith('[error]') and '[file:' not in fb else _pinned_file_blocks(fb, no_match)
                success.update(fb_ok); final_fails += fb_fail
                tid = 'pinned_read_file_fallback_' + uuid.uuid4().hex[:8]
                seeded += [AIMessage(content='', tool_calls=[{'name':'read_file','args':fb_args,'id':tid}]), ToolMessage(content='[PINNED DOCUMENT FALLBACK EVIDENCE — current turn only]\n'+fb, tool_call_id=tid, name='read_file')]
            status['success'] += [p for p in batch if p in success]; status['failures'] += final_fails
    if images:
        from tools.read_image import read_image
        src = images[0] if len(images) == 1 else images; args = {'source': src, 'detail': 'overview'}
        _phase(f"📌 กำลังดูภาพ Pin {len(images)} ภาพ…")
        try: result = str(read_image.invoke(args, config=tool_config or {}))
        except Exception as exc: result = f"[error] pinned read_image failed: {exc}"
        ok, fails = _pinned_image_blocks(result, images); status['success'] += ok; status['failures'] += fails
        tid = 'pinned_read_image_' + uuid.uuid4().hex[:8]
        seeded += [AIMessage(content='', tool_calls=[{'name':'read_image','args':args,'id':tid}]), ToolMessage(content='[PINNED IMAGE EVIDENCE — current turn only]\n'+result, tool_call_id=tid, name='read_image')]
    return list(msgs) + seeded, seeded, status


def _pinned_limitation_message(status: dict) -> str:
    failures = list(status.get('failures') or [])
    if not failures: return ''
    details = '; '.join(f"{os.path.basename(str(x.get('path') or '?'))}: {x.get('reason') or 'อ่านไม่ได้'}" for x in failures)
    return f"📌 ข้อจำกัดไฟล์ Pin: อ่านสำเร็จ {len(status.get('success') or [])}/{int(status.get('requested') or 0)} ไฟล์; อ่านไม่ได้: {details}. คำตอบนี้อาศัยเฉพาะหลักฐานจากไฟล์ที่อ่านได้"


_STARTUP_WARM_THREAD_ID = "__cache_warm__"
_REWARM_THREAD_ID = "__cache_rewarm__"
_WARM_THREAD_IDS = {_STARTUP_WARM_THREAD_ID, _REWARM_THREAD_ID}


def rewarm_after_compact(app, db_conn, seed_msgs: list) -> None:
    """Re-warm the LLM prefix cache after manual /compact (CLI or AGENT_UI).

    The compaction summarizer's call sits between the live conversation's last
    cached entry and the user's next turn, but its prompt diverges (different
    suffix), so by compact-time the [base_prompt + history] entry is already
    evicted from the shared LRU pool (V2-PF03: measured post-compact prefill
    stuck at ~19.7k tokens — full reprocess). Fire a disposable call sharing the
    NEW [base_prompt + summary + kept_msgs] prefix synchronously here — caller
    runs this in a background thread so it doesn't block the user's response.
    """
    def _purge():
        db_conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (_REWARM_THREAD_ID,))
        db_conn.execute("DELETE FROM writes WHERE thread_id = ?", (_REWARM_THREAD_ID,))
        db_conn.commit()
    try:
        _purge()
        rcfg = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": _REWARM_THREAD_ID}}
        seed = [m.model_copy(update={"id": str(uuid.uuid4())}) for m in seed_msgs]
        app.update_state(rcfg, {"messages": seed})
        for _ in app.stream({"messages": [{"role": "user", "content": "hi"}]},
                            config=rcfg, stream_mode="updates"):
            pass
    except Exception:
        pass
    finally:
        try:
            _purge()
        except Exception:
            pass


def _last_ai_content(messages: list) -> str:
    """คืน content ของ AIMessage สุดท้ายที่ไม่มี tool_calls"""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not (getattr(m, "tool_calls", None) or []):
            return (m.content or "").strip()
    return ""


def _last_human_content(messages: list) -> str:
    """คืน content ของ HumanMessage สุดท้าย (current turn's user query)"""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return (m.content or "").strip()
    return ""


_FOCUS_FOLDER_DIRECTIVE = (
    "[ACTIVE WORKSPACE — temporary edit access]\n"
    "Active Workspace: {folder}\n"
    "Relative paths in bash, read_file, read_image and edit resolve here; use them, never retype this path. "
    "This is a temporary user-selected context and edit grant while it remains focused; "
    "it is not a persistent Approved Edit Folder. Do not assume it remains available after "
    "the user changes or clears Active Workspace. Keep writes within the workspace, explicitly approved "
    "folders, or the current Active Workspace, and respect all protected-path rules."
)
_ACTIVE_WORKSPACE_NOT_SET_DIRECTIVE = (
    "[ACTIVE WORKSPACE]\n"
    "Active Workspace: Not set"
)


def _focus_folder_for_config(config: RunnableConfig | None) -> str | None:
    """Resolve Active Workspace; ``None`` means state lookup itself failed."""
    configurable = dict(((config or {}).get("configurable") or {}))
    if "focus_folder" in configurable:
        raw = configurable.get("focus_folder")
    else:
        try:
            from tools.edit_access import get_focus_folder
            raw = get_focus_folder()
        except Exception:
            return None
    if not isinstance(raw, str) or not raw.strip():
        return ""
    resolved = os.path.realpath(os.path.abspath(raw.strip()))
    return resolved if os.path.isdir(resolved) else ""


def _add_turn_notes(messages: list, config: RunnableConfig | None = None) -> list:
    """Attach the Active Workspace and the date/context note to this turn's request (react.with_turn_notes).

    They stay with that message, so a later turn sees the workspace that was active then; the newest message always states
    the current one, and the edit grant itself is enforced by the tools, not by this text.
    """
    idx = next((i for i in range(len(messages) - 1, -1, -1)
                if isinstance(messages[i], HumanMessage)), None)
    if idx is None:
        return messages
    folder = _focus_folder_for_config(config)
    before = "" if folder is None else (
        _FOCUS_FOLDER_DIRECTIVE.format(folder=folder) if folder else _ACTIVE_WORKSPACE_NOT_SET_DIRECTIVE) + "\n\n"
    patched = list(messages)
    patched[idx] = with_turn_notes(messages[idx], before, make_ctx_note())
    return patched


# Notes of turns that ended before they could be saved (stopped or failed): the request stays in the history, so it gets the
# same notes back at the next turn. By message id, newest last.
_UNSAVED_NOTES: dict[str, HumanMessage] = {}


def _restore_notes(messages: list) -> tuple[list, list]:
    """(messages with the notes of a stopped turn put back, the restored messages to save)."""
    restored = {m.id: _UNSAVED_NOTES[m.id] for m in messages
                if isinstance(m, HumanMessage) and m.id in _UNSAVED_NOTES and not turn_notes(m)}
    return [restored.get(m.id, m) if isinstance(m, HumanMessage) else m for m in messages], list(restored.values())


def react_node(state: V2State, config: RunnableConfig) -> dict:
    """Run one outer turn with independent read-image/computer lifecycles."""
    thread_id = (config.get("configurable") or {}).get("thread_id")
    if thread_id in _WARM_THREAD_IDS:
        # Cache utility turns share this node with real traffic. They need the
        # normal model prompt, but must not enter or clear the module-local
        # read_image/computer lifecycle (or publish a user's transient pixels).
        # "hi" gets no turn notes: the cache snapshot ends 64 tokens before the
        # end of the prompt, so a short tail keeps it reusable by the next turn.
        trimmed = _drop_leading_tool_messages(state["messages"])
        with suspend_vision_publication():
            out = _REACT.invoke(
                {"messages": trimmed},
                config={**config, "recursion_limit": RECURSION_LIMIT},
            )
        read = (getattr(out["messages"][-1], "usage_metadata", None) or {}).get("input_tokens")
        if read and len(trimmed) == 1:   # only "hi": everything else in that request is system prompt + tool schemas
            context_budget.set_static_tokens(read - context_budget.count_message(trimmed[0]))
        return {"messages": out["messages"][len(trimmed):]}

    from tools._call_guard import reset as _reset_call_guard
    from tools.computer_use import end_computer_turn, reset_computer_guards
    from tools.read_image import begin_image_turn, end_image_turn, reset_read_guards

    stale_images = begin_image_turn()
    if stale_images:
        log.warning("[react_node] cleared %s stale read_image publication(s)", stale_images)
    try:
        reset_read_guards()
        reset_computer_guards()
        _reset_call_guard()
        with context_budget.track():
            return _react_node_impl(state, config)
    finally:
        try:
            end_image_turn()
        finally:
            end_computer_turn()


def _react_node_impl(state: V2State, config: RunnableConfig) -> dict:
    """main agent — เห็น full cross-turn history, ตัดสินใจเองว่าจะเรียก tool ไหน

    Context management: ย่อที่ต้น turn ตาม % ที่ผู้ใช้เลือก; ถ้าเกิน context_budget.max_tokens() ข้อความเก่าสุดจะหลุดจาก
    window ใน react.dynamic_prompt (state ไม่ถูกตัด)

    Retry logic: ถ้า agent ทำ tool ครบแต่ไม่ synthesize (final='') →
    inject synthesis prompt แล้ว call LLM 1 ครั้ง (ไม่ใช่ full react loop ใหม่)
    """
    state_msgs, extra_updates = _restore_notes(state["messages"])
    trimmed = _drop_leading_tool_messages(state_msgs)

    view = render_turn_notes(trimmed)
    hidden = context_budget.window_start(view)   # > 0: the oldest messages already left the window (ceiling reached)
    current_tokens = context_budget.note_state(view)
    trigger = context_budget.compact_trigger(user_settings.compact_percent())
    pct = current_tokens / context_budget.max_tokens()
    ctx_stats["compact_msg"] = None

    # Cooldown reset: usage fell clearly below the trigger → allow the next compaction. Also when the window has slid:
    # staying locked out would keep the hidden messages in the state for good.
    if ctx_stats["cooldown"] and (pct < trigger - _COMPACT_RESET_GAP or hidden):
        ctx_stats["cooldown"] = False

    if pct >= trigger and not ctx_stats["cooldown"] and len(state_msgs) >= _COMPACT_MIN_MSGS:
        # Cut what the model still sees: a cut among the hidden messages would free nothing.
        first = len(state_msgs) - len(trimmed) + hidden
        cut_idx = _find_turn_cut(state_msgs[first:], keep_share=_compact_keep_share(current_tokens, trigger))
        cut_idx = first + cut_idx if cut_idx > 0 else 0
        if cut_idx > 0:
            ctx_stats["compact_before"] = current_tokens
            _phase("⚙️ กำลังบีบอัด context…")
            log.info(f"[compact] {pct*100:.0f}% (trigger {trigger*100:.0f}%) — summarizing {cut_idx} messages")

            # Order-correct rebuild (shared with force_compact): remove ALL +
            # re-add [summary] + kept(new ids). Appending the summary onto the
            # untouched kept tail would persist it AFTER the newer kept
            # messages and scramble the next turn's history.
            extra_updates, compacted = _build_compaction(state_msgs, cut_idx)
            trimmed = _drop_leading_tool_messages(compacted)
            after = context_budget.note_state(render_turn_notes(trimmed))
            ctx_stats["cooldown"] = True
            ctx_stats["compact_msg"] = cut_idx
            log.info(f"[compact] after: {after:,} tokens ({after/context_budget.max_tokens()*100:.0f}%)")

    # Default every human-supervised turn to refusing a destructive-looking
    # computer click/drag/hotkey UNLESS this turn's OWN request explicitly
    # signals delete/remove intent — closes the gap where an ambiguous request
    # could otherwise reach a Delete/Trash control with zero code-level
    # friction (previously only the awake-fired path had any such guard).
    # Checked against the raw, pre-directive content (this is a background
    # safety-scope decision, not a prompt directive, so it must not depend on
    # whatever _force_plan_or_directive patches in afterward) — the
    # awake-FIRED pin above still unconditionally re-applies block_destructive
    # for a background-fired turn regardless of what its own task text says.
    _last_human_msg = next((m for m in reversed(trimmed) if isinstance(m, HumanMessage)), None)
    if _last_human_msg is not None:
        _human_text = _last_human_msg.content if isinstance(_last_human_msg.content, str) else " ".join(
            seg.get("text", "") for seg in (_last_human_msg.content or []) if isinstance(seg, dict) and seg.get("type") == "text"
        )
        if not _DESTRUCTIVE_INTENT_RE.search(_human_text):
            from tools.computer_use import set_computer_turn_scope
            set_computer_turn_scope(block_destructive=True)

    # Active Workspace, the date and the context fill go into this turn's own message and stay there, so the prompt of the
    # next turn starts with the bytes of this one (the server's prompt cache needs that). ``content`` stays what the user typed.
    trimmed = _add_turn_notes(trimmed, config)

    # Persistent Pin is a hard current-turn evidence phase: validate in the
    # backend, read every file here before ReAct, then discard raw tool evidence
    # from cross-turn history so the working set is reread fresh next turn.
    pin_query = _last_human_content(trimmed)
    trimmed, pinned_seeded, pinned_status = _seed_pinned_files(
        trimmed, pin_query, tool_config=config,
    )

    # Deterministic intercept: when user explicitly commands research, seed create_plan
    # in code (complex) or nudge (simple). `seeded` must be persisted so the plan call
    # survives in cross-turn history and is not dropped by the slice below.
    trimmed, seeded = _force_plan_or_directive(trimmed)
    pinned_ids = {id(m) for m in pinned_seeded}
    persisted_window = [m for m in trimmed if id(m) not in pinned_ids]
    request = next((m for m in reversed(trimmed) if isinstance(m, HumanMessage)), None)
    noted = [request] if request is not None and request.id and turn_notes(request) else []
    for m in noted:
        _UNSAVED_NOTES[m.id] = m
        while len(_UNSAVED_NOTES) > 32:
            _UNSAVED_NOTES.pop(next(iter(_UNSAVED_NOTES)))

    out = _REACT.invoke(
        {"messages": trimmed},
        config={**config, "recursion_limit": RECURSION_LIMIT},
    )
    new_msgs = out["messages"][len(trimmed):]  # excludes seeded Pin/plan evidence already in invoke window
    context_budget.note_usage(getattr(new_msgs[-1], "usage_metadata", None) if new_msgs else None)

    # Code-driven follow-up: a request that needs a tool (plot / a look at a web image) whose answer claims the result while
    # that tool never ran is withdrawn and resumed once; a second skip is noted honestly at the end of the turn.
    current_query = _last_human_content(state["messages"])
    claim_note = None
    try:
        out, new_msgs, still_unbacked = _enforce_tool_claims(out, trimmed, seeded, new_msgs, current_query, config)
        if still_unbacked:
            log.warning("[tool-claim-guard] %s still not called after the resume; appending an honest note", still_unbacked["tool"])
            claim_note = AIMessage(content=tool_claim_guard.unbacked_note(still_unbacked),
                                   additional_kwargs={"_no_thinking": True, "_tool_claim_note": True})
    except Exception:
        log.exception("[tool-claim-guard] follow-up failed; keeping the first answer")

    # ตรวจว่ามี final synthesis หรือไม่
    if not _last_ai_content(new_msgs):
        new_msgs = _recover_empty_final(out, new_msgs, seeded, state, config)

    if claim_note is not None:
        new_msgs = new_msgs + [claim_note]

    pinned_limitation = _pinned_limitation_message(pinned_status)
    if pinned_limitation:
        new_msgs = new_msgs + [AIMessage(
            content=pinned_limitation,
            additional_kwargs={"_no_thinking": True, "_pinned_limitation": True},
        )]

    # Final persisted accounting excludes transient Pin tool evidence but includes
    # any synthesis retry and deterministic Pin limitation note.
    context_budget.note_state(render_turn_notes(list(persisted_window) + list(new_msgs)))

    # Order: removes+summary (old) → this turn's request with its notes (same id: replaced in place) → seeded plan call →
    # agent output. pinned_seeded is intentionally current-turn-only and is not persisted.
    return {"messages": extra_updates + noted + seeded + new_msgs}


def _last_final_ai(messages: list):
    """Last AIMessage without tool_calls (None if absent)."""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not (getattr(m, "tool_calls", None) or []):
            return m
    return None


def _turn_has_published_images() -> bool:
    """True when this turn has transient image pixels published for the model."""
    probe = prepare_turn_vision_messages([HumanMessage(content="")])
    return isinstance(probe[0].content, list)


def _recover_empty_final(out: dict, new_msgs: list, seeded: list, state: dict, config: RunnableConfig) -> list:
    """Retry an empty final answer once (forked from Agent MAX VLM).

    A text-only turn retries on the main agent's own request prefix (same
    render, same tool schemas, same thinking switch, main cache tenant) so the
    prompt cache is reused and the retry does not break the cached prefix. An
    image turn, a reply that still calls a tool, or a reply that is still empty
    falls back once to the isolated no-thinking synth helper.
    """
    current_query = _last_human_content(state["messages"])
    last_ai = _last_final_ai(new_msgs)
    finish = ((getattr(last_ai, "response_metadata", None) or {}).get("finish_reason") if last_ai is not None else None)
    truncated = finish == "length"
    turn_scope = [*seeded, *new_msgs]
    image_used = any(
        (isinstance(m, ToolMessage) and getattr(m, "name", "") in {"read_image", "computer"})
        or (
            isinstance(m, AIMessage)
            and any(tc.get("name") in {"read_image", "computer"} for tc in (getattr(m, "tool_calls", None) or []))
        )
        for m in turn_scope
    ) or _turn_has_published_images()
    prior = [m for m in out["messages"] if not isinstance(m, SystemMessage)]

    synth = ""
    if not image_used:
        log.warning("[react_node] final empty (%s) — recover on the primary prefix",
                    "truncated" if truncated else "stop")
        retry_prompt = (_TRUNCATED_EMPTY_RECOVERY_PROMPT if truncated else _EMPTY_STOP_RECOVERY_PROMPT).format(
            query=current_query)
        # The empty AIMessage is generated output, not part of the prompt that
        # produced it. Exclude it, then render through the SAME dynamic prompt
        # as ReAct so the token prefix matches the main request.
        recovery_prefix = [m for m in prior if m is not last_ai]
        try:
            resp = _get_primary_recovery_llm().invoke(
                render_active_prompt(recovery_prefix + [HumanMessage(content=retry_prompt)]),
                config=config,
            )
            if getattr(resp, "tool_calls", None):
                log.warning("[react_node] primary recovery tried a tool call — falling back")
            else:
                synth = _message_text_content(resp).strip()
        except Exception:
            log.exception("[react_node] primary recovery failed — falling back")
        if synth:
            log.info(f"[react_node] primary recovery OK ({len(synth)} chars)")
            return new_msgs + [AIMessage(content=synth)]

    log.warning("[react_node] final empty — isolated synthesis retry")
    retry_msgs = prepare_turn_vision_messages(
        [SystemMessage(content=get_system_prompt())]
        + render_turn_notes(prior)
        + [HumanMessage(content=_SYNTH_RETRY_PROMPT.format(query=current_query))]
    )
    resp = _get_synth_llm().invoke(retry_msgs)
    synth = _message_text_content(resp).strip()
    if synth:
        log.info(f"[react_node] retry synthesis OK ({len(synth)} chars)")
        return new_msgs + [AIMessage(content=synth)]
    log.warning("[react_node] retry synthesis also empty")
    return new_msgs


def build_graph(checkpointer=None, memory: str = "", tools=None):
    global _REACT, _BOUND_TOOL_NAMES
    _REACT = build_react_agent(checkpointer=None, memory=memory, tools=tools)
    if tools is None:
        from tools import ALL_TOOLS
        tools = ALL_TOOLS
    _BOUND_TOOL_NAMES = {getattr(t, "name", "") for t in tools}
    g = StateGraph(V2State)
    g.add_node("react", react_node)
    g.add_edge(START, "react")
    g.add_edge("react", END)
    return g.compile(checkpointer=checkpointer)
