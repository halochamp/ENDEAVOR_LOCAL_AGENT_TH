# ENDEAVOR_LOCAL_AGENT_TH — Agent Overview

Quick operating map for an agent working directly in this public repository.

Read order:

1. [`CLAUDE.md`](CLAUDE.md) — hard constraints.
2. **This file** — architecture and quick workflow.
3. [`AGENT_PROCEDURE.md`](AGENT_PROCEDURE.md) — full procedure.
4. [`README.md`](README.md) — authoritative public product/runtime documentation.

## Core architecture

The project is a local Thai-capable agent built around a local MLX model and LangGraph/ReAct orchestration, with two supported front ends sharing runtime infrastructure: CLI and the Tauri desktop app.

Important components documented by the project include:

- `react.py` / planner logic — model/tool reasoning and planning;
- `system/<model>.py` — one main system prompt per model (selected by the active model repo, `system/__init__.py`; reloaded from disk when the model changes, then prepared on the running model server with one disposable greeting turn on thread `__cache_warm__`; the switch result reports the real outcome as `base_prompt.ready`);
- `graph.py` — LangGraph state/routing/retry behavior;
- `llm.py` — local OpenAI-compatible MLX client;
- `runtime_common.py` — shared turn/runtime behavior used by CLI and the desktop-app backend path;
- `model_runtime.py` — shared model-server owner state/lifecycle for Standalone mode, plus the read-only Shared MAX boundary;
- `agent_server.py` — authenticated WebSocket/REST backend for the desktop app and explicit custom clients; publishes self-contained host telemetry in UI order CPU/GPU/RAM/TOK/network, validates recursive Workspace `@file` mentions, and revalidates persistent Pin File paths every normal turn through the same protected read-path policy as `read_file` before graph-owned reads;
- `pdf_to_text.py` — direct deterministic-first PDF → text pipeline used by the desktop app, with native text extraction, OCR/table reconstruction, Thai formatting repair, and optional local no-think rewrite;
- `translate_documents.py` — resumable document → Thai translation pipeline for the desktop app's Translate tab (stable page/block boundaries, checkpointed pause/resume/cancel, protected tokens kept verbatim);
- `activity_text.py` — redaction and bounding for the Activity log: tool arguments and result previews pass through it before reaching the UI (secrets, private keys, credential URLs and base64 payloads never leave the server);
- `endeavor_agent.py` — CLI front end;
- `cli_extras.py` — CLI commands for the desktop app's settings, Model page and document tools; they call the same functions, so put shared logic in those modules, not here;
- `generation_meter.py` — the one tok/s meter for the server and the CLI;
- `AGENT_UI/` — Tauri 2 (Rust) desktop front end (left-rail layout, Model page, light theme) with Workspace browsing, `@file` autocomplete, direct PDF to Text, resumable Translate (document → Thai), newest-first activity log with redacted tool arguments/results, `/skill <instruction> @file` composer support, history and runtime Settings;
- `context_budget.py` — context size in real tokens, the per-model/per-Mac ceiling and the compaction point;
- `scripts/ram_limit.py` — RAM limit of the model server + agent (the Mac's RAM − 4 GB);
- `awake_engine.py` — standing-trigger execution;
- `workspace/`, logs/history/memory — runtime state.

The whole runtime ships as open-source Python/HTML.

## Start every task

Before editing:

1. inspect Git status;
2. identify which runtime/front end is affected;
3. read the relevant README architecture/security section;
4. identify shared code paths before duplicating behavior;
5. state the exact invariant and realistic verification available in the public tree.

## Hard boundaries

Preserve:

- local model/API use by default;
- authenticated Web/WS access;
- shared internal-workspace, Active Workspace, and Approved Edit Folder writes with protected sensitive paths;
- process-level sandboxing and bounded execution;
- symlink/traversal defenses;
- shared runtime semantics across front ends;
- persistence/history/memory formats unless intentionally migrated;
- standing-trigger safety and lifecycle;
- model-specific tool/prompt/generation tuning.

## Authentication

`.agent_token` is local secret runtime state and must never be committed or echoed. Do not weaken auth because it is inconvenient in development. `AGENT_AUTH_DISABLED=1` is a temporary dev-only escape hatch and must not become the normal launch path.

## Model verification

The harness is tuned for its documented production model. A different model may be useful for experimentation, but its behavior is not production verification.

When changing prompts, tools, planner/routing, context trimming, or generation parameters, explicitly check whether the production model path is available. If it is not, report that limit rather than silently substituting another model.

## Testing

This public tree does not currently document one universal deterministic root test command comparable to the other public repos. Before testing, inspect the currently available public source/test/developer artifacts and use only supported entry points you can actually verify.

Do not invent commands or claim that unrun checks are tests. Separate static/source checks, local runtime checks, and live production-model checks in the final report.

## Git/release hygiene

Do not commit `.agent_token`, `.env`, logs, history DBs, memory files, workspaces, credentials, private documents, or personal absolute paths.

Full workflow: [`AGENT_PROCEDURE.md`](AGENT_PROCEDURE.md).

**Mental model:** one local agent runtime, two supported front ends (CLI + desktop app), one shared runtime/model-server owner state. Standalone is TH-owned; Shared MAX is a verified read-only client mode that must never mutate Agent MAX VLM's server. Explicit auth/sandbox boundaries and model-specific behavior remain unchanged.
