# ENDEAVOR_LOCAL_AGENT_TH — Agent Procedure

Complete repository-agent workflow for this standalone public project.

Document roles:

- `AGENTS.md` — discovery entry point.
- `CLAUDE.md` — hard constraints.
- `AGENT.md` — quick architecture/workflow map.
- **This file** — full execution procedure.
- `README.md` — authoritative public product/runtime documentation.

## 1. Start-of-task procedure

Before changing code:

1. Read `CLAUDE.md` and `AGENT.md`.
2. Inspect Git status and preserve unrelated work.
3. Classify the change: orchestration/planner, shared runtime, CLI, Web/API, tool, persistence, standing trigger, model/generation, sandbox/security, packaging/docs.
4. Read the relevant README section.
5. State the exact invariant and the strongest verification available from this public repository.

## 2. Architecture ownership

Do not duplicate shared lifecycle/state logic casually across front ends.

The documented architecture uses multiple entry points over shared infrastructure. Before changing one UI/runtime path, inspect whether the same behavior belongs in `runtime_common.py` or another shared layer.

Preserve consistent semantics across CLI, Web server, and desktop/runtime consumers where they intentionally share behavior.

A front-end-specific fix must not silently diverge from another supported path unless the difference is deliberate and documented.

## 3. Local-model boundary

The project is local-first.

- The normal LLM path is the configured local MLX/OpenAI-compatible server.
- Do not silently send conversation history, local file content, memory, or tool output to a cloud LLM.
- Do not substitute a different model and label the result production verification.
- Model/prompt/tool-routing behavior is tuned for the documented production model and may change materially on another model.

For prompt/planner/tool/generation changes, distinguish:

1. source/static verification;
2. deterministic helper verification;
3. local runtime verification;
4. live production-model behavior.

Report exactly which levels ran.

## 4. Authentication boundary

`agent_server.py` protects REST/WebSocket access with a local token.

Preserve these rules:

- `.agent_token` is secret runtime state;
- token creation/permissions must remain safe;
- requests without valid auth fail closed;
- do not log or expose the token;
- do not commit the token;
- `AGENT_AUTH_DISABLED=1` is development-only and must not become default behavior;
- disabling auth while a general browser or untrusted local client can reach the server is unsafe.

Any auth change requires explicit negative tests/verification for missing and invalid credentials where public source/testing permits it.

## 5. Filesystem and process sandbox

For tool/path/process changes, preserve:

- writes confined to the internal workspace, current temporary Active Workspace, or persistent Approved Edit Folders, using one shared edit-access policy;
- protected credential/system paths remain blocked;
- path checks reject lexical symlink components before canonicalization and resist `..` traversal;
- process execution remains sandboxed; a requested Bash mutation receives only the request-relevant subset of shared authorized roots and yields host-observed delta evidence;
- timeouts/bounded execution remain enforced;
- errors/logs do not disclose sensitive local content unnecessarily.

Do not create an alternate tool path that bypasses the shared guardrail merely because the primary path refuses an action.

## 6. Tool changes

When changing a tool:

1. Read its registration/description, implementation, validators, and consumers.
2. Preserve the documented write/read/network boundary.
3. Keep outputs bounded and useful to the model.
4. Reject invalid input before side effects.
5. Keep model-facing descriptions aligned with runtime behavior.
6. Check whether the same tool semantics are assumed by CLI/desktop-app/backend paths.
7. Use synthetic test data rather than real private documents or credentials.

## 7. Planner/routing/orchestration changes

For `react`, planner, graph, prompt, or routing changes:

- define the expected classification/routing behavior before editing;
- avoid broad prompt changes to solve one narrow failure when a deterministic helper can solve it;
- check interactions with `create_plan`, tool selection, retries, synthesis, and context trimming;
- preserve single-source/shared behavior where documented;
- test with the intended production model when claiming production routing quality.

Do not conclude a limitation is a model ceiling until deterministic/prompt/routing causes have been examined.

## 8. Persistence/history/memory

Conversation history, persistent memory, web cache, and runtime state have different lifecycles.

When changing persistence:

- identify which store owns the data;
- preserve existing format/lifecycle or provide an explicit migration;
- do not mix process-memory caches with persistent user memory silently;
- bound loaded history/context;
- do not commit runtime databases, logs, or user memory;
- handle corruption/missing state fail-safely.

### Prompt cache and context size

The product is one long conversation, and the model server reuses its prompt cache only when the new prompt starts with
exactly the same bytes. So:

- text that changes per turn (date, context status, directives) is stored once with that turn's message
  (`react.render_turn_notes`) and never rewritten in a later turn; `HumanMessage.content` stays what the user typed;
- old messages are dropped in one large cut, not a little every turn, and the cut is a pure function of the messages;
- helper requests (summary, planner, profile) use the background tenant, so they cannot evict the conversation's snapshots;
- a new model slot needs `cache_limit_bytes` and an `apc_memory_max_gb` larger than its snapshot, else reuse is refused;
- `apc_base_prefix_disk` keeps the processed system prompt + tool schemas on SSD (`scripts/base_prefix_disk.py`): only the
  tokens before the first user message of the main tenant. Never let conversation text move in front of that point, and
  never widen what is written;
- `reasoning_efforts` lists the levels the model's chat template knows (leading `off` = thinking can be switched off). The
  level is text at the start of the prompt, so changing it prepares the prompt again.

SSD Stream flags `expert_gpu_resolve` and `expert_prefill_reuse` must never change the answer: after touching
`scripts/qwen4_expert_stream.py` or `scripts/expert_prefill.py` run `tests/test_ssd_stream.py` in both model-server
environments and compare the text at temperature 0 with the flags on and off.

Tests: `tests/test_prompt_stability.py`, `tests/test_context_budget.py`, `tests/test_apc_contract.py`. Two need a model-server
Python (mlx-vlm), without loading a model, and are skipped elsewhere: `<server python> -I tests/test_ram_limit.py` (0.7.10 and
0.8.4) and `<0.8.4 python> -I tests/test_qwen4_qsa_zero_copy.py`. On the live server the check is `cached_tokens` in
`logs/model_server.log`: from the second turn on it must be close to `prompt_tokens`.

## 9. Standing triggers / awake engine

Standing triggers can cause work without a new interactive prompt, so changes require extra care.

Preserve:

- explicit trigger creation semantics;
- bounded/reasonable scheduling behavior;
- clear distinction between one-shot and recurring triggers;
- safe shutdown/restart lifecycle;
- no accidental duplicate firing from multiple runtime paths;
- the same auth/tool/sandbox restrictions as interactive work.

How it works now (`tests/test_awake.py`):

- registry and result files live in `workspace/_awake/`; files that an older version left in the workspace root are moved
  there, a user's own `awake/` folder is never touched, and an unreadable registry is kept beside the new one;
- `every`/`times`/`file` jobs with `max_runs` stop by themselves; a run that failed because the model server was down does
  not count;
- when a trigger fires the chat shows the exact instruction (websocket event `awake_command`) before the answer, and a
  failed run says so;
- an unattended turn has the smaller `computer` scope. The scope is read from the `[AWAKE:` marker at the start of the
  message: never put any text in front of it.

Do not make background execution a bypass around user-facing safety boundaries.

## 10. Backend/API/UI changes

For `agent_server.py`, WebSocket/REST, desktop-app integration, or an explicit custom client:

- preserve authentication;
- preserve localhost/local-machine assumptions unless deliberately redesigned;
- preserve append/stream/state semantics expected by clients;
- keep shared business logic out of duplicated UI-only branches when a shared runtime layer exists;
- validate malformed requests and disconnected clients safely;
- do not expose workspace file contents to third-party resources by default;
- keep CLI and desktop-app runtime model/Think Budget state on the shared owner config rather than UI-private state.

## 11. Testing procedure

Unlike several other public projects, this repository currently does not document
one canonical root deterministic regression command. It does contain targeted
public Python regression scripts, but they are not a single universal suite.

Therefore:

1. Inspect the current public tree for actual test/source entry points before running anything.
2. Run syntax/static/import checks only where source and dependencies make them meaningful.
3. Run the smallest local runtime acceptance check for the changed path when safe.
4. Use the documented production model for production-behavior claims.
5. Never invent a test command.
6. Report verification limits explicitly.

If a proper deterministic public test suite is added later, update `CLAUDE.md`, `AGENT.md`, this section, and README together.

## 12. Documentation changes

Keep roles distinct:

- `AGENT.md` = quick map;
- this file = detailed agent procedure;
- `CLAUDE.md` = hard constraints;
- README = product/user documentation.

Public agent docs must remain self-contained and must not rely on private parent-repository workflow.

## 13. Git/release hygiene

Before commit/push:

- inspect status/diff;
- stage only intended files;
- ensure `.agent_token`, `.env`, logs, history DBs, memory, workspace output, credentials, screenshots/private docs, and machine-specific absolute paths are not staged;
- never force-push unless explicitly requested and appropriate.

## 14. Completion criteria

A task is complete when applicable items hold:

- requested change is implemented in source actually available here;
- shared runtime/front-end semantics remain consistent;
- auth/sandbox/local-model boundaries remain intact;
- verification claims match what was actually tested;
- final diff contains only intended changes;
- no runtime secret/private state is staged.

**Decision rule:** preserve shared local-runtime/security invariants; never compensate for missing evidence by guessing.
