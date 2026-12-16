"""Enforce the agent's thinking_budget on mlx-vlm 0.7.x native DFlash speculative decode.

mlx-vlm rejects ``draft_model + thinking_budget`` in ``ResponseGenerator.generate``
before preprocessing. This module keeps every upstream step and changes only:

1. Admission: the guard sees ``thinking_budget=None`` while the caller-thread
   ``_make_thinking_budget_criteria`` still builds the real criterion.
2. Enforcement: DFlash's verifier may accept several tokens per round. At the
   budget boundary the round ends on the last verified token, and the forced
   end-of-thinking token is emitted as the next round's target bonus. That keeps
   upstream's normal rollback/hidden/KV commit path; no committed token is ever
   replaced after the fact.

Both the greedy walk (``_speculative_walk_batch``) and the sampled walk
(``_sample_dflash_target_walk``, used at temperature > 0) are bounded. The
sampled walk may call the greedy one internally, so a reentrancy guard bounds
each verifier round exactly once.
"""
from __future__ import annotations

import contextvars
import dataclasses
from functools import wraps
import logging
import threading
from typing import Any

_logger = logging.getLogger(__name__)

_PATCHED = "_endeavor_speculative_thinking_budget"
_STATE_ATTR = "_endeavor_speculative_thinking_budget_state"
_BUDGET_ARGS: contextvars.ContextVar = contextvars.ContextVar(
    "endeavor_speculative_budget_args", default=None
)


class ThinkingBudgetState:
    """Apply the native token criterion to *verified* speculative tokens."""

    def __init__(self, criteria: list, batch: Any = None) -> None:
        self.criteria = list(criteria)
        self.pending = [None] * len(criteria)
        self.batch = batch
        self._walks = 0

    def _consume(self, row: int, token: int) -> None:
        criterion = self.criteria[row]
        if criterion is None:
            return
        criterion(int(token))
        self.pending[row] = criterion.pop_forced_token_id()

    def consume_first(self, tokens: list) -> None:
        if len(tokens) != len(self.criteria):
            raise RuntimeError("speculative thinking-budget first-token row mismatch")
        for row, token in enumerate(tokens):
            if token is not None:
                self._consume(row, token)

    def bound_walk(self, accepted: list, tokens: list) -> tuple[list, list]:
        batch = self.batch
        # The first verifier round admits every first-bonus row, including a
        # row that already reached EOS on that bonus; later rounds only walk
        # the batch's still-active rows.
        if self._walks == 0 and len(accepted) == len(self.criteria):
            active_rows = list(range(len(self.criteria)))
        elif batch is not None:
            active_rows = [row for row, done in enumerate(batch._finished) if not done]
        else:
            active_rows = list(range(len(self.criteria)))
        if len(active_rows) != len(accepted) or len(tokens) != len(accepted):
            # Fail closed: silently dropping a supplied budget recreates the
            # 2026-10-01 8,192-token thinking runaway.
            raise RuntimeError("speculative thinking-budget active-row mismatch")
        bounded_accepted, bounded_tokens = [], []
        for active_row, (count, candidate) in enumerate(zip(accepted, tokens)):
            row = active_rows[active_row]
            actual = []
            kept = int(count)
            for pos, proposed in enumerate(candidate):
                forced = self.pending[row]
                token = int(forced if forced is not None else proposed)
                actual.append(token)
                self._consume(row, token)
                if forced is not None:
                    criterion = self.criteria[row]
                    if not getattr(criterion, "in_thinking", False):
                        _logger.info(
                            "speculative thinking budget closed at %d thinking tokens (configured=%d)",
                            criterion.thinking_token_count, criterion.thinking_budget,
                        )
                    # A forced token is a target-verifier bonus, never a draft
                    # token; upstream rollback keeps exactly ``pos`` drafts.
                    kept = pos
                    break
                if self.pending[row] is not None and pos < len(candidate) - 1:
                    # Stop at the boundary; the next verifier round supplies
                    # the forced newline/end-of-thinking token.
                    kept = pos if pos < count else count
                    break
            bounded_accepted.append(kept)
            bounded_tokens.append(actual)
        self._walks += 1
        return bounded_accepted, bounded_tokens


def apply() -> bool:
    """Install admission + enforcement once. Returns False if a seam is missing."""
    from mlx_vlm.generate import ar
    from mlx_vlm.server import generation
    from mlx_vlm.speculative import dflash

    response_cls = generation.ResponseGenerator
    if getattr(response_cls.generate, _PATCHED, False):
        return True
    required = (
        (response_cls, "generate"), (response_cls, "_make_thinking_budget_criteria"),
        (response_cls, "wait_until_ready"), (ar.PromptProcessingBatch, "generate"),
        (ar.SpeculativeGenerationBatch, "next"), (dflash, "_speculative_walk_batch"),
        (dflash, "_sample_dflash_target_walk"),
    )
    if any(not callable(getattr(owner, name, None)) for owner, name in required):
        return False

    upstream_response_generate = response_cls.generate
    upstream_make_criteria = response_cls._make_thinking_budget_criteria
    upstream_batch_generate = ar.PromptProcessingBatch.generate
    upstream_next = ar.SpeculativeGenerationBatch.next
    upstream_walk = dflash._speculative_walk_batch
    upstream_sampled_walk = dflash._sample_dflash_target_walk
    scope = threading.local()

    @wraps(upstream_response_generate)
    def response_generate(self, prompt, images=None, audio=None, args=None, videos=None):
        if args is None or getattr(args, "thinking_budget", None) is None:
            return upstream_response_generate(self, prompt, images, audio, args, videos)
        _logger.info("endeavor_thinking_budget: request thinking_budget=%d", int(args.thinking_budget))
        # The drafter loads on the worker thread; deciding before readiness
        # would let the first budgeted request hit upstream's guard.
        self.wait_until_ready()
        if getattr(self, "draft_model", None) is None:
            return upstream_response_generate(self, prompt, images, audio, args, videos)
        token = _BUDGET_ARGS.set(args)
        try:
            unguarded = dataclasses.replace(args, thinking_budget=None)
            return upstream_response_generate(self, prompt, images, audio, unguarded, videos)
        finally:
            _BUDGET_ARGS.reset(token)

    @wraps(upstream_make_criteria)
    def make_criteria(self, args, input_ids):
        real = _BUDGET_ARGS.get()
        return upstream_make_criteria(self, real if real is not None else args, input_ids)

    @wraps(upstream_batch_generate)
    def batch_generate(self, *args, **kwargs):
        result = upstream_batch_generate(self, *args, **kwargs)
        if getattr(result, "draft_kind", None) == "dflash":
            criteria = list(getattr(self, "thinking_budget_criteria", ()) or ())
            if any(c is not None for c in criteria):
                if len(criteria) != len(result._all_uids):
                    raise RuntimeError("speculative thinking-budget setup row mismatch")
                setattr(result, _STATE_ATTR, ThinkingBudgetState(criteria, result))
        return result

    @wraps(upstream_next)
    def next_step(self):
        state = getattr(self, _STATE_ATTR, None)
        if state is None:
            return upstream_next(self)
        if not self._sent_first:
            outputs = upstream_next(self)
            by_uid = {resp.uid: resp.token for resp in outputs}
            state.consume_first([by_uid.get(uid) for uid in self._all_uids])
            return outputs
        previous = getattr(scope, "state", None)
        scope.state = state
        try:
            return upstream_next(self)
        finally:
            scope.state = previous

    def _bounded(upstream):
        @wraps(upstream)
        def walk(*args, **kwargs):
            state = getattr(scope, "state", None)
            if state is None or getattr(scope, "walking", False):
                return upstream(*args, **kwargs)
            scope.walking = True
            try:
                accepted, proposed = upstream(*args, **kwargs)
            finally:
                scope.walking = False
            return state.bound_walk(accepted, proposed)
        return walk

    response_cls.generate = response_generate
    response_cls._make_thinking_budget_criteria = make_criteria
    ar.PromptProcessingBatch.generate = batch_generate
    ar.SpeculativeGenerationBatch.next = next_step
    dflash._speculative_walk_batch = _bounded(upstream_walk)
    dflash._sample_dflash_target_walk = _bounded(upstream_sampled_walk)
    setattr(response_generate, _PATCHED, True)
    _logger.info("endeavor_thinking_budget: DFlash speculative budget admission + verified-token enforcement installed")
    return True
