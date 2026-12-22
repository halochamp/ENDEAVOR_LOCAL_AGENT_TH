# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com
"""Keep the processed system prompt on SSD, so a restart or a new conversation does not read it again.

The system prompt and the tool schemas are the same ~18,000 tokens at the start of every request. mlx-vlm keeps processed
prompts in memory only (``apc_disk_policy.py`` keeps conversations off the disk, and that stays), so each server start had
to read them again. Slots with ``runtime.apc_base_prefix_disk`` write that one part to a file and load it back.

What is written: only the tokens BEFORE the first user message, only for Agent TH's own main requests, never for helpers,
other clients of the server, or pictures. No conversation text can be in it. (The user's ``memory.md`` is part of the
system prompt, so its processed form is in the file too; the folder is readable by the owner only.)

How it fits in: mlx-vlm already stops a prompt at "checkpoints" to copy the state. This adds one checkpoint where the
first user message starts and writes the state there to a file. When a request finds less than that in memory, the file is
read into the normal prompt cache and the normal lookup runs again, so mlx-vlm's own checks decide whether it is used.

The file name is a hash of everything that decides the content: model revision, mlx-vlm version and every token. A changed
prompt, tool, memory or reasoning level is therefore another file; the last ``KEEP`` are kept and unused ones expire.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
from pathlib import Path
import time

MIN_TOKENS = 2048          # a shorter prefix is read faster than it is worth a file
KEEP = 3                   # files per model: e.g. the reasoning levels in use, or Internet on/off (Qwen4: ~0.45 GB each)
MAX_AGE_DAYS = 14
_SCHEMA = "1"
_MARKER = "_endeavor_th_base_prefix"
_META_KEY = "_endeavor_base_len"


def main_tenant() -> str:
    return os.getenv("V2_APC_TENANT", "endeavor-th-main")


def root_dir(model: str) -> Path:
    base = os.environ.get("ENDEAVOR_TH_BASE_PREFIX_DIR") or Path.home() / ".cache" / "endeavor-agent-th" / "base-prefix"
    return Path(base) / "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in model)


def static_length(tokens, start_id: int, user_ids: list[int]) -> int:
    """How many tokens come before the first user message; 0 when there is none or the part is short."""
    width = len(user_ids)
    at = -1
    while True:
        try:
            at = tokens.index(start_id, at + 1)
        except ValueError:
            return 0
        if tokens[at + 1:at + 1 + width] == user_ids:
            return at if at >= MIN_TOKENS else 0


class BasePrefix:
    """The files of one model, and which requests may use them."""

    def __init__(self, model: str, revision: str, root: Path | None = None):
        self.root = root or root_dir(model)
        self.identity = f"{_SCHEMA}|{model}@{revision}|mlx-vlm {importlib.metadata.version('mlx-vlm')}"
        self.salts: set[int] = set()      # request salts of Agent TH's main conversation, without pictures
        self.failed: set[str] = set()     # not writable or not restorable in this process: do not try again
        self.marks: tuple[int, list[int]] | None = None
        self._store = None
        self._last: tuple[tuple, str] | None = None

    # ---- files
    def store(self):
        if self._store is None:
            from mlx_vlm.apc import DiskBlockStore

            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(self.root, 0o700)
            self._store = DiskBlockStore(self.root, namespace="base", num_workers=1)
        return self._store

    def key(self, tokens: tuple) -> str:
        if self._last is None or self._last[0] != tokens:
            text = self.identity + "|" + ",".join(map(str, tokens))
            self._last = (tokens, hashlib.sha256(text.encode()).hexdigest())
        return self._last[1]

    @staticmethod
    def _number(key: str) -> int:
        return int(key[:15], 16)

    def exists(self, key: str) -> bool:
        return self.store().exact_cache_bytes(self._number(key)) > 0

    def save(self, tokens: tuple, prompt_cache) -> bool:
        key, store = self.key(tokens), self.store()
        started = time.time()
        done = store.save_exact_cache(self._number(key), tokens, 0, prompt_cache, synchronous=True)
        size = store.exact_cache_bytes(self._number(key)) if done else 0
        if not size:
            self.failed.add(key)
            print("endeavor_base_prefix: the system prompt could not be written to SSD", flush=True)
            return False
        self.clean()
        print(f"endeavor_base_prefix: written tokens={len(tokens)} size={size / 2**20:.0f}MiB "
              f"took={time.time() - started:.2f}s", flush=True)
        return True

    def load(self, tokens: tuple):
        key = self.key(tokens)
        if key in self.failed or not self.exists(key):
            return None
        found = self.store().load_exact_cache(self._number(key))
        if found is None or tuple(found[0]) != tokens:
            self.drop(key)
            return None
        return found[2]

    def drop(self, key: str) -> None:
        """This file is no use to this process: remove it, and do not write it again before the next start."""
        self.failed.add(key)
        self._remove(self._number(key))

    def _remove(self, number: int) -> None:
        store = self.store()
        with store._index_lock:
            path = store._exact_index.pop(number, None)
        if path is not None:
            Path(path).unlink(missing_ok=True)

    def clean(self) -> None:
        """Keep the most recently used files (loading one touches it) and nothing older than ``MAX_AGE_DAYS``."""
        store = self.store()
        with store._index_lock:
            files = list(store._exact_index.items())
        dated = []
        for number, path in files:
            try:
                dated.append((Path(path).stat().st_mtime, number))
            except OSError:
                pass
        oldest = time.time() - MAX_AGE_DAYS * 86400
        for place, (used, number) in enumerate(sorted(dated, reverse=True)):
            if place >= KEEP or used < oldest:
                self._remove(number)

    # ---- requests
    def length(self, generator, tokens: list[int], extra_hash: int) -> int:
        """Length of the static part of an Agent TH request, 0 for every other request."""
        if extra_hash not in self.salts:
            return 0
        if self.marks is None:
            processor = generator.processor
            tokenizer = getattr(processor, "tokenizer", processor)
            self.marks = (tokenizer.convert_tokens_to_ids("<|im_start|>"), tokenizer.encode("user", add_special_tokens=False))
        return static_length(tokens, *self.marks)

    def restore(self, generator, tokens: list[int], extra_hash: int, have: int) -> bool:
        """Put the file for this request into the prompt cache when memory holds less than the static part."""
        n = self.length(generator, tokens, extra_hash)
        if n <= have:
            return False
        static = tuple(tokens[:n])
        started = time.time()
        prompt_cache = self.load(static)
        if prompt_cache is None:
            return False
        if not generator.apc_manager.store_exact_cache(static, prompt_cache, extra_hash=extra_hash):
            return False                  # no room for it right now; the file itself is fine
        print(f"endeavor_base_prefix: loaded tokens={n} took={time.time() - started:.2f}s", flush=True)
        return True

    def plan(self, generator, meta: list | None) -> None:
        """Add the end of the static part to the checkpoints of a row whose file does not exist yet."""
        for row in meta or []:
            if not row or not row.get("checkpoint_lengths"):
                continue
            n = self.length(generator, row["full_input_ids"], row.get("extra_hash", 0))
            if n <= int(row.get("prefix_len") or 0):
                continue
            key = self.key(tuple(row["full_input_ids"][:n]))
            if key in self.failed or self.exists(key):
                continue
            if n in row["checkpoint_lengths"]:
                continue                  # mlx-vlm keeps this one in memory itself; the next conversation writes the file
            row["checkpoint_lengths"] = sorted({*row["checkpoint_lengths"], n})
            row[_META_KEY] = n

    def store_due(self, batch) -> None:
        """Write the rows that have just reached the end of their static part (called at every checkpoint)."""
        from mlx_vlm import apc

        for index, row in enumerate(batch._apc_meta or []):
            n = (row or {}).get(_META_KEY)
            if not n or batch._row_real_tokens_processed(index) != n:
                continue
            del row[_META_KEY]
            row["checkpoint_stored"] = n      # to SSD only: memory has room for two snapshots, both for the conversation
            state = apc.snapshot_prompt_cache_row(batch.prompt_cache, index, clone=False)
            if state is not None:
                self.save(tuple(row["full_input_ids"][:n]), state)


def apply(prefix: BasePrefix) -> bool:
    """Install the hooks after ``apc_extra_hash_patch``. False (nothing changed) when mlx-vlm has another shape."""
    try:
        from mlx_vlm import apc
        from mlx_vlm.generate.ar import BatchGenerator, PromptProcessingBatch

        pick, cold = BatchGenerator._apc_pick_for, BatchGenerator._build_apc_meta_for_cold
        mixed, checkpoints = BatchGenerator._build_mixed_prompt_batch, PromptProcessingBatch._store_apc_exact_checkpoints
        PromptProcessingBatch._row_real_tokens_processed, apc.DiskBlockStore.exact_cache_bytes
        salt_of = apc.semantic_extra_hash
    except (ImportError, AttributeError):
        return False
    if getattr(BatchGenerator, _MARKER, False):
        return True

    def guarded(what, call, *args):
        """The file is only a shortcut: a fault in it must never fail the user's request."""
        try:
            return call(*args)
        except Exception as exc:
            print(f"endeavor_base_prefix: {what} skipped ({type(exc).__name__}: {exc})", flush=True)
            return None

    def semantic_extra_hash(*args, **kwargs):
        salt = salt_of(*args, **kwargs)
        # A request without media still names every kind of it: with None, or () for the video times (mlx-vlm 0.8.4).
        media = any(not (item is None or (isinstance(item, tuple) and not item)) for item in (kwargs.get("media") or {}).values())
        if kwargs.get("tenant") == main_tenant() and not kwargs.get("image_hash") and not media:
            prefix.salts.add(int(salt))
        return salt

    for name, value in vars(salt_of).items():
        setattr(semantic_extra_hash, name, value)      # markers of the patches below this one

    def pick_for(self, sequence, *args, **kwargs):
        found = pick(self, sequence, *args, **kwargs)
        if self.apc_manager is None:
            return found
        have = int(found.get("prefix_len") or 0) if found else 0
        salt = self._apc_extra_hash(sequence[3] or {})
        if guarded("loading", prefix.restore, self, list(sequence[1]), salt, have):
            if found:
                self.apc_manager.release(found.get("matched_blocks", []))
            found = pick(self, sequence, *args, **kwargs)
        return found

    def meta_for_cold(self, *args, **kwargs):
        meta = cold(self, *args, **kwargs)
        guarded("planning", prefix.plan, self, meta)
        return meta

    def mixed_batch(self, *args, **kwargs):
        batch = mixed(self, *args, **kwargs)
        guarded("planning", prefix.plan, self, getattr(batch, "_apc_meta", None))
        return batch

    def store_checkpoints(self):
        guarded("writing", prefix.store_due, self)
        return checkpoints(self)

    apc.semantic_extra_hash = semantic_extra_hash
    BatchGenerator._apc_pick_for = pick_for
    BatchGenerator._build_apc_meta_for_cold = meta_for_cold
    BatchGenerator._build_mixed_prompt_batch = mixed_batch
    PromptProcessingBatch._store_apc_exact_checkpoints = store_checkpoints
    setattr(BatchGenerator, _MARKER, True)
    return True


__all__ = ["BasePrefix", "apply", "main_tenant", "root_dir", "static_length"]
