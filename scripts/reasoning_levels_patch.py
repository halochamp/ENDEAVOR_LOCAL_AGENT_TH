# ENDEAVOR_LOCAL_AGENT_TH — © HaloChamp
# License: MIT License + Commons Clause — personal/educational use only, no commercial use without permission
# Website: https://www.poomwat.com | GitHub: https://github.com/halochamp | Email: champoomwat@gmail.com

"""Keep the reasoning level of every request one the model's chat template knows.

Slots declare the levels with ``runtime.reasoning_efforts`` (Qwen4: off / low / high / xhigh). That template refuses a level
it does not know, and a level next to thinking switched off, so any client of the shared server could get an error for a
harmless setting. This sits where every endpoint builds its generation arguments:

* thinking off    -> no level at all;
* unknown level   -> the nearest known level above it (medium -> high, max -> xhigh);
* no level given  -> the template's own default. The level is the first text of the prompt, so deriving one from the token
  budget would give every caller a different cached prefix.
"""
from __future__ import annotations

ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def nearest_level(effort: str, levels: tuple[str, ...]) -> str:
    effort = str(effort).strip().lower()
    if effort in levels:
        return effort
    if effort not in ORDER:
        return levels[-1]
    rank = ORDER.index(effort)
    return next((level for level in levels if ORDER.index(level) >= rank), levels[-1])


def normalize(args, levels: tuple[str, ...]):
    """Apply the rules above to one ``GenerationArguments`` in place (``levels`` without "off")."""
    if not args.enable_thinking:
        args.reasoning_effort = None
    elif args.reasoning_effort is not None:
        args.reasoning_effort = nearest_level(args.reasoning_effort, levels)
    return args


def install(efforts) -> bool:
    levels = tuple(effort for effort in efforts if effort != "off")
    try:
        from mlx_vlm.server import request_normalization as module
        original = getattr(module._build_gen_args, "_endeavor_levels_original", module._build_gen_args)
    except (ImportError, AttributeError):
        return False

    def build_gen_args(*args, **kwargs):
        return normalize(original(*args, **kwargs), levels)

    build_gen_args._endeavor_levels_original = original
    module._build_gen_args = build_gen_args
    return True
