"""Checked text edits of the generated CUDA source.

Optional features edit the engine's source text: each edit names a search string and how many times it must occur,
so a base text that changed under a feature fails at build time instead of silently building without the edit.
"""

import sys


class PatchError(RuntimeError, AssertionError):
    """A source edit's search string was not found the expected number of times (the base text changed, or another
    build option rewrote it first). Also an AssertionError, as the edits that used assert raised before."""


def sub(src, old, new, n=1, what=""):
    """src with every occurrence of old replaced by new; PatchError unless old occurs exactly n times."""
    k = src.count(old)
    if k != n:
        where = sys._getframe(1).f_globals.get("__name__", "?")
        raise PatchError(f"{where}: {what or repr(old[:80])}: found {k} times, expected {n}")
    return src.replace(old, new)


def apply(src, hooks, what=""):
    """src with each hook of hooks applied in order: (old, new) must occur once, (old, new, n) n times."""
    for h in hooks:
        old, new, n = h if len(h) == 3 else (*h, 1)
        k = src.count(old)
        if k != n:
            where = sys._getframe(1).f_globals.get("__name__", "?")
            raise PatchError(f"{where}: {what + ': ' if what else ''}{old[:80]!r}: found {k} times, expected {n}")
        src = src.replace(old, new)
    return src
