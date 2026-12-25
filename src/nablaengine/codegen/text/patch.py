"""Checked text edits of the generated CUDA source.

Optional features edit the engine's source text: each edit names a search string and how many times it must occur,
so a base text that changed under a feature fails at build time instead of silently building without the edit.
Features whose code has moved into the kernel text under #if use feature() and slot() instead (below).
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


# --- features in the kernel text (no search strings) -------------------------------------------------------------
# A feature's fixed code sits in the kernel text under `#if FEAT_<NAME>`; the feature switches it on with feature()
# (the macro is undefined otherwise, and #if reads an undefined macro as 0). Code generated for the model goes into a
# named slot, a `// @slot <name>` line the kernel text keeps for it.

def feature(src, name):
    """src with the feature `name` switched on: `#define FEAT_<name> 1` as its first line."""
    line = f"#define FEAT_{name} 1\n"
    if line in src:
        raise PatchError(f"feature {name}: switched on twice")
    return line + src


def slot(src, name, text):
    """src with text inserted before the line `// @slot <name>` (which stays, for more text)."""
    mark = f"// @slot {name}\n"
    k = src.count(mark)
    if k != 1:
        where = sys._getframe(1).f_globals.get("__name__", "?")
        raise PatchError(f"{where}: slot {name}: found {k} times, expected 1")
    return src.replace(mark, text + mark)


def is_on(src, name):
    """Whether feature() switched `name` on in src (the kernel text holds its code either way)."""
    return f"#define FEAT_{name} 1\n" in src


def contact_row_line(src):
    """adj_contacts' line of a contact's first row (r0), as the build's edits left it."""
    i = src.index("void adj_contacts(Adj& s, int lane, float* dbg_in) {")
    k = src.index("  // the contact's first row", i)
    line = src[src.rindex("\n", 0, k) + 1:src.index("\n", k)]
    if not line.startswith("    const int r0 = ") or "nlim + " not in line:
        raise RuntimeError(f"adj_contacts' contact row line: {line!r}")
    return line[:line.index(";") + 1]
