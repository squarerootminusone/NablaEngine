"""Shared CUDA device source files (.cuh) loaded by NablaEngine modules."""
from functools import cache
from pathlib import Path

_DIR = Path(__file__).parent


@cache
def load(name: str) -> str:
    """Return the full text of cuda_src/<name>."""
    return (_DIR / name).read_text(encoding="utf-8")


@cache
def _sections(name: str) -> dict[str, str]:
    """Parse a .cuh file split by '// @section <key>' lines into {key: text}."""
    out: dict[str, list[str]] = {}
    cur: str | None = None
    for line in load(name).splitlines(keepends=True):
        if line.startswith("// @section "):
            cur = line[len("// @section "):].strip()
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return {k: "".join(v) for k, v in out.items()}


def section(name: str, key: str) -> str:
    """Return section <key> of cuda_src/<name>."""
    return _sections(name)[key]


def _eval_directives(text: str, flags: dict[str, bool]) -> str:
    """Evaluate `// @if [!]FLAG`, `// @else`, `// @endif` template directives in a .cuh file."""
    out: list[str] = []
    # Stack entries: (parent_active, cond_value, in_else)
    stack: list[tuple[bool, bool, bool]] = []
    active = True
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("// @if "):
            expr = s[len("// @if "):].strip()
            neg = expr.startswith("!")
            key = expr[1:].strip() if neg else expr
            val = bool(flags.get(key, False))
            if neg:
                val = not val
            stack.append((active, val, False))
            active = active and val
        elif s == "// @else":
            if not stack or stack[-1][2]:
                raise ValueError("cuda_src: unmatched // @else")
            parent, val, _ = stack[-1]
            stack[-1] = (parent, val, True)
            active = parent and (not val)
        elif s == "// @endif":
            if not stack:
                raise ValueError("cuda_src: unmatched // @endif")
            parent, _, _ = stack.pop()
            active = parent
        elif active:
            out.append(line)
    if stack:
        raise ValueError("cuda_src: unclosed // @if")
    return "".join(out)


def render(name: str, section_key: str | None = None, **flags: bool) -> str:
    """Load cuda_src/<name> (or one @section of it) and evaluate // @if directives with boolean flags."""
    raw = section(name, section_key) if section_key is not None else load(name)
    return _eval_directives(raw, flags)
