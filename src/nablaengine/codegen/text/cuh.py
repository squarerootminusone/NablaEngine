"""Load, slice (`// @section`), and template-render (`// @if`) CUDA `.cuh` headers co-located with their owning modules."""
from functools import cache
from pathlib import Path

_PKG = Path(__file__).parents[2]


def _resolve(name: str, base: Path | None = None) -> Path:
    if base is not None:
        cand = base / name
        if cand.is_file():
            return cand
    return _PKG / name


@cache
def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@cache
def _sections(path: Path) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    cur: str | None = None
    for line in _read(path).splitlines(keepends=True):
        if line.startswith("// @section "):
            cur = line[len("// @section "):].strip()
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return {k: "".join(v) for k, v in out.items()}


def _eval_directives(text: str, flags: dict[str, bool]) -> str:
    """Evaluate `// @if [!]FLAG`, `// @else`, `// @endif` template directives in a .cuh file."""
    out: list[str] = []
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
                raise ValueError("_cuh: unmatched // @else")
            parent, val, _ = stack[-1]
            stack[-1] = (parent, val, True)
            active = parent and (not val)
        elif s == "// @endif":
            if not stack:
                raise ValueError("_cuh: unmatched // @endif")
            parent, _, _ = stack.pop()
            active = parent
        elif active:
            out.append(line)
    if stack:
        raise ValueError("_cuh: unclosed // @if")
    return "".join(out)


def load(name: str, base: Path | None = None) -> str:
    """Return the full text of a .cuh file (relative to `base` if present, else `nablaengine/`)."""
    return _read(_resolve(name, base))


def section(name: str, key: str, base: Path | None = None) -> str:
    """Return `// @section <key>` of a .cuh file."""
    return _sections(_resolve(name, base))[key]


def render(name: str, section_key: str | None = None, base: Path | None = None, **flags: bool) -> str:
    """Load a .cuh file (or one `@section` of it) and evaluate `// @if` directives with boolean flags."""
    raw = section(name, section_key, base) if section_key is not None else load(name, base)
    return _eval_directives(raw, flags)


class _DirLoader:
    __slots__ = ("_dir",)

    def __init__(self, directory: Path):
        self._dir = directory

    def load(self, name: str) -> str:
        return load(name, self._dir)

    def section(self, name: str, key: str) -> str:
        return section(name, key, self._dir)

    def render(self, name: str, section_key: str | None = None, **flags: bool) -> str:
        return render(name, section_key, self._dir, **flags)


def here(file: str | Path) -> _DirLoader:
    """Return a loader bound to the directory containing `file` (falling back to `nablaengine/`)."""
    return _DirLoader(Path(file).resolve().parent)
