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
