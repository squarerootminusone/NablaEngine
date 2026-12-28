"""Every DK_* environment variable the engine reads is a knob (nablaengine.config.KNOBS) and has a row in
docs/configuration.md; every knob is still read somewhere. Static (AST), CPU only; run by CI.

  python scripts/codegen/check_knobs.py        # exit 1 on a problem
"""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "nablaengine"


def knobs():
    t = ast.parse((SRC / "config.py").read_text())
    for n in t.body:
        if isinstance(n, ast.Assign) and any(getattr(x, "id", None) == "KNOBS" for x in n.targets):
            return {e.value for e in n.value.args[0].elts}
    raise SystemExit("config.KNOBS not found")


def reads():
    """{name: [file:line]} of the DK_* names read through config.env / os.environ with a literal or a module-constant
    key; computed keys are listed separately."""
    consts = {}
    for p in SRC.rglob("*.py"):
        mod = ".".join(p.relative_to(SRC.parent).with_suffix("").parts)
        for n in ast.parse(p.read_text()).body:
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                for x in n.targets:
                    if isinstance(x, ast.Name):
                        consts[(mod, x.id)] = n.value.value
    out, computed = {}, []
    for p in SRC.rglob("*.py"):
        s = p.read_text()
        t = ast.parse(s)
        mod = ".".join(p.relative_to(SRC.parent).with_suffix("").parts)
        alias = {}
        for n in ast.walk(t):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    alias[a.asname or a.name] = (f"{n.module}.{a.name}" if isinstance(n, ast.ImportFrom) and n.module
                                                 else a.name)

        def is_env(x):
            return (isinstance(x, ast.Attribute) and x.attr in ("env", "environ") and isinstance(x.value, ast.Name)
                    and x.value.id in ("config", "_config", "os", "_os"))

        for n in ast.walk(t):
            key = None
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and is_env(n.func.value) \
                    and n.func.attr in ("get", "setdefault") and n.args:
                key = n.args[0]
            elif isinstance(n, ast.Subscript) and is_env(n.value) and isinstance(n.ctx, ast.Load):
                key = n.slice
            elif isinstance(n, ast.Compare) and any(is_env(c) for c in n.comparators):
                key = n.left
            if key is None:
                continue
            name = None
            if isinstance(key, ast.Constant):
                name = key.value
            elif isinstance(key, ast.Name):
                name = consts.get((mod, key.id))
            elif isinstance(key, ast.Attribute) and isinstance(key.value, ast.Name):
                name = consts.get((alias.get(key.value.id, key.value.id), key.attr))
            where = f"{p.relative_to(ROOT)}:{n.lineno}"
            if name is None:
                computed.append(f"{where}: {ast.get_source_segment(s, key)}")
            elif isinstance(name, str) and name.startswith("DK_"):
                out.setdefault(name, []).append(where)
    return out, computed


def documented():
    text = (ROOT / "docs" / "configuration.md").read_text()
    return set(re.findall(r"`(DK_[A-Z0-9_]+)`", text))


def main():
    k, (r, computed), d = knobs(), reads(), documented()
    bad = []
    for n in sorted(set(r) - k):
        bad.append(f"read but not in config.KNOBS: {n} ({r[n][0]})")
    for n in sorted(k - d):
        bad.append(f"in config.KNOBS but not in docs/configuration.md: {n}")
    src = "\n".join(p.read_text() for pat in ("*.py", "*.cuh") for p in SRC.rglob(pat) if p.name != "config.py")
    for n in sorted(k):
        if n not in r and n not in src:
            bad.append(f"in config.KNOBS but never read: {n}")
    for c in computed:
        print("computed key (check by hand):", c)
    for b in bad:
        print(b)
    print(f"{len(k)} knobs, {len(r)} read by name, {len(computed)} computed keys, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
