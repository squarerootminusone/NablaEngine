"""Keep nablaengine's imports tidy: drop what is unused, and report what a linter that reads one file cannot see.

  python scripts/codegen/tidy_imports.py          # fix what can be fixed, report the rest
  python scripts/codegen/tidy_imports.py --check  # change nothing; exit 1 if anything is left (CI)

Fixed:    unused: an imported name the file does not use and no other file reads through it
          repeated: an import inside a function of what the file already imports at its top
Reported: missing: an import (also inside a function) or module.name that does not exist
          detour: a name read through a file that only imports it itself; import it from the file that defines it, or
          from a folder (its __init__.py is the folder's import file, so names there count as the folder's own)

`# noqa: F401` on the import keeps it (a public name of the module, or an import for its side effect); so does a
try / except around it (a test whether a package is there).
benchmarks/ is read for uses but never edited: its adapters import packages for their side effects."""
import argparse
import ast
import collections
import sys
import textwrap
from pathlib import Path

from pyflakes import checker, messages

REPO = Path(__file__).resolve().parents[2]
SRC, PKG = REPO / "src", "nablaengine"
EDIT = ("src", "scripts", "parity", "tools", "examples")
READ = EDIT + ("benchmarks",)


class File:
    def __init__(self, path):
        self.path, self.text = path, path.read_text()
        self.tree = ast.parse(self.text)
        self.lines = self.text.splitlines()
        self.module = None
        self.is_init = path.name == "__init__.py"
        if path.is_relative_to(SRC):
            parts = path.relative_to(SRC).with_suffix("").parts
            self.module = ".".join(parts[:-1] if self.is_init else parts)
        inner = {id(x) for f in ast.walk(self.tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                 for x in ast.walk(f)}
        self.guarded = {id(x) for t in ast.walk(self.tree) if isinstance(t, ast.Try) and t.handlers
                        for s in t.body for x in ast.walk(s)}  # (try: import x: a test whether x is there)
        self.imports = [(n, id(n) not in inner) for n in ast.walk(self.tree) if isinstance(n, (ast.Import, ast.ImportFrom))]

    def base(self, node):
        """The absolute module an ImportFrom reads from."""
        if not node.level or not self.module:
            return node.module or ""
        parts = self.module.split(".")
        parts = parts[:len(parts) - node.level + (1 if self.is_init else 0)]
        return ".".join(parts + ([node.module] if node.module else []))

    def kept(self, node):
        return id(node) in self.guarded or any("noqa" in x for x in self.lines[node.lineno - 1:node.end_lineno])


def bound(alias):
    return alias.asname or alias.name


def defined(tree):
    """The names a module's top level defines itself (functions, classes, assignments; not imports)."""
    out, todo = set(), list(tree.body)
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
            continue
        if isinstance(n, ast.Global):
            out.update(n.names)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        todo += ast.iter_child_nodes(n)
    return out | {x for n in ast.walk(tree) if isinstance(n, ast.Global) for x in n.names}


class Package:
    def __init__(self):
        self.files = [File(p) for d in READ for p in sorted((REPO / d).rglob("*.py")) if "__pycache__" not in p.parts]
        self.mods = {f.module: f for f in self.files if f.module}
        self.own = {m: defined(f.tree) for m, f in self.mods.items()}
        self.top = {m: {bound(a): self.target(f, n, a) for n, top in f.imports if top for a in n.names}
                    for m, f in self.mods.items()}
        self.dynamic = {m for m, own in self.own.items() if "__getattr__" in own}

    def target(self, f, node, alias):
        """(module, name) an import binds; name None: the module itself."""
        if isinstance(node, ast.Import):
            return (alias.name if alias.asname else alias.name.split(".")[0]), None
        base = f.base(node)
        full = f"{base}.{alias.name}"
        return (full, None) if full in self.mods else (base, alias.name)

    def home(self, module, name, depth=0):
        """The module that defines module.name (None: it does not exist)."""
        if f"{module}.{name}" in self.mods or name.startswith("__") or name in self.own[module]:
            return module
        t = self.top[module].get(name)
        if t is None or depth > 8:
            return module if module in self.dynamic or name == "*" else None
        if t[1] is None or t[0] not in self.mods:
            return t[0] if t[0] in self.mods else module
        return self.home(*t, depth + 1)

    def mentions(self):
        """{name: files} of every x.name, whatever x is, and every string: what might read a name in a way reads() cannot
        follow (engines.modules(m).step.name, a parameter called jax_ffi, getattr)."""
        out = collections.defaultdict(set)
        for f in self.files:
            for n in ast.walk(f.tree):
                if isinstance(n, ast.Attribute):
                    out[n.attr].add(f)
                elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
                    out[n.value].add(f)
        return out

    def reads(self):
        """(file, line, module, name) of every nablaengine name read from another file: imported, or module.name."""
        for f in self.files:
            alias = collections.defaultdict(set)
            for node, _ in f.imports:
                for a in node.names:
                    mod, name = self.target(f, node, a)
                    if mod.split(".")[0] != PKG:
                        continue
                    if name is not None or mod not in self.mods:
                        yield f, node.lineno, mod, name
                    elif isinstance(node, ast.ImportFrom) or a.asname:
                        alias[bound(a)].add(mod)
            shadowed = {n.arg for n in ast.walk(f.tree) if isinstance(n, ast.arg)} | {
                n.id for n in ast.walk(f.tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            for n in ast.walk(f.tree):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and len(alias.get(n.value.id, ())) == 1 \
                        and n.value.id not in shadowed:
                    yield f, n.lineno, next(iter(alias[n.value.id])), n.attr


def rewrite(f, node, drop):
    """The source lines of import statement node without the names of drop."""
    left = [a for a in node.names if bound(a) not in drop]
    pad = " " * node.col_offset
    old = f.lines[node.lineno - 1:node.end_lineno]
    if not left:
        return []
    names = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in left)
    head = "import " if isinstance(node, ast.Import) else f"from {'.' * node.level}{node.module or ''} import "
    note = old[-1].partition("#")[2]
    line = f"{pad}{head}{names}" + (f"  #{note}" if note else "")
    if len(line) <= 120:
        return [line]
    return [f"{pad}{head}("] + textwrap.wrap(names, 120, initial_indent=pad + "    ", subsequent_indent=pad + "    ") + [f"{pad})"]


def alone_on_lines(f, node):
    """Whether node is the only statement on its lines (else it is reported, not edited)."""
    before = f.lines[node.lineno - 1][:node.col_offset].strip()
    after = f.lines[node.end_lineno - 1][node.end_col_offset:].partition("#")[0].strip()
    return not before and not after


def only_statement(f, node):
    return any(getattr(n, k, None) == [node] for n in ast.walk(f.tree) for k in ("body", "orelse", "finalbody", "handlers"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="change nothing; exit 1 if anything is left")
    a = ap.parse_args()
    fixed = []
    for _ in range(6):  # (dropping an import can leave another one unused)
        p = Package()
        reads, mentions = list(p.reads()), p.mentions()
        through = collections.defaultdict(set)
        for f, line, mod, name in reads:
            if name and f.module != mod:
                through[mod, name].add(f"{f.path.relative_to(REPO)}:{line}")
        found, problems, edits = [], [], collections.defaultdict(dict)
        for f in p.files:
            where = f.path.relative_to(REPO)
            if where.parts[0] not in EDIT:
                continue
            tops = {(p.target(f, n, x), bound(x)) for n, top in f.imports if top and n in f.tree.body for x in n.names}
            unused = {(m.lineno, m.message_args[0]) for m in checker.Checker(f.tree, str(f.path)).messages
                      if isinstance(m, messages.UnusedImport)}
            for node, top in f.imports:
                for x in node.names:
                    name, why = bound(x), None
                    label = (("." * node.level + (node.module or "") + "." if isinstance(node, ast.ImportFrom) else "")
                             + x.name)
                    if not top and (p.target(f, node, x), name) in tops:
                        why = "repeated"
                    elif not f.is_init and any(l == node.lineno and u.split(" as ")[0].endswith(x.name)
                                               and (x.asname is None or u.endswith(x.asname) or x.asname == x.name)
                                               for l, u in unused) and not through.get((f.module, name)):
                        mod, attr = p.target(f, node, x)
                        whole = attr is None or isinstance(node, ast.Import) or mod.split(".")[0] != PKG
                        if not top or (whole and f.module) or not mentions[name] - {f}:
                            why = "unused"
                    if why and not f.kept(node):
                        found.append((f"{where}:{node.lineno}", why, label))
                        if alone_on_lines(f, node):
                            edits[f, node].setdefault("drop", set()).add(name)
        for f, line, mod, name in reads:
            where = f"{f.path.relative_to(REPO)}:{line}"
            if mod not in p.mods:
                problems.append((where, "missing", f"{mod}{'.' + name if name else ''}"))
                continue
            home = p.home(mod, name)
            if home is None:
                problems.append((where, "missing", f"{mod}.{name}"))
            elif f.module and home != mod and not p.mods[mod].is_init and not (f.is_init and f.module):
                problems.append((where, "detour", f"{mod}.{name} (defined in {home})"))
        if a.check or not edits:
            break
        by_file = collections.defaultdict(list)
        for (f, node), e in edits.items():
            new = rewrite(f, node, e["drop"])
            if not new and only_statement(f, node):
                new = [" " * node.col_offset + "pass"]
            by_file[f].append((node.lineno, node.end_lineno, new))
        for f, es in by_file.items():
            lines = list(f.lines)
            for lo, hi, new in sorted(es, reverse=True):
                lines[lo - 1:hi] = new
            f.path.write_text("\n".join(lines) + "\n")
        fixed += [x for x in found if x not in fixed]
        found = []
    for where, why, what in fixed:
        print(f"fixed    {where}: {why}: {what}")
    left = sorted(set(problems + found))
    for where, why, what in left:
        print(f"{'fix it' if why in ('missing', 'detour') else 'found':8} {where}: {why}: {what}")
    print(f"imports: {len(p.files)} files, {len(fixed)} fixed, {len(left)} left")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
