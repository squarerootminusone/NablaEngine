#!/usr/bin/env python3
"""Build an interactive Emerge-style D3.js force tree & dependency graph with a time-scaled git timeline.

Includes ONLY engine (`src/`) and parity (`parity/`) source code (excluding results, datasets,
fixtures, assets, and binaries).

Usage:
    python3 tools/build_codebase_timeline.py                    # milestones + hygiene merges -> docs/codebase_timeline.html
    python3 tools/build_codebase_timeline.py --first-parent 80  # last 80 first-parent commits on HEAD
"""
import argparse
import ast
import json
import re
import subprocess
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CODE_EXTS = {
    ".py", ".cu", ".cuh", ".c", ".h", ".cpp", ".hpp", ".cc", ".metal", ".swift",
    ".sh", ".bash", ".zsh", ".sbatch",
}

EXCLUDE_PREFIXES = (
    "parity/results/",
    "parity/bench_diffsim/results/",
    "parity/report/site/",
    "parity/data/",
    "parity/hoi/data14/",
    "parity/hoi/scenes/",
    "docs/results/",
    "docs/assets/",
    "benchmarks/data/",
    "fixtures/",
)
EXCLUDE_RE = re.compile(r"^parity/hoi/scenes[\w]*\.py$")
EXCLUDE_EXACT = {
    "parity/report/tracker.json",
    "docs/codebase_timeline.html",
}

# Monotonic milestone lineage (skip raw side-branch m29 tip in favor of its merge a63741d to avoid sawtooth)
DEFAULT_TAGS = (
    ["v0.1.0", "v0.2.0", "v1.0.0", "v1.0.5", "mimic-v1"]
    + [f"m{i}" for i in range(29)]
)
DEFAULT_EXTRAS = [
    ("hygiene+dedup", "fe93e1a"),     # -7,625 LOC (dead code, probes, convex.py)
    ("dead-instrs", "fdad293"),       # dead CUDA instructions
    ("m29 merge", "a63741d"),         # m29 + diffsim bench merged into main
    ("diffsim-r2", "2351606"),        # diffsim bench round 2 + path scrub
    ("patches-to-ifs", "03c656d"),    # -2,215 LOC (experimental switches removed)
    ("main-base", "e9aafa1"),         # CHANGELOG m0..m29
    ("extract-ops", "a49fef1"),       # -424 LOC (cluster ops -> NablaEngine-ops)
    ("drop-metal+trim", "529eb66"),   # -3,089 LOC (Metal/MLX dropped, comments trimmed, scenes pkg)
    ("engine_common", "90688ca"),     # 0 forest_engine -> g1_engine imports
    ("dedup-v2", "3214e20"),          # FFI, ray sensors, rows4095, prism CCD, elliptic dedup
    ("cap-diag-if", "18a4c0a"),       # #if FEAT_CAPACITY_DIAG
    ("merge-v2", "23f1ddd"),          # Merge feat/docs-layout-v2 -> main
    ("tier1-common", "ef539f3"),      # -1,089 LOC (linalg, rigid_body, SMEM structs -> engine_common)
    ("tier1-subpkgs", "c0c227c"),     # forest_engine -> capacity/, params/, queries/, features/
    ("tier2-cuh+ifs", "19763b3"),     # shared CUDA -> cuda_src/*.cuh, #if FEAT_ROOT_SPREAD/DIRECT_SOLREF, clariden removed
    ("main-nv128fix", "f5a8ab8"),     # nv128 Broadcast variant anchor fix + README visuals
    ("m30", "76edf19"),               # pooled box-box & capbox contact-geometry adjoint (DK_ADJ_GEOM_POOL=1)
    ("perf-sec7", "6cb15e9"),         # CUDA hot-path micro-opts (dead code, sym3 inertia, CRB/plane_box, 3-pass sort_contacts)
    ("m31", "d09952c"),               # Play2Perfect switches default, old paths removed
    ("ccd-unify", "351ce1f"),         # unify GJK/EPA/multicontact into templated cuda_src/ccd_core.cuh & cylccd.cuh
    ("tier3-cuh", "8cf7e66"),         # Tier 3: extract 9.9k LOC CUDA -> cuda_src/*.cuh, #if FEAT_*
    ("wave1-3-fixes", "442f8fa"),     # Waves 1-3 bug fixes (FFI, sensors, params, cy_pool, anchor, hscale)
    ("wave1-5", "0513374"),           # Waves 1-5 bug-fix pass merged into main
    ("track-a+b", "9177a53"),         # Track A+B: dedup/unification + intrinsics/micro-opts
    ("hf-assets", "48a99e5"),         # Track C: 53 MB binary assets externalized to HF
]
AUTO_SINCE = "48a99e5"

IMPORT_FROM_RE = re.compile(r"^\s*from\s+(\.{1,4}[\w.]*|[A-Za-z_][\w.]*)\s+import\s+([^\n#\\]+)", re.M)
IMPORT_MOD_RE = re.compile(r"^\s*import\s+([A-Za-z_][\w., \t]*)", re.M)
CUDA_KERNEL_RE = re.compile(r"__global__\s+(?:void|[\w:<>*]+\s+)\s*([A-Za-z_]\w*)\s*\(")
CUDA_DEV_RE = re.compile(r"(?:__device__|kernel\s+void)\s+(?:__forceinline__\s+|__noinline__\s+|static\s+|inline\s+)*(?:void|float|double|int|bool|unsigned|[\w:]+)\s+([A-Za-z_]\w*)\s*\(")


def clean_doc(text, max_len=240):
    """Collapse whitespace and return the first 1-2 meaningful sentences of a docstring/comment."""
    if not text:
        return ""
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            if lines:
                break
            continue
        if s.startswith(("Usage:", "usage:", ">>>", "---", "===")):
            if lines:
                break
            continue
        lines.append(s)
        if sum(len(x) for x in lines) > max_len:
            break
    out = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if len(out) > max_len:
        cut = out[:max_len].rsplit(" ", 1)[0]
        out = cut.rstrip(".,;:") + "…"
    return out


def extract_leading_comment(text, prefix="#"):
    lines = []
    for raw in text.splitlines()[:40]:
        s = raw.strip()
        if not s:
            if lines:
                break
            continue
        if s.startswith("#!") or s.startswith("#SBATCH") or s.startswith("# -*-"):
            continue
        if s.startswith(prefix):
            body = s[len(prefix):].strip(" -*=/")
            if body:
                lines.append(body)
        elif prefix == "//" and s.startswith("/*"):
            body = s[2:].rstrip("*/").strip(" *")
            if body:
                lines.append(body)
        else:
            break
    return clean_doc("\n".join(lines))


def summarize_blob(text, ext):
    """Extract (summary, symbols, kernels) from a source blob."""
    summary, symbols, kernels = "", [], []
    if ext == ".py":
        try:
            tree = ast.parse(text)
            doc = ast.get_docstring(tree)
            if doc:
                summary = clean_doc(doc)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if not node.name.startswith("_"):
                        symbols.append(node.name)
        except SyntaxError:
            pass
        if not summary:
            summary = extract_leading_comment(text, "#")
        kernels = list(dict.fromkeys(CUDA_KERNEL_RE.findall(text)))[:6]
        if not kernels:
            kernels = list(dict.fromkeys(CUDA_DEV_RE.findall(text)))[:5]
    elif ext in (".sh", ".bash", ".zsh", ".sbatch"):
        summary = extract_leading_comment(text, "#")
    else:
        summary = extract_leading_comment(text, "//")
        kernels = list(dict.fromkeys(CUDA_KERNEL_RE.findall(text)))[:6]
        if not kernels:
            kernels = list(dict.fromkeys(CUDA_DEV_RE.findall(text)))[:5]
    return summary, symbols[:6], kernels


def fallback_summary(path, symbols, kernels):
    name = Path(path).name
    if name == "__init__.py":
        pkg = Path(path).parent.name
        return f"Package initializer and public exports for {pkg}."
    if path.startswith("parity/hoi/scenes/") or re.match(r"parity/hoi/scenes\d*p?\.py$", path):
        return f"Parity scene definitions ({Path(path).stem}) for MuJoCo vs NablaEngine forward/backward validation."
    if path.startswith("src/nablaengine/cuda_src/"):
        base = "Shared CUDA device header (.cuh) loaded by engine_common / core modules"
    elif path.startswith("src/nablaengine/forest_engine/"):
        base = "Multi-body forest physics engine module"
    elif path.startswith("src/nablaengine/engine_common/"):
        base = "Shared CUDA/Python physics primitives used by both forest_engine and g1_engine"
    elif path.startswith("src/nablaengine/g1_engine/"):
        base = "Legacy single-tree G1 engine module / compatibility shim"
    elif path.startswith("src/nablaengine/sensors/"):
        base = "Differentiable raycasting / depth / LiDAR sensor module"
    elif path.startswith("src/nablaengine/metal/") or path.endswith("mlx_ffi.py"):
        base = "Legacy Apple Metal / MLX backend module (removed in cleanup)"
    elif path.startswith("src/nablaengine/envs/"):
        base = "RL environment and observation/action wrapper"
    elif path.startswith("src/nablaengine/model/"):
        base = "MuJoCo XML/model compiler and capability analysis"
    elif path.startswith("src/nablaengine/"):
        base = "Core NablaEngine runtime / FFI / compilation module"
    elif path.startswith("parity/bench_diffsim/"):
        base = "Differentiable simulator speed and gradient benchmark script"
    elif path.startswith("parity/clariden/"):
        base = "Clariden cluster Slurm / uenv job runner (later extracted to NablaEngine-ops)"
    elif path.startswith("parity/hoi/"):
        base = "HOI / parity test harness or diagnostic probe script"
    else:
        base = "Parity validation and reporting script"
    if kernels:
        return f"{base}; defines CUDA kernels {', '.join(kernels[:3])}."
    if symbols:
        return f"{base}; defines {', '.join(symbols[:4])}."
    return f"{base}."


def git(*args, cwd=REPO):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True)


def included(path, all_dirs=False):
    if path in EXCLUDE_EXACT or any(path.startswith(p) for p in EXCLUDE_PREFIXES) or EXCLUDE_RE.match(path):
        return False
    if Path(path).suffix.lower() not in CODE_EXTS:
        return False
    if not all_dirs and not (path.startswith("src/") or path.startswith("parity/")):
        return False
    return True


def resolve_milestones(first_parent=0):
    seen, items = set(), []

    def add(label, ref):
        r = subprocess.run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
                           cwd=REPO, capture_output=True, text=True)
        if r.returncode != 0:
            return
        sha = r.stdout.strip()
        if sha in seen:
            return
        seen.add(sha)
        ts, dt, msg = git("show", "-s", "--format=%ct|%ci|%s", sha).strip().split("|", 2)
        items.append((int(ts), label, sha, dt[:19], msg))

    if first_parent > 0:
        tag_map = {}
        for t in git("tag").splitlines():
            r = subprocess.run(["git", "rev-parse", "--verify", f"{t}^{{commit}}"],
                               cwd=REPO, capture_output=True, text=True)
            if r.returncode == 0:
                tag_map.setdefault(r.stdout.strip(), t)
        for sha in reversed(git("rev-list", "--first-parent", f"-n{first_parent}", "HEAD").splitlines()):
            add(tag_map.get(sha, sha[:7]), sha)
    else:
        for t in DEFAULT_TAGS:
            add(t, t)
        for label, ref in DEFAULT_EXTRAS:
            add(label, ref)
        # Automatically append any newer first-parent commits on HEAD since AUTO_SINCE (for CI auto-updates)
        tag_map = {}
        for t in git("tag").splitlines():
            r = subprocess.run(["git", "rev-parse", "--verify", f"{t}^{{commit}}"],
                               cwd=REPO, capture_output=True, text=True)
            if r.returncode == 0:
                tag_map.setdefault(r.stdout.strip(), t)
        r_since = subprocess.run(["git", "rev-parse", "--verify", f"{AUTO_SINCE}^{{commit}}"],
                                 cwd=REPO, capture_output=True, text=True)
        head_sha = git("rev-parse", "HEAD").strip()
        if r_since.returncode == 0:
            newer = list(reversed(
                git("rev-list", "--first-parent", f"{AUTO_SINCE}..HEAD", "--", "src/", "parity/").splitlines()
            ))
            for sha in newer:
                lbl = tag_map.get(sha, "main" if sha == head_sha else sha[:7])
                add(lbl, sha)
        if head_sha not in seen:
            br = git("rev-parse", "--abbrev-ref", "HEAD").strip()
            add("main" if br in ("main", "HEAD") else f"HEAD ({br})", head_sha)
        items.sort(key=lambda x: x[0])
    return items


def parse_py_imports(text):
    """Return list of (mod_spec, imported_names) for intra-repo Python import resolution."""
    out = []
    for m in IMPORT_FROM_RE.finditer(text):
        spec = m.group(1)
        raw_names = m.group(2).strip("() \t")
        names = []
        for part in raw_names.split(","):
            tok = part.strip().split(" as ")[0].strip()
            if tok and tok.isidentifier():
                names.append(tok)
        out.append((spec, names))
    for m in IMPORT_MOD_RE.finditer(text):
        for part in m.group(1).split(","):
            mod = part.strip().split(" as ")[0].strip()
            if mod and re.match(r"^[A-Za-z_][\w.]*$", mod):
                out.append((mod, []))
    cuhs = re.findall(r"""(?:load|section|render)\(\s*["']([^"']+\.cuh)["']""", text)
    if cuhs:
        out.append(("__cuh__", cuhs))
    return out


def scan_blobs(blob_exts):
    """Count LOC, extract Python imports, and extract doc/symbol summaries in one git cat-file stream."""
    if not blob_exts:
        return {}, {}, {}
    p = subprocess.Popen(["git", "cat-file", "--batch"], cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    sha_list = list(blob_exts.keys())

    def writer():
        for s in sha_list:
            p.stdin.write((s + "\n").encode())
        p.stdin.close()

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    counts, imports_by_blob, meta_by_blob = {}, {}, {}
    for s in sha_list:
        hdr = p.stdout.readline().decode("utf-8", "replace").strip().split()
        if len(hdr) >= 3 and hdr[1] == "blob":
            data = p.stdout.read(int(hdr[2]))
            p.stdout.read(1)
            if b"\x00" in data[:8192]:
                counts[s] = 0
            else:
                n = data.count(b"\n")
                counts[s] = n + (1 if data and not data.endswith(b"\n") else 0)
                ext = blob_exts[s]
                text = data.decode("utf-8", "replace")
                if ext == ".py":
                    imports_by_blob[s] = parse_py_imports(text)
                meta_by_blob[s] = summarize_blob(text, ext)
        else:
            counts[s] = 0
    t.join()
    p.wait()
    return counts, imports_by_blob, meta_by_blob


def module_keys_for_path(path):
    """Map a Python file path to canonical dotted module names (supports src/ and parity/ roots)."""
    if not path.endswith(".py"):
        return []
    keys = []
    for prefix in ("src/", "parity/", ""):
        if prefix and not path.startswith(prefix):
            continue
        rel = path[len(prefix):]
        if rel.endswith("/__init__.py"):
            mod = rel[:-len("/__init__.py")].replace("/", ".")
        else:
            mod = rel[:-3].replace("/", ".")
        if mod:
            keys.append(mod)
    return keys


def package_parts(path):
    """Return dotted package parts for resolving relative imports."""
    for prefix in ("src/", "parity/"):
        if path.startswith(prefix):
            rel = path[len(prefix):]
            parts = rel.split("/")
            if parts[-1] == "__init__.py":
                return parts[:-1]
            return parts[:-1]
    return path.split("/")[:-1]


def resolve_edges(entries, path_to_id, imports_by_blob):
    mod_to_pid = {}
    for path, _bsha, _sz in entries:
        if not path.endswith(".py"):
            continue
        pid = path_to_id[path]
        for k in module_keys_for_path(path):
            mod_to_pid.setdefault(k, pid)

    edges = set()
    for path, bsha, _sz in entries:
        imps = imports_by_blob.get(bsha)
        if not imps:
            continue
        src_pid = path_to_id[path]
        pkg = package_parts(path)
        for spec, names in imps:
            if spec == "__cuh__":
                cur_dir = path.rsplit("/", 1)[0] if "/" in path else ""
                for nm in names:
                    for cand in (f"{cur_dir}/{nm}" if cur_dir else nm,
                                 f"src/nablaengine/{nm}",
                                 f"src/nablaengine/cuda_src/{nm}"):
                        dst = path_to_id.get(cand)
                        if dst is not None and dst != src_pid:
                            edges.add((src_pid, dst))
                            break
                continue
            if spec.startswith("."):
                dots = len(spec) - len(spec.lstrip("."))
                rem = spec[dots:]
                up = dots - 1
                if up > len(pkg):
                    continue
                base = pkg[:len(pkg) - up] if up > 0 else list(pkg)
                full = ".".join(base + ([rem] if rem else []))
            else:
                full = spec

            matched = False
            if full:
                for nm in names:
                    cand = f"{full}.{nm}"
                    dst = mod_to_pid.get(cand)
                    if dst is not None and dst != src_pid:
                        edges.add((src_pid, dst))
                        matched = True
            if not matched and full:
                dst = mod_to_pid.get(full)
                if dst is not None and dst != src_pid:
                    edges.add((src_pid, dst))
    return sorted(edges)


def collect_data(first_parent=0, all_dirs=False):
    milestones = resolve_milestones(first_parent)
    trees, blob_exts = [], {}
    for ts, label, sha, dt, msg in milestones:
        entries = []
        for line in git("ls-tree", "-r", "-l", sha).splitlines():
            if not line:
                continue
            head, path = line.split("\t", 1)
            if not included(path, all_dirs=all_dirs):
                continue
            parts = head.split()
            if len(parts) < 4 or parts[1] != "blob":
                continue
            bsha, sz = parts[2], (int(parts[3]) if parts[3] != "-" else 0)
            entries.append((path, bsha, sz))
            if sz <= 4_000_000:
                blob_exts.setdefault(bsha, Path(path).suffix.lower())
        trees.append((ts, label, sha, dt, msg, entries))

    loc_map, imports_by_blob, meta_by_blob = scan_blobs(blob_exts)
    path_to_id, paths, snapshots = {}, [], []
    latest_blob = {}
    for ts, label, sha, dt, msg, entries in trees:
        files = []
        for path, bsha, sz in entries:
            pid = path_to_id.get(path)
            if pid is None:
                pid = len(paths)
                path_to_id[path] = pid
                paths.append(path)
            latest_blob[pid] = bsha
            files.append([pid, loc_map.get(bsha, 0), sz])
        edges = resolve_edges(entries, path_to_id, imports_by_blob)
        snapshots.append({
            "label": label, "sha": sha[:10], "date": dt, "ts": ts, "msg": msg,
            "files": files, "edges": edges,
        })

    # Build per-path explanation metadata (latest version seen in history)
    file_info = []
    for pid, path in enumerate(paths):
        bsha = latest_blob.get(pid)
        summary, symbols, kernels = meta_by_blob.get(bsha, ("", [], []))
        if not summary:
            summary = fallback_summary(path, symbols, kernels)
        file_info.append([summary, symbols, kernels])

    return {"repo": REPO.name, "paths": paths, "info": file_info, "snapshots": snapshots}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NablaEngine — Codebase Tree &amp; Dependency Timeline</title>
<script src="https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js"></script>
<style>
  :root {
    --bg: #05070c; --panel: #0b101b; --panel2: #121a2b; --border: #1e2a42;
    --text: #e6edf7; --muted: #7f92b0; --accent: #60a5fa;
    --green: #34d399; --amber: #fbbf24; --red: #f87171;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; overflow: hidden; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif; font-size: 12.5px; }
  #app { display: grid; grid-template-rows: 48px 1fr 132px; grid-template-columns: 1fr 330px; height: 100vh; width: 100vw; }

  header { grid-column: 1 / -1; display: flex; align-items: center; gap: 8px; padding: 0 14px;
    background: var(--panel); border-bottom: 1px solid var(--border); overflow-x: auto; }
  .brand { font-weight: 700; font-size: 14px; display: flex; align-items: center; gap: 7px; white-space: nowrap; }
  .brand .dot { width: 9px; height: 9px; border-radius: 50%; background: radial-gradient(circle, #60a5fa, #a78bfa); box-shadow: 0 0 12px #60a5fa; }
  .spacer { flex: 1; min-width: 8px; }
  .ctrl-group { display: flex; gap: 2px; background: var(--panel2); border: 1px solid var(--border); border-radius: 7px; padding: 2px; white-space: nowrap; }
  .ctrl-group button { background: transparent; border: none; color: var(--muted); padding: 4px 8px; border-radius: 5px; cursor: pointer; font-size: 11.5px; font-weight: 500; }
  .ctrl-group button.active { background: #233454; color: var(--text); }
  .ctrl-group button:hover:not(.active) { color: var(--text); }
  .tog-btn { background: var(--panel2); border: 1px solid var(--border); color: var(--muted); padding: 4px 8px; border-radius: 6px; cursor: pointer; font-size: 11.5px; font-weight: 500; white-space: nowrap; }
  .tog-btn.active { background: #1c2e4f; border-color: #3b5998; color: #dbeafe; }
  select, #search { background: var(--panel2); border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 4px 8px; font-size: 11.5px; outline: none; }
  #search { width: 155px; }
  #search:focus, select:focus { border-color: var(--accent); }

  #stage { position: relative; overflow: hidden; background: radial-gradient(circle at 48% 46%, #0d1424 0%, #05070c 72%); }
  #canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  #canvas:active { cursor: grabbing; }

  .hud-stats { position: absolute; top: 12px; left: 14px; pointer-events: none; display: flex; gap: 8px; flex-wrap: wrap; }
  .pill { background: rgba(11,16,27,0.82); backdrop-filter: blur(8px); border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; display: flex; flex-direction: column; gap: 1px; }
  .pill .k { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .pill .v { font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .pill .d { font-size: 10.5px; font-variant-numeric: tabular-nums; }
  .pos { color: var(--green); } .neg { color: var(--red); } .mod { color: var(--amber); }

  .stage-actions { position: absolute; top: 12px; right: 12px; display: flex; gap: 5px; }
  .stage-actions button { background: rgba(11,16,27,0.85); border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 4px 8px; cursor: pointer; font-size: 11px; }
  .stage-actions button:hover { border-color: var(--accent); }

  .legend { position: absolute; bottom: 12px; left: 14px; background: rgba(11,16,27,0.82); backdrop-filter: blur(8px);
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; display: flex; flex-wrap: wrap; gap: 9px; font-size: 11px; color: var(--muted); max-width: calc(100% - 28px); }
  .legend-item { display: flex; align-items: center; gap: 5px; cursor: pointer; }
  .legend-item:hover { color: var(--text); }
  .legend-item.dim { opacity: 0.35; }
  .swatch { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }

  #tooltip { position: fixed; pointer-events: none; z-index: 20; display: none; background: rgba(9,13,22,0.96);
    border: 1px solid #2e4268; border-radius: 8px; padding: 8px 11px; max-width: 340px; box-shadow: 0 12px 32px rgba(0,0,0,0.65); }
  #tooltip .tp-path { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; word-break: break-all; margin-bottom: 4px; font-weight: 600; color: #f1f5f9; }
  #tooltip .tp-grid { display: grid; grid-template-columns: auto auto; gap: 2px 14px; font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
  #tooltip .tp-grid b { color: var(--text); }

  aside { background: var(--panel); border-left: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
  .aside-head { padding: 10px 13px; border-bottom: 1px solid var(--border); }
  .ms-tag { display: inline-block; background: #1b2c4c; color: #93c5fd; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; font-size: 11.5px; padding: 2px 7px; border-radius: 5px; }
  .ms-sha { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; color: var(--muted); margin-left: 5px; }
  .ms-date { font-size: 10.5px; color: var(--muted); float: right; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .ms-msg { margin-top: 6px; font-size: 12px; line-height: 1.38; color: #dbe5f4; }
  .diff-summary { display: flex; gap: 10px; margin-top: 6px; font-size: 11px; font-variant-numeric: tabular-nums; }

  #node-card { display: none; padding: 9px 13px; border-bottom: 1px solid var(--border); background: #090e18; max-height: 48%; overflow-y: auto; }
  #node-card .nc-top { display: flex; align-items: center; gap: 6px; margin-bottom: 5px; }
  #node-card .nc-path { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--accent); flex: 1; word-break: break-all; font-weight: 600; }
  #node-card .nc-close { background: none; border: none; color: var(--muted); cursor: pointer; font-size: 14px; padding: 0 3px; flex-shrink: 0; }
  #node-card .nc-close:hover { color: var(--text); }
  #node-card .nc-desc { font-size: 11.5px; line-height: 1.42; color: #dbe5f4; margin-bottom: 7px; }
  #node-card .nc-chips { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 7px; }
  .nc-chip { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; padding: 1px 5px; border-radius: 4px; background: #132038; border: 1px solid #24375a; color: #93c5fd; }
  .nc-chip.kern { background: #1c1934; border-color: #4338ca; color: #c4b5fd; }
  #node-card .nc-deps { font-size: 10.5px; color: var(--muted); margin-bottom: 6px; line-height: 1.5; }
  #node-card .nc-deps a { color: #93c5fd; cursor: pointer; text-decoration: none; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  #node-card .nc-deps a:hover { text-decoration: underline; }
  #node-card .nc-metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; margin-bottom: 6px; font-size: 10.5px; font-variant-numeric: tabular-nums; }
  .nc-m { background: #101829; border: 1px solid #1d2b45; border-radius: 5px; padding: 4px 6px; }
  .nc-m span { display: block; color: var(--muted); font-size: 9.5px; }
  .nc-m b { font-size: 12px; }
  #node-card svg { width: 100%; height: 46px; display: block; }

  .aside-tabs { display: flex; border-bottom: 1px solid var(--border); }
  .aside-tabs button { flex: 1; background: transparent; border: none; border-bottom: 2px solid transparent; color: var(--muted); padding: 7px 4px; cursor: pointer; font-size: 11.5px; font-weight: 600; }
  .aside-tabs button.active { color: var(--text); border-bottom-color: var(--accent); }
  .aside-list { flex: 1; overflow-y: auto; padding: 6px 8px; }
  .change-row { display: flex; align-items: center; gap: 7px; padding: 5px 7px; border-radius: 5px; cursor: pointer; font-size: 11px; border-bottom: 1px solid rgba(30,42,66,0.35); }
  .change-row:hover { background: var(--panel2); }
  .badge { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9.5px; font-weight: 700; padding: 1px 5px; border-radius: 4px; flex-shrink: 0; }
  .badge.add { background: rgba(52,211,153,0.16); color: var(--green); }
  .badge.del { background: rgba(248,113,113,0.16); color: var(--red); }
  .badge.mod { background: rgba(251,191,36,0.16); color: var(--amber); }
  .change-path { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .change-delta { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; flex-shrink: 0; }

  footer { grid-column: 1 / -1; background: var(--panel); border-top: 1px solid var(--border); padding: 7px 14px 8px; display: flex; flex-direction: column; gap: 5px; }
  .tl-top { display: flex; align-items: center; gap: 8px; flex-wrap: nowrap; }
  .tl-btn { background: var(--panel2); border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 4px 9px; cursor: pointer; font-size: 11.5px; font-weight: 600; }
  .tl-btn:hover { border-color: var(--accent); }
  .tl-btn.play { background: #1d4ed8; border-color: #2563eb; min-width: 72px; }
  .tl-btn.play:hover { background: #2563eb; }
  .tl-wrap { height: 78px; }
  #spark { width: 100%; height: 78px; display: block; cursor: pointer; border-radius: 6px; background: #080d18; border: 1px solid var(--border); }
  .tl-hint { font-size: 11px; color: var(--muted); white-space: nowrap; }
  .axis text { fill: #7f92b0; font-size: 9.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .axis line, .axis path { stroke: #1e2a42; }
</style>
</head>
<body>
<div id="app">
  <header>
    <div class="brand"><span class="dot"></span> NablaEngine</div>
    <div class="ctrl-group" id="edge-grp" title="Graph edges">
      <button data-v="both" class="active">Tree + Imports</button>
      <button data-v="tree">Tree</button>
      <button data-v="imports">Imports</button>
    </div>
    <div class="ctrl-group" id="scope-grp" title="Code scope">
      <button data-v="all" class="active">Engine + Parity</button>
      <button data-v="src">Engine</button>
      <button data-v="parity">Parity</button>
    </div>
    <div class="ctrl-group" id="color-grp" title="Node color">
      <button data-v="sub" class="active">Cluster</button>
      <button data-v="diff">Diff</button>
      <button data-v="fanin">Fan-in</button>
    </div>
    <button class="tog-btn active" id="btn-hulls" title="Cluster convex hulls">Hulls</button>
    <button class="tog-btn active" id="btn-labels" title="Node labels">Labels</button>
    <select id="base-sel" title="Diff baseline"><option value="prev">vs prev</option></select>
    <div class="spacer"></div>
    <input id="search" type="text" placeholder="Filter file or folder..." />
  </header>

  <div id="stage">
    <canvas id="canvas"></canvas>
    <div class="hud-stats" id="hud"></div>
    <div class="stage-actions">
      <button id="btn-fit" title="Fit graph to view (Esc)">Fit</button>
      <button id="btn-reheat" title="Re-relax force layout">Relax</button>
    </div>
    <div class="legend" id="legend"></div>
  </div>

  <aside>
    <div class="aside-head">
      <div>
        <span class="ms-tag" id="ms-tag"></span>
        <span class="ms-sha" id="ms-sha"></span>
        <span class="ms-date" id="ms-date"></span>
      </div>
      <div class="ms-msg" id="ms-msg"></div>
      <div class="diff-summary" id="diff-summary"></div>
    </div>
    <div id="node-card">
      <div class="nc-top"><span class="nc-path" id="nc-path"></span><button class="nc-close" id="nc-close">&times;</button></div>
      <div class="nc-desc" id="nc-desc"></div>
      <div class="nc-chips" id="nc-chips"></div>
      <div class="nc-deps" id="nc-deps"></div>
      <div class="nc-metrics" id="nc-metrics"></div>
      <svg id="nc-svg"></svg>
    </div>
    <div class="aside-tabs">
      <button class="active" data-tab="changes">Changes</button>
      <button data-tab="clusters">Clusters</button>
      <button data-tab="largest">Largest</button>
      <button data-tab="timeline">History</button>
    </div>
    <div class="aside-list" id="aside-list"></div>
  </aside>

  <footer>
    <div class="tl-top">
      <button class="tl-btn play" id="btn-play">&#9654; Play</button>
      <button class="tl-btn" id="btn-prev" title="Previous commit">&#8592;</button>
      <button class="tl-btn" id="btn-next" title="Next commit">&#8594;</button>
      <div class="ctrl-group" id="range-grp" title="Time axis window">
        <button data-v="dec15" class="active">Dec 15–22</button>
        <button data-v="dec21">Dec 21–22</button>
        <button data-v="all">All Time</button>
      </div>
      <div class="ctrl-group" id="scale-grp" title="Timeline X-axis scale">
        <button data-v="time" class="active">By Time</button>
        <button data-v="even">Even</button>
      </div>
      <div class="ctrl-group" id="speed-grp" title="Playback speed">
        <button data-v="0.5">0.5x</button>
        <button data-v="1" class="active">1x</button>
        <button data-v="2">2x</button>
        <button data-v="4">4x</button>
      </div>
      <div class="spacer"></div>
      <span class="tl-hint" id="tl-counter"></span>
    </div>
    <div class="tl-wrap"><svg id="spark"></svg></div>
  </footer>
</div>
<div id="tooltip"></div>

<script>
const DATA = __DATA_JSON__;

const SUB_META = {
  forest_engine: { label: "forest_engine", color: "#3b82f6", angle: -0.65, dist: 230 },
  engine_common: { label: "engine_common", color: "#10b981", angle: -1.35, dist: 195 },
  g1_engine:     { label: "g1_engine",     color: "#f59e0b", angle: -2.05, dist: 245 },
  core:          { label: "src/ core & FFI", color: "#22d3ee", angle: -2.75, dist: 175 },
  sensors:       { label: "sensors",       color: "#06b6d4", angle: 2.65,  dist: 245 },
  envs:          { label: "envs & model",  color: "#84cc16", angle: 1.95,  dist: 235 },
  metal:         { label: "metal / mlx",   color: "#f87171", angle: 1.30,  dist: 265 },
  parity_hoi:    { label: "parity/hoi",    color: "#a78bfa", angle: 0.35,  dist: 270 },
  parity_other:  { label: "parity/ tools", color: "#ec4899", angle: 0.90,  dist: 235 },
};
const SPARK_KEYS = Object.keys(SUB_META);

function subsystem(path) {
  if (path.startsWith("src/nablaengine/forest_engine/") || path === "src/nablaengine/forest_engine") return "forest_engine";
  if (path.startsWith("src/nablaengine/engine_common/") || path === "src/nablaengine/engine_common") return "engine_common";
  if (path.startsWith("src/nablaengine/g1_engine/") || path === "src/nablaengine/g1_engine") return "g1_engine";
  if (path.startsWith("src/nablaengine/sensors/") || path === "src/nablaengine/sensors") return "sensors";
  if (path.startsWith("src/nablaengine/metal/") || path === "src/nablaengine/metal" || path.endsWith("mlx_ffi.py")) return "metal";
  if (path.startsWith("src/nablaengine/envs/") || path.startsWith("src/nablaengine/model/")
      || path.startsWith("src/nablaengine/actuators/") || path.startsWith("src/nablaengine/reference/")
      || path === "src/nablaengine/envs" || path === "src/nablaengine/model") return "envs";
  if (path.startsWith("src/") || path === "src") return "core";
  if (path.startsWith("parity/hoi/") || path === "parity/hoi") return "parity_hoi";
  return "parity_other";
}

const fmtNum = n => Math.abs(n) >= 1e6 ? (n / 1e6).toFixed(2) + "M" : Math.abs(n) >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(Math.round(n));
const fmtBytes = b => b >= 1048576 ? (b / 1048576).toFixed(2) + " MB" : b >= 1024 ? (b / 1024).toFixed(1) + " KB" : b + " B";
const pathIdMap = new Map(DATA.paths.map((p, i) => [p, i]));

const state = {
  idx: DATA.snapshots.length - 1,
  base: "prev",
  edgeMode: "both",      // both | tree | imports
  scope: "all",          // all | src | parity
  color: "sub",          // sub | diff | fanin
  showHulls: true,
  showLabels: true,
  tab: "changes",
  search: "",
  selectedId: "",        // node id (file path or dir:path)
  highlightSub: "",      // legend cluster highlight
  timeRange: "dec15",    // dec15 | dec21 | all
  timeScale: "time",     // time | even
  playing: false,
  speed: 1,
  playTimeMs: 0,
  lastFrameMs: 0,
  rafId: 0,
  nodes: [],
  treeLinks: [],
  impLinks: [],
  nodeById: new Map(),
  posCache: new Map(),   // persist x,y across snapshots!
  ghosts: [],            // fading deleted bubbles
  pulses: [],            // blooming added bubbles
  hovered: null,
  currentDiff: null,
  transform: d3.zoomIdentity,
};

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const tooltip = d3.select("#tooltip");
let W = 800, H = 600, DPR = window.devicePixelRatio || 1;

function resizeCanvas() {
  const el = document.getElementById("stage");
  W = el.clientWidth; H = el.clientHeight;
  DPR = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.max(1, Math.floor(W * DPR));
  canvas.height = Math.max(1, Math.floor(H * DPR));
  drawGraph();
  drawSpark();
}

const sim = d3.forceSimulation()
  .alphaDecay(0.032)
  .velocityDecay(0.42)
  .on("tick", () => {
    for (const n of state.nodes) state.posCache.set(n.id, { x: n.x, y: n.y });
    drawGraph();
  });

const zoom = d3.zoom()
  .scaleExtent([0.12, 12])
  .on("zoom", e => { state.transform = e.transform; drawGraph(); });

d3.select(canvas).call(zoom);

function filteredFiles(snap) {
  const out = [];
  for (const [pid, loc, bytes] of snap.files) {
    const path = DATA.paths[pid];
    if (state.scope === "src" && !path.startsWith("src/")) continue;
    if (state.scope === "parity" && !path.startsWith("parity/")) continue;
    out.push({ pid, path, loc, bytes, sub: subsystem(path) });
  }
  return out;
}

function baseIdx(idx) {
  if (state.base === "prev") return idx - 1;
  const bi = Number(state.base);
  return Number.isFinite(bi) ? bi : idx - 1;
}

function computeDiff(idx) {
  const snap = DATA.snapshots[idx];
  const cur = filteredFiles(snap);
  const curMap = new Map(cur.map(f => [f.path, f]));
  const bi = baseIdx(idx);
  const prevFiles = (bi >= 0 && bi < DATA.snapshots.length) ? filteredFiles(DATA.snapshots[bi]) : [];
  const prevMap = new Map(prevFiles.map(f => [f.path, f]));
  const status = new Map(), changes = [];
  let added = 0, removed = 0, modified = 0, deltaLoc = 0, deltaBytes = 0, totalLoc = 0, totalBytes = 0;

  for (const [path, f] of curMap) {
    totalLoc += f.loc; totalBytes += f.bytes;
    const p = prevMap.get(path);
    if (!p) {
      status.set(path, { kind: "add", dLoc: f.loc, dBytes: f.bytes });
      added++; deltaLoc += f.loc; deltaBytes += f.bytes;
      changes.push({ kind: "add", path, dLoc: f.loc, dBytes: f.bytes });
    } else if (f.loc !== p.loc || f.bytes !== p.bytes) {
      const dLoc = f.loc - p.loc, dBytes = f.bytes - p.bytes;
      status.set(path, { kind: "mod", dLoc, dBytes });
      modified++; deltaLoc += dLoc; deltaBytes += dBytes;
      changes.push({ kind: "mod", path, dLoc, dBytes });
    } else {
      status.set(path, { kind: "same", dLoc: 0, dBytes: 0 });
    }
  }
  const deletedPaths = [];
  for (const [path, p] of prevMap) {
    if (!curMap.has(path)) {
      removed++; deltaLoc -= p.loc; deltaBytes -= p.bytes;
      changes.push({ kind: "del", path, dLoc: -p.loc, dBytes: -p.bytes });
      deletedPaths.push(p);
    }
  }
  changes.sort((a, b) => Math.abs(b.dLoc) - Math.abs(a.dLoc));
  return { files: cur, status, changes, added, removed, modified, deltaLoc, deltaBytes, totalLoc, totalBytes, deletedPaths };
}

function fileRadius(loc) {
  return Math.max(3.0, Math.min(28, 2.2 + Math.sqrt(Math.max(1, loc)) * 0.44));
}

function clusterAnchor(sub) {
  const m = SUB_META[sub] || SUB_META.core;
  return { x: Math.cos(m.angle) * m.dist, y: Math.sin(m.angle) * m.dist };
}

function buildGraph(idx, animateDelta = true) {
  state.idx = Math.max(0, Math.min(DATA.snapshots.length - 1, idx));
  const snap = DATA.snapshots[state.idx];
  const diff = computeDiff(state.idx);
  state.currentDiff = diff;

  const now = performance.now();
  if (animateDelta) {
    for (const del of diff.deletedPaths) {
      const prev = state.posCache.get(del.path);
      if (prev) state.ghosts.push({ x: prev.x, y: prev.y, r: fileRadius(del.loc), born: now, dur: 900 });
    }
  } else {
    state.ghosts = []; state.pulses = [];
  }

  const nodeMap = new Map();
  const treeLinks = [];
  const rootId = "dir:";
  const rootPrev = state.posCache.get(rootId);
  nodeMap.set(rootId, {
    id: rootId, path: "", name: DATA.repo, isDir: true, depth: 0, sub: "core",
    loc: diff.totalLoc, bytes: diff.totalBytes, r: 7.5, fanIn: 0, fanOut: 0,
    x: rootPrev ? rootPrev.x : 0, y: rootPrev ? rootPrev.y : 0,
    fx: 0, fy: 0, // anchor root at center of tree
  });

  function ensureDir(dirPath, subHint) {
    const id = "dir:" + dirPath;
    if (nodeMap.has(id)) return nodeMap.get(id);
    const parentPath = dirPath.includes("/") ? dirPath.slice(0, dirPath.lastIndexOf("/")) : "";
    const parent = parentPath ? ensureDir(parentPath, subHint) : nodeMap.get(rootId);
    const depth = dirPath.split("/").length;
    const sub = subsystem(dirPath);
    const anc = clusterAnchor(sub);
    const prev = state.posCache.get(id);
    const frac = Math.min(1, depth * 0.32);
    const node = {
      id, path: dirPath, name: dirPath.split("/").pop(), isDir: true, depth, sub,
      loc: 0, bytes: 0, r: Math.max(3.6, 6.2 - depth * 0.7), fanIn: 0, fanOut: 0,
      x: prev ? prev.x : anc.x * frac + (Math.random() - 0.5) * 18,
      y: prev ? prev.y : anc.y * frac + (Math.random() - 0.5) * 18,
    };
    nodeMap.set(id, node);
    treeLinks.push({ source: parent.id, target: id, kind: "tree", depth });
    return node;
  }

  const pidToPath = new Map();
  for (const f of diff.files) {
    pidToPath.set(f.pid, f.path);
    const parts = f.path.split("/");
    const dirPath = parts.length > 1 ? parts.slice(0, -1).join("/") : "";
    const parent = dirPath ? ensureDir(dirPath, f.sub) : nodeMap.get(rootId);
    // accumulate dir stats upward
    let pCur = dirPath;
    while (pCur) {
      const dn = nodeMap.get("dir:" + pCur);
      if (dn) { dn.loc += f.loc; dn.bytes += f.bytes; }
      pCur = pCur.includes("/") ? pCur.slice(0, pCur.lastIndexOf("/")) : "";
    }
    const st = diff.status.get(f.path) || { kind: "same", dLoc: 0, dBytes: 0 };
    const prev = state.posCache.get(f.path);
    const ang = Math.random() * Math.PI * 2;
    const rad = fileRadius(f.loc);
    const x = prev ? prev.x : parent.x + Math.cos(ang) * (24 + Math.random() * 20);
    const y = prev ? prev.y : parent.y + Math.sin(ang) * (24 + Math.random() * 20);
    const node = {
      id: f.path, path: f.path, name: parts[parts.length - 1], isDir: false,
      depth: parts.length, sub: f.sub, loc: f.loc, bytes: f.bytes, r: rad,
      diffKind: st.kind, dLoc: st.dLoc, dBytes: st.dBytes,
      fanIn: 0, fanOut: 0, inSet: new Set(), outSet: new Set(),
      x, y,
    };
    nodeMap.set(f.path, node);
    treeLinks.push({ source: parent.id, target: f.path, kind: "tree", depth: parts.length });
    if (animateDelta && st.kind === "add") {
      state.pulses.push({ id: f.path, born: now, dur: 950 });
    }
  }

  const impLinks = [];
  let crossForestG1 = 0;
  for (const [sPid, tPid] of (snap.edges || [])) {
    const sp = pidToPath.get(sPid), tp = pidToPath.get(tPid);
    if (!sp || !tp) continue;
    const sn = nodeMap.get(sp), tn = nodeMap.get(tp);
    if (!sn || !tn) continue;
    sn.fanOut++; tn.fanIn++;
    sn.outSet.add(tp); tn.inSet.add(sp);
    if (sn.sub === "forest_engine" && tn.sub === "g1_engine") crossForestG1++;
    impLinks.push({ source: sp, target: tp, kind: "imp", cross: sn.sub !== tn.sub });
  }
  diff.importCount = impLinks.length;
  diff.crossForestG1 = crossForestG1;

  const nodes = Array.from(nodeMap.values());
  state.nodes = nodes;
  state.treeLinks = treeLinks;
  state.impLinks = impLinks;
  state.nodeById = nodeMap;

  if (state.selectedId && !nodeMap.has(state.selectedId)) {
    state.selectedId = "";
    document.getElementById("node-card").style.display = "none";
  }

  applyForces(!animateDelta);
  updateUI();
  drawSpark();
  if (state.selectedId) renderNodeCard(state.selectedId);
  if (state.ghosts.length || state.pulses.length) kickFxLoop();
}

function applyForces(coldStart = false) {
  const showTree = state.edgeMode !== "imports";
  const showImp = state.edgeMode !== "tree";
  const activeLinks = [];
  if (showTree) activeLinks.push(...state.treeLinks);
  if (showImp) activeLinks.push(...state.impLinks);

  sim.nodes(state.nodes);
  sim.force("link", d3.forceLink(activeLinks).id(d => d.id)
    .distance(l => l.kind === "tree" ? (l.depth <= 2 ? 78 : 34) : (l.cross ? 130 : 48))
    .strength(l => l.kind === "tree" ? (showTree ? 0.65 : 0) : (state.edgeMode === "imports" ? 0.32 : 0.045))
  );
  sim.force("charge", d3.forceManyBody()
    .strength(d => d.isDir ? -95 : -24 - d.r * 2.4)
    .distanceMax(420)
  );
  sim.force("collide", d3.forceCollide().radius(d => d.r + 3.2).iterations(2));
  sim.force("cx", d3.forceX(d => d.depth === 0 ? 0 : clusterAnchor(d.sub).x).strength(d => d.isDir ? 0.09 : 0.055));
  sim.force("cy", d3.forceY(d => d.depth === 0 ? 0 : clusterAnchor(d.sub).y).strength(d => d.isDir ? 0.09 : 0.055));

  if (coldStart) {
    sim.alpha(1);
    for (let i = 0; i < 140; i++) sim.tick();
    for (const n of state.nodes) state.posCache.set(n.id, { x: n.x, y: n.y });
    sim.alpha(0.18).restart();
    fitView(true);
  } else {
    sim.alpha(0.38).restart();
  }
  drawGraph();
}

function fitView(instant = false) {
  if (!state.nodes.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const n of state.nodes) {
    if (n.x - n.r < minX) minX = n.x - n.r;
    if (n.x + n.r > maxX) maxX = n.x + n.r;
    if (n.y - n.r < minY) minY = n.y - n.r;
    if (n.y + n.r > maxY) maxY = n.y + n.r;
  }
  const bw = Math.max(80, maxX - minX + 90), bh = Math.max(80, maxY - minY + 110);
  const k = Math.min(2.2, Math.min((W - 70) / bw, (H - 95) / bh));
  const tr = d3.zoomIdentity.translate(W / 2 - ((minX + maxX) / 2) * k, H / 2 + 12 - ((minY + maxY) / 2) * k).scale(k);
  const sel = d3.select(canvas);
  if (instant) sel.call(zoom.transform, tr);
  else sel.transition().duration(420).ease(d3.easeCubicOut).call(zoom.transform, tr);
}

function nodeFill(n) {
  if (n.isDir) return "#94a3b8";
  if (state.color === "diff") {
    if (n.diffKind === "add") return "#34d399";
    if (n.diffKind === "mod") return n.dLoc >= 0 ? "#fbbf24" : "#38bdf8";
    return "#334155";
  }
  if (state.color === "fanin") {
    const t = Math.min(1, n.fanIn / 12);
    return d3.interpolateTurbo(0.15 + t * 0.78);
  }
  return (SUB_META[n.sub] || SUB_META.core).color;
}

function isNodeHighlighted(n, selNode, q) {
  if (q) return n.path.toLowerCase().includes(q);
  if (state.highlightSub) return n.sub === state.highlightSub;
  if (selNode) {
    if (n.id === selNode.id) return true;
    if (!selNode.isDir) {
      if (selNode.inSet.has(n.id) || selNode.outSet.has(n.id)) return true;
      if (n.isDir && selNode.path.startsWith(n.path + "/")) return true;
      return false;
    } else {
      return n.path === selNode.path || n.path.startsWith(selNode.path + "/");
    }
  }
  return true;
}

function drawGraph() {
  ctx.save();
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const tr = state.transform;
  ctx.translate(tr.x, tr.y);
  ctx.scale(tr.k, tr.k);

  const q = state.search.trim().toLowerCase();
  const selNode = state.selectedId ? state.nodeById.get(state.selectedId) : null;
  const hasFilter = Boolean(q || state.highlightSub || selNode);
  const hasBase = baseIdx(state.idx) >= 0;

  // 1. Emerge-style translucent convex hulls + prominent group labels per subsystem cluster
  const subGroups = new Map();
  for (const n of state.nodes) {
    if (n.isDir) continue;
    let g = subGroups.get(n.sub);
    if (!g) { g = { pts: [], loc: 0, files: 0, minY: Infinity, sumX: 0, sumY: 0 }; subGroups.set(n.sub, g); }
    g.pts.push([n.x, n.y]);
    g.loc += n.loc; g.files++;
    g.sumX += n.x; g.sumY += n.y;
    if (n.y - n.r < g.minY) g.minY = n.y - n.r;
  }
  if (state.showHulls && state.color === "sub") {
    for (const [sub, g] of subGroups) {
      if (g.pts.length < 3) continue;
      const hull = d3.polygonHull(g.pts);
      if (!hull) continue;
      const col = (SUB_META[sub] || SUB_META.core).color;
      const dim = state.highlightSub && state.highlightSub !== sub;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(hull[0][0], hull[0][1]);
      for (let i = 1; i < hull.length; i++) ctx.lineTo(hull[i][0], hull[i][1]);
      ctx.closePath();
      ctx.lineJoin = "round";
      ctx.fillStyle = col;
      ctx.globalAlpha = dim ? 0.025 : 0.09;
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 14 / Math.sqrt(Math.max(0.5, tr.k));
      ctx.globalAlpha = dim ? 0.02 : 0.065;
      ctx.stroke();
      ctx.lineWidth = 1.2 / tr.k;
      ctx.globalAlpha = dim ? 0.06 : 0.34;
      ctx.stroke();
      ctx.restore();
    }
  }

  // 2. Directory tree edges
  if (state.edgeMode !== "imports") {
    ctx.save();
    for (const l of state.treeLinks) {
      const s = l.source, t = l.target;
      if (typeof s !== "object" || typeof t !== "object") continue;
      const hi = !hasFilter || (isNodeHighlighted(s, selNode, q) && isNodeHighlighted(t, selNode, q));
      const col = (SUB_META[t.sub] || SUB_META.core).color;
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(t.x, t.y);
      ctx.strokeStyle = col;
      ctx.lineWidth = (t.isDir ? 1.35 : 0.8) / Math.sqrt(Math.max(0.4, tr.k));
      ctx.globalAlpha = hi ? (t.isDir ? 0.42 : 0.22) : 0.035;
      ctx.stroke();
    }
    ctx.restore();
  }

  // 3. Python import dependency edges
  if (state.edgeMode !== "tree") {
    ctx.save();
    for (const l of state.impLinks) {
      const s = l.source, t = l.target;
      if (typeof s !== "object" || typeof t !== "object") continue;
      const isSelOut = selNode && s.id === selNode.id;
      const isSelIn = selNode && t.id === selNode.id;
      const hi = selNode ? (isSelOut || isSelIn) : (!hasFilter || (isNodeHighlighted(s, selNode, q) && isNodeHighlighted(t, selNode, q)));
      ctx.beginPath();
      // gentle quadratic curve for Emerge organic feel
      const mx = (s.x + t.x) / 2 - (t.y - s.y) * 0.12;
      const my = (s.y + t.y) / 2 + (t.x - s.x) * 0.12;
      ctx.moveTo(s.x, s.y);
      ctx.quadraticCurveTo(mx, my, t.x, t.y);
      if (isSelOut) { ctx.strokeStyle = "#fbbf24"; ctx.globalAlpha = 0.85; ctx.lineWidth = 1.6 / Math.sqrt(Math.max(0.5, tr.k)); }
      else if (isSelIn) { ctx.strokeStyle = "#22d3ee"; ctx.globalAlpha = 0.85; ctx.lineWidth = 1.6 / Math.sqrt(Math.max(0.5, tr.k)); }
      else {
        ctx.strokeStyle = l.cross ? "#f472b6" : (SUB_META[s.sub] || SUB_META.core).color;
        ctx.globalAlpha = hi ? (state.edgeMode === "imports" ? 0.34 : (l.cross ? 0.24 : 0.13)) : 0.02;
        ctx.lineWidth = (l.cross ? 1.05 : 0.7) / Math.sqrt(Math.max(0.4, tr.k));
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  // 4. Fading red ghost rings for deleted files
  const now = performance.now();
  if (state.ghosts.length) {
    state.ghosts = state.ghosts.filter(g => now - g.born < g.dur);
    for (const g of state.ghosts) {
      const p = (now - g.born) / g.dur;
      ctx.save();
      ctx.beginPath();
      ctx.arc(g.x, g.y, g.r * (1 + p * 0.9), 0, Math.PI * 2);
      ctx.strokeStyle = "#f87171";
      ctx.lineWidth = 2 / tr.k;
      ctx.globalAlpha = (1 - p) * 0.8;
      ctx.stroke();
      ctx.fillStyle = "#f87171";
      ctx.globalAlpha = (1 - p) * 0.25;
      ctx.fill();
      ctx.restore();
    }
  }

  // 5. Nodes (directories as subtle glowing rings, files as glowing LOC bubbles)
  for (const n of state.nodes) {
    const hi = isNodeHighlighted(n, selNode, q);
    const col = nodeFill(n);
    ctx.save();
    ctx.globalAlpha = hi ? 1.0 : 0.11;
    if (n.isDir) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = n.depth === 0 ? "#e2e8f0" : "#0c1322";
      ctx.fill();
      ctx.strokeStyle = n.depth === 0 ? "#60a5fa" : (SUB_META[n.sub] || SUB_META.core).color;
      ctx.lineWidth = (n.depth === 0 ? 2.2 : 1.3) / Math.sqrt(Math.max(0.5, tr.k));
      ctx.stroke();
    } else {
      // subtle Emerge glow halo for larger or highlighted bubbles
      if (hi && (n.r >= 9 || n === state.hovered || n === selNode)) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r + 3.5 / Math.sqrt(Math.max(0.5, tr.k)), 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.globalAlpha = (n === selNode || n === state.hovered) ? 0.32 : 0.16;
        ctx.fill();
        ctx.globalAlpha = 1.0;
      }
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      if (n === selNode || n === state.hovered) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.0 / Math.sqrt(Math.max(0.5, tr.k));
        ctx.stroke();
      } else if (hasBase && n.diffKind === "add") {
        ctx.strokeStyle = "#6ee7b7";
        ctx.lineWidth = 1.6 / Math.sqrt(Math.max(0.5, tr.k));
        ctx.stroke();
      } else if (hasBase && n.diffKind === "mod") {
        ctx.strokeStyle = "#fde68a";
        ctx.lineWidth = 1.1 / Math.sqrt(Math.max(0.5, tr.k));
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // 6. Blooming green pulse rings for newly added files
  if (state.pulses.length) {
    state.pulses = state.pulses.filter(p => now - p.born < p.dur);
    for (const p of state.pulses) {
      const n = state.nodeById.get(p.id);
      if (!n) continue;
      const frac = (now - p.born) / p.dur;
      ctx.save();
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + frac * 18, 0, Math.PI * 2);
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2 / tr.k;
      ctx.globalAlpha = (1 - frac) * 0.85;
      ctx.stroke();
      ctx.restore();
    }
  }

  // 7. Labels: prominent group/cluster headers + scale-aware file/dir labels
  if (state.showLabels) {
    ctx.save();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const invK = 1 / tr.k;
    for (const n of state.nodes) {
      const hi = isNodeHighlighted(n, selNode, q);
      if (!hi && hasFilter) continue;
      const screenR = n.r * tr.k;
      const forceShow = n === state.hovered || n === selNode || (q && hi) || (n.isDir && n.depth === 0);
      if (!forceShow && !n.isDir && screenR < 11) continue;
      if (!forceShow && n.isDir && tr.k < 1.15) continue;
      const fs = (n.isDir ? Math.max(9.5, Math.min(12, 11 - n.depth * 0.4)) : Math.max(8.5, Math.min(12, screenR * 0.62))) * invK;
      ctx.font = `${n.isDir ? "700" : "600"} ${fs}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const yOff = n.isDir ? -(n.r + 7 * invK) : (screenR >= 22 ? 0 : -(n.r + 6 * invK));
      const txt = n.isDir ? (n.depth === 0 ? n.name : n.name + "/") : n.name;
      ctx.lineWidth = 3.2 * invK;
      ctx.strokeStyle = "rgba(5,7,12,0.88)";
      ctx.strokeText(txt, n.x, n.y + yOff);
      ctx.fillStyle = n.isDir ? "#94a3b8" : "#f8fafc";
      ctx.fillText(txt, n.x, n.y + yOff);
    }

    // Group/cluster badge labels at the top of each subsystem cluster
    for (const [sub, g] of subGroups) {
      const dim = (state.highlightSub && state.highlightSub !== sub) || Boolean(q) || Boolean(selNode);
      const meta = SUB_META[sub] || SUB_META.core;
      const cx = g.sumX / g.files;
      const ly = g.minY - 14 * invK;
      const fs = Math.max(11, Math.min(15, 13)) * invK;
      const title = `${meta.label}`;
      const subTxt = `${fmtNum(g.loc)} LOC · ${g.files}f`;
      ctx.globalAlpha = dim ? 0.25 : 0.95;
      ctx.font = `700 ${fs}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const tw = Math.max(ctx.measureText(title).width, ctx.measureText(subTxt).width * 0.85) + 14 * invK;
      const bh = 28 * invK;
      const bx = cx - tw / 2, by = ly - bh / 2;
      ctx.fillStyle = "rgba(8,12,22,0.82)";
      ctx.strokeStyle = meta.color;
      ctx.lineWidth = 1.2 * invK;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, bh, 5 * invK);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = meta.color;
      ctx.fillText(title, cx, ly - 5 * invK);
      ctx.font = `500 ${fs * 0.78}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(subTxt, cx, ly + 7 * invK);
    }
    ctx.restore();
  }
  ctx.restore();
}

function kickFxLoop() {
  if (state.rafId) return;
  const step = () => {
    drawGraph();
    if (state.ghosts.length || state.pulses.length) state.rafId = requestAnimationFrame(step);
    else state.rafId = 0;
  };
  state.rafId = requestAnimationFrame(step);
}

function hitTest(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const [wx, wy] = state.transform.invert([clientX - rect.left, clientY - rect.top]);
  let best = null, bestDist = Infinity;
  for (let i = state.nodes.length - 1; i >= 0; i--) {
    const n = state.nodes[i];
    const dx = wx - n.x, dy = wy - n.y;
    const hitR = Math.max(n.r + 3 / state.transform.k, 6 / state.transform.k);
    const d2 = dx * dx + dy * dy;
    if (d2 <= hitR * hitR && d2 < bestDist) { best = n; bestDist = d2; }
  }
  return best;
}

canvas.addEventListener("mousemove", e => {
  const hit = hitTest(e.clientX, e.clientY);
  if (hit !== state.hovered) { state.hovered = hit; drawGraph(); }
  if (!hit) { tooltip.style("display", "none"); return; }
  const d = state.currentDiff;
  const pct = d.totalLoc ? (100 * hit.loc / d.totalLoc).toFixed(2) : "0";
  const extra = hit.isDir
    ? `<span>Cluster</span><b>${(SUB_META[hit.sub] || SUB_META.core).label}</b>`
    : `<span>Fan-in / out</span><b>${hit.fanIn} in &middot; ${hit.fanOut} out</b>
       <span>Change</span><b class="${hit.diffKind === "add" ? "pos" : hit.diffKind === "mod" ? "mod" : ""}">${hit.diffKind === "add" ? "NEW" : hit.diffKind === "mod" ? ((hit.dLoc >= 0 ? "+" : "") + hit.dLoc + " LOC") : "unchanged"}</b>`;
  tooltip.html(`
    <div class="tp-path">${hit.path || hit.name}${hit.isDir ? "/" : ""}</div>
    <div class="tp-grid">
      <span>LOC</span><b>${hit.loc.toLocaleString()} (${pct}%)</b>
      <span>Size</span><b>${fmtBytes(hit.bytes)}</b>
      ${extra}
    </div>`)
    .style("display", "block")
    .style("left", Math.min(window.innerWidth - 350, e.clientX + 14) + "px")
    .style("top", Math.min(window.innerHeight - 135, e.clientY + 14) + "px");
});
canvas.addEventListener("mouseleave", () => { state.hovered = null; tooltip.style("display", "none"); drawGraph(); });

let downXY = null;
canvas.addEventListener("mousedown", e => { downXY = [e.clientX, e.clientY]; });
canvas.addEventListener("mouseup", e => {
  if (!downXY) return;
  const dist = Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]);
  downXY = null;
  if (dist > 5) return;
  const hit = hitTest(e.clientX, e.clientY);
  if (hit) selectNode(hit.id);
  else selectNode("");
});

function selectNode(id) {
  state.selectedId = (id && id === state.selectedId) ? "" : (id || "");
  if (state.selectedId) renderNodeCard(state.selectedId);
  else document.getElementById("node-card").style.display = "none";
  drawGraph();
}

const DIR_DESCS = {
  "": "NablaEngine repository root (engine + parity source code).",
  "src": "Core Python & CUDA physics engine package.",
  "src/nablaengine": "Main NablaEngine library: JAX/PyTorch FFI, model compiler, CUDA engines, sensors, and RL envs.",
  "src/nablaengine/forest_engine": "Primary multi-body CUDA physics engine (15 core modules at root + capacity/, params/, queries/, features/ subpackages).",
  "src/nablaengine/forest_engine/capacity": "Capacity scaling (nb64, nb128, con512, rows4095, nv128, chol_blk) and sparse Hessian patterns.",
  "src/nablaengine/forest_engine/params": "Per-world domain randomization and physics parameter hooks (body_params, world_params, world_forces, object_size, foot_offset, actuator_gains, hscale).",
  "src/nablaengine/forest_engine/queries": "Runtime query kernels (dist_device, dyn_device), contact force readouts/VJPs, and capacity diagnostics.",
  "src/nablaengine/forest_engine/features": "Optional physics features, constraints, actuators, terrain, and precision modes (noslip, dent, equality, tendon, muscle, anchor, surrogate, elliptic, terrain, fp64, etc.).",
  "src/nablaengine/cuda_src": "Shared CUDA device headers (.cuh) extracted from Python strings (math, primitives, duals, CCD, Cholesky/linalg, rigid-body, solver, adjoint).",
  "src/nablaengine/engine_common": "Shared CUDA/Python physics building blocks extracted from g1_engine & forest_engine (CCD, elliptic cone, meshes, heightfield terrain, adjoint contact).",
  "src/nablaengine/g1_engine": "Legacy single-tree G1 CUDA engine and compatibility shims forwarding to engine_common.",
  "src/nablaengine/sensors": "Differentiable raycasting, depth cameras, height scans, OptiX rays, and Livox MID-360 LiDAR.",
  "src/nablaengine/envs": "Differentiable RL environments, reward/observation wrappers, and MuJoCo conversion helpers.",
  "src/nablaengine/model": "MuJoCo XML/MJB parser, model compilation, capability checks, and inverse-weight tables.",
  "src/nablaengine/actuators": "Actuator models (motors, servos, gain/bias clamping, implicit/explicit torque curves).",
  "src/nablaengine/reference": "Reference MuJoCo / Warp physics implementations for numerical cross-checking.",
  "src/nablaengine/metal": "Legacy Apple Metal / MLX GPU backend (removed during repo cleanup).",
  "parity": "MuJoCo vs NablaEngine numerical parity, gradient verification, and diffsim benchmark suite.",
  "parity/hoi": "Human-object interaction (HOI) & pick-to-place parity harness (46-step scene ladder, gradcheck, P2P rollout).",
  "parity/hoi/scenes": "Modular parity test scenes (scenes0..scenes90) organized into a package with dynamic registry.",
  "parity/bench_diffsim": "Differentiable simulator comparison benchmarks (NablaEngine vs MuJoCo Warp, DiffMJX, JaxSim, Rewarped).",
  "parity/bench_mimic": "∇Mimic policy training benchmarks (LAFAN1 & BONES-SEED) comparing upstream 1.0.5 vs fork main.",
  "parity/report": "Status report and GitHub Pages dashboard generator from parity tracker & benchmark JSONs.",
  "parity/clariden": "CSCS Clariden Slurm/uenv runners (later extracted into private NablaEngine-ops repo).",
};

function escHtml(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function renderNodeCard(id) {
  const n = state.nodeById.get(id);
  const card = document.getElementById("node-card");
  if (!n) { card.style.display = "none"; return; }
  card.style.display = "block";
  document.getElementById("nc-path").textContent = (n.path || n.name) + (n.isDir ? "/" : "");

  // Explanation + key symbols/kernels + clickable import links
  const descEl = document.getElementById("nc-desc");
  const chipsEl = document.getElementById("nc-chips");
  const depsEl = document.getElementById("nc-deps");
  if (n.isDir) {
    const childFiles = state.nodes.filter(x => !x.isDir && (!n.path || x.path.startsWith(n.path + "/")));
    descEl.textContent = DIR_DESCS[n.path] || `Directory containing ${childFiles.length} source files (${n.loc.toLocaleString()} LOC) in ${(SUB_META[n.sub] || SUB_META.core).label}.`;
    chipsEl.innerHTML = "";
    const topF = [...childFiles].sort((a, b) => b.loc - a.loc).slice(0, 4);
    depsEl.innerHTML = topF.length
      ? `<b>Largest:</b> ` + topF.map(f => `<a data-jump="${escHtml(f.id)}">${escHtml(f.name)}</a> (${fmtNum(f.loc)})`).join(", ")
      : "";
  } else {
    const pid = pathIdMap.get(n.path);
    const info = (DATA.info && pid !== undefined && DATA.info[pid]) ? DATA.info[pid] : ["", [], []];
    descEl.textContent = info[0] || `Source file in ${(SUB_META[n.sub] || SUB_META.core).label}.`;
    const chips = [
      ...(info[2] || []).map(k => `<span class="nc-chip kern" title="CUDA kernel">${escHtml(k)}()</span>`),
      ...(info[1] || []).map(s => `<span class="nc-chip" title="Python symbol">${escHtml(s)}</span>`),
    ];
    chipsEl.innerHTML = chips.join("");
    const outs = Array.from(n.outSet || []).slice(0, 5);
    const ins = Array.from(n.inSet || []).slice(0, 5);
    const parts = [];
    if (outs.length) parts.push(`<span style="color:#fbbf24">Imports (${n.fanOut}):</span> ` + outs.map(p => `<a data-jump="${escHtml(p)}">${escHtml(p.split("/").pop())}</a>`).join(", ") + (n.fanOut > outs.length ? ` +${n.fanOut - outs.length}` : ""));
    if (ins.length) parts.push(`<span style="color:#22d3ee">Used by (${n.fanIn}):</span> ` + ins.map(p => `<a data-jump="${escHtml(p)}">${escHtml(p.split("/").pop())}</a>`).join(", ") + (n.fanIn > ins.length ? ` +${n.fanIn - ins.length}` : ""));
    depsEl.innerHTML = parts.join("<br>");
  }
  depsEl.querySelectorAll("[data-jump]").forEach(a => {
    a.onclick = () => {
      const t = state.nodeById.get(a.dataset.jump);
      if (t) {
        selectNode(t.id);
        const k = Math.max(state.transform.k, 1.35);
        d3.select(canvas).transition().duration(350).call(zoom.transform, d3.zoomIdentity.translate(W / 2 - t.x * k, H / 2 - t.y * k).scale(k));
      }
    };
  });

  document.getElementById("nc-metrics").innerHTML = `
    <div class="nc-m"><span>LOC</span><b>${n.loc.toLocaleString()}</b></div>
    <div class="nc-m"><span>Fan-in</span><b style="color:#22d3ee">${n.fanIn}</b></div>
    <div class="nc-m"><span>Fan-out</span><b style="color:#fbbf24">${n.fanOut}</b></div>`;

  const isFile = !n.isDir, pid = isFile ? pathIdMap.get(n.path) : -1, pfx = n.path ? n.path + "/" : "";
  const series = DATA.snapshots.map((snap, i) => {
    let loc = 0, present = false;
    if (isFile) {
      for (const [fpid, l] of snap.files) if (fpid === pid) { loc = l; present = true; break; }
    } else {
      for (const [fpid, l] of snap.files) if (!pfx || DATA.paths[fpid].startsWith(pfx)) { loc += l; present = true; }
    }
    return { i, ts: snap.ts * 1000, loc, present };
  });
  const peak = d3.max(series, d => d.loc) || 1;
  const el = document.getElementById("nc-svg"), sw = el.clientWidth || 300, sh = 46;
  const s = d3.select(el).attr("viewBox", `0 0 ${sw} ${sh}`);
  s.selectAll("*").remove();
  const [t0, t1] = currentTimeDomain();
  const x = state.timeScale === "time"
    ? d3.scaleTime().domain([t0, t1]).range([4, sw - 4])
    : d3.scaleLinear().domain([0, Math.max(1, series.length - 1)]).range([4, sw - 4]);
  const y = d3.scaleLinear().domain([0, peak]).range([sh - 4, 4]);
  const vis = series.filter(d => state.timeScale !== "time" || (d.ts >= t0 && d.ts <= t1));
  const xOf = d => state.timeScale === "time" ? x(d.ts) : x(d.i);
  s.append("path").datum(vis).attr("d", d3.area().curve(d3.curveStepAfter).x(xOf).y0(sh - 4).y1(d => y(d.loc))).attr("fill", "rgba(96,165,250,0.22)");
  s.append("path").datum(vis).attr("d", d3.line().curve(d3.curveStepAfter).x(xOf).y(d => y(d.loc))).attr("fill", "none").attr("stroke", "#60a5fa").attr("stroke-width", 1.5);
  const cur = series[state.idx];
  s.append("circle").attr("cx", xOf(cur)).attr("cy", y(cur.loc)).attr("r", 3.5).attr("fill", cur.present ? "#34d399" : "#f87171");
}
document.getElementById("nc-close").onclick = () => selectNode("");

function updateUI() {
  const snap = DATA.snapshots[state.idx], d = state.currentDiff;
  document.getElementById("ms-tag").textContent = snap.label;
  document.getElementById("ms-sha").textContent = snap.sha;
  document.getElementById("ms-date").textContent = snap.date.slice(0, 16);
  document.getElementById("ms-msg").textContent = snap.msg;
  document.getElementById("tl-counter").textContent = `${snap.date.slice(0, 16)} · ${state.idx + 1}/${DATA.snapshots.length}`;

  const bi = baseIdx(state.idx);
  const baseTag = bi >= 0 && bi < DATA.snapshots.length ? `vs ${state.base === "prev" ? "prev" : DATA.snapshots[bi].label}` : "initial";
  const dlCls = d.deltaLoc > 0 ? "pos" : d.deltaLoc < 0 ? "neg" : "";
  document.getElementById("hud").innerHTML = `
    <div class="pill"><span class="k">Files</span><span class="v">${d.files.length}</span><span class="d"><span class="pos">+${d.added}</span> / <span class="neg">-${d.removed}</span></span></div>
    <div class="pill"><span class="k">Lines of Code</span><span class="v">${d.totalLoc.toLocaleString()}</span><span class="d ${dlCls}">${bi >= 0 ? (d.deltaLoc >= 0 ? "+" : "") + fmtNum(d.deltaLoc) + " " + baseTag : "initial"}</span></div>
    <div class="pill"><span class="k">Imports</span><span class="v">${d.importCount}</span><span class="d ${d.crossForestG1 === 0 ? "pos" : "mod"}">forest&rarr;g1: ${d.crossForestG1}</span></div>`;
  document.getElementById("diff-summary").innerHTML =
    `<span class="pos">+${d.added} added</span><span class="mod">~${d.modified} changed</span><span class="neg">-${d.removed} deleted</span>`;

  const leg = document.getElementById("legend");
  if (state.color === "sub") {
    leg.innerHTML = SPARK_KEYS.map(k =>
      `<span class="legend-item ${state.highlightSub && state.highlightSub !== k ? "dim" : ""}" data-sub="${k}"><span class="swatch" style="background:${SUB_META[k].color}"></span>${SUB_META[k].label}</span>`
    ).join("");
    leg.querySelectorAll("[data-sub]").forEach(el => {
      el.onclick = () => { state.highlightSub = state.highlightSub === el.dataset.sub ? "" : el.dataset.sub; updateUI(); drawGraph(); };
    });
  } else if (state.color === "diff") {
    leg.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:#34d399"></span>Added</span>
      <span class="legend-item"><span class="swatch" style="background:#fbbf24"></span>Grown</span>
      <span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>Shrunk</span>
      <span class="legend-item"><span class="swatch" style="background:#334155"></span>Unchanged</span>`;
  } else {
    leg.innerHTML = `<span class="legend-item">Fan-in heatmap: low (blue) &rarr; high imports (red/yellow)</span>`;
  }
  renderAsideList();
}

function renderAsideList() {
  const el = document.getElementById("aside-list"), d = state.currentDiff;
  if (state.tab === "changes") {
    if (!d.changes.length) { el.innerHTML = `<div style="padding:14px;color:var(--muted)">No changes vs baseline.</div>`; return; }
    el.innerHTML = d.changes.slice(0, 140).map(c => {
      const delta = (c.dLoc >= 0 ? "+" : "") + c.dLoc.toLocaleString() + " L";
      const cls = c.kind === "add" ? "pos" : c.kind === "del" ? "neg" : (c.dLoc >= 0 ? "mod" : "pos");
      return `<div class="change-row" data-id="${c.path}" title="${c.path}"><span class="badge ${c.kind}">${c.kind.toUpperCase()}</span><span class="change-path">${c.path}</span><span class="change-delta ${cls}">${delta}</span></div>`;
    }).join("");
  } else if (state.tab === "clusters") {
    const agg = new Map();
    for (const n of state.nodes) {
      if (n.isDir) continue;
      const a = agg.get(n.sub) || { sub: n.sub, files: 0, loc: 0, fanIn: 0, fanOut: 0 };
      a.files++; a.loc += n.loc; a.fanIn += n.fanIn; a.fanOut += n.fanOut;
      agg.set(n.sub, a);
    }
    const rows = Array.from(agg.values()).sort((a, b) => b.loc - a.loc);
    el.innerHTML = rows.map(r => `
      <div class="change-row" data-sub="${r.sub}" style="${state.highlightSub === r.sub ? "background:#1c2c48;" : ""}">
        <span class="swatch" style="background:${SUB_META[r.sub].color}"></span>
        <span class="change-path">${SUB_META[r.sub].label} <span style="color:var(--muted)">(${r.files}f, avg in ${(r.fanIn / r.files).toFixed(1)})</span></span>
        <span class="change-delta" style="color:var(--text)">${r.loc.toLocaleString()} L</span>
      </div>`).join("");
    el.querySelectorAll("[data-sub]").forEach(r => {
      r.onclick = () => { state.highlightSub = state.highlightSub === r.dataset.sub ? "" : r.dataset.sub; updateUI(); drawGraph(); };
    });
    return;
  } else if (state.tab === "largest") {
    el.innerHTML = [...d.files].sort((a, b) => b.loc - a.loc).slice(0, 100).map(f =>
      `<div class="change-row" data-id="${f.path}" title="${f.path}"><span class="swatch" style="background:${(SUB_META[f.sub] || SUB_META.core).color}"></span><span class="change-path">${f.path}</span><span class="change-delta" style="color:var(--muted)">${f.loc.toLocaleString()} L</span></div>`
    ).join("");
  } else {
    el.innerHTML = sparkRows.map((row, i) => {
      const s = DATA.snapshots[i];
      const dl = i > 0 ? row.total - sparkRows[i - 1].total : 0;
      const cls = dl < -300 ? "neg" : dl > 500 ? "pos" : "";
      const dStr = i > 0 ? ((dl >= 0 ? "+" : "") + fmtNum(dl)) : fmtNum(row.total);
      return `<div class="change-row" data-idx="${i}" style="${i === state.idx ? "background:#1b2c4b;" : ""}">
        <span class="badge ${dl < -300 ? "del" : i === state.idx ? "add" : "mod"}" style="min-width:62px;text-align:center">${s.label.slice(0, 11)}</span>
        <span class="change-path" title="${s.date} — ${s.msg}">${s.date.slice(5, 16)} ${s.msg}</span>
        <span class="change-delta ${cls}">${dStr}</span>
      </div>`;
    }).join("");
    el.querySelectorAll("[data-idx]").forEach(r => { r.onclick = () => { stopPlay(); buildGraph(Number(r.dataset.idx)); }; });
    return;
  }
  el.querySelectorAll("[data-id]").forEach(r => {
    r.onclick = () => {
      const n = state.nodeById.get(r.dataset.id);
      if (n) {
        selectNode(n.id);
        const k = Math.max(state.transform.k, 1.35);
        d3.select(canvas).transition().duration(380).call(zoom.transform, d3.zoomIdentity.translate(W / 2 - n.x * k, H / 2 - n.y * k).scale(k));
      }
    };
  });
}

// --- Real time-scaled timeline ---
let sparkRows = [];
function computeSpark() {
  sparkRows = DATA.snapshots.map((snap, i) => {
    const row = { i, ts: snap.ts * 1000, date: new Date(snap.ts * 1000), total: 0 };
    for (const k of SPARK_KEYS) row[k] = 0;
    for (const [pid, loc] of snap.files) {
      const p = DATA.paths[pid];
      if (state.scope === "src" && !p.startsWith("src/")) continue;
      if (state.scope === "parity" && !p.startsWith("parity/")) continue;
      row[subsystem(p)] += loc;
      row.total += loc;
    }
    return row;
  });
}

function currentTimeDomain() {
  const minTs = sparkRows[0].ts, maxTs = sparkRows[sparkRows.length - 1].ts;
  if (state.timeRange === "dec15") {
    const d15 = new Date(2026, 11, 15, 0, 0, 0).getTime();
    return [d15, maxTs + 2 * 3600e3];
  }
  if (state.timeRange === "dec21") {
    const d21 = new Date(2026, 11, 21, 0, 0, 0).getTime();
    return [d21, maxTs + 900e3];
  }
  return [minTs, maxTs + 12 * 3600e3];
}

let sparkXScale = null;
function drawSpark() {
  const el = document.getElementById("spark");
  const sw = el.clientWidth, sh = el.clientHeight, padL = 18, padR = 18, padTop = 9, padBot = 20;
  const s = d3.select(el).attr("viewBox", `0 0 ${sw} ${sh}`);
  s.selectAll("*").remove();

  const [t0, t1] = currentTimeDomain();
  const visRows = state.timeScale === "time"
    ? sparkRows.filter((r, i) => r.ts >= t0 || (i + 1 < sparkRows.length && sparkRows[i + 1].ts >= t0))
    : sparkRows;
  if (!visRows.length) return;

  sparkXScale = state.timeScale === "time"
    ? d3.scaleTime().domain([new Date(t0), new Date(t1)]).range([padL, sw - padR])
    : d3.scaleLinear().domain([0, Math.max(1, sparkRows.length - 1)]).range([padL, sw - padR]);
  const xOf = d => state.timeScale === "time" ? sparkXScale(d.date) : sparkXScale(d.i);
  const y = d3.scaleLinear().domain([0, Math.max(1, d3.max(sparkRows, d => d.total)) * 1.06]).range([sh - padBot, padTop]);

  // Clip path so areas stay clean inside chart bounds
  s.append("defs").append("clipPath").attr("id", "tl-clip")
    .append("rect").attr("x", padL).attr("y", 0).attr("width", Math.max(1, sw - padL - padR)).attr("height", sh - padBot);

  const gPlot = s.append("g").attr("clip-path", "url(#tl-clip)");
  const stacked = d3.stack().keys(SPARK_KEYS)(visRows);
  const area = d3.area().curve(d3.curveStepAfter).x(d => xOf(d.data)).y0(d => y(d[0])).y1(d => y(d[1]));
  gPlot.selectAll("path.area").data(stacked).join("path")
    .attr("d", area).attr("fill", d => SUB_META[d.key].color + "66");

  gPlot.append("path").datum(visRows)
    .attr("d", d3.line().curve(d3.curveStepAfter).x(xOf).y(d => y(d.total)))
    .attr("fill", "none").attr("stroke", "#93c5fd").attr("stroke-width", 1.5);

  // Commit dots — highlight big deletion merges in red!
  gPlot.selectAll("circle.dot").data(visRows).join("circle")
    .attr("cx", xOf).attr("cy", d => y(d.total))
    .attr("r", d => {
      const dl = d.i > 0 ? d.total - sparkRows[d.i - 1].total : 0;
      return d.i === state.idx ? 5 : dl < -1000 ? 3.8 : 2.1;
    })
    .attr("fill", d => {
      const dl = d.i > 0 ? d.total - sparkRows[d.i - 1].total : 0;
      return d.i === state.idx ? "#60a5fa" : dl < -1000 ? "#f87171" : "#64748b";
    })
    .attr("stroke", d => d.i === state.idx ? "#ffffff" : "none").attr("stroke-width", 1.2);

  // Real time axis or milestone labels
  if (state.timeScale === "time") {
    const ax = d3.axisBottom(sparkXScale).ticks(Math.max(5, Math.floor((sw - padL - padR) / 95)));
    s.append("g").attr("class", "axis").attr("transform", `translate(0,${sh - padBot})`).call(ax);
  } else {
    const step = Math.max(1, Math.ceil(sparkRows.length / Math.max(6, Math.floor((sw - padL - padR) / 62))));
    s.selectAll("text.lbl").data(sparkRows.filter(d => d.i % step === 0 || d.i === sparkRows.length - 1)).join("text")
      .attr("x", xOf).attr("y", sh - 5).attr("text-anchor", "middle")
      .attr("font-family", "ui-monospace, SFMono-Regular, Menlo, monospace").attr("font-size", 9.5)
      .attr("fill", d => d.i === state.idx ? "#e6edf7" : "#7f92b0")
      .text(d => DATA.snapshots[d.i].label.slice(0, 10));
  }

  // Playhead line (follows smooth playTimeMs during time-based playback)
  const headX = (state.playing && state.timeScale === "time")
    ? sparkXScale(new Date(state.playTimeMs))
    : xOf(sparkRows[state.idx]);
  s.append("line").attr("x1", headX).attr("x2", headX).attr("y1", 2).attr("y2", sh - padBot)
    .attr("stroke", "#60a5fa").attr("stroke-width", 2);
}

let scrubbing = false;
const sparkEl = document.getElementById("spark");
function scrubAt(clientX) {
  if (!sparkXScale) return;
  const rect = sparkEl.getBoundingClientRect();
  const px = Math.max(18, Math.min(rect.width - 18, clientX - rect.left));
  let best = state.idx;
  if (state.timeScale === "time") {
    const targetTs = sparkXScale.invert(px).getTime();
    let bestD = Infinity;
    for (let i = 0; i < sparkRows.length; i++) {
      const dd = Math.abs(sparkRows[i].ts - targetTs);
      if (dd < bestD) { bestD = dd; best = i; }
    }
  } else {
    best = Math.max(0, Math.min(sparkRows.length - 1, Math.round(sparkXScale.invert(px))));
  }
  if (best !== state.idx) buildGraph(best);
}
sparkEl.addEventListener("mousedown", e => { stopPlay(); scrubbing = true; scrubAt(e.clientX); });
window.addEventListener("mousemove", e => { if (scrubbing) scrubAt(e.clientX); });
window.addEventListener("mouseup", () => { scrubbing = false; });

// Time-proportional playback!
let playRaf = 0;
function startPlay() {
  const [t0, t1] = currentTimeDomain();
  if (state.timeScale === "time") {
    const curTs = sparkRows[state.idx].ts;
    state.playTimeMs = (curTs >= t1 - 60e3 || curTs < t0) ? t0 : curTs;
  } else if (state.idx >= sparkRows.length - 1) {
    buildGraph(0);
  }
  state.playing = true;
  state.lastFrameMs = performance.now();
  document.getElementById("btn-play").innerHTML = "&#9646;&#9646; Pause";
  const tickPlay = now => {
    if (!state.playing) return;
    const dtSec = Math.min(0.1, (now - state.lastFrameMs) / 1000);
    state.lastFrameMs = now;
    if (state.timeScale === "time") {
      const [a, b] = currentTimeDomain();
      // Traverse full visible time window in 16s at 1x
      state.playTimeMs += ((b - a) / 16) * state.speed * dtSec;
      let targetIdx = 0;
      for (let i = 0; i < sparkRows.length; i++) {
        if (sparkRows[i].ts <= state.playTimeMs) targetIdx = i;
        else break;
      }
      if (targetIdx !== state.idx) buildGraph(targetIdx);
      else drawSpark();
      if (state.playTimeMs >= b) {
        buildGraph(sparkRows.length - 1);
        stopPlay();
        return;
      }
    } else {
      state.playTimeMs += dtSec * state.speed;
      if (state.playTimeMs >= 0.65) {
        state.playTimeMs = 0;
        if (state.idx >= sparkRows.length - 1) { stopPlay(); return; }
        buildGraph(state.idx + 1);
      }
    }
    playRaf = requestAnimationFrame(tickPlay);
  };
  playRaf = requestAnimationFrame(tickPlay);
}
function stopPlay() {
  state.playing = false;
  cancelAnimationFrame(playRaf);
  document.getElementById("btn-play").innerHTML = "&#9654; Play";
  drawSpark();
}

function bindGroup(id, fn) {
  document.getElementById(id).querySelectorAll("button").forEach(b => {
    b.onclick = () => {
      b.parentElement.querySelectorAll("button").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      fn(b.dataset.v);
    };
  });
}

bindGroup("edge-grp", v => { state.edgeMode = v; applyForces(false); });
bindGroup("scope-grp", v => { state.scope = v; computeSpark(); buildGraph(state.idx, false); });
bindGroup("color-grp", v => { state.color = v; updateUI(); drawGraph(); });
bindGroup("range-grp", v => {
  state.timeRange = v;
  const [t0, t1] = currentTimeDomain();
  if (sparkRows[state.idx].ts < t0) {
    const first = sparkRows.findIndex(r => r.ts >= t0);
    if (first >= 0) buildGraph(first, false);
  }
  drawSpark();
  if (state.selectedId) renderNodeCard(state.selectedId);
});
bindGroup("scale-grp", v => { state.timeScale = v; drawSpark(); if (state.selectedId) renderNodeCard(state.selectedId); });
bindGroup("speed-grp", v => { state.speed = Number(v); });

document.getElementById("btn-hulls").onclick = e => { state.showHulls = !state.showHulls; e.target.classList.toggle("active", state.showHulls); drawGraph(); };
document.getElementById("btn-labels").onclick = e => { state.showLabels = !state.showLabels; e.target.classList.toggle("active", state.showLabels); drawGraph(); };
document.getElementById("btn-fit").onclick = () => fitView(false);
document.getElementById("btn-reheat").onclick = () => { sim.alpha(0.65).restart(); };
document.getElementById("btn-play").onclick = () => state.playing ? stopPlay() : startPlay();
document.getElementById("btn-prev").onclick = () => { stopPlay(); buildGraph(state.idx - 1); };
document.getElementById("btn-next").onclick = () => { stopPlay(); buildGraph(state.idx + 1); };

document.querySelectorAll(".aside-tabs button").forEach(b => {
  b.onclick = () => {
    b.parentElement.querySelectorAll("button").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    state.tab = b.dataset.tab;
    renderAsideList();
  };
});
document.getElementById("search").addEventListener("input", e => { state.search = e.target.value; drawGraph(); });

const baseSel = document.getElementById("base-sel");
["v0.1.0", "v1.0.5", "m0", "m14", "m25", "m28", "m30", "m31", "tier3-cuh", "hygiene+dedup", "patches-to-ifs", "main-base"].forEach(lbl => {
  const i = DATA.snapshots.findIndex(s => s.label === lbl);
  if (i >= 0) { const o = document.createElement("option"); o.value = String(i); o.textContent = "vs " + lbl; baseSel.appendChild(o); }
});
baseSel.onchange = () => { state.base = baseSel.value; buildGraph(state.idx, false); };

window.addEventListener("keydown", e => {
  if (document.activeElement.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") { stopPlay(); buildGraph(state.idx - 1); }
  else if (e.key === "ArrowRight") { stopPlay(); buildGraph(state.idx + 1); }
  else if (e.key === " ") { e.preventDefault(); state.playing ? stopPlay() : startPlay(); }
  else if (e.key === "Escape") { state.highlightSub = ""; selectNode(""); fitView(false); updateUI(); }
});
window.addEventListener("resize", resizeCanvas);

computeSpark();
resizeCanvas();
buildGraph(DATA.snapshots.length - 1, false);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "docs" / "codebase_timeline.html"))
    ap.add_argument("--first-parent", type=int, default=0)
    ap.add_argument("--all-dirs", action="store_true")
    args = ap.parse_args()

    data = collect_data(first_parent=args.first_parent, all_dirs=args.all_dirs)
    payload = json.dumps(data, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__DATA_JSON__", payload)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    last = data["snapshots"][-1]
    print(f"Wrote {out} ({len(html)/1024:.1f} KB, {len(data['snapshots'])} snapshots, "
          f"{len(data['paths'])} unique paths, HEAD edges: {len(last['edges'])})")


if __name__ == "__main__":
    main()
