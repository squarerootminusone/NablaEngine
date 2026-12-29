"""Source matrix: the generated CUDA of every build case, hashed, for refactor checks and patch coverage.

A case is (model, init option, DK_* environment, build target). For each case this script runs the production source
generation (jax_ffi.build_plan, then jax_ffi._build's source transforms up to the cache key, with nvcc stubbed out)
and records the sha256 of every translation unit and of the rest of the cache key (-D options, packed constants,
architecture flags), or the error the case raised. Nothing is compiled; no GPU, nvcc or JAX is needed (mujoco and
numpy only), so it runs in CI.

Uses:
  - a pure refactor must leave every case identical: run this on the base tree and on the changed tree, then compare;
  - every text patch must apply in every case that is not refused (a "patch" error: a search string found the wrong
    number of times).

The environment knobs are found, not listed: each case records the DK_* variables the source generation read, and
phase 2 reruns the case with each of them set (to 1 and to the values docs/configuration.md names for it).

  python scripts/codegen/source_matrix.py run --src src --out runs/matrix_head.json [--shard 0/4] [--quick]
  python scripts/codegen/source_matrix.py compare runs/matrix_base.json runs/matrix_head.json
  python scripts/codegen/source_matrix.py merge --out runs/all.json runs/shard*.json

--src: the tree's src directory (its scripts/ next to it supplies the scene loaders), so one copy of this script checks
two trees. Run with PYTHONHASHSEED=0 on both sides. Exit status of compare: 0 identical and no new patch errors, 1 a
case differs or a patch error appeared.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TARGETS_ALL = ("sm_70", "sm_86", "sm_90", "sm_120")
TARGETS_CASE = ("sm_86", "sm_90")  # option and environment cases (base cases: every target)
# knobs that never change generated source (paths, caches, run time, test fixtures)
NOT_SOURCE = {"DK_CACHE_DIR", "DK_BUILD_JOBS", "DK_KEEP_WORK", "DK_FIXTURES", "DK_BENCH_DATA", "DK_DIGESTS",
              "DK_OVERFLOW_WARN",
              "DK_ENVS_REUSE_FRAMES", "DK_TAPE_IN", "DK_ALLOW_UNSUPPORTED", "DK_ARCH"}
PATCH_ERROR = re.compile(r"found \d+ times|\d+ anchors, expected|PatchError")
HEX = re.compile(r"0x[0-9a-fA-F]+")


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else str(b).encode()).hexdigest()[:16]


# --- recording environment -------------------------------------------------------------------------------------------

# C tokens (pp-numbers, strings, identifiers, operators): the preprocessed code is compared token by token, so
# whitespace (indentation, the space an empty macro leaves) is not a difference
TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|\.?\d(?:[eEpP][+-]|[\w.])*|[A-Za-z_]\w*'
                   r'|<<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|::|##|\.\.\.|\S')
FEAT = re.compile(r"^#define FEAT_(\w+) 1$", re.M)  # a step-1 feature switched on (nablaengine._patch.feature)


class RecEnv(dict):
    """os.environ stand-in that records the DK_* names read."""

    def __init__(self, base):
        super().__init__(base)
        self.read = set()

    def _note(self, k):
        if isinstance(k, str) and k.startswith("DK_"):
            self.read.add(k)

    def get(self, k, d=None):
        self._note(k)
        return super().get(k, d)

    def __getitem__(self, k):
        self._note(k)
        return super().__getitem__(k)

    def __contains__(self, k):
        self._note(k)
        return super().__contains__(k)


VALUE_KNOBS = {"DK_FP32_DEFINES": [" ", "CV_EPA_C=1 SPLIT_NCON=32 SPLIT_NEFC=128"]}  # (#define lines: "1" is none)


def knob_values():
    """{DK_X: [values]} from docs/configuration.md: 1 plus short backquoted values in the knob's row."""
    vals = {}
    doc = REPO / "docs" / "configuration.md"
    for line in doc.read_text().splitlines():
        if not line.startswith("| `DK_"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        names = re.findall(r"`(DK_[A-Z0-9_]+)`", cells[0])
        default = cells[1].strip("` ") if len(cells) > 1 else ""
        cand = []
        for t in re.findall(r"`([^`\s]{1,12})`", " ".join(cells[1:])):
            # values: numbers and short lowercase words (not kernel or module names: no underscores, no capitals)
            if not re.fullmatch(r"-?[0-9.]+|[a-z]{1,9}", t) or t == default or t in cand:
                continue
            cand.append(t)
        for n in names:
            vals[n] = (["1"] + [c for c in cand if c != "1"])[:4]
    # knobs whose value is not a switch: values a build can take
    vals.update(VALUE_KNOBS)
    return vals


# --- models ----------------------------------------------------------------------------------------------------------

def _module(name, old):
    """The module nablaengine.<name>, in a base commit from before the move of 28 Dec 2026 nablaengine.<old>."""
    import importlib
    import importlib.util
    return importlib.import_module(f"nablaengine.{old if importlib.util.find_spec(f'nablaengine.{old}') else name}")


def model_specs(root, quick):
    """[(name, loader)] with loader() -> (MjModel, foot_pairs, com_body)."""
    import mujoco
    from nablaengine.data import fixtures
    top = _module("model.topology", "engines")
    no_com_body = getattr(top, "no_com_body", None) or top.prefer_forest
    specs = []

    def g1():
        def load():
            m, mt = fixtures.load_model()
            no_com_body(m)
            return m, [int(p) for p in mt["foot_pairs"]], "torso_link"
        return load

    specs += [("g1_forest", g1())]
    robots = sorted((root / "fixtures" / "robots").glob("*/*.xml"))
    if quick:
        robots = [p for p in robots if p.parent.name in ("go1", "microduck", "apollo")]

    def robot(path):
        def load():
            meta = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
            m = mujoco.MjModel.from_xml_path(str(path))
            return m, [int(p) for p in meta.get("foot_pairs", [])], meta.get("com_body")
        return load

    specs += [(f"robot_{p.parent.name}", robot(p)) for p in robots]
    scenes = []
    for d in ("engine/models", "components/tendons/models", "components/actuators/models", "components/equality/models", "components/bodies/models", "contact/shapes/models", "contact/friction/models", "contact/margin/models", "queries/models"):
        scenes += sorted((root / "scripts" / d).glob("*.xml"))
    if quick:
        scenes = scenes[::4]

    def scene(path):
        def load():
            m = mujoco.MjModel.from_xml_path(str(path))
            no_com_body(m)
            if path.parent.parent.name == "bodies":  # deformable objects: their mode joints' axes to 0
                from nablaengine.components.bodies import deformable
                deformable.prepare(m)
            return m, [], None
        return load

    specs += [(f"scene_{p.parent.parent.name}_{p.stem}",
               scene(p)) for p in scenes]
    return specs


def option_cases(name):
    """[(option name, kwargs builder(m, foot_pairs))]: the init options each model is tried with."""
    P, T = _module("engine.per_world.params", "params"), _module("contact.terrain", "terrain")

    def k(**kw):
        return lambda m, fp: kw

    out = [("base", k())]
    out += [("contact_forces", lambda m, fp: {"contact_forces": _cspec(m, True)}),
            ("contact_forces_substeps", lambda m, fp: {"contact_forces": _cspec(m, "substeps")}),
            ("contact_frame", lambda m, fp: {"contact_forces": _cspec(m, True, contact_frame=True)}),
            ("surrogate", k(surrogate=True)),
            ("capacity_diag", k(capacity_diag=True)), ("max_contacts_300", k(max_contacts=300)),
            ("max_rows_2000", k(max_rows=2000)), ("motor_g1", k(motor="unitree_g1")),
            ("terrain_analytic", k(terrain=T.TerrainConfig())),
            ("terrain_native", k(terrain=T.TerrainConfig(mode="native"))),
            ("terrain_body", k(terrain=T.TerrainConfig(geoms="body")))]
    for f in P.WIDTHS:
        out.append((f"param_{f}", (lambda f: lambda m, fp: {"params": _params(m, (f,))})(f)))
    out.append(("param_invweight0_world",
                lambda m, fp: {"params": P.PhysicsParams(fields=("gravity",), invweight0="per_world")}))
    out.append(("param_gravity_kp_kv", lambda m, fp: {"params": _params(m, ("gravity", "actuator_kp", "actuator_kv"))}))
    out.append(("noslip_objects", lambda m, fp: {"noslip_pairs": _noslip(m, fp, "objects")}))
    # the step-1 features with every other option: a combination the matrix never builds is a conversion it cannot check
    for feat, kw in COMBINE:
        out += [(f"{feat}+{n}", (lambda b, kw: lambda m, fp: dict(b(m, fp), **kw))(b, kw))
                for n, b in list(out) if n not in ("base", feat) and "+" not in n]
    out += [("lib_dyn", k(__lib="dyn")), ("lib_dist", k(__lib="dist"))]
    return out


COMBINE = (("surrogate", {"surrogate": True}),)  # (option, kwargs): built with each other option too


def _params(m, fields):
    """PhysicsParams with the extras its fields need (actuator count, a moving body for the body fields)."""
    P = _module("engine.per_world.params", "params")
    body = next((b for b in range(1, m.nbody) if m.body_parentid[b] != b and m.body_dofnum[b] > 0), 1)
    kw = {}
    if {"actuator_kp", "actuator_kv"} & set(fields):
        kw["nu"] = int(m.nu)
    if "body_inertial" in fields:
        kw["inertial_bodies"] = (int(body),)
    if "xfrc" in fields:
        kw["xfrc_bodies"] = (int(body),)
    return P.PhysicsParams(fields=tuple(fields), **kw)


def _cspec(m, cf, **kw):
    from nablaengine import jax_ffi
    return jax_ffi.contact_spec(m, cf, **kw)


def _noslip(m, fp, spec):
    from nablaengine import jax_ffi
    return jax_ffi._noslip_pairs(m, fp, spec)


# --- one case ---

class _Done(Exception):
    pass


def _other_library(kind, m, fp, com, pp_units=None):
    """The query libraries' generated source (no build target). pp_units: also the preprocessed hashes of these units."""
    import numpy as np

    def rec(units, consts, defines, extra=None):
        r = dict(status="ok", units={n: sha(t) for n, t in sorted(units.items())},
                 key=sha(json.dumps(dict(consts=sha(np.ascontiguousarray(consts).tobytes()), defines=defines,
                                         extra=extra), sort_keys=True, default=str)))
        if pp_units:
            r["pp"] = {n: preprocess(units[n], list(defines.get(n, []) if isinstance(defines, dict) else defines or []),
                                     "lib") for n in sorted(pp_units) if n in units}
        return r
    if kind == "dyn":
        from nablaengine.queries import dynamics as dyn_query
        return rec(*dyn_query.library_sources(m, com))
    from nablaengine.queries import distance as dist_query
    geoms = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]][:2]
    slots, _ = dist_query.resolve(m, [tuple(geoms)])
    units, consts, defines, qg = dist_query.library_sources(m, fp, com, slots)
    return rec(units, consts, defines, qg)


class Captured(Exception):
    pass


class _Out:
    def __truediv__(self, other):
        raise Captured(other)


def capture_key(jax_ffi, units, defines, arch, consts, unit_arch, prefix):
    """jax_ffi._build's cache-key inputs (kd) and library name, stopping before the compile: the source transforms
    (float64, DK_FP32_DEFINES, DK_CONTACT_ROLL, per-world step, anchors, ...) all happen before the key."""
    import subprocess
    from nablaengine.codegen import cuda
    real_cache = jax_ffi.cache_dir  # (assigning jax_ffi.cache_dir reaches compiler.cache_dir after the split)
    real_nvcc = cuda.nvcc
    real_run = subprocess.run

    class R:
        stdout = "nvcc: stub"
        returncode = 0

    jax_ffi.cache_dir = lambda: _Out()
    cuda.nvcc = lambda: "/stub/nvcc"
    subprocess.run = lambda *a, **k: R()
    try:
        jax_ffi._build(units, defines, arch, None, consts, unit_arch, prefix=prefix)
    except Captured as e:
        tb, frame = e.__traceback__, None
        while tb is not None:
            if tb.tb_frame.f_code.co_name in ("_build", "library_key"):  # (the last: _build made the key itself until 29 Dec 2026)
                frame = tb.tb_frame
            tb = tb.tb_next
        return frame.f_locals["kd"], str(e.args[0])
    finally:
        jax_ffi.cache_dir = real_cache
        cuda.nvcc = real_nvcc
        subprocess.run = real_run
    raise RuntimeError("_build returned without reaching the cache key")


def run_case(loader, opt_builder, env, target, pp_units=None, keep=None):
    """One case -> record dict (status ok / refused / patch / error, unit hashes, key hash), plus the DK_* read. keep: a
    dict that receives the build's units, defines, common flags and unit_arch (scripts/codegen/sass_check.py)."""
    from nablaengine import jax_ffi
    saved = os.environ
    rec = RecEnv({k: v for k, v in saved.items() if not k.startswith("DK_")})
    rec.update(env)
    os.environ = rec
    t0 = time.time()
    try:
        m, fp, com = loader()
        kw = opt_builder(m, fp)
        if "__lib" in kw:
            r = _other_library(kw["__lib"], m, fp, com, pp_units)
            raise _Done(r)
        plan = jax_ffi.build_plan(m, fp, target, kw.get("terrain"), com, kw.get("params"), kw.get("max_contacts"),
                                  kw.get("max_rows"), kw.get("motor"), kw.get("contact_forces", False),
                                  **{x: kw[x] for x in ("surrogate", "noslip_pairs",
                                                        "capacity_diag") if x in kw})
        units = dict(plan["units"])
        ffi = units.pop("dk_ffi.cu", None)
        kd, lib = capture_key(jax_ffi, units, plan["defines"], target, plan["consts"], plan["unit_arch"] or None,
                              "libdk_g1")
        if keep is not None:
            keep.update(units=dict(kd["units"]), defines=dict(kd.get("defines") or plan["defines"]),
                        common=list(kd.get("common") or []), unit_arch=dict(kd.get("unit_arch") or {}))
        u = {n: sha(t) for n, t in sorted(kd["units"].items())}
        if ffi is not None:
            u["dk_ffi.cu"] = sha(ffi)
        feat = sorted({f for t in kd["units"].values() for f in FEAT.findall(t)})
        pp = {}
        if pp_units:
            texts = dict(kd["units"]) if "units" in kd else {}
            if ffi is not None:
                texts["dk_ffi.cu"] = ffi
            defs = dict(kd.get("defines") or plan["defines"])
            for n in sorted(pp_units):
                if n in texts:
                    pp[n] = preprocess(texts[n], list(defs.get(n, [])) + [x for x in kd.get("common", [])
                                                                          if isinstance(x, str)], target)
        kd.pop("nvcc", None)
        kd_units = kd.pop("units")
        r = dict(status="ok", units=u, key=sha(json.dumps(kd, sort_keys=True, default=str)),
                 lib=re.sub(r"_[0-9a-f]{20}\.so$", "", lib),
                 plan=sha(json.dumps(dict(arch_flags=plan["arch_flags"], split=plan["split"],
                                          forward_unit=plan["forward_unit"],
                                          forward_defines=plan["forward_defines"]), sort_keys=True)))
        if feat:
            r["feat"] = feat  # the step-1 features on (#define FEAT_x 1): not compared, reported
        if pp_units:
            r["pp"] = pp
        del kd_units
    except _Done as d:
        r = d.args[0]
    except Exception as e:  # a refusal is part of the result: it must not change either
        msg = HEX.sub("0x", str(e).splitlines()[0] if str(e) else "")[:300]
        status = "patch" if PATCH_ERROR.search(str(e)) or type(e).__name__ == "PatchError" else (
            "refused" if isinstance(e, (ValueError, TypeError, NotImplementedError, KeyError)) or
            type(e).__name__ in ("RuntimeError", "Unsupported") else "error")
        r = dict(status=status, error=f"{type(e).__name__}: {msg}")
        if status == "error":
            r["trace"] = traceback.format_exc()[-1500:]
    finally:
        os.environ = saved
    r["read"] = sorted(rec.read - NOT_SOURCE)
    r["seconds"] = round(time.time() - t0, 2)
    return r


# --- preprocessed source (step-1 refactors: text patches become #if blocks) -----------------------------------------

STUB_HEADERS = ("cuda_runtime.h", "math.h", "vector", "climits", "string", "mutex", "cstdio", "cstdint", "cstdlib",
                "cmath", "optional", "cstring", "optix.h", "optix_stubs.h", "optix_function_table_definition.h",
                "xla/ffi/api/ffi.h", "xla/ffi/api/api.h", "xla/ffi/api/c_api.h")
_STUB = []


def _stub_dir():
    if not _STUB:
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="srcmatrix_stub_"))
        for h in STUB_HEADERS:
            (d / h).parent.mkdir(parents=True, exist_ok=True)
            (d / h).write_text("")
        _STUB.append(d)
    return _STUB[0]


def preprocess(text, defines, target):
    """sha of the unit after the C preprocessor (host cpp, system headers stubbed), whitespace collapsed: the device
    pass (__CUDA_ARCH__ of target) and the host pass. Equal hashes: the same code reaches the compiler."""
    import shutil
    import subprocess
    import tempfile
    out = {}
    arch = int(target[3:]) * 10 if target.startswith("sm_") and target[3:].isdigit() else 860
    cpp_bin = (["clang", "-E"] if sys.platform == "darwin" and shutil.which("clang") else ["cpp"])
    with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        for pas, extra in (("device", [f"-D__CUDA_ARCH__={arch}"]), ("host", [])):
            cmd = [*cpp_bin, "-P", "-undef", "-nostdinc", "-x", "c++", "-I", str(_stub_dir()), "-D__CUDACC__",
                   "-D__CUDACC_VER_MAJOR__=12", "-D__CUDACC_VER_MINOR__=8", "-D__NVCC__",
                   *[d for d in defines if d.startswith(("-D", "-U"))], *extra, path]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            if r.returncode:
                msg = (r.stderr.strip().splitlines() or ["?"])[0].replace(path, "<unit>")
                out[pas] = "cpp-error: " + msg[:200]
            else:
                toks = "\x00".join(TOKEN.findall(r.stdout))
                out[pas] = sha(toks)
                keep = os.environ.get("SRCMATRIX_TOKENS")  # (scripts/codegen/pp_hunks.py: the token streams by hash)
                if keep and not (Path(keep) / out[pas]).exists():
                    import zlib
                    Path(keep).mkdir(parents=True, exist_ok=True)
                    (Path(keep) / out[pas]).write_bytes(zlib.compress(toks.encode(), 6))
    finally:
        os.unlink(path)
    return out


# --- driver ----------------------------------------------------------------------------------------------------------

class CallCoverage:
    """Functions of nablaengine entered (uses sys.monitoring on Python 3.12+ with DISABLE for near-zero overhead)."""

    def __init__(self, src):
        self.prefix = str(Path(src).resolve() / "nablaengine")
        self.seen = set()
        self._tool_id = None

    def __call__(self, frame, event, arg):
        if event == "call":
            f = frame.f_code.co_filename
            if f.startswith(self.prefix):
                self.seen.add((f[len(self.prefix) + 1:], frame.f_code.co_name))
        return None

    def start(self):
        mon = getattr(sys, "monitoring", None)
        if mon is not None:
            for tid in range(6):
                if mon.get_tool(tid) is None:
                    self._tool_id = tid
                    break
            if self._tool_id is not None:
                prefix, seen, disable = self.prefix, self.seen, mon.DISABLE
                n = len(prefix) + 1

                def on_start(code, offset):
                    f = code.co_filename
                    if f.startswith(prefix):
                        seen.add((f[n:], code.co_name))
                    return disable

                mon.use_tool_id(self._tool_id, "source_matrix_cov")
                mon.register_callback(self._tool_id, mon.events.PY_START, on_start)
                mon.set_events(self._tool_id, mon.events.PY_START)
                return
        sys.setprofile(self)

    def stop(self):
        if self._tool_id is not None:
            mon = sys.monitoring
            mon.set_events(self._tool_id, 0)
            mon.register_callback(self._tool_id, mon.events.PY_START, None)
            mon.free_tool_id(self._tool_id)
            self._tool_id = None
        else:
            sys.setprofile(None)


def all_functions(src):
    import ast
    out = set()
    base = Path(src).resolve() / "nablaengine"
    for p in base.rglob("*.py"):
        try:
            t = ast.parse(p.read_text())
        except SyntaxError:
            continue
        for n in ast.walk(t):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.add((str(p.relative_to(base)), n.name))
    return out


def cmd_run(a):
    src = Path(a.src).resolve()
    root = src.parent
    sys.path.insert(0, str(src))
    os.environ.setdefault("DK_FP64", "0")
    glob_env = dict(x.split("=", 1) for x in a.env)
    os.environ.update(glob_env)
    saved = os.environ
    rec = RecEnv(dict(os.environ))
    os.environ = rec
    import importlib
    import pkgutil
    import nablaengine  # noqa: F401 (from --src)
    for mod in pkgutil.walk_packages(nablaengine.__path__, "nablaengine."):
        if mod.name.split(".")[1] in ("forest_engine", "g1_engine", "engine_common", "jax_ffi", "cuda", "engines", "params",
                                      "terrain", "motor", "model", "actuators"):
            try:
                importlib.import_module(mod.name)
            except Exception:
                pass
    os.environ = saved
    import_read = set(rec.read)
    from nablaengine.codegen import cuda
    # no nvcc: the toolchain answers of a current CUDA 12.8+ (the virtual-architecture path on sm_120, __maxnreg__)
    cuda._n7_applies = lambda target, nvcc_path: True
    cuda._maxnreg_ok = lambda nvcc_path, var: True
    cuda.nvcc = lambda: "/stub/nvcc"
    if import_read:
        print("DK_* read at import (cover with --env):", sorted(import_read - NOT_SOURCE))
    values = knob_values()
    specs = model_specs(root, a.quick)
    if a.models:
        keep = set(a.models.split(","))
        specs = [s for s in specs if s[0] in keep]
    n_shard, i_shard = 1, 0
    if a.shard:
        i_shard, n_shard = (int(x) for x in a.shard.split("/"))
    specs = [s for j, s in enumerate(specs) if j % n_shard == i_shard]
    jobs = (os.cpu_count() or 1) if a.jobs == 0 else max(1, a.jobs)
    if jobs > 1 and len(specs) > 1:
        import subprocess
        import tempfile
        t0 = time.time()
        n_w = min(jobs, len(specs))
        chunks = [[s[0] for s in specs[w::n_w]] for w in range(n_w)]
        with tempfile.TemporaryDirectory(prefix="sm_jobs_") as td:
            procs, outs = [], []
            for w, names in enumerate(chunks):
                wo = str(Path(td) / f"w{w}.json")
                outs.append(wo)
                cmd = [sys.executable, str(Path(__file__).resolve()), "run",
                       "--src", str(src), "--out", wo, "--models", ",".join(names), "--jobs", "1"]
                if a.quick:
                    cmd.append("--quick")
                if a.coverage:
                    cmd.append("--coverage")
                for kv in a.env:
                    cmd += ["--env", kv]
                procs.append(subprocess.Popen(cmd))
            rcs = [p.wait() for p in procs]
            if any(rc != 0 for rc in rcs):
                raise SystemExit(next(rc for rc in rcs if rc != 0))
            merged = dict(src=str(src), cases={})
            seen = set()
            for wo in outs:
                d = json.loads(Path(wo).read_text())
                merged["cases"].update(d["cases"])
                seen |= {tuple(x) for x in d.get("coverage", {}).get("seen", [])}
            if a.coverage:
                merged["coverage"] = dict(seen=sorted(map(list, seen)))
            merged["seconds"] = round(time.time() - t0, 1)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(merged, indent=0, sort_keys=True))
            st = {}
            for r in merged["cases"].values():
                st[r["status"]] = st.get(r["status"], 0) + 1
            print(json.dumps(dict(cases=len(merged["cases"]), status=st, seconds=merged["seconds"])))
            return
    cov = CallCoverage(src) if a.coverage else None
    if cov:
        cov.start()
    out = dict(src=str(src), cases={})
    t0 = time.time()
    base_env = dict({"DK_FP64": "0"}, **glob_env)
    tag = ",".join(a.env)
    for name, loader in specs:
        opts = option_cases(name)
        phase1 = {}
        for oname, ob in opts:
            targets = TARGETS_ALL if oname == "base" else ("lib",) if oname.startswith("lib_") else TARGETS_CASE
            for t in targets:
                cid = f"{name}|{oname}|{tag or '-'}|{t}"
                r = run_case(loader, ob, base_env, t)
                out["cases"][cid] = r
                phase1[(oname, t)] = r
        # phase 2: every DK_* knob the case read, set
        base_read = {t: set(phase1[("base", t)]["read"]) for t in TARGETS_ALL}
        for (oname, t), r1 in phase1.items():
            knobs = set(r1["read"]) if oname == "base" else set(r1["read"]) - base_read.get(t, set())
            if r1["status"] not in ("ok",) and oname != "base":
                continue
            for knob in sorted(knobs):
                for v in values.get(knob, ["1"]):
                    if knob == "DK_FP64" and v == "0":
                        continue
                    env = dict(base_env, **{knob: v})
                    cid = f"{name}|{oname}|{','.join(filter(None, [tag, f'{knob}={v}']))}|{t}"
                    out["cases"][cid] = run_case(loader, dict(opts)[oname], env, t)
        print(f"{name}: {sum(1 for c in out['cases'] if c.startswith(name + '|'))} cases, "
              f"{time.time() - t0:.0f} s", flush=True)
    if cov:
        cov.stop()
        out["coverage"] = dict(seen=sorted(map(list, cov.seen)))
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=0, sort_keys=True))
    st = {}
    for r in out["cases"].values():
        st[r["status"]] = st.get(r["status"], 0) + 1
    print(json.dumps(dict(cases=len(out["cases"]), status=st, seconds=out["seconds"])))


def cmd_pp(a):
    """Preprocess the listed (case, units) of --cases (compare --diff-out) on the tree --src."""
    src = Path(a.src).resolve()
    sys.path.insert(0, str(src))
    os.environ.setdefault("DK_FP64", "0")
    import nablaengine  # noqa: F401
    from nablaengine.codegen import cuda
    cuda._n7_applies = lambda target, nvcc_path: True
    cuda._maxnreg_ok = lambda nvcc_path, var: True
    cuda.nvcc = lambda: "/stub/nvcc"
    want = json.loads(Path(a.cases).read_text())
    specs = dict(model_specs(src.parent, False))
    out, t0 = {}, time.time()
    for cid, units in sorted(want.items()):
        model, oname, env, target = cid.split("|")
        if model not in specs:
            out[cid] = dict(status="skipped")
            continue
        opts = dict(option_cases(model))
        envd = dict({"DK_FP64": "0"}, **dict(x.split("=", 1) for x in env.split(",") if x and x != "-"))
        r = run_case(specs[model], opts[oname], envd, target, pp_units=set(units))
        out[cid] = dict(status=r["status"], pp=r.get("pp", {}))
    Path(a.out).write_text(json.dumps(out, indent=0, sort_keys=True))
    print(f"{len(out)} cases preprocessed in {time.time() - t0:.0f} s")


def cmd_compare_pp(a):
    A = json.loads(Path(a.base).read_text())
    B = json.loads(Path(a.head).read_text())
    bad, same, skipped, unread = [], 0, 0, []
    for cid in sorted(set(A) & set(B)):
        ra, rb = A[cid], B[cid]
        if ra["status"] == "skipped" or rb["status"] == "skipped":
            skipped += 1
            continue
        for n in sorted(set(ra.get("pp", {})) | set(rb.get("pp", {}))):
            pa, pb = ra.get("pp", {}).get(n), rb.get("pp", {}).get(n)
            if pa != pb:
                bad.append((cid, n, pa, pb))
            elif any(isinstance(v, str) and v.startswith("cpp-error") for v in (pa or {}).values()) or not pa:
                unread.append((cid, n, pa))  # the same error on both sides proves nothing
            else:
                same += 1
    print(f"preprocessed units: {same} identical, {len(bad)} differing, {len(unread)} not readable by cpp, "
          f"{skipped} cases skipped")
    for cid, n, pa, pb in bad[:200]:
        print("PP DIFF", cid, n, pa, "->", pb)
    for cid, n, pa in unread[:50]:
        print("PP UNREAD", cid, n, pa)
    return 1 if bad or unread or skipped else 0


def cmd_merge(a):
    out = dict(cases={}, coverage=dict(seen=[]))
    seen = set()
    for f in a.inputs:
        d = json.loads(Path(f).read_text())
        out["cases"].update(d["cases"])
        out.setdefault("src", d.get("src"))
        seen |= {tuple(x) for x in d.get("coverage", {}).get("seen", [])}
    out["coverage"]["seen"] = sorted(map(list, seen))
    Path(a.out).write_text(json.dumps(out, indent=0, sort_keys=True))
    print(f"{len(out['cases'])} cases")


def comparable(r):
    """What must not change: status, unit and key hashes, a refusal's message (a patch error's wording may)."""
    drop = ("seconds", "trace", "read", "feat") + (("error",) if r.get("status") == "patch" else ())
    return {k: v for k, v in r.items() if k not in drop}


def cmd_compare(a):
    A = json.loads(Path(a.base).read_text())["cases"]
    B = json.loads(Path(a.head).read_text())
    cov = B.get("coverage")
    B = B["cases"]
    bad = []
    for cid in sorted(set(A) | set(B)):
        ra, rb = A.get(cid), B.get(cid)
        if ra is None or rb is None:
            # a case only one side generated (a knob the other side does not read): fine for the side that has it
            # unless the other side read the knob in the same case (then it is a real difference)
            continue
        if comparable(ra) != comparable(rb):
            why = []
            if ra["status"] != rb["status"]:
                why.append(f"status {ra['status']} -> {rb['status']}: {rb.get('error', '')}")
            else:
                for n in sorted(set(ra.get("units", {})) | set(rb.get("units", {}))):
                    if ra.get("units", {}).get(n) != rb.get("units", {}).get(n):
                        why.append(f"unit {n}")
                for k in ("key", "lib", "plan", "error"):
                    if ra.get(k) != rb.get(k):
                        why.append(f"{k}: {ra.get(k)} -> {rb.get(k)}")
            bad.append((cid, "; ".join(why)))
    only_b = sorted(set(B) - set(A))
    only_a = sorted(set(A) - set(B))
    patch_b = sorted(c for c, r in B.items() if r["status"] == "patch")
    patch_new = [c for c in patch_b if A.get(c, {}).get("status") != "patch"]
    errors = sorted(c for c, r in B.items() if r["status"] == "error")
    if a.diff_out:
        diff = {}
        for cid, _ in bad:
            ra, rb = A[cid], B[cid]
            if ra["status"] == rb["status"] == "ok":
                units = [n for n in sorted(set(ra["units"]) | set(rb["units"]))
                         if ra["units"].get(n) != rb["units"].get(n)]
                if units:
                    diff[cid] = units
        keys = sorted(diff, key=lambda c: hashlib.sha256(c.encode()).hexdigest())[:a.diff_max]
        Path(a.diff_out).write_text(json.dumps({k: diff[k] for k in keys}, indent=0))
        print(f"text differences in {len(diff)} ok cases; {len(keys)} written to {a.diff_out} for preprocessing")
        # a case whose only difference is unit text (same status, key, lib, plan) can be cleared by the pp stage
        textonly = {cid for cid, _ in bad if A[cid]["status"] == B[cid]["status"] == "ok"
                    and all(A[cid].get(k) == B[cid].get(k) for k in ("key", "lib", "plan"))}
        bad = [(c, w) for c, w in bad if c not in textonly] + ([] if a.pp_clears else [(c, "unit text") for c in sorted(textonly)])
    print(f"cases: base {len(A)}, head {len(B)}, common {len(set(A) & set(B))}, differing {len(bad)}")
    print(f"only in base {len(only_a)}, only in head {len(only_b)} (knobs one side reads and the other does not)")
    for c in only_a[:20]:
        print("  only base:", c)
    for c in only_b[:20]:
        print("  only head:", c)
    print(f"patch errors in head: {len(patch_b)} ({len(patch_new)} new); other errors in head: {len(errors)}")
    for cid, why in bad[:200]:
        print("DIFF", cid, "::", why)
    for c in patch_new[:50]:
        print("NEW PATCH ERROR", c, "::", B[c].get("error"))
    if a.coverage and cov:
        allf = all_functions(Path(B and json.loads(Path(a.head).read_text())["src"]))
        seen = {tuple(x) for x in cov["seen"]}
        mods = {}
        for f, fn in allf:
            mods.setdefault(f, [0, 0])
            mods[f][1] += 1
            mods[f][0] += (f, fn) in seen
        print("modules never entered:")
        for f in sorted(mods):
            if mods[f][0] == 0:
                print("  ", f)
    fail = bool(bad) or bool(patch_new)
    if a.strict_only:
        fail = fail or bool(only_a) or bool(only_b)
    return 1 if fail else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--src", default=str(REPO / "src"))
    r.add_argument("--out", required=True)
    r.add_argument("--shard", default="")
    r.add_argument("--quick", action="store_true")
    r.add_argument("--coverage", action="store_true")
    r.add_argument("--env", action="append", default=[], help="KNOB=V set before import (import-time knobs)")
    r.add_argument("--models", default="", help="comma-separated model names (default: all)")
    r.add_argument("--jobs", "-j", type=int, default=1, help="parallel worker processes (0: all CPU cores)")
    m = sp.add_parser("merge")
    m.add_argument("--out", required=True)
    m.add_argument("inputs", nargs="+")
    c = sp.add_parser("compare")
    c.add_argument("base")
    c.add_argument("head")
    c.add_argument("--coverage", action="store_true")
    c.add_argument("--strict-only", action="store_true", help="also fail on cases only one side has")
    c.add_argument("--diff-out", default="", help="write {case: [units]} whose generated text differs")
    c.add_argument("--diff-max", type=int, default=1500)
    c.add_argument("--pp-clears", action="store_true",
                   help="text-only differences do not fail here (the preprocessed stage decides)")
    q = sp.add_parser("pp")
    q.add_argument("--src", required=True)
    q.add_argument("--cases", required=True)
    q.add_argument("--out", required=True)
    cq = sp.add_parser("compare-pp")
    cq.add_argument("base")
    cq.add_argument("head")
    a = p.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "merge":
        cmd_merge(a)
    elif a.cmd == "pp":
        cmd_pp(a)
    elif a.cmd == "compare-pp":
        sys.exit(cmd_compare_pp(a))
    else:
        sys.exit(cmd_compare(a))


if __name__ == "__main__":
    main()
