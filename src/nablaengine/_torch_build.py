"""Artifact compilation, hashing, and staleness checks for nablaengine.torch_ffi (re-exported there)."""
import functools
import hashlib
import json
from pathlib import Path

import numpy as np
from nablaengine import _ffi_common, compiler, config, sources

DIAG = sources.DIAG
OVERFLOW_CONTACTS, OVERFLOW_ROWS = sources.OVERFLOW_CONTACTS, sources.OVERFLOW_ROWS
_ns_dep = sources._ns_dep
NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_CTRL, NONFINITE_COT, NONFINITE_SHIFT = (
    sources.NONFINITE_QPOS, sources.NONFINITE_QVEL, sources.NONFINITE_CTRL, sources.NONFINITE_COT, sources.NONFINITE_SHIFT)
VARIANTS = sources.VARIANTS
ARTIFACT_VERSION = 1
SOURCES = ("cuda.py", "jax_ffi.py", "torch_ffi.py", "_jax_physics.py", "_torch_build.py",
           "sources.py", "compiler.py", "config.py", "ffi_cmdbuf.py",
           "_cuh.py", "_ffi_common.py", "_shared.py", "_cuda_shared.py", "_patch.py", "fixtures.py", "engines.py",
           "ccd.py", "boxbox.py", "dual.py", "params.py", "terrain.py", "actuators/*.py", "*.cuh",
           "engine_common/*.py", "engine_common/*.cuh", "g1_engine/*.py", "forest_engine/*.py", "forest_engine/*.cuh",
           "forest_engine/*/*.py", "forest_engine/*/*.cuh", "model/*.py", "sensors/*.cuh")
_tag = sources._tag
_BUILT = {}
cache_dir = compiler.cache_dir


def _err(msg, exc=TypeError):
    return exc(f"nablaengine.torch_ffi: {msg}")


TORCH_UNIT = (
    "\n#include <cuda_runtime.h>\n"
    "// the diagnostic counters of jax_ffi's FFI unit (k_diag_fwd / k_diag_bwd, the same counts) into a caller's\n"
    "// (NDIAG,) uint64 array: one launch per forward / backward instead of one elementwise kernel per count\n"
    "@DEFINES@\n"
    "namespace {\n"
    + sources.diag_kernels_source(prefix="k_tdiag", param_ptr=True)
    + "unsigned diag_grid(long long nw) { long long g = (nw + 255) / 256; return (unsigned)(g < 1 ? 1 : g > 160 ? 160 : g); }\n"
    "}  // namespace\n"
    'extern "C" int dk_torch_diag_fwd(cudaStream_t st, unsigned long long* d, int nw, int nsub, int iterations,\n'
    "                                 const int* info, const float* tape) {\n"
    "  k_tdiag_fwd<<<diag_grid(nw), 256, 0, st>>>(d, nw, nsub, iterations, info, tape);\n"
    "  return (int)cudaGetLastError();\n"
    "}\n"
    'extern "C" int dk_torch_diag_bwd(cudaStream_t st, unsigned long long* d, int nw, const float* gq, const float* gv,\n'
    "                                 const float* gu, const float* cq, const float* cv, int* info) {\n"
    "  k_tdiag_bwd<<<diag_grid(nw), 256, 0, st>>>(d, nw, gq, gv, gu, cq, cv, info);\n"
    "  return (int)cudaGetLastError();\n"
    "}\n"
)


def _torch_unit(m, rec_words=None):
    from nablaengine import engines
    E = engines.modules(m)
    g1_adjoint, g1_tape = E.adjoint, E.tape
    defs = [f"#define {k} {v}" for k, v in (
        ("NQ", m.nq), ("NV", m.nv), ("NU", m.nu), ("REC_WORDS", rec_words or g1_tape.rec_words(m)),
        ("OFF_FLAGS", g1_tape.layout(m)["flags"][0]), ("TAPE_REFACT", f"{g1_tape.FLAG_REFACT}u"),
        ("TAPE_NONCONV", f"{g1_tape.FLAG_NONCONV}u"), ("TAPE_SINGULAR", f"{g1_tape.FLAG_SINGULAR}u"),
        ("ADJ_REPLAY_MISMATCH", g1_adjoint.ADJ_REPLAY_MISMATCH), ("NONFINITE_QPOS", NONFINITE_QPOS),
        ("ADJ_NOSLIP_DEPENDENT", f"{_ns_dep()}u"),
        ("NONFINITE_QVEL", NONFINITE_QVEL), ("NONFINITE_CTRL", NONFINITE_CTRL), ("NONFINITE_COT", NONFINITE_COT),
        ("NONFINITE_SHIFT", NONFINITE_SHIFT), ("OVERFLOW_CONTACTS", OVERFLOW_CONTACTS),
        ("OVERFLOW_ROWS", OVERFLOW_ROWS))]
    defs += [f"#define D_{name.upper()} {i}" for i, name in enumerate(DIAG)]
    return TORCH_UNIT.replace("@DEFINES@", "\n".join(defs))


def sources_sha256():
    """sha256 over the package files the library is generated from (SOURCES, sorted by path) and the default model
    files (the .mjb and its meta.json of $DK_FIXTURES, else of the checkout's fixtures/mjlab or the packaged copy)
    where they are installed."""
    from nablaengine import _paths
    root = Path(__file__).resolve().parent
    files = sorted({f for pat in SOURCES for f in root.glob(pat)})
    fix = Path(config.env.get("DK_FIXTURES") or _paths.default_fixtures())
    files += [f for f in (fix / "g1_train.mjb", fix / "g1_meta.json") if f.exists()]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _check_supported_env():
    if config.env.get("DK_FP64", "0").strip() not in ("", "0"):
        raise _err("DK_FP64=1 is not supported by torch_ffi (use jax_ffi for float64 builds)", NotImplementedError)
    if config.env.get("DK_ANCHOR", "0").strip() not in ("", "0"):
        raise _err("DK_ANCHOR is not supported by torch_ffi (warm buffer is fixed to nv words; use jax_ffi)",
                   NotImplementedError)


def _build(arch, model_dir=None, model=None, foot_pairs=None, set_current=True, terrain=None, com_body=None,
           params=None, max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
           contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None,
           foot_normal=False, capacity_diag=False):
    """Generate and compile the library for the model and architecture arch (sm_XY) and write its artifact into the
    cache directory: the library libdk_g1_torch_<arch>_<key>.so (the CUDA runtime linked statically), the packed model
    constants (.npy) and the model facts (.json); returns the .json's path. Needs mujoco 3.17 and nvcc (CUDA 12.x), no
    torch and no JAX; cached (the same sources reuse the library). set_current: make it the architecture's artifact
    that init() loads by default (torch_<arch>_current.json); False for another model's, loaded by its path. terrain:
    a nablaengine.terrain.TerrainConfig for a terrain build (never made current; set_terrain() uploads the terrain).
    com_body: the body that takes the per-world COM offset (as jax_ffi.init). params: per-world physics parameters
    (as jax_ffi.init; never made current). max_contacts, max_rows: the capacities per world (as jax_ffi.init; a build
    with them is never made current). actuator: an actuator model (nablaengine.actuators, as jax_ffi.init; never made
    current); motor_limits: its permanent alias. contact_forces: the contact table with the forces (as jax_ffi.init; a G1 build with them is never made
    current; "substeps", foot_wrench, contact_frame as jax_ffi.init). contact_surrogate: the backward's contact-gradient
    surrogates (as jax_ffi.init; never made current). contact_grad: the contact output's VJP (as jax_ffi.init; never
    made current). foot_normal: the foot / toe-weight contact words (as jax_ffi.init; never made current).
    capacity_diag: the forward info's capacity counts, info (B, 6) (as jax_ffi.init; never made current)."""
    _check_supported_env()
    ctx = _ffi_common.prepare_build(
        "torch_ffi.build", arch, model_dir, model, foot_pairs, terrain, com_body, params, max_contacts, max_rows,
        motor_limits, contact_forces, actuator, contact_surrogate, foot_wrench, contact_frame, contact_grad,
        noslip_pairs, foot_normal, capacity_diag)
    m, fp, E, params, act = ctx["m"], ctx["fp"], ctx["E"], ctx["params"], ctx["act"]
    mc_in, mr_in, cspec, nsp, plan, rec = (ctx["mc_in"], ctx["mr_in"], ctx["cspec"], ctx["nsp"], ctx["plan"],
                                           ctx["rec"])
    g1_tape = E.tape
    if (params or act is not None or mc_in is not None or mr_in is not None or cspec is not None
            or contact_surrogate or contact_grad or capacity_diag or nsp is not None or terrain is not None):
        set_current = False
    if terrain is not None:
        from nablaengine import terrain as _terrain
        tgeoms = [[int(g), int(p), int(f)] for g, p, f in _terrain.robot_terrain_geoms(m, fp, terrain.geoms)]
    units = {k: v for k, v in plan["units"].items() if k != "dk_ffi.cu"}
    defines = {k: v for k, v in plan["defines"].items() if k in units}
    unit_arch = {k: v for k, v in (plan["unit_arch"] or {}).items() if k in units}
    units["dk_torch.cu"], defines["dk_torch.cu"] = _torch_unit(m, rec), []
    if E.forest and any("#define DK_ADJ_GEOM_POOL 1" in u for u in units.values()):
        from nablaengine.forest_engine import adj_geom_pool as _agp
        units["dk_torch.cu"] += _agp.FFI_POOL
    if capacity_diag:
        from nablaengine._optional import FOREST, load as _load
        _capd = _load("nablaengine.forest_engine.queries", FOREST, "capacity_diag")
        units["dk_torch.cu"] = _capd.torch_unit(units["dk_torch.cu"])
    nov = terrain.velocity_words() + terrain.material_words() if terrain is not None else 0
    if params or nov:
        gw = m.nu + (params.width(m.nv) + 1 if params else 0) + nov
        units["dk_torch.cu"] = units["dk_torch.cu"].replace("all_finite(gu + (size_t)w * NU, NU)",
                                                            f"all_finite(gu + (size_t)w * {gw}, {gw})")
    if unit_arch:
        adj = unit_arch.get(f"{_tag(VARIANTS[0])}.cu")
        if adj:
            unit_arch["dk_torch.cu"] = adj
    consts = np.ascontiguousarray(plan["consts"], np.float32)
    path, built, key = compiler._build(units, defines, arch, None, consts, unit_arch or None, prefix="libdk_g1_torch")
    stem = path.with_suffix("")
    np.save(stem.with_suffix(".npy"), consts)
    meta = dict(ctx["base_info"], artifact_version=ARTIFACT_VERSION, library=path.name,
                consts=stem.with_suffix(".npy").name, key=key, sources_sha256=sources_sha256(),
                terrain_geoms=tgeoms if terrain is not None else None,
                tree_chol_mode=config.env.get("DK_TREE_CHOL") or "0",
                consts_sha256=hashlib.sha256(consts.tobytes()).hexdigest(),
                off_flags=int(g1_tape.layout(m)["flags"][0]), built=built,
                default_model=model_dir is None and model is None)
    js = stem.with_suffix(".json")
    js.write_text(json.dumps(meta, indent=1) + "\n")
    _BUILT[str(js)] = (m, params)
    if set_current:
        (cache_dir() / f"torch_{arch}_current.json").write_text(json.dumps({"artifact": js.name}) + "\n")
    return js


@functools.wraps(_build)
def build(*args, **kwargs):
    with config.frozen():  # one DK_* snapshot for the whole build (recorded as info['config'])
        return _build(*args, **kwargs)


def _artifact_path(arch, artifact):
    a = artifact or config.env.get("DK_TORCH_ARTIFACT")
    if a:
        return Path(a)
    ptr = cache_dir() / f"torch_{arch}_current.json"
    return cache_dir() / json.loads(ptr.read_text())["artifact"] if ptr.exists() else None


_STALE_IGNORE = frozenset(("DK_CACHE_DIR", "DK_TORCH_ARTIFACT", "DK_OVERFLOW_WARN", "DK_FIXTURES"))


def _stale(js, arch):
    if js is None or not js.exists():
        return "no artifact"
    meta = json.loads(js.read_text())
    if meta.get("artifact_version") != ARTIFACT_VERSION:
        return f"artifact version {meta.get('artifact_version')}, this module reads {ARTIFACT_VERSION}"
    if meta["arch"] != arch:
        return f"built for {meta['arch']}, the GPU is {arch}"
    if not (js.parent / meta["library"]).exists() or not (js.parent / meta["consts"]).exists():
        return "its library or constants file is missing"
    if meta.get("default_model") and meta["sources_sha256"] != sources_sha256():
        return "built from other package sources (the package changed since): rebuild it"
    want = "g1" if (config.env.get("DK_ENGINE") or "").strip().lower() in ("tree", "g1") else "forest"
    if meta.get("default_model") and meta.get("engine", want) != want:
        return f"built for the {meta['engine']} engine, $DK_ENGINE selects the {want} engine"
    if meta.get("tree_chol_mode", "0") != (config.env.get("DK_TREE_CHOL") or "0"):
        return f"built with DK_TREE_CHOL={meta.get('tree_chol_mode', '0')}, the environment has another value"
    saved_cfg = {k: v for k, v in (meta.get("config") or {}).items() if k not in _STALE_IGNORE}
    cur_cfg = {k: v for k, v in config.snapshot().items() if k not in _STALE_IGNORE}
    if saved_cfg != cur_cfg:
        diff = sorted({k for k in set(saved_cfg) | set(cur_cfg) if saved_cfg.get(k) != cur_cfg.get(k)})
        return f"built with different DK_* environment ({', '.join(diff)}): rebuild"
    for k, what in (("forest_fused_mode", "DK_FOREST_FUSED"), ("forest_tree_chol_mode", "DK_FOREST_TREE_CHOL")):
        if meta.get(k, "0") != "0":  # (switches since removed)
            return f"built with {what}={meta[k]}, which this version no longer has: rebuild"
    return None
