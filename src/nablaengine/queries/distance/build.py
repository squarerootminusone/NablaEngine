"""Source generation, pair resolution, and CUDA compilation helpers for nablaengine.dist_query."""
import ctypes
import re
import threading

import numpy as np

from nablaengine.codegen.text import cuh as _cuh
from nablaengine.codegen import compiler, sources

MAX_SLOTS = 128
TERRAIN = "@terrain"
TERRAIN_GEOM = -1
FACE_PX, FACE_NX, FACE_PY, FACE_NY, FACE_PZ, FACE_NZ = range(6)
UNIT_NAME = "dist_query.cu"
PREFIX = "dist"

_cu = _cuh.here(__file__)
UNIT = _cu.section("shims.cuh", "unit")
FFI = _cu.section("shims.cuh", "ffi")
TERRAIN_UNIT = _cu.section("shims.cuh", "terrain_unit")
FFI_TERRAIN = (("!dims_are(*face, {B, NS, 2})", "!dims_are(*face, {B, NS, 4})"),
               ("face (B, S, 2)\");", "face (B, S, 4)\");"))

_LOCK = threading.Lock()


def _collision_geoms_of(m, b, who="nablaengine.dist_query"):
    import mujoco
    from nablaengine.engine.forward import step
    cg = set(step.collision_geoms(m))
    gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b and g in cg]
    if not gs:
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b
              and int(m.geom_type[g]) in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                                          int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_MESH),
                                          int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID))]
    if not gs:
        raise ValueError(f"{who}: body {m.body(b).name!r} has no geom to query")
    return gs


def resolve(m, pairs, who="nablaengine.dist_query"):
    """(slots: per pair a list of model geom id pairs, labels) of the query pairs."""
    import mujoco
    slots, labels = [], []
    for p in pairs:
        if len(p) == 2:
            g1, g2 = int(p[0]), int(p[1])
            slots.append([(g1, g2)])
            labels.append(f"geom:{m.geom(g1).name}|{TERRAIN if g2 == TERRAIN_GEOM else m.geom(g2).name}")
            continue
        kind, a, b = p
        if a == TERRAIN:
            raise ValueError(f"{who}: the terrain is the second geom of a pair: {p}")
        if kind == "geom":
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, x) if x != TERRAIN else TERRAIN_GEOM for x in (a, b)]
            if ids[0] < 0 or (ids[1] < 0 and b != TERRAIN):
                raise ValueError(f"{who}: unknown geom in {p}")
            slots.append([tuple(ids)])
        elif kind == "body":
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, x) if x != TERRAIN else TERRAIN_GEOM for x in (a, b)]
            if ids[0] < 0 or (ids[1] < 0 and b != TERRAIN):
                raise ValueError(f"{who}: unknown body in {p}")
            g2s = [TERRAIN_GEOM] if b == TERRAIN else _collision_geoms_of(m, ids[1], who)
            slots.append([(g1, g2) for g1 in _collision_geoms_of(m, ids[0], who) for g2 in g2s])
        else:
            raise ValueError(f"{who}: a pair is ('geom' | 'body', name1, name2) or (geom1, geom2): {p}")
        labels.append(f"{kind}:{a}|{b}")
    if not slots or len(slots) > MAX_SLOTS:
        raise ValueError(f"{who}: 1 .. {MAX_SLOTS} query pairs")
    return slots, labels


def check_terrain_params(terrain, params, who="nablaengine.dist_query"):
    """ValueError for a terrain build with per-world parameters."""
    from nablaengine.params import as_params
    if terrain is not None and as_params(params):
        raise ValueError(f"{who}: per-world parameters (params=) with a terrain build (terrain=) are not supported")


def engine_text(m, foot_pairs, com_body, max_contacts=None, max_rows=None, terrain=None, params=None,
                who="nablaengine.dist_query"):
    """The forest engine's text a query library is built on and its inputs."""
    from nablaengine import engines
    from nablaengine.engine.backward import adjoint
    from nablaengine.engine.forward import host
    from nablaengine.contact.shapes import object_size
    from nablaengine.engine.per_world import world_params
    from nablaengine.params import as_params
    if not engines.is_forest(m):
        raise ValueError(f"{who}: the forest engine's models only (nablaengine.engines)")
    params = as_params(params)
    check_terrain_params(terrain, params, who)
    if params:
        world_params.check(m, params, foot_pairs, com_body)
        if "sole_thickness" in params.fields or params.invweight0 != "model":
            raise ValueError(f"{who}: PhysicsParams sole_thickness / invweight0='per_world' are not supported in this "
                             "build yet")
        params = object_size.resolve(m, params, com_body)
        m = object_size.bound_model(m, params)
    ter = None
    if terrain is not None:
        from nablaengine import terrain as _terrain
        if getattr(terrain, "terrain_sand", False):
            raise ValueError(f"{who}: TerrainConfig.terrain_sand is not supported in this build")
        ter = (terrain, _terrain.robot_terrain_geoms(m, foot_pairs, terrain.geoms))
    consts, lays, sizes = adjoint.engine_constants(m, foot_pairs, com_body, **({"terrain": ter} if ter else {}))
    load = host.loader(lays, sizes)
    load = re.sub(r"cudaMemcpyToSymbol\(([^;]*)\);", r"cudaMemcpyToSymbolAsync(\1, 0, cudaMemcpyHostToDevice, st);", load)
    mc_in, mr_in, mc, _ = sources.capacity(m, terrain, max_contacts, max_rows)
    engine = adjoint.cuda_source(m, mc_in, ter, **({"max_rows": mr_in} if mr_in is not None else {}),
                                 **({"params": params} if params else {}))
    engine = engine.replace("#include <cuda_runtime.h>\n", "")
    return dict(m=m, params=params, ter=ter, consts=consts, load=load, engine=engine, mc=mc, mr=mr_in)


def terrain_unit(prefix, ter):
    """The unit's terrain upload entry <prefix>_set_terrain."""
    tu = TERRAIN_UNIT.replace("@PFX@", prefix)
    if getattr(ter[0], "terrain_material", False):
        tu = tu.replace("  cudaSetDevice(old);\n", "  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_tmat, "
                        "(const void* const*)p + 8, sizeof(const float*));\n  cudaSetDevice(old);\n")
    return tu


def com_words(m, ter, params):
    """Floats per world of the com input of a build (the step's com row)."""
    from nablaengine.engine.forward import step as fstep
    comw = fstep.com_words(m) + (ter[0].com_words() - 3 if ter else 0)
    return comw + (params.width(m.nv) if params else 0)


def library_sources(m, foot_pairs, com_body, slots, max_contacts=None, max_rows=None, ffi=True, terrain=None,
                    params=None):
    """({unit: source}, packed constants, {unit: -D options}, query geom ids) of the query library."""
    from nablaengine.contact.shapes import object_size
    from nablaengine.queries.distance import device as dist_device
    e = engine_text(m, foot_pairs, com_body, max_contacts, max_rows, terrain, params)
    m, params, ter = e["m"], e["params"], e["ter"]
    engine, geoms = dist_device.apply(e["engine"], m, slots, **({"terrain": True} if ter else {}))
    engine = object_size.queries(engine, m, params, geoms)
    unit = UNIT.replace("@PFX@", PREFIX).replace("@LOAD_CONSTS@", e["load"]).replace("@ENGINE@", engine)
    if params:
        assert unit.count("o[4] = COM_WORDS;") == 1
        unit = unit.replace("o[4] = COM_WORDS;", "o[4] = COM_STRIDE;")
    if ter:
        unit += terrain_unit(PREFIX, ter)
    units, defines = {UNIT_NAME: unit}, {UNIT_NAME: []}
    if ffi:
        defs = [f"#define {k} {val}" for k, val in (("NQ", m.nq), ("NV", m.nv), ("NS", len(slots)),
                                                    ("NCONST", len(e["consts"])),
                                                    ("COMW", com_words(m, ter, params)), ("NVAR", 1))]
        decls = [f'extern "C" int {PREFIX}_upload(const float*, cudaStream_t);',
                 f'extern "C" int {PREFIX}_query(cudaStream_t, int, const float*, const float*, float, float*, float*, '
                 'float*, int*, int*);',
                 f'extern "C" int {PREFIX}_query_vjp(cudaStream_t, int, const float*, const float*, float, '
                 'const float*, const float*, float*);',
                 f"static const QueryFn kQuery = {PREFIX}_query;",
                 f"static const QueryVjpFn kQueryVjp = {PREFIX}_query_vjp;",
                 f"static const UploadFn kUpload[NVAR] = {{{PREFIX}_upload}};"]
        ffi_text = FFI
        if ter:
            for a, b in FFI_TERRAIN:
                assert ffi_text.count(a) == 1
                ffi_text = ffi_text.replace(a, b)
        units["dk_ffi.cu"] = ffi_text.replace("@DEFINES@", "\n".join(defs)).replace("@DECLS@", "\n".join(decls))
        defines["dk_ffi.cu"] = []
    return units, e["consts"], defines, geoms


def _build(m, foot_pairs, com_body, pairs, max_contacts, max_rows, ffi, arch, include, prefix, terrain=None,
           params=None):
    from nablaengine.codegen import cuda
    slots, labels = resolve(m, pairs)
    units, consts, defines, geoms = library_sources(m, foot_pairs, com_body, slots, max_contacts, max_rows, ffi,
                                                    **({"terrain": terrain} if terrain else {}),
                                                    **({"params": params} if params else {}))
    for n in units:
        defines[n] = list(defines[n]) + cuda.forest_hold_defines(arch, units[n], defines[n])
    flags = cuda.arch_flags(None, arch)
    unit_arch = {n: flags for n in units} if flags != [f"-arch={arch}"] else None
    path, built, key = compiler._build(units, defines, arch, include, consts, unit_arch, prefix=prefix)
    return dict(path=str(path), built=built, key=key, slots=slots, labels=labels, geoms=geoms, consts=consts,
                nslot=len(slots))


def _check_sizes(lib, nq, nv, nslot, comw, who="nablaengine.dist_query"):
    sz = np.zeros(5, np.int64)
    fn = getattr(lib, f"{PREFIX}_sizes")
    fn(ctypes.c_void_p(sz.ctypes.data))
    if tuple(int(x) for x in sz[1:5]) != (nq, nv, nslot, comw):
        raise RuntimeError(f"{who}: the library's sizes {sz.tolist()} do not match (nq, nv, S, com_words) = "
                           f"{(nq, nv, nslot, comw)}")


def _info(b, max_distance, einfo, terrain):
    return dict(path=b["path"], key=b["key"], built=b["built"], labels=b["labels"],
                slots=[[list(map(int, p)) for p in s] for s in b["slots"]], max_distance=float(max_distance),
                engine=einfo, nslot=b["nslot"], terrain=terrain is not None, geoms=[int(g) for g in b["geoms"]])


def query_outputs(r, faces, elements, who="nablaengine.dist_query"):
    """(dist, points, normal, far) of a query's raw outputs, then face (faces=True) and element (elements=True)."""
    if not (faces or elements):
        return r[:4]
    if elements and r[4].shape[-1] != 4:
        raise ValueError(f"{who}: elements=True needs a terrain build (init(terrain=...))")
    return r[:4] + ((r[4][..., :2],) if faces else ()) + ((r[4][..., 2:],) if elements else ())
