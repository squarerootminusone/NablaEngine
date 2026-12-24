"""Translation-unit assembly (library_sources, build_plan) for the step library."""
import contextlib
import re

from nablaengine import config, cuda, engines
from nablaengine.engine_common.helpers import with_adj_bounds

from .layout import (
    _bam_tape_words, _gain_tape_words, _iw_hoist, _iw_tape_words, _muscle_build, _tag,
    adj_stage, adj_stage_default, capacity, con_words, contact_spec,
)
from .shims import (
    DIAG, FFI_TERRAIN, FFI_UNIT, FOREST_FWD_ATTR, FWD_SHIM, FWD_UNIT, FWD_VARIANT, LAST,
    MAX_DEVICES, NONFINITE_COT, NONFINITE_CTRL, NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_SHIFT,
    NSLOT, OVERFLOW_CONTACTS, OVERFLOW_ROWS, UPLOAD_ERR_SMEM, VARIANTS, VARIANT_UNIT,
    _ns_dep, surrogate_units,
)

_FOREST_ONLY_PARAMS = ("object_size", "gravity", "xfrc", "body_inertial", "sole_thickness", "foot_offset",
                       "dof_frictionloss", "frictionloss_solref", "frictionloss_solimp", "actuator_kp", "actuator_kv")


def _resolve_params(E, m, params, foot_pairs, com_body, terrain, motor, bam, surrogate, contact_grad):
    body_params = foot_offset = object_size = None
    if contact_grad and E.forest:
        from nablaengine.forest_engine.features import dent as _dent
        if _dent.active(m):
            raise ValueError("forest_engine.dent: not with contact_grad (contact_vjp's own contact columns)")
    if E.forest:
        from nablaengine._optional import FOREST, load
        world_params = load("nablaengine.forest_engine.params", FOREST, "world_params")
        world_params.check(m, params, foot_pairs, com_body)
        load("nablaengine.forest_engine.params", FOREST, "actuator_gains").check_build(params, motor, bam)
        body_params = load("nablaengine.forest_engine.params", FOREST, "body_params")
        body_params.check(m, params, foot_pairs, com_body, terrain, surrogate)
        params = body_params.resolve(m, params, foot_pairs)
        foot_offset = load("nablaengine.forest_engine.params", FOREST, "foot_offset")
        if foot_offset.active(params):
            from nablaengine import terrain as _tr
            foot_offset.check(m, params, foot_pairs, (terrain, _tr.robot_terrain_geoms(m, foot_pairs, terrain.geoms))
                              if terrain is not None else None, surrogate)
        params = foot_offset.resolve(m, params)
        if "object_size" in params.fields:
            object_size = load("nablaengine.forest_engine.params", FOREST, "object_size")
            object_size.check(m, params, com_body, terrain)
            params = object_size.resolve(m, params, com_body)
            m = object_size.bound_model(m, params)
    else:
        from nablaengine.engine_common import world_params
        if (set(_FOREST_ONLY_PARAMS) & set(params.fields)) or getattr(params, "invweight0", "model") != "model":
            bad = [f for f in params.fields if f in _FOREST_ONLY_PARAMS]
            bad += [f"invweight0={params.invweight0!r}"] if params.invweight0 != "model" else []
            raise ValueError(f"PhysicsParams {bad}: the forest engine only (this model goes to the G1 engine; route it "
                             "with nablaengine.engines.prefer_forest)")
    return m, params, world_params, body_params, foot_offset, object_size


def _resolve_terrain(E, m, foot_pairs, terrain, params, bam):
    if terrain is None:
        return None
    from nablaengine import terrain as _terrain
    for attr in ("terrain_material", "object_material", "object_velocity"):
        if getattr(terrain, attr, False) and not E.forest:
            raise ValueError(f"TerrainConfig.{attr}: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        if getattr(terrain, attr, False) and bam is not None:
            raise ValueError(f"TerrainConfig.{attr}: not with the BAM servo model")
    if getattr(terrain, "terrain_sand", False) and not (E.forest and params and "foot_offset" in params.fields):
        raise ValueError("TerrainConfig.terrain_sand: the forest engine with the foot_offset parameter "
                         "(PhysicsParams((\"foot_offset\", ...)): the sand elements scale its offsets)")
    return (terrain, _terrain.robot_terrain_geoms(m, foot_pairs, terrain.geoms))


def _assemble_ffi_unit(E, m, consts, mc, mr_in, ter, terrain, params, motor, bam, fp, forward_unit,
                       act_hooks, act_n, cspec, contact_forces, pw_off, surrogate, _cvjp, _capd, body_params, units):
    from nablaengine.engine_common import contact_forces as _cf
    adjoint, g1_step, g1_tape = E.adjoint, E.step, E.tape
    defs = [f"#define {k} {val}" for k, val in (
        ("NQ", m.nq), ("NV", m.nv), ("NU", m.nu), ("NB", m.nbody), ("MAXCON", mc),
        ("REC_WORDS", g1_tape.rec_words(m, mc, g1_tape.kind(ter), mr_in, **({"motor": True} if motor else {}))
         + (_bam_tape_words(m) if bam is not None else 0) + _gain_tape_words(m, params) + _iw_tape_words(m, params)),
        ("OFF_FLAGS", g1_tape.layout(m)["flags"][0]), ("TAPE_REFACT", f"{g1_tape.FLAG_REFACT}u"),
        ("TAPE_NONCONV", f"{g1_tape.FLAG_NONCONV}u"), ("TAPE_SINGULAR", f"{g1_tape.FLAG_SINGULAR}u"),
        ("ADJ_REPLAY_MISMATCH", adjoint.ADJ_REPLAY_MISMATCH), ("NONFINITE_QPOS", NONFINITE_QPOS),
        ("ADJ_NOSLIP_DEPENDENT", f"{_ns_dep()}u"),
        ("NONFINITE_QVEL", NONFINITE_QVEL), ("NONFINITE_CTRL", NONFINITE_CTRL), ("NONFINITE_COT", NONFINITE_COT),
        ("NONFINITE_SHIFT", NONFINITE_SHIFT), ("NCONST", len(consts)), ("NVARIANT", len(VARIANTS)),
        ("NDIAG", len(DIAG)), ("MAX_DEVICES", MAX_DEVICES), ("NSLOT", NSLOT), ("NLAST", len(LAST)),
        ("UPLOAD_ERR_SMEM", UPLOAD_ERR_SMEM), ("OVERFLOW_CONTACTS", OVERFLOW_CONTACTS),
        ("OVERFLOW_ROWS", OVERFLOW_ROWS))]
    defs += [f"#define D_{name.upper()} {i}" for i, name in enumerate(DIAG)]
    decls = []
    for v in VARIANTS:
        t = _tag(v)
        decls.append(f'extern "C" int {t}_upload(const float*, cudaStream_t);')
        decls.append(f'extern "C" int {t}_adjoint(cudaStream_t, int, int, const float*, const float*, const float*, '
                     f'const float*, const float*, float*, float*, float*, int*, const float*, float);')
        decls.append(f'extern "C" void {t}_sizes(long long*);')
        decls.append(f'extern "C" int {t}_launch(int, long long*);')
    decls.append(f'extern "C" int {fp}_forward(cudaStream_t, int, const float*, const float*, '
                 f'const float*, const float*, const float*, const float*, int, int, float*, float*, float*, int*, '
                 f'float*, float*, void*);')
    decls.append(f'extern "C" long long {fp}_work_bytes(int);')
    decls.append(f'extern "C" int {fp}_kinematics(cudaStream_t, int, const float*, const float*, '
                 f'const float*, float*, float*, float*, float*, float*);')
    decls.append(f'extern "C" int {fp}_kinematics_vjp(cudaStream_t, int, const float*, const float*, '
                 f'const float*, const float*, const float*, const float*, const float*, const float*, const float*, '
                 f'const float*, float*, float*);')
    decls.append(f"static const KinFn kKin = {fp}_kinematics;")
    decls.append(f"static const KinVjpFn kKinVjp = {fp}_kinematics_vjp;")
    upload = [f"{_tag(v)}_upload" for v in VARIANTS]
    if forward_unit:
        t = _tag(FWD_VARIANT)
        decls.append(f'extern "C" int {FWD_UNIT}_upload(const float*, cudaStream_t);')
        decls.append(f"static int {t}_upload_fwd(const float* p, cudaStream_t st) {{ const int rc = {t}_upload(p, st); "
                     f"return rc ? rc : {FWD_UNIT}_upload(p, st); }}")
        upload[VARIANTS.index(FWD_VARIANT)] = f"{t}_upload_fwd"
    decls.append("static const UploadFn kUpload[NVARIANT] = {" + ", ".join(upload) + "};")
    decls.append("typedef void (*SizesFn)(long long*);")
    decls.append("static const SizesFn kSizes[NVARIANT] = {" + ", ".join(f"{_tag(v)}_sizes" for v in VARIANTS) + "};")
    decls.append("static const LaunchFn kLaunch[NVARIANT] = {" + ", ".join(f"{_tag(v)}_launch" for v in VARIANTS)
                 + "};")
    adj = [[f"{_tag((kv, n))}_adjoint" if (kv, n) in VARIANTS else "nullptr" for n in range(4)] for kv in range(3)]
    decls.append("static const AdjointFn kAdjoint[3][4] = {" + ", ".join("{" + ", ".join(r) + "}" for r in adj) + "};")
    decls.append(f"static const ForwardFn kForward = {fp}_forward;")
    decls.append(f"static long long (*const kWorkBytes)(int) = {fp}_work_bytes;")
    units["dk_ffi.cu"] = FFI_UNIT.replace("@DEFINES@", "\n".join(defs)).replace("@DECLS@", "\n".join(decls))
    if act_hooks is not None:
        units["dk_ffi.cu"] = act_hooks.ffi(units["dk_ffi.cu"], act_n)
    if ter is not None:
        units["dk_ffi.cu"] += FFI_TERRAIN.replace("@FWD@", fp)
    if cspec is not None:
        units["dk_ffi.cu"] = _cf.ffi(units["dk_ffi.cu"], cspec)
    elif con_words(m, contact_forces) != 8:
        u = units["dk_ffi.cu"]
        assert u.count("MAXCON * 8") >= 2
        units["dk_ffi.cu"] = u.replace("MAXCON * 8", f"MAXCON * {con_words(m, contact_forces)}")
    nov = terrain.velocity_words() + terrain.material_words() if terrain is not None else 0
    if params or nov:
        u, gw = units["dk_ffi.cu"], m.nu + (params.width(m.nv) + 1 if params else 0) + nov
        assert u.count("dims_are(*gu, {B, NU})") == 1 and u.count("all_finite(gu + (size_t)w * NU, NU)") == 1
        units["dk_ffi.cu"] = (u.replace("dims_are(*gu, {B, NU})", f"dims_are(*gu, {{B, {gw}}})")
                              .replace("all_finite(gu + (size_t)w * NU, NU)", f"all_finite(gu + (size_t)w * {gw}, {gw})"))
    if (ter is not None and terrain.objects) or params or (E.forest and g1_step.com_words(m) != 3):
        cw = pw_off + params.width(m.nv)
        u = units["dk_ffi.cu"]
        assert u.count("dims_are(com, {B, 3})") == 2 and u.count("dims_are(com, {*B, 3})") == 1
        u = u.replace("dims_are(com, {B, 3})", f"dims_are(com, {{B, {cw}}})").replace("dims_are(com, {*B, 3})", f"dims_are(com, {{*B, {cw}}})")
        units["dk_ffi.cu"] = u
    if surrogate:
        surrogate_units(units)
    if _cvjp is not None:
        _cvjp.units(units, cspec, len(VARIANTS))
    if _capd is not None:
        units["dk_ffi.cu"] = _capd.ffi(units["dk_ffi.cu"])
    if E.forest and any("#define DK_ADJ_GEOM_POOL 1" in u for u in units.values()):  # ($DK_ADJ_GEOM_POOL=1)
        from nablaengine.forest_engine import adj_geom_pool as _agp
        for u in list(units):
            if u != "dk_ffi.cu" and _agp.LAUNCH in units[u]:
                units[u] = _agp.pool_unit(units[u])
        units["dk_ffi.cu"] += _agp.FFI_POOL
    if E.forest and any("#define CY_POOL 1" in u for u in units.values()):  # (contact_coop cy_pool)
        from nablaengine.forest_engine import contact_coop as _cc
        for u in list(units):
            if u != "dk_ffi.cu" and (_cc.LAUNCH in units[u] or _cc.LAUNCH.replace("<<<nw, 32,", "<<<nw, 64,") in units[u]):
                units[u] = _cc.pool_unit(units[u])
        units["dk_ffi.cu"] += _cc.FFI_POOL
    if E.forest and _iw_hoist(m, params):  # ($DK_IW_HOIST=1: the parameter-cotangent flag in substeps' bit 16)
        units["dk_ffi.cu"] = body_params.hoist_ffi(units["dk_ffi.cu"])
    from nablaengine import ffi_cmdbuf
    if ffi_cmdbuf.enabled(bam, act=act_hooks is not None):  # ($DK_FFI_CMDBUF=1: handlers XLA may record into CUDA graphs)
        units["dk_ffi.cu"] = ffi_cmdbuf.ffi_unit(units["dk_ffi.cu"])


def library_sources(m, foot_pairs, forward_unit=False, target=None, terrain=None, com_body=None, params=None,
                    max_contacts=None, max_rows=None, motor=None, contact_forces=False, bam=None, surrogate=False,
                    contact_grad=False, noslip_pairs=None, capacity_diag=False):
    """({file name: CUDA source} of the library's translation units, the packed constants, the per-unit -D options)."""
    from nablaengine.params import as_params
    from nablaengine.motor import as_motor
    params, motor = as_params(params), as_motor(motor)
    E = engines.modules(m)
    m, params, world_params, body_params, foot_offset, object_size = _resolve_params(
        E, m, params, foot_pairs, com_body, terrain, motor, bam, surrogate, contact_grad)
    adjoint, host, model_hooks, g1_kin, g1_step = E.adjoint, E.host, E.model_hooks, E.kinematics, E.step
    cspec = contact_spec(m, contact_forces, terrain=terrain)
    if cspec is not None and cspec.terrain != (terrain is not None):
        raise ValueError("contact_forces: the Spec's terrain flag must match the build")
    ter = _resolve_terrain(E, m, foot_pairs, terrain, params, bam)
    consts, lays, sizes = (adjoint.engine_constants(m, foot_pairs, com_body, **({"terrain": ter} if ter else {}))
                           if E.forest else adjoint.engine_constants(m, foot_pairs, ter, com_body))
    load = host.loader(lays, sizes)
    load = re.sub(r"cudaMemcpyToSymbol\(([^;]*)\);", r"cudaMemcpyToSymbolAsync(\1, 0, cudaMemcpyHostToDevice, st);", load)
    assert "cudaMemcpyToSymbol(" not in load
    mc_in, mr_in, mc, _ = capacity(m, terrain, max_contacts, max_rows)
    kw = {"params": params} if params else {}
    if mr_in is not None:
        kw["max_rows"] = mr_in
    if motor is not None:
        kw["motor"] = motor
    if bam is not None:
        kw["bam"] = bam
    if surrogate:
        if not E.forest:
            raise ValueError("contact_surrogate: the forest engine only (this model goes to the G1 engine)")
        if terrain is not None and getattr(terrain, "object_material", False):
            raise ValueError("contact_surrogate: not with TerrainConfig.object_material")
        if terrain is not None and terrain.object_velocity:
            raise ValueError("contact_surrogate: not with TerrainConfig.object_velocity (the surrogate's contact VJP "
                             "has no slot velocity)")
        kw["surrogate"] = True
    if noslip_pairs is not None:
        if not E.forest:
            raise ValueError("noslip_pairs: the forest engine only (this model goes to the G1 engine)")
        kw["noslip_pairs"] = noslip_pairs
    if E.forest and params and int(m.opt.noslip_iterations) > 0:
        from nablaengine._optional import FOREST, load as _ld
        _ld("nablaengine.forest_engine.features", FOREST, "noslip").check_foot(m, params, foot_pairs, noslip_pairs)
    engine = adjoint.cuda_source(m, mc_in, ter, **kw)
    pw_off = (g1_step.com_words(m) if E.forest else 3) + (terrain.com_words() - 3 if terrain is not None else 0)
    assert engine.count("#include <cuda_runtime.h>\n") == 1 and engine.count("#include") == 1, \
        "the engine source may only include cuda_runtime.h (it is wrapped in a namespace)"
    engine = engine.replace("#include <cuda_runtime.h>\n", "")
    host_kernel = host.KERNEL
    if E.forest:
        from nablaengine._optional import FOREST, load as _load
        host_kernel = _load("nablaengine.forest_engine.capacity", FOREST, "nv128").host(host_kernel, m)
        host_kernel = _load("nablaengine.forest_engine.features", FOREST, "margin_convex").host(host_kernel, m)
        host_kernel = _load("nablaengine.forest_engine", FOREST, "defer_cyl").host(host_kernel, m)
        host_kernel = _load("nablaengine.forest_engine.features", FOREST, "dent").host(host_kernel, m)
    if cspec is not None:
        from nablaengine.engine_common import contact_forces as _cf
        if E.forest:
            from nablaengine._optional import FOREST, load as _load
            _fcf = _load("nablaengine.forest_engine.queries", FOREST, "contact_forces")
            engine, host_kernel = _fcf.engine(engine, cspec), _fcf.host(host_kernel, cspec)
            if cspec.foot_split:
                if "foot_offset" not in params.fields:
                    raise ValueError("foot_normal: needs the foot_offset parameter in the build (PhysicsParams; its "
                                     "feet, heel / toe line and axis define the split)")
                host_kernel = foot_offset.host_split(host_kernel, **({"sand": True} if cspec.foot_sand else {}))
        else:
            engine, host_kernel = _cf.engine(engine, cspec), _cf.host(host_kernel, cspec)
    _cvjp = None
    if contact_grad:
        if not E.forest:
            raise ValueError("contact_grad: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        from nablaengine._optional import FOREST, load as _load
        _cvjp = _load("nablaengine.forest_engine.queries", FOREST, "contact_vjp")
        _cvjp.check(m, cspec, ter, surrogate, bam)
        engine = _cvjp.engine(engine, cspec, m)
        if cspec.foot_split:
            engine = foot_offset.engine_split(engine)
    act_hooks, act_n = None, None
    if bam is not None:
        from nablaengine._optional import BAM, load as _load_opt
        act_hooks = _load_opt("nablaengine.forest_engine.features" if E.forest else "nablaengine.g1_engine", BAM, "bam_hooks")
        act_n = m.nv
        host_kernel = act_hooks.host(host_kernel)
    elif E.forest and _muscle_build(m):
        from nablaengine._optional import FOREST, load as _load
        act_hooks, act_n = _load("nablaengine.forest_engine.features", FOREST, "muscle"), int(m.na)
        host_kernel = act_hooks.host(host_kernel)
    _capd = None
    if capacity_diag:
        if not E.forest:
            raise ValueError("capacity_diag: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        from nablaengine._optional import FOREST, load as _load
        _capd = _load("nablaengine.forest_engine.queries", FOREST, "capacity_diag")
        engine = _capd.engine(engine)
    units, defines = {}, {}

    def osz_host(text):
        return object_size.host(text, engine) if "object_size" in params.fields else text

    def unit(v, fwd, pfx):
        src = (VARIANT_UNIT.replace("@FWD_SHIM@", FWD_SHIM if fwd else "")
               .replace("@FWD_ATTR@", (FOREST_FWD_ATTR if E.forest else
                                       "  cudaFuncSetAttribute(k_substep, cudaFuncAttributeMaxDynamicSharedMemorySize, "
                                       "(int)sizeof(Sim));") if fwd else "")
               .replace("@PFX@", pfx).replace("@MAX_DEVICES@", str(MAX_DEVICES))
               .replace("@UPLOAD_ERR_SMEM@", str(UPLOAD_ERR_SMEM)).replace("@LOAD_CONSTS@", load)
               .replace("@ENGINE@", engine + (osz_host(world_params.apply(g1_step.object_hooks(
                                                  host_kernel, g1_step.OBJECT_HOST_HOOKS, ter,
                                                  **({"m": m} if E.forest else {})), m, params, "host", pw_off))
                                              + world_params.apply(model_hooks.apply(g1_step.object_hooks(
                                                  g1_kin.KIN_DEVICE, g1_step.OBJECT_KIN_HOOKS, ter), m, "kinematics"),
                                                  m, params, "kinematics", pw_off)
                                              if fwd else "")))
        if ter is not None:
            src += (f'extern "C" int {pfx}_set_terrain(int dev, const void* p) {{\n'
                    f'  int old = 0;\n  cudaGetDevice(&old);\n  cudaError_t e = cudaSetDevice(dev);\n'
                    f'  if (e == cudaSuccess) e = cudaDeviceSynchronize();\n'
                    f'  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_ter, p, sizeof(TerrainPtrs));\n'
                    + ('  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_tmat, (const void* const*)p + 8, '
                       'sizeof(const float*));  // (TerrainConfig.terrain_material: the elements\' materials)\n'
                       if getattr(terrain, "terrain_material", False) or getattr(terrain, "terrain_sand", False)
                       else '')
                    + '  cudaSetDevice(old);\n  return (int)e;\n}\n'
                    f'extern "C" int {pfx}_terrain_rays(cudaStream_t st, int n, const float* pnt, const float* vec, '
                    f'float maxd, float* dist, float* nrm) {{\n'
                    f'  if (n > 0) k_terrain_rays<<<(n + 127) / 128, 128, 0, st>>>(n, pnt, vec, maxd, dist, nrm);\n'
                    f'  return (int)cudaGetLastError();\n}}\n')
        units[f"{pfx}.cu"] = src
        defines[f"{pfx}.cu"] = [f"-DDK_ADJ_CLAMP_KV={v[0]}", f"-DDK_ADJ_NORMAL={v[1]}"]
        if config.env.get("DK_ADJ_STAGE") and (E.forest or adj_stage(E, m) != adj_stage_default(E)):
            defines[f"{pfx}.cu"].append(f"-DDK_ADJ_STAGE={adj_stage(E, m)}")

    for v in VARIANTS:
        unit(v, v == FWD_VARIANT and not forward_unit, _tag(v))
    if forward_unit:
        unit(FWD_VARIANT, True, FWD_UNIT)
    fp = FWD_UNIT if forward_unit else _tag(FWD_VARIANT)
    if act_hooks is not None:
        units[f"{fp}.cu"] = act_hooks.fwd_shim(units[f"{fp}.cu"])
        for u in list(units):
            units[u] = act_hooks.adj_unit(units[u])
    defines[f"{fp}.cu"] += cuda.unit_defines("forward", target, defines[f"{fp}.cu"], forest=E.forest)
    light = E.forest and cuda.forest_adj_light(m)
    agp_on = E.forest and any("#define DK_ADJ_GEOM_POOL 1" in u for u in units.values())
    for v in VARIANTS:
        u = f"{_tag(v)}.cu"
        caps = cuda.adjoint_defines(target, defines[u], forest=E.forest, light=light)
        caps += cuda.tree_adj_cap_defines(target, defines[u] + caps, forest=E.forest, terrain=ter is not None,
                                          adj_pool=agp_on)
        if caps:
            units[u] = with_adj_bounds(units[u])
            defines[u] += caps
        defines[u] += cuda.capbox_coop_defines(target, units[u], defines[u], forest=E.forest)
    if E.forest:
        for u in units:
            defines.setdefault(u, [])
            defines[u] += cuda.forest_hold_defines(target, units[u], defines[u])

    _assemble_ffi_unit(E, m, consts, mc, mr_in, ter, terrain, params, motor, bam, fp, forward_unit,
                       act_hooks, act_n, cspec, contact_forces, pw_off, surrogate, _cvjp, _capd, body_params, units)
    defines["dk_ffi.cu"] = []
    return units, consts, defines


def build_plan(m, foot_pairs, arch, terrain=None, com_body=None, params=None, max_contacts=None, max_rows=None,
               motor=None, contact_forces=False, bam=None, surrogate=False, contact_grad=False, noslip_pairs=None,
               capacity_diag=False):
    """How init() builds the library for build target arch."""
    fwd_flags = cuda.arch_flags("forward", arch)
    adj_flags = cuda.arch_flags(None, arch)
    split = fwd_flags != adj_flags
    cap = {k: v for k, v in (("max_contacts", max_contacts), ("max_rows", max_rows), ("motor", motor))
           if v is not None}
    if contact_forces:
        cap["contact_forces"] = contact_forces
    if bam is not None:
        cap["bam"] = bam
    if surrogate:
        cap["surrogate"] = True
    if contact_grad:
        cap["contact_grad"] = True
    if noslip_pairs is not None:
        cap["noslip_pairs"] = noslip_pairs
    if capacity_diag:
        cap["capacity_diag"] = True
    from nablaengine.forest_engine.features import fp64 as _fp64
    from nablaengine.forest_engine import defer_cyl as _dcyl
    with (_fp64.wide_numpy() if _fp64.enabled() else contextlib.nullcontext()), \
            (_dcyl.inline() if cap.get("bam") is not None else contextlib.nullcontext()):  # (BAM: no deferred pairs)
        units, consts, defines = library_sources(m, foot_pairs, forward_unit=split, target=arch, terrain=terrain,
                                                 com_body=com_body, **({"params": params} if params else {}), **cap)
    fu = FWD_UNIT if split else _tag(FWD_VARIANT)
    fwd_defines = [d for d in defines[f"{fu}.cu"]
                   if not d.startswith(("-DDK_ADJ_CLAMP_KV=", "-DDK_ADJ_NORMAL="))]
    unit_arch = {n: f for n, f in ((n, fwd_flags if split and n == f"{FWD_UNIT}.cu" else adj_flags) for n in units)
                 if f != [f"-arch={arch}"]}
    return dict(units=units, consts=consts, defines=defines, unit_arch=unit_arch,
                arch_flags=dict(forward=fwd_flags, adjoint=adj_flags), split=split, forward_unit=fu,
                forward_defines=fwd_defines)
