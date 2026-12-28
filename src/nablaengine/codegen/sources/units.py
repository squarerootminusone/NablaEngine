"""Translation-unit assembly (`library_sources`, `build_plan`) for the compiled CUDA step library."""
from dataclasses import dataclass, field
import contextlib

from nablaengine import config
from nablaengine.codegen import cuda
from nablaengine.engine.assembly.helpers import with_adj_bounds
from nablaengine.model.shared import loader as _const_loader

from .layout import (
    _gain_tape_words, _iw_hoist, _iw_tape_words, _muscle_build, _tag,
    adj_stage, capacity, con_words, contact_spec,
)
from . import shims as _shims
from .shims import (
    DIAG, FFI_TERRAIN, FFI_UNIT, FOREST_FWD_ATTR, FWD_SHIM, FWD_UNIT, FWD_VARIANT, LAST,
    MAX_DEVICES, NONFINITE_COT, NONFINITE_CTRL, NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_SHIFT,
    NSLOT, OVERFLOW_CONTACTS, OVERFLOW_ROWS, UPLOAD_ERR_SMEM, VARIANT_UNIT,
    _ns_dep, surrogate_units,
)


@dataclass
class _BuildCtx:
    """Resolved inputs and mutable outputs shared across translation-unit assembly stages."""
    model: object
    consts: object
    load_consts: str
    engine_src: str
    host_kernel: str
    max_contacts: int
    max_rows_in: object
    terrain_pair: object
    terrain: object
    params: object
    motor: object
    params_offset: int
    contact_spec: object
    contact_forces: object
    surrogate: bool
    forward_unit: bool
    fwd_prefix: str
    muscle_hooks: object
    muscle_act_n: object
    capacity_diag_mod: object
    body_params: object
    world_params: object
    object_size: object
    units: dict = field(default_factory=dict)
    defines: dict = field(default_factory=dict)


def _resolve_params(model, params, foot_pairs, com_body, terrain, motor, surrogate):
    """Validate and resolve per-world PhysicsParams (inertials, foot_offset, object_size)."""
    from nablaengine.components.actuators import gains as actuator_gains
    from nablaengine.components.bodies import inertials as body_params
    from nablaengine.contact.shapes import object_size as object_size_mod
    from nablaengine.contact.terrain import foot_offset
    from nablaengine.engine.per_world import world_params

    world_params.check(model, params, foot_pairs, com_body)
    actuator_gains.check_build(params, motor)
    body_params.check(model, params, foot_pairs, com_body, terrain, surrogate)
    params = body_params.resolve(model, params, foot_pairs)

    if foot_offset.active(params):
        from nablaengine.contact import terrain as terrain_mod
        ter_arg = (
            (terrain, terrain_mod.robot_terrain_geoms(model, foot_pairs, terrain.geoms))
            if terrain is not None else None
        )
        foot_offset.check(model, params, foot_pairs, ter_arg, surrogate)
    params = foot_offset.resolve(model, params)

    object_size = None
    if "object_size" in params.fields:
        object_size = object_size_mod
        object_size.check(model, params, com_body, terrain)
        params = object_size.resolve(model, params, com_body)
        model = object_size.bound_model(model, params)

    return model, params, world_params, body_params, foot_offset, object_size


def _resolve_terrain(model, foot_pairs, terrain, params):
    """Validate terrain options and return (terrain, robot_terrain_geoms) or None."""
    if terrain is None:
        return None
    from nablaengine.contact import terrain as terrain_mod

    if getattr(terrain, "terrain_sand", False) and not (params and "foot_offset" in params.fields):
        raise ValueError(
            "TerrainConfig.terrain_sand: needs the foot_offset parameter "
            "(PhysicsParams((\"foot_offset\", ...)): the sand elements scale its offsets)"
        )
    return (terrain, terrain_mod.robot_terrain_geoms(model, foot_pairs, terrain.geoms))


def _validate_build_options(model, foot_pairs, terrain, params, contact_spec_val, surrogate, noslip_pairs):
    """Cross-validate incompatible build-option combinations before generating CUDA."""
    if contact_spec_val is not None and contact_spec_val.terrain != (terrain is not None):
        raise ValueError("contact_forces: the Spec's terrain flag must match the build")

    if surrogate:
        if terrain is not None and getattr(terrain, "object_material", False):
            raise ValueError("contact_surrogate: not with TerrainConfig.object_material")
        if terrain is not None and terrain.object_velocity:
            raise ValueError(
                "contact_surrogate: not with TerrainConfig.object_velocity "
                "(the surrogate's contact VJP has no slot velocity)"
            )

    if params and int(model.opt.noslip_iterations) > 0:
        from nablaengine.contact.friction import noslip
        noslip.check_foot(model, params, foot_pairs, noslip_pairs)


def _prepare_host_kernel(model, engine_src, host_kernel, cspec, params, foot_offset, capacity_diag):
    """Apply optional host/engine feature passes (nv128, margin_convex, defer_cyl, deformable, contact_forces, muscle)."""
    from nablaengine.components.bodies import deformable
    from nablaengine.contact.margin import margin_convex
    from nablaengine.contact.passes import defer_cyl
    from nablaengine.engine.capacity import nv128

    host_kernel = nv128.host(host_kernel, model)
    host_kernel = margin_convex.host(host_kernel, model)
    host_kernel = defer_cyl.host(host_kernel, model)
    host_kernel = deformable.host(host_kernel, model)

    if cspec is not None:
        from nablaengine.queries import contact_forces as cf_mod
        engine_src = cf_mod.engine(engine_src, cspec)
        host_kernel = cf_mod.host(host_kernel, cspec)
        if cspec.foot_split:
            if "foot_offset" not in params.fields:
                raise ValueError(
                    "foot_normal: needs the foot_offset parameter in the build "
                    "(PhysicsParams; its feet, heel / toe line and axis define the split)"
                )
            sand_kw = {"sand": True} if cspec.foot_sand else {}
            host_kernel = foot_offset.host_split(host_kernel, **sand_kw)

    muscle_hooks, muscle_act_n = None, None
    if _muscle_build(model):
        from nablaengine.components.actuators import muscle as muscle_mod
        muscle_hooks, muscle_act_n = muscle_mod, int(model.na)
        host_kernel = muscle_hooks.host(host_kernel)

    cap_diag_mod = None
    if capacity_diag:
        from nablaengine.queries import capacity_diag as cap_diag_mod
        engine_src = cap_diag_mod.engine(engine_src)

    return engine_src, host_kernel, muscle_hooks, muscle_act_n, cap_diag_mod


def _terrain_unit_shims(prefix, terrain):
    """Emit `<prefix>_set_terrain` and `<prefix>_terrain_rays` C shims for terrain builds."""
    mat_copy = ""
    if getattr(terrain, "terrain_material", False) or getattr(terrain, "terrain_sand", False):
        mat_copy = (
            "  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_tmat, (const void* const*)p + 8, "
            "sizeof(const float*));  // (TerrainConfig.terrain_material: the elements' materials)\n"
        )
    return (
        f'extern "C" int {prefix}_set_terrain(int dev, const void* p) {{\n'
        f"  int old = 0;\n"
        f"  cudaGetDevice(&old);\n"
        f"  cudaError_t e = cudaSetDevice(dev);\n"
        f"  if (e == cudaSuccess) e = cudaDeviceSynchronize();\n"
        f"  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_ter, p, sizeof(TerrainPtrs));\n"
        f"{mat_copy}"
        f"  cudaSetDevice(old);\n"
        f"  return (int)e;\n"
        f"}}\n"
        f'extern "C" int {prefix}_terrain_rays(cudaStream_t st, int n, const float* pnt, const float* vec, '
        f"float maxd, float* dist, float* nrm) {{\n"
        f"  if (n > 0) k_terrain_rays<<<(n + 127) / 128, 128, 0, st>>>(n, pnt, vec, maxd, dist, nrm);\n"
        f"  return (int)cudaGetLastError();\n"
        f"}}\n"
    )


def _forward_host_and_kinematics(ctx):
    """Compose host kernels + kinematics device code for the unit that hosts forward/kinematics."""
    from nablaengine.components.bodies import kinematics as kin
    from nablaengine.engine.assembly import model_hooks
    from nablaengine.engine.forward import step
    m, params, ter, pw_off = ctx.model, ctx.params, ctx.terrain_pair, ctx.params_offset

    host_src = step.object_hooks(ctx.host_kernel, step.OBJECT_HOST_HOOKS, ter, m=m)
    host_src = ctx.world_params.apply(host_src, m, params, "host", pw_off)
    if "object_size" in params.fields:
        host_src = ctx.object_size.host(host_src, ctx.engine_src)

    kin_src = step.object_hooks(kin.KIN_DEVICE, step.OBJECT_KIN_HOOKS, ter)
    kin_src = model_hooks.apply(kin_src, m, "kinematics")
    kin_src = ctx.world_params.apply(kin_src, m, params, "kinematics", pw_off)

    return host_src + kin_src


def _emit_variant_unit(ctx, variant, is_forward, prefix):
    """Emit one adjoint/forward `.cu` translation unit and its baseline `-D` flags."""
    from nablaengine.contact.shapes import surface
    engine_body = ctx.engine_src + (_forward_host_and_kinematics(ctx) if is_forward else "")
    src = (
        VARIANT_UNIT
        .replace("@FWD_SHIM@", FWD_SHIM if is_forward else "")
        .replace("@FWD_ATTR@", FOREST_FWD_ATTR if is_forward else "")
        .replace("@PFX@", prefix)
        .replace("@MAX_DEVICES@", str(MAX_DEVICES))
        .replace("@UPLOAD_ERR_SMEM@", str(UPLOAD_ERR_SMEM))
        .replace("@LOAD_CONSTS@", ctx.load_consts)
        .replace("@ENGINE@", engine_body)
    )
    if ctx.terrain_pair is not None:
        src += _terrain_unit_shims(prefix, ctx.terrain)

    if surface.FILE in ctx.engine_src:
        src = surface.file_unit(src)

    unit_name = f"{prefix}.cu"
    unit_defs = [f"-DDK_ADJ_CLAMP_KV={variant[0]}", f"-DDK_ADJ_NORMAL={variant[1]}"]
    if config.env.get("DK_ADJ_STAGE"):
        unit_defs.append(f"-DDK_ADJ_STAGE={adj_stage(ctx.model)}")

    ctx.units[unit_name] = src
    ctx.defines[unit_name] = unit_defs


def _apply_unit_defines(ctx, target):
    """Attach architecture register caps, sm_90 holds, and muscle shims across all variant units."""
    if ctx.muscle_hooks is not None:
        fwd_name = f"{ctx.fwd_prefix}.cu"
        ctx.units[fwd_name] = ctx.muscle_hooks.fwd_shim(ctx.units[fwd_name])
        for name in list(ctx.units):
            ctx.units[name] = ctx.muscle_hooks.adj_unit(ctx.units[name])

    fwd_name = f"{ctx.fwd_prefix}.cu"
    ctx.defines[fwd_name] += cuda.unit_defines("forward", target, ctx.defines[fwd_name])

    light = cuda.forest_adj_light(ctx.model)
    agp_on = any("#define DK_ADJ_GEOM_POOL 1" in u for u in ctx.units.values())
    has_terrain = ctx.terrain_pair is not None

    for variant in _shims.VARIANTS:
        name = f"{_tag(variant)}.cu"
        caps = cuda.adjoint_defines(target, ctx.defines[name], light=light)
        caps += cuda.tree_adj_cap_defines(
            target, ctx.defines[name] + caps, terrain=has_terrain, adj_pool=agp_on
        )
        if caps:
            ctx.units[name] = with_adj_bounds(ctx.units[name])
            ctx.defines[name] += caps
        ctx.defines[name] += cuda.capbox_coop_defines(target, ctx.units[name], ctx.defines[name])

    for name in ctx.units:
        ctx.defines.setdefault(name, [])
        ctx.defines[name] += cuda.forest_hold_defines(target, ctx.units[name], ctx.defines[name])
        ctx.defines[name] += cuda.tuned_defines(target, ctx.defines[name])


def _ffi_macro_defs(ctx):
    """Build `#define` lines for `dk_ffi.cu`."""
    m = ctx.model
    from nablaengine.engine.assembly import plumbing
    from nablaengine.engine.backward import tape
    motor_kw = {"motor": True} if ctx.motor else {}
    rec_words = (
        tape.rec_words(m, ctx.max_contacts, tape.kind(ctx.terrain_pair), ctx.max_rows_in, **motor_kw)
        + _gain_tape_words(m, ctx.params)
        + _iw_tape_words(m, ctx.params)
    )
    pairs = (
        ("NQ", m.nq), ("NV", m.nv), ("NU", m.nu), ("NB", m.nbody), ("MAXCON", ctx.max_contacts),
        ("REC_WORDS", rec_words),
        ("OFF_FLAGS", tape.layout(m)["flags"][0]),
        ("TAPE_REFACT", f"{plumbing.FLAG_REFACT}u"),
        ("TAPE_NONCONV", f"{plumbing.FLAG_NONCONV}u"),
        ("TAPE_SINGULAR", f"{plumbing.FLAG_SINGULAR}u"),
        ("ADJ_REPLAY_MISMATCH", plumbing.ADJ_REPLAY_MISMATCH),
        ("NONFINITE_QPOS", NONFINITE_QPOS),
        ("ADJ_NOSLIP_DEPENDENT", f"{_ns_dep()}u"),
        ("NONFINITE_QVEL", NONFINITE_QVEL),
        ("NONFINITE_CTRL", NONFINITE_CTRL),
        ("NONFINITE_COT", NONFINITE_COT),
        ("NONFINITE_SHIFT", NONFINITE_SHIFT),
        ("NCONST", len(ctx.consts)),
        ("NVARIANT", len(_shims.VARIANTS)),
        ("NDIAG", len(DIAG)),
        ("MAX_DEVICES", MAX_DEVICES),
        ("NSLOT", NSLOT),
        ("NLAST", len(LAST)),
        ("UPLOAD_ERR_SMEM", UPLOAD_ERR_SMEM),
        ("OVERFLOW_CONTACTS", OVERFLOW_CONTACTS),
        ("OVERFLOW_ROWS", OVERFLOW_ROWS),
    )
    defs = [f"#define {k} {val}" for k, val in pairs]
    defs += [f"#define D_{name.upper()} {i}" for i, name in enumerate(DIAG)]
    return defs


def _ffi_extern_decls(ctx):
    """Build `extern "C"` declarations and dispatch tables for `dk_ffi.cu`."""
    fp = ctx.fwd_prefix
    variants = _shims.VARIANTS
    decls = []
    for variant in variants:
        tag = _tag(variant)
        decls += [
            f'extern "C" int {tag}_upload(const float*, cudaStream_t);',
            f'extern "C" int {tag}_adjoint(cudaStream_t, int, int, const float*, const float*, const float*, '
            f'const float*, const float*, float*, float*, float*, int*, const float*, float);',
            f'extern "C" void {tag}_sizes(long long*);',
            f'extern "C" int {tag}_launch(int, long long*);',
        ]

    decls += [
        f'extern "C" int {fp}_forward(cudaStream_t, int, const float*, const float*, '
        f'const float*, const float*, const float*, const float*, int, int, float*, float*, float*, int*, '
        f'float*, float*, void*);',
        f'extern "C" long long {fp}_work_bytes(int);',
        f'extern "C" int {fp}_kinematics(cudaStream_t, int, const float*, const float*, '
        f'const float*, float*, float*, float*, float*, float*);',
        f'extern "C" int {fp}_kinematics_vjp(cudaStream_t, int, const float*, const float*, '
        f'const float*, const float*, const float*, const float*, const float*, const float*, const float*, '
        f'const float*, float*, float*);',
        f"static const KinFn kKin = {fp}_kinematics;",
        f"static const KinVjpFn kKinVjp = {fp}_kinematics_vjp;",
    ]

    upload = [f"{_tag(v)}_upload" for v in variants]
    if ctx.forward_unit:
        tag = _tag(FWD_VARIANT)
        decls += [
            f'extern "C" int {FWD_UNIT}_upload(const float*, cudaStream_t);',
            f"static int {tag}_upload_fwd(const float* p, cudaStream_t st) {{ const int rc = {tag}_upload(p, st); "
            f"return rc ? rc : {FWD_UNIT}_upload(p, st); }}",
        ]
        upload[variants.index(FWD_VARIANT)] = f"{tag}_upload_fwd"

    adj_table = [
        [f"{_tag((kv, n))}_adjoint" if (kv, n) in variants else "nullptr" for n in range(4)]
        for kv in range(3)
    ]
    decls += [
        "static const UploadFn kUpload[NVARIANT] = {" + ", ".join(upload) + "};",
        "typedef void (*SizesFn)(long long*);",
        "static const SizesFn kSizes[NVARIANT] = {" + ", ".join(f"{_tag(v)}_sizes" for v in variants) + "};",
        "static const LaunchFn kLaunch[NVARIANT] = {" + ", ".join(f"{_tag(v)}_launch" for v in variants) + "};",
        "static const AdjointFn kAdjoint[3][4] = {" + ", ".join("{" + ", ".join(r) + "}" for r in adj_table) + "};",
        f"static const ForwardFn kForward = {fp}_forward;",
        f"static long long (*const kWorkBytes)(int) = {fp}_work_bytes;",
    ]
    return decls


def _assemble_ffi_unit(ctx):
    """Emit `dk_ffi.cu` and apply optional FFI feature passes (contact_forces, params, pools, cmdbuf)."""
    from nablaengine.codegen import ffi_cmdbuf
    from nablaengine.queries import contact_forces as cf_mod

    m, units = ctx.model, ctx.units
    ffi = (
        FFI_UNIT
        .replace("@DEFINES@", "\n".join(_ffi_macro_defs(ctx)))
        .replace("@DECLS@", "\n".join(_ffi_extern_decls(ctx)))
    )

    if ctx.muscle_hooks is not None:
        ffi = ctx.muscle_hooks.ffi(ffi, ctx.muscle_act_n)
    if ctx.terrain_pair is not None:
        ffi += FFI_TERRAIN.replace("@FWD@", ctx.fwd_prefix)

    if ctx.contact_spec is not None:
        ffi = cf_mod.ffi(ffi, ctx.contact_spec)
    elif con_words(m, ctx.contact_forces) != 8:
        assert ffi.count("MAXCON * 8") >= 2
        ffi = ffi.replace("MAXCON * 8", f"MAXCON * {con_words(m, ctx.contact_forces)}")

    nov = ctx.terrain.velocity_words() + ctx.terrain.material_words() if ctx.terrain is not None else 0
    if ctx.params or nov:
        gw = m.nu + (ctx.params.width(m.nv) + 1 if ctx.params else 0) + nov
        assert ffi.count("dims_are(*gu, {B, NU})") == 1
        assert ffi.count("all_finite(gu + (size_t)w * NU, NU, lane)") == 1
        ffi = (
            ffi
            .replace("dims_are(*gu, {B, NU})", f"dims_are(*gu, {{B, {gw}}})")
            .replace("all_finite(gu + (size_t)w * NU, NU, lane)", f"all_finite(gu + (size_t)w * {gw}, {gw}, lane)")
        )

    from nablaengine.engine.forward import step
    if (ctx.terrain_pair is not None and ctx.terrain.objects) or ctx.params or step.com_words(m) != 3:
        cw = ctx.params_offset + ctx.params.width(m.nv)
        assert ffi.count("dims_are(com, {B, 3})") == 2 and ffi.count("dims_are(com, {*B, 3})") == 1
        ffi = (
            ffi
            .replace("dims_are(com, {B, 3})", f"dims_are(com, {{B, {cw}}})")
            .replace("dims_are(com, {*B, 3})", f"dims_are(com, {{*B, {cw}}})")
        )

    from nablaengine.contact.shapes import surface
    if surface.FILE in ctx.engine_src:
        ffi += surface.file_ffi()

    units["dk_ffi.cu"] = ffi

    if ctx.surrogate:
        surrogate_units(units)
    if ctx.capacity_diag_mod is not None:
        units["dk_ffi.cu"] = ctx.capacity_diag_mod.ffi(units["dk_ffi.cu"])

    if any("#define DK_ADJ_GEOM_POOL 1" in u for u in units.values()):
        from nablaengine.contact.passes import adj_geom_pool
        for name in list(units):
            if name != "dk_ffi.cu" and adj_geom_pool.LAUNCH in units[name]:
                units[name] = adj_geom_pool.pool_unit(units[name])
        units["dk_ffi.cu"] += adj_geom_pool.FFI_POOL

    if any("#define CY_POOL 1" in u for u in units.values()):
        from nablaengine.contact.passes import contact_coop
        for name in list(units):
            if name != "dk_ffi.cu" and (
                contact_coop.LAUNCH in units[name]
                or contact_coop.LAUNCH.replace("<<<nw, 32,", "<<<nw, 64,") in units[name]
            ):
                units[name] = contact_coop.pool_unit(units[name])
        units["dk_ffi.cu"] += contact_coop.FFI_POOL

    if _iw_hoist(m, ctx.params):
        units["dk_ffi.cu"] = ctx.body_params.hoist_ffi(units["dk_ffi.cu"])

    if ffi_cmdbuf.enabled(act=ctx.muscle_hooks is not None):
        units["dk_ffi.cu"] = ffi_cmdbuf.ffi_unit(units["dk_ffi.cu"])

    ctx.defines["dk_ffi.cu"] = []


def library_sources(
    m, foot_pairs, forward_unit=False, target=None, terrain=None, com_body=None, params=None,
    max_contacts=None, max_rows=None, motor=None, contact_forces=False, surrogate=False,
    noslip_pairs=None, capacity_diag=False,
):
    """Return `(units, consts, defines)` for the compiled CUDA step library."""
    from nablaengine.components.actuators.torque_speed.motor import as_motor
    from nablaengine.engine.per_world.params import as_params

    params, motor = as_params(params), as_motor(motor)
    from nablaengine.engine.backward import adjoint
    from nablaengine.engine.forward import host, step
    m, params, world_params, body_params, foot_offset, object_size = _resolve_params(
        m, params, foot_pairs, com_body, terrain, motor, surrogate
    )

    cspec = contact_spec(m, contact_forces, terrain=terrain)
    ter = _resolve_terrain(m, foot_pairs, terrain, params)
    _validate_build_options(m, foot_pairs, terrain, params, cspec, surrogate, noslip_pairs)

    ter_kw = {"terrain": ter} if ter else {}
    consts, lays, sizes = adjoint.engine_constants(m, foot_pairs, com_body, **ter_kw)
    load_consts = _const_loader(lays, sizes, async_stream=True)

    mc_in, mr_in, mc, _ = capacity(m, terrain, max_contacts, max_rows)
    adj_kw = {}
    if params:
        adj_kw["params"] = params
    if mr_in is not None:
        adj_kw["max_rows"] = mr_in
    if motor is not None:
        adj_kw["motor"] = motor
    if surrogate:
        adj_kw["surrogate"] = True
    if noslip_pairs is not None:
        adj_kw["noslip_pairs"] = noslip_pairs

    engine_src = adjoint.cuda_source(m, mc_in, ter, **adj_kw)
    assert engine_src.count("#include <cuda_runtime.h>\n") == 1 and engine_src.count("#include") == 1, (
        "the engine source may only include cuda_runtime.h (it is wrapped in a namespace)"
    )
    engine_src = engine_src.replace("#include <cuda_runtime.h>\n", "")

    engine_src, host_kernel, muscle_hooks, muscle_act_n, cap_diag_mod = _prepare_host_kernel(
        m, engine_src, host.KERNEL, cspec, params, foot_offset, capacity_diag
    )

    params_offset = step.com_words(m) + (terrain.com_words() - 3 if terrain is not None else 0)
    fwd_prefix = FWD_UNIT if forward_unit else _tag(FWD_VARIANT)

    ctx = _BuildCtx(
        model=m, consts=consts, load_consts=load_consts,
        engine_src=engine_src, host_kernel=host_kernel, max_contacts=mc, max_rows_in=mr_in,
        terrain_pair=ter, terrain=terrain, params=params, motor=motor,
        params_offset=params_offset, contact_spec=cspec, contact_forces=contact_forces,
        surrogate=surrogate, forward_unit=forward_unit, fwd_prefix=fwd_prefix,
        muscle_hooks=muscle_hooks, muscle_act_n=muscle_act_n, capacity_diag_mod=cap_diag_mod,
        body_params=body_params, world_params=world_params, object_size=object_size,
    )

    for variant in _shims.VARIANTS:
        _emit_variant_unit(ctx, variant, variant == FWD_VARIANT and not forward_unit, _tag(variant))
    if forward_unit:
        _emit_variant_unit(ctx, FWD_VARIANT, True, FWD_UNIT)

    _apply_unit_defines(ctx, target)
    _assemble_ffi_unit(ctx)
    return ctx.units, ctx.consts, ctx.defines


def build_plan(
    m, foot_pairs, arch, terrain=None, com_body=None, params=None, max_contacts=None, max_rows=None,
    motor=None, contact_forces=False, surrogate=False, noslip_pairs=None, capacity_diag=False,
):
    """Build the full compilation plan (`units`, `consts`, `defines`, `unit_arch`, ...) for target `arch`."""
    from nablaengine.engine.assembly import fp64

    fwd_flags = cuda.arch_flags("forward", arch)
    adj_flags = cuda.arch_flags(None, arch)
    split = fwd_flags != adj_flags

    opt_kw = {k: v for k, v in (("max_contacts", max_contacts), ("max_rows", max_rows), ("motor", motor)) if v is not None}
    if params:
        opt_kw["params"] = params
    if contact_forces:
        opt_kw["contact_forces"] = contact_forces
    if surrogate:
        opt_kw["surrogate"] = True
    if noslip_pairs is not None:
        opt_kw["noslip_pairs"] = noslip_pairs
    if capacity_diag:
        opt_kw["capacity_diag"] = True

    with (fp64.wide_numpy() if fp64.enabled() else contextlib.nullcontext()):
        units, consts, defines = library_sources(
            m, foot_pairs, forward_unit=split, target=arch, terrain=terrain, com_body=com_body, **opt_kw
        )

    fwd_unit = FWD_UNIT if split else _tag(FWD_VARIANT)
    fwd_defines = [
        d for d in defines[f"{fwd_unit}.cu"]
        if not d.startswith(("-DDK_ADJ_CLAMP_KV=", "-DDK_ADJ_NORMAL="))
    ]
    unit_arch = {
        name: flags
        for name, flags in ((n, fwd_flags if split and n == f"{FWD_UNIT}.cu" else adj_flags) for n in units)
        if flags != [f"-arch={arch}"]
    }
    return dict(
        units=units, consts=consts, defines=defines, unit_arch=unit_arch,
        arch_flags=dict(forward=fwd_flags, adjoint=adj_flags),
        split=split, forward_unit=fwd_unit, forward_defines=fwd_defines,
    )
