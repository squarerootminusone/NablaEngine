"""The step library's generated source, without JAX: the translation units (library_sources, build_plan), their
variants, the XLA FFI unit's text and the build options that shape them. jax_ffi re-exports every name here."""

import re

import mujoco

from nablaengine import cuda
from nablaengine import engines
from nablaengine.engine_common import kinematics as g1_kin
from nablaengine.engine_common.helpers import with_adj_bounds
from nablaengine import config

__all__ = ("VARIANTS", "FWD_VARIANT", "FWD_UNIT", "NONFINITE_QPOS", "NONFINITE_QVEL", "NONFINITE_CTRL",
           "NONFINITE_COT", "NONFINITE_SHIFT", "DIAG", "OVERFLOW_CONTACTS", "OVERFLOW_ROWS", "_ns_dep", "LAST",
           "NSLOT", "MAX_DEVICES", "UPLOAD_ERR_SMEM", "FOREST_FWD_ATTR", 
           "VARIANT_UNIT", "FWD_SHIM", "FFI_UNIT", "FFI_SURROGATE", "surrogate_units", "FFI_TERRAIN",
           "_tag", "_tree_chol_info", "adj_stage_default", "adj_stage", "com_layout", "con_words", "contact_spec",
           "contact_info", "con_width", 
           "capacity", "_warn_rows", "library_sources", "_muscle_build", "_act_info", "_gain_tape_words",
           "_iw_tape_words", "_iw_hoist", "_bam_tape_words", "_noslip_pairs", "build_plan", "_anchor_words")  # (re-exported by jax_ffi)

VARIANTS = tuple((kv, n) for kv in (0, 1, 2) for n in (0, 1, 2, 3))
FWD_VARIANT = (0, 3)
FWD_UNIT = "dk_fwd"
NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_CTRL, NONFINITE_COT = 1, 2, 4, 8
NONFINITE_SHIFT = 16
DIAG = ("fwd_calls", "fwd_worlds", "fwd_unsupported_worlds", "fwd_iteration_limit_worlds", "tape_records",
        "refact_records", "nonconv_records", "singular_records", "bwd_calls", "bwd_rows", "nonfinite_rows",
        "nonfinite_qpos_rows", "nonfinite_qvel_rows", "nonfinite_ctrl_rows", "nonfinite_cotangent_rows",
        "replay_mismatch_worlds", "fwd_contact_overflow_worlds", "fwd_row_overflow_worlds", "noslip_dependent_worlds")
OVERFLOW_CONTACTS, OVERFLOW_ROWS = 4, 16


def _ns_dep():
    """forest_engine.noslip.ADJ_NOSLIP_DEPENDENT (info bit of a world whose noslip adjoint is not valid)."""
    from nablaengine.forest_engine.features.noslip import ADJ_NOSLIP_DEPENDENT
    return ADJ_NOSLIP_DEPENDENT


# one counter += the block's sum of v (warp shuffles, then one integer atomic per warp: exact in any order)
def diag_kernels_source(prefix="k_diag", param_ptr=False, between=""):
    """Generate the shared forward/backward diagnostic CUDA kernels for jax_ffi (g_diag) and torch_ffi (param d)."""
    dp = "unsigned long long* d, " if param_ptr else ""
    da = "d, " if param_ptr else ""
    arr = "d" if param_ptr else "g_diag"
    return (
        f"__device__ __forceinline__ void diag_add({dp}int k, unsigned v) {{\n"
        f"  __syncwarp();\n"
        f"  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);\n"
        f"  if ((threadIdx.x & 31) == 0 && v) atomicAdd(&{arr}[k], (unsigned long long)v);\n"
        f"}}\n"
        f"__global__ void {prefix}_fwd({dp}int nw, int nsub, int iterations, const int* info, const float* tape) {{\n"
        f"  unsigned unsup = 0, lim = 0, refact = 0, nonconv = 0, sing = 0, ocon = 0, orow = 0;\n"
        f"  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nw; w += gridDim.x * blockDim.x) {{\n"
        f"#if FEAT_CAPACITY_DIAG\n"
        f"    unsup += info[6 * w + 3] != 0;\n"
        f"    ocon += (info[6 * w + 3] & OVERFLOW_CONTACTS) != 0; orow += (info[6 * w + 3] & OVERFLOW_ROWS) != 0;\n"
        f"    lim += info[6 * w] >= iterations;\n"
        f"#else\n"
        f"    unsup += info[4 * w + 3] != 0;\n"
        f"    ocon += (info[4 * w + 3] & OVERFLOW_CONTACTS) != 0; orow += (info[4 * w + 3] & OVERFLOW_ROWS) != 0;\n"
        f"    lim += info[4 * w] >= iterations;\n"
        f"#endif\n"
        f"    if (tape)\n"
        f"      for (int k = 0; k < nsub; k++) {{\n"
        f"        unsigned f = __float_as_uint(tape[((size_t)w * nsub + k) * REC_WORDS + OFF_FLAGS]);\n"
        f"        refact += (f & TAPE_REFACT) != 0; nonconv += (f & TAPE_NONCONV) != 0; sing += (f & TAPE_SINGULAR) != 0;\n"
        f"      }}\n"
        f"  }}\n"
        f"  diag_add({da}D_FWD_UNSUPPORTED_WORLDS, unsup); diag_add({da}D_FWD_ITERATION_LIMIT_WORLDS, lim);\n"
        f"  diag_add({da}D_REFACT_RECORDS, refact); diag_add({da}D_NONCONV_RECORDS, nonconv);\n"
        f"  diag_add({da}D_SINGULAR_RECORDS, sing);\n"
        f"  diag_add({da}D_FWD_CONTACT_OVERFLOW_WORLDS, ocon); diag_add({da}D_FWD_ROW_OVERFLOW_WORLDS, orow);\n"
        f"  if (blockIdx.x == 0 && threadIdx.x == 0) {{\n"
        f"    atomicAdd(&{arr}[D_FWD_CALLS], 1ull); atomicAdd(&{arr}[D_FWD_WORLDS], (unsigned long long)nw);\n"
        f"    if (tape) atomicAdd(&{arr}[D_TAPE_RECORDS], (unsigned long long)nw * nsub);\n"
        f"  }}\n"
        f"}}\n"
        + between
        + "__device__ __forceinline__ bool all_finite(const float* x, int n) {\n"
        "  bool ok = true;\n"
        "  for (int i = 0; i < n; i++) ok &= isfinite(x[i]);\n"
        "  return ok;\n"
        "}\n"
        f"__global__ void {prefix}_bwd({dp}int nw, const float* gq, const float* gv, const float* gu,\n"
        f"                            const float* cq, const float* cv, int* info) {{\n"
        f"  unsigned rows = 0, rq = 0, rv = 0, ru = 0, rc = 0, rm = 0, nd = 0;\n"
        f"  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nw; w += gridDim.x * blockDim.x) {{\n"
        f"    unsigned b = (all_finite(gq + (size_t)w * NQ, NQ) ? 0u : (unsigned)NONFINITE_QPOS)\n"
        f"                 | (all_finite(gv + (size_t)w * NV, NV) ? 0u : (unsigned)NONFINITE_QVEL)\n"
        f"                 | (all_finite(gu + (size_t)w * NU, NU) ? 0u : (unsigned)NONFINITE_CTRL)\n"
        f"                 | (all_finite(cq + (size_t)w * NQ, NQ) && all_finite(cv + (size_t)w * NV, NV) ? 0u\n"
        f"                                                                                                : (unsigned)NONFINITE_COT);\n"
        f"    int f = info[w];\n"
        f"    info[w] = f | (int)(b << NONFINITE_SHIFT);\n"
        f"    rows += (b & 7u) != 0; rq += (b & NONFINITE_QPOS) != 0; rv += (b & NONFINITE_QVEL) != 0;\n"
        f"    ru += (b & NONFINITE_CTRL) != 0; rc += (b & NONFINITE_COT) != 0; rm += (f & ADJ_REPLAY_MISMATCH) != 0;\n"
        f"    nd += (f & ADJ_NOSLIP_DEPENDENT) != 0;  // (forest_engine.noslip: the noslip adjoint's gradient is not valid)\n"
        f"  }}\n"
        f"  diag_add({da}D_NONFINITE_ROWS, rows); diag_add({da}D_NONFINITE_QPOS_ROWS, rq); diag_add({da}D_NONFINITE_QVEL_ROWS, rv);\n"
        f"  diag_add({da}D_NONFINITE_CTRL_ROWS, ru); diag_add({da}D_NONFINITE_COTANGENT_ROWS, rc);\n"
        f"  diag_add({da}D_REPLAY_MISMATCH_WORLDS, rm); diag_add({da}D_NOSLIP_DEPENDENT_WORLDS, nd);\n"
        f"  if (blockIdx.x == 0 && threadIdx.x == 0) {{\n"
        f"    atomicAdd(&{arr}[D_BWD_CALLS], 1ull); atomicAdd(&{arr}[D_BWD_ROWS], (unsigned long long)nw);\n"
        f"  }}\n"
        f"}}\n"
    )


LAST = ("worlds", "contacts", "contacts_max", "rows_max")
NSLOT = 16
MAX_DEVICES = 64
UPLOAD_ERR_SMEM = -1
FOREST_FWD_ATTR = ("  if (cudaFuncSetAttribute(k_substep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Sim)) != "
                   "cudaSuccess)\n    (void)cudaGetLastError();  // (the fused forward unavailable: the split one only)")
from nablaengine import cuda_src as _cu

VARIANT_UNIT = _cu.section("ffi_shims.cuh", "variant_unit")
FWD_SHIM = _cu.section("ffi_shims.cuh", "fwd_shim")
FFI_UNIT = (
    _cu.section("ffi_shims.cuh", "ffi_head")
    + diag_kernels_source(prefix="k_diag", param_ptr=False, between=_cu.section("ffi_shims.cuh", "ffi_last_fwd"))
    + _cu.section("ffi_shims.cuh", "ffi_body")
)
FFI_SURROGATE = _cu.section("ffi_shims.cuh", "ffi_surrogate")


def surrogate_units(units, ffi_unit="dk_ffi.cu"):
    """A contact_surrogate build's edits of the library's units (in place): every variant unit's <unit>_adjoint takes
    cone_mu, impulse_clip after clamp_soft and passes them to k_adjoint; the FFI unit's declarations, bwd_impl (the
    existing handlers pass the surrogates off) and the handlers FFI_SURROGATE (absent: the PyTorch library)."""
    sig = "int* info, const float* ctrl, float clamp_soft) {"
    for u in list(units):
        t = units[u]
        if sig in t:
            assert t.count(sig) == 1 and t.count("ADJ_SOFT_ARG(clamp_soft));") == 1
            units[u] = (t.replace(sig, "int* info, const float* ctrl, float clamp_soft, float cone_mu, float impulse_clip) {")
                        .replace("ADJ_SOFT_ARG(clamp_soft));", "ADJ_SOFT_ARG(clamp_soft), cone_mu, impulse_clip);"))
    if ffi_unit in units:
        t = units[ffi_unit]
        n = t.count("int*, const float*, float);")
        assert n == 1 + len(VARIANTS), n
        t = t.replace("int*, const float*, float);", "int*, const float*, float, float, float);")
        a = "ffi::ScratchAllocator* scratch = nullptr) {"
        b = "               clamp_soft);\n  if (rc) return cuda_error((cudaError_t)rc, \"k_adjoint launch\");"
        assert t.count(a) == 1 and t.count(b) == 1
        t = t.replace(a, "ffi::ScratchAllocator* scratch = nullptr, float cone_mu = 0.f,\n"
                         "                           float impulse_clip = INFINITY) {  // (the surrogates: off)")
        t = t.replace(b, b.replace("clamp_soft);", "clamp_soft, cone_mu, impulse_clip);"))
        units[ffi_unit] = t + FFI_SURROGATE


FFI_TERRAIN = _cu.section("ffi_shims.cuh", "ffi_terrain")


def _tag(v):
    return f"dk_kv{v[0]}_n{v[1]}"


def _tree_chol_info(E, m):
    return None if E.forest else E.step.tree_chol_stages(m)


def adj_stage_default(E):
    """The engine E's (engines.modules) default DK_ADJ_STAGE: its adjoint text's #define."""
    import inspect
    hit = re.search(r"#ifndef DK_ADJ_STAGE\n#define DK_ADJ_STAGE (\d)", inspect.getsource(E.adjoint))
    return int(hit.group(1))


def adj_stage(E, m=None):
    """The adjoint stage a build of engine E gets (info["adj_stage"]): $DK_ADJ_STAGE, else the engine's default
    (adj_stage_default; docs/configuration.md). auto: on the forest engine 2 where model m has no contact pair between
    two moving bodies (this part then differentiates every contact: bitwise the tree factor's gradients), else 3; the G1
    engine's default."""
    v = (config.env.get("DK_ADJ_STAGE") or "").strip()
    if v == "auto":
        if E.forest and m is not None:
            from nablaengine._optional import FOREST, load
            return load("nablaengine.forest_engine", FOREST, "adjoint").auto_stage(m)
        return adj_stage_default(E)
    if v and v not in ("1", "2", "3"):
        raise ValueError(f"DK_ADJ_STAGE={v!r}: 1, 2, 3 or auto")
    return int(v) if v else adj_stage_default(E)


def com_layout(m, terrain=None, params=None):
    """{name: (offset, width)} of the com input's words per world (info["com_layout"]; their sum is
    info["com_words"]): com_offset (0, 3), the COM offset of the COM-offset body (info["com_body"]; none on the forest
    engine by default, the words are then read and ignored); then the engine's extras: fixtures (the forest engine:
    7 words per fixture group, translation and quaternion relative to the exported placement) or objects (a terrain
    build's object slots, nablaengine.terrain); then each per-world parameter field (params.<field>,
    nablaengine.params)."""
    out, o = {"com_offset": (0, 3)}, 3
    if engines.is_forest(m):
        from nablaengine._optional import FOREST, load
        fstep = load("nablaengine.forest_engine", FOREST, "step")
        nfix = fstep.com_words(m) - 3
        if nfix:
            out["fixtures"], o = (3, nfix), 3 + nfix
    if terrain is not None and terrain.com_words() > 3:
        from nablaengine import terrain as _terrain
        nobj = _terrain.OBJ_WORDS * int(terrain.objects)
        out["objects"], o = (o, nobj), o + nobj
        nvel = terrain.com_words() - 3 - nobj - terrain.material_words()
        if nvel:
            out["object_velocity"], o = (o, nvel), o + nvel
        if terrain.material_words():
            out["object_material"], o = (o, terrain.material_words()), o + terrain.material_words()
    if params:
        for f, (off, w) in params.layout(m.nv).items():
            out[f"params.{f}"] = (o + off, w)
    return out


def con_words(m, contact_forces=False):
    """Words per contact of the contact table (info["con_words"]): 12 with the forces (the forest engine's table, or
    the G1 engine's with contact_forces=True: g1_engine.contact_forces), else 8."""
    from nablaengine.engine_common import contact_forces as _cf
    if isinstance(contact_forces, _cf.Spec):
        return int(contact_forces.con_words)
    if engines.is_forest(m):
        from nablaengine._optional import FOREST, load
        fstep = load("nablaengine.forest_engine", FOREST, "step")
        return int(fstep.CON_WORDS)
    if contact_forces:
        return int(_cf.CON_WORDS)
    return 8


def contact_spec(m, contact_forces=False, foot_wrench=None, contact_frame=False, terrain=None, foot_normal=False):
    """The G1 engine's contact-force options (g1_engine.contact_forces.Spec; None: the build without them) of init()'s
    contact_forces ("last" / True, "substeps"), foot_wrench (True: the G1's ankle-roll links, or body names / ids) and
    contact_frame; terrain: the build's TerrainConfig; foot_normal: the foot contacts' foot and toe-weight words
    (Spec.foot_split; the forest engine with foot_offset). The forest engine's table always has the forces: there the
    plain opt-in (True / "last" without foot_wrench / contact_frame) gives None, the default build byte for byte, and
    the other options a Spec for forest_engine.contact_forces."""
    from nablaengine.engine_common import contact_forces as _cf
    if isinstance(contact_forces, _cf.Spec):
        return contact_forces
    if engines.is_forest(m):
        if (contact_forces in (False, None, True, "last") and foot_wrench in (None, False) and not contact_frame
                and not foot_normal and not (terrain is not None and contact_forces in (True, "last"))):
            return None
        spec = _cf.as_spec(contact_forces, foot_wrench, contact_frame, terrain is not None, m, bool(foot_normal),
                           bool(foot_normal) and bool(getattr(terrain, "terrain_sand", False)))
        from nablaengine._optional import FOREST, load
        load("nablaengine.forest_engine.queries", FOREST, "contact_forces").check(m, spec)
        return spec
    return _cf.as_spec(contact_forces, foot_wrench, contact_frame, terrain is not None, m, bool(foot_normal))


def contact_info(m, spec):
    """info["contact_forces"]: None, or dict(mode, feet (body ids), foot_bodies (names), frame, terrain, con_layout;
    foot_split: True with foot_normal)."""
    if spec is None:
        return None
    out = dict(mode=spec.mode, feet=list(spec.feet),
               foot_bodies=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.feet],
               frame=spec.frame, terrain=spec.terrain, con_layout={k: list(v) for k, v in spec.layout().items()})
    if spec.foot_split:
        out["foot_split"] = True
    if spec.foot_sand:
        out["foot_sand"] = True
    return out


def con_width(info, substeps):
    """Words per world of forward / step's contact output (contacts=True) for `substeps` substeps."""
    cf, mc, cw = info.get("contact_forces"), int(info["maxcon"]), int(info.get("con_words", 8))
    if not cf:
        return mc * cw
    nf = len(cf["feet"])
    return (int(substeps) if cf["mode"] == "substeps" else 1) * mc * cw + (int(substeps) * nf * 6 + nf if nf else 0)


def capacity(m, terrain=None, max_contacts=None, max_rows=None):
    """A build's capacities per world: (max_contacts, max_rows) as the engine generators take them (None: their
    defaults; a terrain build's TerrainConfig.maxcon when max_contacts is None) and the resulting (contacts, rows).
    Raises ValueError where they do not fit the model's engine (step.check_capacity: G1 class 64 contacts, forest
    engine 255; both 1023 rows) or contradict TerrainConfig.maxcon."""
    E = engines.modules(m)
    tmc = terrain.maxcon if terrain is not None and terrain.maxcon else None
    if tmc is not None and max_contacts is not None and int(max_contacts) != int(tmc):
        raise ValueError(f"max_contacts={max_contacts} but the terrain configuration's maxcon={tmc}")
    mc_in = int(max_contacts) if max_contacts is not None else tmc
    mr_in = int(max_rows) if max_rows is not None else None
    if E.forest:
        E.step.check_capacity(m, mc_in, mr_in)
        mc = mc_in or E.step.maxcon(m)
        out = mc_in, mr_in, mc, E.step.nefc(mc, m, mr_in)
    else:
        E.step.check_capacity(m, mc_in, mr_in, None)
        out = mc_in, mr_in, mc_in or E.step.maxcon(m), E.step.nefc(mr_in)
    _warn_rows(m, *out)
    return out


def _warn_rows(m, mc_in, mr_in, mc, nefc):
    from nablaengine.forest_engine import step as fstep
    if mc_in is None and mr_in is None and engines.is_g1_class(m):
        return
    need = fstep.rows_needed(mc, m)
    if nefc < need:
        import warnings
        reserve = fstep.rows_needed(0, m)
        per = (need - reserve) // mc
        warnings.warn(f"constraint rows {nefc} < {need} that {mc} contacts can take ({per} per contact, {reserve} for "
                      f"the dofs): with the dof rows all in use the rows fill at {max(0, nefc - reserve) // per} "
                      "contacts and the rows beyond are dropped (their forces lost; diagnostics: row overflow). "
                      + (f"Raise max_rows to {need} or lower max_contacts" if need <= fstep.MAX_ROWS_BIG else
                         f"The rows stop at {fstep.MAX_ROWS_BIG}: max_contacts <= {(fstep.MAX_ROWS_BIG - reserve) // per} "
                         "keeps every contact's rows"), RuntimeWarning, stacklevel=3)


def library_sources(m, foot_pairs, forward_unit=False, target=None, terrain=None, com_body=None, params=None,
                    max_contacts=None, max_rows=None, motor=None, contact_forces=False, bam=None, surrogate=False,
                    contact_grad=False, noslip_pairs=None, capacity_diag=False):
    """({file name: CUDA source} of the library's translation units, the packed constants, the per-unit -D options).
    forward_unit: the forward and kinematics kernels in a unit of their own, FWD_UNIT.cu (the text of FWD_VARIANT's unit,
    built with other architecture flags: cuda.arch_flags('forward')), every adjoint variant's unit without them. target:
    the build target (default cuda.arch()), whose forward-unit -D options (cuda.unit_defines: the register caps on
    sm_90) the unit with the forward kernels gets. terrain: a nablaengine.terrain.TerrainConfig (a terrain build: every
    unit gets <unit>_set_terrain; the PyTorch interface's library only). com_body: the COM-offset body. params: a
    nablaengine.params.PhysicsParams (per-world parameters in the com rows; none: the text unchanged). max_contacts,
    max_rows: the capacities per world (capacity(); None: the engine's defaults, the text unchanged). motor:
    actuator torque-speed limits (nablaengine.motor.as_motor's argument; None: the text unchanged). contact_forces:
    the contact table with the forces, 12 words per contact (con_words(); the G1 engine's opt-in,
    g1_engine.contact_forces; False: the text unchanged; the forest engine's table always has them). bam: a
    nablaengine.actuators.Bam, the BAM servo model (the tree engine: g1_engine.bam_hooks; the forward entry and the
    FFI handlers dk_step_act / dk_step_fwd_act take the state rows; None: the text unchanged). surrogate: the
    backward-only contact-gradient surrogates (the forest engine: forest_engine.surrogate, surrogate_units; False: the
    text unchanged). contact_grad: the contact output's VJP (the forest engine: forest_engine.contact_vjp, a Spec in
    contact_forces; False: the text unchanged). capacity_diag: the forward's per-world capacity counts in info's words
    4, 5 (the forest engine: forest_engine.capacity_diag, info (B, 6); False: the text unchanged)."""
    from nablaengine.params import as_params
    from nablaengine.engine_common import world_params
    from nablaengine.motor import as_motor
    params, motor = as_params(params), as_motor(motor)
    E = engines.modules(m)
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
    elif ({"object_size", "gravity", "xfrc", "body_inertial", "sole_thickness", "foot_offset", "dof_frictionloss",
           "frictionloss_solref", "frictionloss_solimp", "actuator_kp", "actuator_kv"} & set(params.fields)
          or getattr(params, "invweight0", "model") != "model"):
        bad = [f for f in params.fields if f in ("object_size", "gravity", "xfrc", "body_inertial", "sole_thickness",
                                                 "foot_offset", "dof_frictionloss", "frictionloss_solref",
                                                 "frictionloss_solimp", "actuator_kp", "actuator_kv")]
        bad += [f"invweight0={params.invweight0!r}"] if params.invweight0 != "model" else []
        raise ValueError(f"PhysicsParams {bad}: the forest engine only (this model goes to the G1 engine; route it "
                         "with nablaengine.engines.prefer_forest)")
    adjoint, host, model_hooks, g1_kin, g1_step, g1_tape = E.adjoint, E.host, E.model_hooks, E.kinematics, E.step, E.tape
    ter = None
    cspec = contact_spec(m, contact_forces, terrain=terrain)
    if cspec is not None and cspec.terrain != (terrain is not None):
        raise ValueError("contact_forces: the Spec's terrain flag must match the build")
    if terrain is not None:
        from nablaengine import terrain as _terrain
        if getattr(terrain, "object_velocity", False) and bam is not None:
            raise ValueError("TerrainConfig.object_velocity: not with the BAM servo model")
        if getattr(terrain, "terrain_material", False) and not E.forest:
            raise ValueError("TerrainConfig.terrain_material: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        if getattr(terrain, "terrain_material", False) and bam is not None:
            raise ValueError("TerrainConfig.terrain_material: not with the BAM servo model")
        if getattr(terrain, "terrain_sand", False) and not (E.forest and params and "foot_offset" in params.fields):
            raise ValueError("TerrainConfig.terrain_sand: the forest engine with the foot_offset parameter "
                             "(PhysicsParams((\"foot_offset\", ...)): the sand elements scale its offsets)")
        if getattr(terrain, "object_material", False) and not E.forest:
            raise ValueError("TerrainConfig.object_material: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        if getattr(terrain, "object_material", False) and bam is not None:
            raise ValueError("TerrainConfig.object_material: not with the BAM servo model")
        if getattr(terrain, "object_velocity", False) and not E.forest:
            raise ValueError("TerrainConfig.object_velocity: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        ter = (terrain, _terrain.robot_terrain_geoms(m, foot_pairs, terrain.geoms))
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
                    + (f'  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_tmat, (const void* const*)p + 8, '
                       f'sizeof(const float*));  // (TerrainConfig.terrain_material: the elements\' materials)\n'
                       if getattr(terrain, "terrain_material", False) or getattr(terrain, "terrain_sand", False)
                       else '')
                    + f'  cudaSetDevice(old);\n  return (int)e;\n}}\n'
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
    defines[f"{fp}.cu"] += cuda.unit_defines("forward", target, defines[f"{fp}.cu"],
                                             forest=E.forest)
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
    defines["dk_ffi.cu"] = []
    return units, consts, defines


def _muscle_build(m):
    try:
        from nablaengine.forest_engine.features import muscle
    except ImportError:
        return False
    return muscle.applies(m)


def _act_info(m, bam):
    if bam is None:
        if engines.is_forest(m) and _muscle_build(m):
            return dict(act_words=int(m.na), act_layout="mujoco_act", bam=None)
        return dict(act_words=0, act_layout=None, bam=None)
    from nablaengine._optional import BAM, load
    _bam = load("nablaengine.actuators", BAM, "bam")
    return dict(act_words=_bam.act_words(m.nv), act_layout=_bam.layout(m.nv),
                bam=dict(key=bam.key(), **{k: v for k, v in _bam.servo(bam).items()}))


def _gain_tape_words(m, params):
    if not (params and "actuator_kp" in params.fields):
        return 0
    from nablaengine._optional import FOREST, load as _load
    return _load("nablaengine.forest_engine.params", FOREST, "actuator_gains").tape_words(m, params)


def _iw_tape_words(m, params):
    if not params or not engines.is_forest(m):
        return 0
    from nablaengine._optional import FOREST, load as _load
    return _load("nablaengine.forest_engine.params", FOREST, "body_params").iw_tape_words(m, params)


def _iw_hoist(m, params):
    return _iw_tape_words(m, params) > 0


def _bam_tape_words(m):
    from nablaengine._optional import BAM, load
    _bam = load("nablaengine.actuators", BAM, "bam")
    return _bam.tape_words(m.nv)


def _noslip_pairs(m, foot_pairs, spec):
    if spec is None:
        return None
    from nablaengine._optional import FOREST, load
    return load("nablaengine.forest_engine.features", FOREST, "noslip").resolve_pairs(m, spec)


def build_plan(m, foot_pairs, arch, terrain=None, com_body=None, params=None, max_contacts=None, max_rows=None,
               motor=None, contact_forces=False, bam=None, surrogate=False, contact_grad=False, noslip_pairs=None,
               capacity_diag=False):
    """How init() builds the library for build target arch: dict(units, consts, defines (library_sources), unit_arch
    ({unit: architecture flags} where they are not -arch=<arch>: every unit on sm_120 by default, the forward unit only
    with $DK_SM120_FRONTEND=split; cuda.arch_flags), arch_flags (forward, adjoint), split (the forward / kinematics
    kernels in a unit of their own, FWD_UNIT), forward_unit (the prefix of the forward / kinematics entries),
    forward_defines (the -D options the forward unit gets for the target: cuda.unit_defines)). Also the build plan of
    scripts/identity_gate.py."""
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
    import contextlib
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


def _anchor_words(maxcon):
    """The friction anchors' table in the warm buffer (forest_engine.anchor, DK_ANCHOR): words per world, 0 when off."""
    from nablaengine.forest_engine.features import anchor as _anchor
    return _anchor.words(maxcon) if _anchor.enabled() else 0
