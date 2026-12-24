"""High-level JAX physics object (EnginePhysics) and model verification (check_model), re-exported by jax_ffi."""
import numpy as np

from nablaengine import engines
from nablaengine.model import capability


def check_model(mjm, foot_pairs=None, torso_id=None):
    """Raise ValueError unless the MjModel mjm (with its foot-floor pair indices and torso body id) is a model its
    engine supports (engines.require: nablaengine.model.capability's G1 engine scope or forest scope, UnsupportedModel,
    a ValueError, lists the failing checks; the packed constants below cannot see physics the engine does not model,
    such as joint damping or the integrator) and the model whose constants the library holds (init()): the engine,
    nq / nv / nu, the timestep, the foot pairs (in order), the torso id (the COM-offset body's; -1 for none) and the
    packed physics constants (the engine's adjoint.engine_constants with the library's COM-offset body, compared
    bitwise; the solver iterations are an option of the call, not a constant). Returns the library info."""
    from nablaengine import jax_ffi as _jf
    info = _jf.init()
    fp = info["foot_pairs"] if foot_pairs is None else [int(p) for p in np.asarray(foot_pairs).ravel()]
    if _jf._STATE.get("bam") is not None:
        from nablaengine._optional import BAM, load
        _bam = load("nablaengine.actuators", BAM, "bam")
        mjm = _bam.prepare(mjm, _jf._STATE["bam"])
    E = engines.modules(mjm)
    com = info.get("com_body", capability.COM_BODY)
    if E.name != info.get("engine", engines.G1):
        raise ValueError(f"nablaengine.jax_ffi: the model is one for the {E.name} engine, the library's is for the "
                         f"{info.get('engine')} engine (nablaengine.engines; init(model=, foot_pairs=) builds it for "
                         f"this model)")
    engines.require(mjm, fp, com, "jax_ffi.check_model")
    msg = []
    if (mjm.nq, mjm.nv, mjm.nu) != (info["nq"], info["nv"], info["nu"]):
        msg.append(f"nq / nv / nu {(mjm.nq, mjm.nv, mjm.nu)} != {(info['nq'], info['nv'], info['nu'])}")
    if float(mjm.opt.timestep) != info["timestep"]:
        msg.append(f"timestep {mjm.opt.timestep} != {info['timestep']}")
    if fp != info["foot_pairs"]:
        msg.append(f"foot pairs {fp} != {info['foot_pairs']}")
    if torso_id is not None and int(torso_id) != info["torso_id"]:
        msg.append(f"torso id {int(torso_id)} != {info['torso_id']}")
    if not msg:
        try:
            tcfg = _jf._STATE.get("terrain_cfg")
            if tcfg is not None:
                from nablaengine import terrain as _T
                ter = (tcfg, _T.robot_terrain_geoms(mjm, fp, tcfg.geoms))
            else:
                ter = None
            dt = _jf.real_dtype()
            if dt == np.float64:
                from nablaengine.forest_engine.features import fp64 as _fp64
                with _fp64.wide_numpy():
                    consts, lays, sizes = (E.adjoint.engine_constants(mjm, fp, com, **({"terrain": ter} if ter else {}))
                                           if E.forest else E.adjoint.engine_constants(mjm, fp, ter, com))
            else:
                consts, lays, sizes = (E.adjoint.engine_constants(mjm, fp, com, **({"terrain": ter} if ter else {}))
                                       if E.forest else E.adjoint.engine_constants(mjm, fp, ter, com))
        except AssertionError as e:
            raise ValueError(f"nablaengine.jax_ffi: the {E.name} engine's constant packing rejects the model "
                             f"({e!r})") from None
        mine = _jf._STATE["consts"]
        uview = np.uint64 if dt == np.float64 else np.uint32
        consts_dt = np.ascontiguousarray(consts, dt)
        mine_dt = np.ascontiguousarray(mine, dt)
        if len(consts_dt) != len(mine_dt):
            msg.append(f"{len(consts_dt)} packed constants != {len(mine_dt)}")
        elif not np.array_equal(consts_dt.view(uview), mine_dt.view(uview)):
            names, at = [], 0
            for sym, kind, count, width in lays:
                n = (sizes[count] if isinstance(count, str) else int(count)) * width * (2 if kind == "u" else 1)
                if not np.array_equal(consts_dt[at:at + n].view(uview), mine_dt[at:at + n].view(uview)):
                    names.append(sym)
                at += n
            msg.append(f"packed constants differ ({', '.join(names) or 'layout'})")
    if msg:
        raise ValueError("nablaengine.jax_ffi: the model differs from the library's (the fixtures' unless "
                         "init(model=...)): " + "; ".join(msg) + ". Use the same mjlab model, or EnginePhysics(..., "
                         "use_model=True) / init(model=, foot_pairs=) to build the library for this one")
    return info


class EnginePhysics:
    """A batched physics object for a model: EnginePhysics(mjm, nworld, foot_pairs, torso_id, ...) with .step(qpos,
    qvel, warm, ctrl, friction, com), .stats() (the last forward call's high-water marks: nacon, naconmax, nefc_max,
    njmax), .nconmax / .njmax (the engine's per-world contact and constraint-row capacities) and .diagnostics() (the
    cumulative counters). nworld is the batch size stats() reports (the library serves any B); iterations default to
    mjm.opt.iterations; clamp_kv, normal, clamp_soft, grad_decay and kinematics as make_step's (grad_decay: the
    physics-only form of the gradient decay, see docs/api.md; kinematics=True: .step also returns the output
    state's qpos_n, xpos, xquat, cvel, subtree_com). The model constants come from the fixtures (init()), and mjm (with
    foot_pairs and torso_id) must then be the same model (check_model, else ValueError), unless use_model=True: then
    from mjm, for either engine (nablaengine.engines: the G1 engine or the forest engine, info["engine"]; torso_id is
    the COM-offset body's id, -1 for none, the forest engine's default). Either way a model its engine does not
    support raises nablaengine.model.capability.UnsupportedModel (a ValueError) before anything runs. Other keyword options (those of a MuJoCo Warp based physics object, such as
    graph modes, capacities or a warm-started recompute) are accepted and ignored: the engine has none of them, and
    its tape replaces the recompute. params: per-world physics parameters (nablaengine.params.PhysicsParams or field
    names, e.g. ("foot_solref", "foot_solimp", "dof_damping")): .step then takes them as rand=, a (B, width) array
    (.pack_rand(**values); .rand_layout(): {field: (offset, width)}), and com stays (B, com_words - param_words): (B, 3)
    without engine extras (info["com_layout"]). max_contacts, max_rows:
    the engine's contact and constraint-row capacity per world (init(); MuJoCo Warp's nconmax / njmax options are
    still ignored: their meaning differs between versions). actuator: an actuator model (init(); nablaengine.actuators,
    e.g. "unitree_g1", or "bam": then .step(qpos, qvel, warm, ctrl, friction, com, act) -> (qpos', qvel', warm',
    act'), .initial_act(); None: off); motor_limits: its permanent alias. contact_forces, foot_wrench, contact_frame: the
    contact output's options (init()); contacts=True: .step also returns the contact output after warm' (make_step;
    contact_table() decodes it).
    cone_mu, impulse_clip: the backward's contact-gradient surrogates (backward(); either set builds the library with
    init(contact_surrogate=True), the forest engine only)."""

    def __init__(self, mjm=None, nworld=None, foot_pairs=None, torso_id=None, *, iterations=None, substeps=None,
                 clamp_kv=None, normal=None, clamp_soft=None, grad_decay=None, kinematics=False,
                 use_model=False, params=None, max_contacts=None, max_rows=None, motor_limits=None,
                 contact_forces=False, actuator=None, cone_mu=0.0, impulse_clip=None, foot_wrench=None,
                 contact_frame=False, contacts=False, **_ignored):
        from nablaengine import jax_ffi as _jf
        from nablaengine.params import as_params
        substeps = _jf.SUBSTEPS if substeps is None else substeps
        clamp_kv = _jf.CLAMP_KV if clamp_kv is None else clamp_kv
        normal = _jf.NORMAL if normal is None else normal
        grad_decay = _jf.GRAD_DECAY if grad_decay is None else grad_decay
        self.params = as_params(params)
        kw = {"params": self.params} if self.params else {}
        kw.update({k: v for k, v in (("max_contacts", max_contacts), ("max_rows", max_rows),
                                     ("motor_limits", motor_limits), ("actuator", actuator)) if v is not None})
        if contact_forces:
            kw["contact_forces"] = contact_forces
        if foot_wrench not in (None, False):
            kw["foot_wrench"] = foot_wrench
        if contact_frame:
            kw["contact_frame"] = True
        if _jf._sur(cone_mu, impulse_clip) is not None:
            kw["contact_surrogate"] = True
        if use_model:
            self.info = _jf.init(model=mjm, foot_pairs=foot_pairs, **kw)
            if torso_id is not None:
                check_model(mjm, foot_pairs, torso_id)
        else:
            self.info = _jf.init(**kw)
            if mjm is not None:
                check_model(mjm, foot_pairs, torso_id)
        self.nworld = None if nworld is None else int(nworld)
        self.nconmax, self.njmax = int(self.info["maxcon"]), int(self.info["nefc"])
        self.iterations = int(iterations if iterations is not None else (mjm.opt.iterations if mjm is not None else _jf.ITERATIONS))
        self.options = dict(iterations=self.iterations, substeps=int(substeps), clamp_kv=int(clamp_kv),
                            normal=int(normal), clamp_soft=_jf._soft(clamp_kv, clamp_soft),
                            grad_decay=float(np.float32(grad_decay)), kinematics=bool(kinematics),
                            cone_mu=float(np.float32(cone_mu or 0.0)),
                            impulse_clip=None if impulse_clip is None else float(np.float32(impulse_clip)))
        self.step = _jf.make_step(self.iterations, int(substeps), int(clamp_kv), int(normal), clamp_soft, grad_decay,
                                  kinematics, cone_mu=cone_mu, impulse_clip=impulse_clip,
                                  **({"contacts": True} if contacts else {}))
        if self.params:
            import jax.numpy as jnp
            inner = self.step

            def step(qpos, qvel, warm, ctrl, friction, com, rand):
                return inner(qpos, qvel, warm, ctrl, friction, jnp.concatenate([com, rand], axis=-1))
            self.step = step

    def initial_act(self, batch=None, vin0=None, drop=0.0):
        """A BAM or muscle build's initial actuator state rows (B, info["act_words"]): for BAM, zero torques, supply
        vin0 (default the servo model's nominal voltage), drop gain drop (actuators.bam.initial_state); for MuJoCo
        muscles (act_layout == "mujoco_act"), zero activations."""
        from nablaengine import jax_ffi as _jf
        if not self.info.get("act_words"):
            raise ValueError("nablaengine.jax_ffi.EnginePhysics: this build has no actuator state (actuator='bam' or muscles)")
        B = int(batch if batch is not None else self.nworld)
        if self.info.get("bam") is None:
            return np.zeros((B, int(self.info["act_words"])), dtype=_jf.real_dtype())
        from nablaengine._optional import BAM, load
        _bam = load("nablaengine.actuators", BAM, "bam")
        return _bam.initial_state(self.info["nv"], B, self.info["bam"]["vin_nom"] if vin0 is None else vin0, drop)

    def rand_layout(self):
        """{field: (offset, width)} of .step's rand rows (per-world parameters)."""
        return self.params.layout(int(self.info["nv"]))

    def pack_rand(self, **values):
        """.step's rand (B, width) float32 from per-field arrays (nablaengine.params.PhysicsParams.pack)."""
        return self.params.pack(int(self.info["nv"]), **values)

    def stats(self):
        """High-water marks of the last forward call with this batch size (host sync; call outside jit), with MuJoCo
        Warp's names: nacon (contacts of the last substep, summed over the worlds), naconmax (nconmax x worlds),
        nefc_max (constraint rows of the most loaded world), njmax. A read: nothing is reset."""
        from nablaengine import jax_ffi as _jf
        r = _jf.last_forward(self.nworld)
        nw = self.nworld if self.nworld is not None else r["worlds"]
        return {"nacon": r["contacts"], "naconmax": self.nconmax * nw, "nefc_max": r["rows_max"], "njmax": self.njmax}

    def diagnostics(self, reset=True):
        """The cumulative diagnostic counters since the last reset (read_diagnostics; host sync, call outside jit)."""
        from nablaengine import jax_ffi as _jf
        return _jf.read_diagnostics(reset)
