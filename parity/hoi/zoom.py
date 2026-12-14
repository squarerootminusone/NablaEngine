"""Where the engine and MuJoCo C part: the rare states, and a close look at a few of them, forward and backward.

For every state on MuJoCo's trajectory of a scene (rounded to float32), one substep in both simulators. Per state:
the relative velocity difference (as validate's one-step gate), MuJoCo against itself with 1e-7 noise, MuJoCo on the
engine's contacts (splits contacts from solve), and what the state looks like to the solver: contacts by kind, the
deepest penetration, the largest contact force, MuJoCo's iteration count, and the spectrum of the solver's Hessian
H = M + J' D J relative to the mass matrix M (generalised eigenvalues 1 + stiffness / inertia per direction).

Then for the --zoom worst states and the median state: the contacts with both simulators' normal forces, the force of
every MuJoCo contact at the engine's acceleration, the velocity difference by joint, the acceleration difference by
Hessian direction, MuJoCo's solver trace, images, and the one-substep Jacobians d qvel1 / d ctrl and d qvel1 / d qvel
from the engine's adjoint and from central differences of a converged MuJoCo.

  python -m hoi.zoom --scene s5_grab_phone --out ../out/zoom [--zoom 3]
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .contacts_check import inject, mj_contacts
from .validate import pair_names, rel

QUAD = int(mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
CONE = int(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE)


def kinds(m, sc):
    """Per pair: object-robot, object-world, robot-robot or robot-world (the grouping of contacts_check --attribute)."""
    ob = {b for b in range(m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) in sc.obj_bodies}
    side = lambda g: "object" if int(m.geom_bodyid[g]) in ob else ("world" if int(m.geom_bodyid[g]) == 0 else "robot")
    return ["-".join(sorted((side(m.pair_geom1[p]), side(m.pair_geom2[p])))) for p in range(m.npair)]


def full_M(m, d):
    M = np.zeros((m.nv, m.nv))
    e, col = np.zeros(m.nv), np.zeros(m.nv)
    for j in range(m.nv):
        e[:] = 0
        e[j] = 1
        mujoco.mj_mulM(m, d, col, e)
        M[:, j] = col
    return 0.5 * (M + M.T)


def dense_J(m, d):
    if d.nefc == 0:
        return np.zeros((0, m.nv))
    try:
        sparse = bool(mujoco.mj_isSparse(m))
    except AttributeError:
        sparse = len(d.efc_J) != d.nefc * m.nv
    if sparse:
        J = np.zeros((d.nefc, m.nv))
        for r in range(d.nefc):
            a, n = int(d.efc_J_rowadr[r]), int(d.efc_J_rownnz[r])
            J[r, d.efc_J_colind[a:a + n]] = d.efc_J[a:a + n]
        return J
    return np.asarray(d.efc_J[:d.nefc * m.nv]).reshape(d.nefc, m.nv)


def hessian(m, d):
    """After a solve: M, the solver's Hessian H = M + J' D J over the active rows (cone rows approximated by their D),
    and the generalised eigenpairs of (H, M) as (lam, V) with V M-orthonormal."""
    M = full_M(m, d)
    J = dense_J(m, d)
    st = np.asarray(d.efc_state[:d.nefc])
    act = (st == QUAD) | (st == CONE)
    D = np.asarray(d.efc_D[:d.nefc]) * act
    H = M + (J.T * D) @ J
    L = np.linalg.cholesky(M)
    Li = np.linalg.inv(L)
    lam, Y = np.linalg.eigh(Li @ H @ Li.T)
    V = Li.T @ Y
    return M, H, lam, V


def nl(x):
    """nested list with None for nan"""
    return [[None if not np.isfinite(y) else float(y) for y in row] for row in np.asarray(x)]


def set_state(m, d, q, v, w, u):
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q, v, w, u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--population", type=int, default=0, help="states to describe (0: all)")
    a = ap.parse_args()
    from .engine import Engine
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    names = pair_names(m)
    pk = kinds(m, sc)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1).astype(np.float32)
    tw = np.stack(np.meshgrid(np.arange(T), np.arange(B), indexing="ij"), -1).reshape(T * B, 2)   # (control step, world)
    if a.population and a.population < len(q):
        keep = np.sort(np.random.default_rng(0).choice(len(q), a.population, replace=False))
        q, v, w, u, tw = q[keep], v[keep], w[keep], u[keep], tw[keep]
    N = len(q)
    q64, v64, w64, u64 = [x.astype(np.float64) for x in (q, v, w, u)]

    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"), variants=[(1, 0)])
    _, vE, c = eng.contacts(q, v, w, u)
    maxc = c["pair"].shape[1]
    E = dict(pair=np.where(c["valid"], c["pair"], -1), dist=c["dist"].astype(np.float64), pos=c["pos"].astype(np.float64),
             normal=c["normal"].astype(np.float64), fn=c["force_normal"].astype(np.float64))
    C = mj_contacts(m, q, v, w, u, maxc)
    rng = np.random.default_rng(0)
    Cn = mj_contacts(m, mjc.jitter(rng, q64), mjc.jitter(rng, v64), w, u, maxc)
    from .contacts_check import mj_injected
    vI = mj_injected(m, q64, v64, w64, u64, E)
    err = rel(vE, C["qvel"])
    floor = rel(Cn["qvel"], C["qvel"])
    contact_part = rel(vI, C["qvel"])
    solve_part = rel(vE, vI)
    cnt = lambda P: np.stack([(P == p).sum(1) for p in range(m.npair)], 1)
    nC, nE = cnt(C["pair"]), cnt(E["pair"])
    count_differs = (nC != nE).any(1)
    mt = mjc.tight(m)
    dt_ = mujoco.MjData(mt)
    vT = np.zeros_like(vE)
    for i in range(N):
        set_state(mt, dt_, q64[i], v64[i], w64[i], u64[i])
        mujoco.mj_step(mt, dt_)
        vT[i] = dt_.qvel
    conv_vs_default = rel(vT, C["qvel"])      # MuJoCo's own default answer against its converged one
    eng_vs_conv = rel(vE, vT)                 # the engine against converged MuJoCo

    # what each state looks like to MuJoCo's solver
    d = mujoco.MjData(m)
    feat = {k: np.zeros(N) for k in ("ncon", "robot_robot", "object_robot", "object_world", "nefc", "niter", "depth_max",
                                     "force_max", "lam_max", "lam_min", "cond", "speed", "stopped_early",
                                     "final_gradient")}
    for i in range(N):
        set_state(m, d, q64[i], v64[i], w64[i], u64[i])
        mujoco.mj_forward(m, d)
        feat["ncon"][i], feat["nefc"][i], feat["niter"][i] = d.ncon, d.nefc, int(d.solver_niter[0])
        nit = int(d.solver_niter[0])
        if nit:
            last = d.solver[nit - 1]
            feat["stopped_early"][i] = float(nit < m.opt.iterations and last.gradient > m.opt.tolerance
                                             and last.improvement > m.opt.tolerance)
            feat["final_gradient"][i] = float(last.gradient)
        for k in range(d.ncon):
            p = int(C["pair"][i, k]) if k < maxc else -1
            kd = pk[p] if p >= 0 else ""
            if kd.replace("-", "_") in feat:
                feat[kd.replace("-", "_")][i] += 1
        feat["depth_max"][i] = max([-d.contact[k].dist for k in range(d.ncon)], default=0.0)
        feat["force_max"][i] = float(np.abs(d.efc_force[:d.nefc]).max()) if d.nefc else 0.0
        feat["speed"][i] = float(np.abs(v64[i]).max())
        if d.nefc:
            _, _, lam, _ = hessian(m, d)
            feat["lam_max"][i], feat["lam_min"][i] = lam.max(), lam.min()
            feat["cond"][i] = lam.max() / lam.min()
        else:
            feat["lam_max"][i] = feat["lam_min"][i] = feat["cond"][i] = 1.0

    # the states to look at closely: the worst one against MuJoCo's default answer, the worst ones against converged
    # MuJoCo with equal contacts (the engine's own solve), the one where the contacts matter most, the median one
    picks, seen = [], set()

    def add(label, i):
        if i is not None and int(i) not in seen:
            picks.append((label, int(i)))
            seen.add(int(i))

    add("worst against MuJoCo", int(np.nanargmax(err)))
    ok = ~count_differs & np.isfinite(contact_part)
    for r, i in enumerate([int(i) for i in np.argsort(-np.where(ok, eng_vs_conv, -1))[:a.zoom]]):
        add("worst against converged MuJoCo" + ("" if r == 0 else f" ({r + 1})"), i)
    add("contacts matter most", int(np.nanargmax(np.where(np.isfinite(contact_part), contact_part, -1))))
    add("median", int(np.argsort(err)[len(err) // 2]))
    jn = []
    for j in range(m.njnt):
        nd = 6 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 3 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
        jn += [nm + (f"[{k}]" if nd > 1 else "") for k in range(nd)]
    an = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, k) or f"act{k}" for k in range(m.nu)]

    # backward: the engine's adjoint for the picked states (one substep), all nv output directions
    import jax
    jnp = eng.jnp
    idx = np.array([i for _, i in picks])
    K = len(idx)
    f32 = lambda x: jnp.asarray(np.asarray(x, np.float32))
    fr, com = jnp.ones((K,), jnp.float32), jnp.zeros((K, eng.cw), jnp.float32)

    def fstep(qq, vv, uu):
        return eng.ffi.step(qq, vv, f32(w[idx]), uu, fr, com, substeps=1, iterations=int(m.opt.iterations), clamp_kv=1,
                            normal=0)[1]

    _, pull = jax.vjp(fstep, f32(q[idx]), f32(v[idx]), f32(u[idx]))
    JEu = np.zeros((K, m.nv, m.nu))
    JEv = np.zeros((K, m.nv, m.nv))
    for r in range(m.nv):
        g = np.zeros((K, m.nv), np.float32)
        g[:, r] = 1
        _, bv, bu = pull(f32(g))
        JEu[:, r, :], JEv[:, r, :] = np.asarray(bu, np.float64), np.asarray(bv, np.float64)

    look = mjc.pair_lookup(m)

    def v1_and_set(qq, vv, uu, ww):
        set_state(mt, dt_, qq, vv, ww, uu)
        mujoco.mj_step(mt, dt_)
        s = sorted((int(dt_.contact[k].geom[0]), int(dt_.contact[k].geom[1])) for k in range(dt_.ncon))
        return dt_.qvel.copy(), s

    def fd_jac(i, which, eps=1e-6):
        n = m.nu if which == "u" else m.nv
        J = np.full((m.nv, n), np.nan)
        v0, s0 = v1_and_set(q64[i], v64[i], u64[i], w64[i])
        for k in range(n):
            def at(h):
                qq, vv, uu = q64[i], v64[i].copy(), u64[i].copy()
                (uu if which == "u" else vv)[k] += h
                return v1_and_set(qq, vv, uu, w64[i])
            (vp, sp), (vm, sm) = at(eps), at(-eps)
            (vp3, _), (vm3, _) = at(eps / 3), at(-eps / 3)
            g, g3 = (vp - vm) / (2 * eps), (vp3 - vm3) / (2 * eps / 3)
            # a kink (a control at its range limit, a force at its clamp) makes the one-sided differences disagree:
            # there is no derivative, and the central difference is the average of the two sides
            kink = np.abs((vp - v0) - (v0 - vm)).max() / eps > 0.02 * max(np.abs(g).max(), 0.05)
            if sp == s0 and sm == s0 and not kink and np.abs(g - g3).max() <= 0.01 * max(np.abs(g).max(), 1e-6):
                J[:, k] = g
        return J

    zoom = []
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    for z, (label, i) in enumerate(picks):
        set_state(m, d, q64[i], v64[i], w64[i], u64[i])
        mujoco.mj_forward(m, d)
        M, H, lam, V = hessian(m, d)
        qaccC = d.qacc.copy()
        try:
            trace = [dict(improvement=float(d.solver[k].improvement), gradient=float(d.solver[k].gradient),
                          lineslope=float(d.solver[k].lineslope), nactive=int(d.solver[k].nactive),
                          nchange=int(d.solver[k].nchange), neval=int(d.solver[k].neval), nupdate=int(d.solver[k].nupdate))
                     for k in range(int(d.solver_niter[0]))]
        except Exception:
            trace = []
        contacts = []
        wv = np.zeros(6)
        for k in range(d.ncon):
            cc = d.contact[k]
            mujoco.mj_contactForce(m, d, k, wv)
            p = mjc.pair_lookup(m).get((int(cc.geom[0]), int(cc.geom[1])), -1)
            contacts.append(dict(pair=names[p] if p >= 0 else "?", kind=pk[p] if p >= 0 else "?", dist=float(cc.dist),
                                 pos=[float(x) for x in cc.pos], normal=[float(x) for x in cc.frame[:3]],
                                 force_mujoco=float(wv[0]), friction_mujoco=float(np.linalg.norm(wv[1:3])), efc=int(cc.efc_address)))
        # the engine's contacts and normal forces, matched to MuJoCo's by pair and nearest position
        free = {}
        for k in np.nonzero(E["pair"][i] >= 0)[0]:
            free.setdefault(int(E["pair"][i, k]), []).append(int(k))
        for cd in contacts:
            p = names.index(cd["pair"]) if cd["pair"] in names else -1
            if free.get(p):
                j = min(free[p], key=lambda j: np.linalg.norm(E["pos"][i, j] - np.array(cd["pos"])))
                free[p].remove(j)
                cd["force_engine"] = float(E["fn"][i, j])
                cd["dist_engine"] = float(E["dist"][i, j])
        # every MuJoCo constraint's force at the engine's acceleration and at MuJoCo's own, both taken from the
        # velocity change of the substep (so the integrator's own terms cancel), on MuJoCo's constraints in double
        def forces_at(vnext):
            jar = np.zeros(d.nefc)
            mujoco.mj_mulJacVec(m, d, jar, (vnext - v64[i]) / m.opt.timestep)
            jar -= d.efc_aref
            mujoco.mj_constraintUpdate(m, d, jar, np.zeros(1), 0)
            return d.efc_force[:d.nefc].copy()

        if d.nefc:
            fAtC, fAtE = forces_at(C["qvel"][i]), forces_at(vE[i])
            for kk, cd in enumerate(contacts):
                if cd["efc"] >= 0:
                    dim = int(d.contact[kk].dim)
                    nr = dim if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else max(1, 2 * (dim - 1))
                    sl = slice(cd["efc"], cd["efc"] + nr)
                    cd["rows_force_mujoco"] = fAtC[sl].tolist()
                    cd["rows_force_engine_acc"] = fAtE[sl].tolist()
                    cd["row_force_diff"] = float(np.linalg.norm(fAtE[sl] - fAtC[sl]))
        # the acceleration difference by Hessian direction (M-orthonormal: coefficients are in sqrt(M) units)
        dq = (vE[i] - C["qvel"][i]) / m.opt.timestep
        coef = V.T @ M @ dq
        # converged MuJoCo: how far is its own default answer
        JCu, JCv = fd_jac(i, "u"), fd_jac(i, "v")
        k = list(idx).index(i)
        # images: the state with MuJoCo's contacts; marker size and colour by the force difference at the engine's accel
        mujoco.mj_forward(m, d)   # back to MuJoCo's own forces for the picture
        imgs = []
        try:
            r = mujoco.Renderer(m, height=360, width=480)
            opt = mujoco.MjvOption()
            opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            fmax = max([abs(cd["force_mujoco"]) for cd in contacts] + [1e-6])
            m.vis.map.force = 0.05 / fmax      # the largest contact force drawn 5 cm long
            m.vis.scale.forcewidth = 0.03
            # centre on the contact whose force changes most (hand and object first), frame its neighbours
            if contacts:
                cand = [cd for cd in contacts if "world" not in cd["kind"]] or contacts
                top_c = max(cand, key=lambda cd: cd.get("row_force_diff", 0.0))
                lookat = np.array(top_c["pos"])
                near = np.array([cd["pos"] for cd in contacts if np.linalg.norm(np.array(cd["pos"]) - lookat) < 0.08])
                span = max(float(np.ptp(near, 0).max()) if len(near) > 1 else 0.0, 0.04)
            else:
                lookat, span = d.xpos[1].copy(), 0.05
            body = 0.25 if m.nv < 40 else 1.4   # a wide view: the hand, or the whole G1
            for vn, az, el, dist in (("context", 135, -20, body), ("three-quarter", 135, -25, 0.12 + 2.2 * span),
                                     ("side", 45, -15, 0.12 + 2.2 * span), ("top", 90, -80, 0.12 + 2.2 * span)):
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
                r.update_scene(d, cam, opt)
                diffs = [cd.get("row_force_diff", 0.0) for cd in contacts]
                top = max(diffs + [1e-12])
                for cd, df in zip(contacts, diffs):
                    if r.scene.ngeom >= r.scene.maxgeom:
                        break
                    g = r.scene.geoms[r.scene.ngeom]
                    s = 0.002 + 0.006 * df / top
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([s, s, s]), np.array(cd["pos"]),
                                        np.eye(3).flatten(), np.array([0.9, 0.2 + 0.6 * (1 - df / top), 0.1, 0.85], np.float32))
                    r.scene.ngeom += 1
                fn = f"img/{a.scene}_{z}_{vn}.png"
                from PIL import Image
                Image.fromarray(r.render()).save(out / fn)
                imgs.append(dict(view=vn, file=fn))
            r.close()
        except Exception as ex:   # rendering is optional
            imgs.append(dict(error=str(ex)))
        zoom.append(dict(label=label, index=int(i), step=int(tw[i, 0]), world=int(tw[i, 1]), err=float(err[i]),
                         floor=float(floor[i]), contact_part=float(contact_part[i]), solve_part=float(solve_part[i]),
                         count_differs=bool(count_differs[i]), niter=int(d.solver_niter[0]),
                         converged_vs_default=float(conv_vs_default[i]),
                         engine_vs_converged=float(eng_vs_conv[i]), dv_converged=(vT[i] - C["qvel"][i]).tolist(),
                         lam=lam.tolist(), coef=coef.tolist(), contacts=contacts, trace=trace,
                         dv=(vE[i] - C["qvel"][i]).tolist(), dv_contacts=(vI[i] - C["qvel"][i]).tolist(),
                         dv_floor=(Cn["qvel"][i] - C["qvel"][i]).tolist(), dvel=(C["qvel"][i] - v64[i]).tolist(),
                         J_engine_u=JEu[k].tolist(), J_mujoco_u=nl(JCu),
                         J_engine_v=JEv[k].tolist(), J_mujoco_v=nl(JCv), images=imgs))
        print(f"zoom {label}: state {i} err {err[i]:.2e} floor {floor[i]:.2e} contacts {contact_part[i]:.2e} "
              f"solve {solve_part[i]:.2e} converged-vs-default {conv_vs_default[i]:.2e} engine-vs-converged "
              f"{eng_vs_conv[i]:.2e} cond {feat['cond'][i]:.2e}", flush=True)

    res = dict(scene=a.scene, what=sc.what, pairs=names, pair_kinds=pk, nv=m.nv, nu=m.nu, timestep=m.opt.timestep,
               joints=jn, actuators=an, states=N, steps=T, worlds=B, err=err.tolist(), floor=floor.tolist(),
               contact_part=contact_part.tolist(), solve_part=solve_part.tolist(),
               conv_vs_default=conv_vs_default.tolist(), eng_vs_conv=eng_vs_conv.tolist(),
               tolerance=float(m.opt.tolerance), iterations=int(m.opt.iterations),
               count_differs=count_differs.tolist(), step_world=tw.tolist(),
               features={k: x.tolist() for k, x in feat.items()}, zoom=zoom)
    (out / f"{a.scene}.zoom.json").write_text(json.dumps(res))
    print("wrote", out / f"{a.scene}.zoom.json")


if __name__ == "__main__":
    main()
