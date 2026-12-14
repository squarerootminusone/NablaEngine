"""Heightfield probe (step 27, before the harness takes heightfields): step 4's free-pelvis G1 falls onto a heightfield
of smooth bumps, MuJoCo C against the engine's terrain build.

MuJoCo C gets the heightfield as a geom (4 x 4 m, heights 1 to 4 cm above the floor everywhere, so the floor plane never
shows through), with an explicit pair against every robot geom that has a floor pair, copying that pair's parameters.
The engine gets the scene without it and the heightfield through its terrain build (nablaengine.terrain:
TerrainConfig(geoms=<the robot's spheres, capsules and boxes>, mode=...), set_terrain(Terrain.from_model)), whose contacts take the robot geom's floor
pair's parameters. The object has no heightfield pair in either (the engine's terrain meets robot geoms only), so a
dropped object falls through the bumps to the floor in both. Compared on MuJoCo C's own states: one-step velocity
(relative), and contact counts against the heightfield.

  python -m hoi.hfprobe --mode native --worlds 16 --out ../out/hfprobe"""
import argparse
import json
import os
import re
from pathlib import Path

import mujoco
import numpy as np

from hoi import mjc, scenes
from hoi.engine import engine_model, fp64

N, SIZE, ZLO, ZHI = 64, 2.0, 0.01, 0.04


def heights(seed=27):
    """(N, N) heights in [ZLO, ZHI]: a few smooth Gaussian bumps."""
    r = np.random.default_rng(seed)
    x = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(x, x)
    h = np.zeros_like(X)
    for _ in range(12):
        cx, cy, s = r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(0.1, 0.3)
        h += r.uniform(0.3, 1.0) * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s * s))
    h = (h - h.min()) / (h.max() - h.min())
    return ZLO + (ZHI - ZLO) * h


def with_hfield(xml, centre, prim):
    """The scene's MJCF with the heightfield geom "hf" (centred at centre, xy) and a copy of every floor pair of a robot
    geom in prim (its spheres, capsules and boxes: the engine's terrain meets no other; the mesh hand bases pass
    through the bumps in both simulators)."""
    h = heights()
    # (MuJoCo normalizes the elevations to [0, 1] and scales them by size z: heights ZLO .. ZHI are size z ZHI - ZLO
    # with the geom ZLO up)
    elev = " ".join(f"{(v - ZLO) / (ZHI - ZLO):.6f}" for v in h.ravel())
    asset = (f'<hfield name="hfield" nrow="{N}" ncol="{N}" size="{SIZE} {SIZE} {ZHI - ZLO} 0.05" elevation="{elev}"/>')
    xml = xml.replace("<asset>", "<asset>" + asset, 1) if "<asset>" in xml else xml.replace("<worldbody>", f"<asset>{asset}</asset><worldbody>", 1)
    geom = (f'<geom name="hf" type="hfield" hfield="hfield" pos="{centre[0]} {centre[1]} {ZLO}" contype="0" conaffinity="0" '
            f'group="3" rgba="0.55 0.5 0.45 1"/>')
    xml = xml.replace("<worldbody>", "<worldbody>" + geom, 1)
    pairs = []
    for p in re.findall(r"<pair [^>]*/>", xml):
        g1 = re.search(r'geom1="([^"]+)"', p).group(1)
        g2 = re.search(r'geom2="([^"]+)"', p).group(1)
        if "floor" in (g1, g2):
            other = g2 if g1 == "floor" else g1
            if other in prim:
                q = p.replace(f'"{other}"', "\0").replace('"floor"', '"hf"').replace("\0", f'"{other}"')
                q = re.sub(r'\sname="[^"]*"', "", q)
                pairs.append(q)
    return xml.replace("</contact>", "".join(pairs) + "</contact>", 1), [re.search(r'geom[12]="(?!hf")([^"]+)"', q).group(1) for q in pairs]


def drop_scene(B=16, seed=27, shapes="both"):
    """(--kind drop) no robot, no mesh, no actuator: 6 spheres and 6 capsules (radii 1.5 to 3 cm, capsules 4 to 8 cm
    long) dropped from 5 to 25 cm above the bumps, spread over 0.6 x 0.6 m, each world its own random start; 2 s of
    100 control steps of 10 substeps. The converter's explicit pairs (shape against floor and shape against shape)."""
    from types import SimpleNamespace
    from hoi.scenes3 import convert
    r = np.random.default_rng(seed)
    bodies = []
    for k in range(12):
        sz = r.uniform(0.015, 0.03)
        sph = k < 6 if shapes == "both" else shapes == "spheres"
        g = (f'<geom name="s{k}" type="sphere" size="{sz:.4f}"' if sph else
             f'<geom name="s{k}" type="capsule" size="{sz:.4f} {r.uniform(0.02, 0.04):.4f}"')
        bodies.append(f'<body name="b{k}"><freejoint name="b{k}"/>{g} density="800" friction="0.8 0.01 0.0001"/></body>')
    xml = ('<mujoco><option timestep="0.002"/><worldbody><geom name="floor" type="plane" size="5 5 0.1"/>'
           + "".join(bodies) + '</worldbody></mujoco>')
    xml, _ = convert(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    q = np.tile(m.qpos0, (B, 1))
    for b in range(B):
        for k in range(12):
            a = m.jnt_qposadr[m.joint(f"b{k}").id]
            q[b, a:a + 3] = (r.uniform(-0.3, 0.3), r.uniform(-0.3, 0.3), ZHI + r.uniform(0.05, 0.25))
            v = r.normal(size=4)
            q[b, a + 3:a + 7] = v / np.linalg.norm(v)
    return SimpleNamespace(xml=xml, qpos0=q, qvel0=np.zeros((B, m.nv)), ctrl=np.zeros((100, B, 0)), substeps=10,
                           meta=dict(max_contacts=96), free_root=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="s4_g1_smallbox_free")
    ap.add_argument("--kind", default="scene", help="scene (--scene) or drop (drop_scene)")
    ap.add_argument("--shapes", default="both", help="drop: both, spheres or capsules")
    ap.add_argument("--mode", default="native")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--lift", type=float, default=ZHI + 0.005)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = scenes.get(a.scene) if a.kind == "scene" else drop_scene(a.worlds, shapes=a.shapes)
    if a.kind == "drop":
        a.scene = f"drop_{a.shapes}"
    B = a.worlds
    q0, v0, U = sc.qpos0[:B].astype(np.float64), sc.qvel0[:B].astype(np.float64), sc.ctrl[:, :B].astype(np.float64)
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    root = m0.jnt_qposadr[0]
    if a.kind == "scene":
        q0[:, root + 2] += a.lift   # (the free root up by the bumps' height: the robot lands on them)
        centre = q0[:, root:root + 2].mean(0)
    else:
        centre = np.zeros(2)
    P = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_BOX)}
    prim = {m0.geom(g).name for g in range(m0.ngeom) if int(m0.geom_type[g]) in P and m0.geom_bodyid[g] != 0
            and not m0.geom(g).name.startswith("obj") and (a.kind == "drop" or int(m0.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_BOX) or a.mode != "native")}
    xml_mj, hf_geoms = with_hfield(sc.xml, centre, prim)
    npair_hf = len(hf_geoms)
    m_mj = mujoco.MjModel.from_xml_string(xml_mj)
    for m in (m_mj, m0):
        m.opt.iterations, m.opt.tolerance, m.opt.ls_iterations = 200, 0.0, 50
        m.opt.ccd_iterations, m.opt.ccd_tolerance = 200, 1e-10
    hf = m_mj.geom("hf").id
    ref = mjc.rollout(m_mj, q0, v0, U, sc.substeps)
    T = U.shape[0]
    Q, V, W = ref["qpos"][:-1], ref["qvel"][:-1], ref["warm"][:-1]
    # MuJoCo C's one control step from each of its states, and its heightfield contact count there
    d = mujoco.MjData(m_mj)
    Q1, V1, nhf = np.zeros_like(Q), np.zeros_like(V), np.zeros(Q.shape[:2], int)
    for t in range(T):
        for b in range(B):
            d.qpos[:], d.qvel[:] = Q[t, b], V[t, b]
            if W is not None:
                d.qacc_warmstart[:] = W[t, b]
            d.ctrl[:] = U[t, b]
            mujoco.mj_forward(m_mj, d)
            nhf[t, b] = sum(1 for c in d.contact[:d.ncon] if hf in (c.geom[0], c.geom[1]))
            for _ in range(sc.substeps):
                mujoco.mj_step(m_mj, d)
            Q1[t, b], V1[t, b] = d.qpos, d.qvel
    # the engine: the scene without the heightfield geom, the heightfield through the terrain build
    import jax
    if fp64():
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    from nablaengine import terrain as TT
    R = np.float64 if fp64() else np.float32
    cfg = TT.TerrainConfig(geoms=hf_geoms, mode=a.mode, floor=True)
    from hoi.engine import narrow_variants
    narrow_variants()   # (the forward's build only, as the harness: the soft-clamp adjoint variant kv2 does not compile
    #                     in double, its local "fmax" meeting fp64.py's fmaxf -> fmax)
    info = jax_ffi.init(model=engine_model(m0), foot_pairs=[], terrain=cfg, max_contacts=int(sc.meta.get("max_contacts") or 160))
    if fp64() and not os.environ.get("HFPROBE_NO_CAST"):
        # (candidate patch 0005: Terrain.pack and material_upload give float32 arrays, which the double build reads
        # as double: garbage heights, no terrain contact. Here their float32 arrays go up as float64)
        _pack, _mat = TT.Terrain.pack, TT.Terrain.material_upload
        up = lambda x: x.astype(np.float64) if isinstance(x, np.ndarray) and x.dtype == np.float32 else x
        TT.Terrain.pack = lambda self, *k, **kw: {key: up(v) for key, v in _pack(self, *k, **kw).items()}
        TT.Terrain.material_upload = lambda self, *k, **kw: up(_mat(self, *k, **kw))
    jax_ffi.set_terrain(TT.Terrain.from_model(m_mj))
    cw = int(info.get("com_words", 3))
    N_ = T * B
    f = lambda x: jnp.asarray(np.asarray(x, R).reshape(N_, -1))
    warm = W if W is not None else np.zeros_like(V)
    q1, v1, w1, con = jax_ffi.step(f(Q), f(V), f(warm), f(U), jnp.ones((N_,), R), jnp.zeros((N_, cw), R),
                                   substeps=sc.substeps, iterations=200, contacts=True)
    q1, v1 = np.asarray(q1, np.float64).reshape(Q.shape), np.asarray(v1, np.float64).reshape(V.shape)
    c = jax_ffi.contact_table(con)
    valid, pair = np.asarray(c["valid"]).astype(bool), np.asarray(c["pair"])
    e_all = valid.sum(1).reshape(T, B)
    e_ter = (valid & (pair >= m0.npair)).sum(1).reshape(T, B)   # (the terrain build's contacts: pair indices past the model's)
    nmj = np.zeros((T, B), int)
    for t in range(T):
        for b in range(B):
            d.qpos[:], d.qvel[:] = Q[t, b], V[t, b]
            mujoco.mj_forward(m_mj, d)
            nmj[t, b] = d.ncon
    rel = np.linalg.norm(v1 - V1, axis=-1) / np.maximum(np.linalg.norm(V1, axis=-1), 1e-9)
    touch = nhf > 0
    res = dict(scene=a.scene, mode=a.mode, worlds=B, steps=int(T), hf_pairs=npair_hf, engine=str(info.get("engine")),
               states_touching_heightfield=int(touch.sum()), heightfield_contacts_mujoco_mean=float(nhf[touch].mean()) if touch.any() else 0.0,
               rel_qvel_all=dict(median=float(np.median(rel)), p90=float(np.quantile(rel, 0.9)), p99=float(np.quantile(rel, 0.99)), max=float(rel.max())),
               rel_qvel_touching=dict(median=float(np.median(rel[touch])), p99=float(np.quantile(rel[touch], 0.99))) if touch.any() else None,
               over_1e6=int((rel > 1e-6).sum()), fp64=bool(fp64()),
               contacts_last_substep=dict(engine_all_mean=float(e_all.mean()), engine_terrain_mean=float(e_ter.mean()),
                                          mujoco_all_at_state_mean=float(nmj.mean()), mujoco_hf_at_state_mean=float(nhf.mean())),
               terrain_info={k: str(v) for k, v in info.items() if "terr" in k or k in ("maxcon", "engine", "com_words")})
    try:   # MuJoCo Warp (float32) from the same states: is the engine's heightfield MuJoCo C's or MuJoCo Warp's?
        import warp as wp
        import mujoco_warp as mjw
        mw = mjw.put_model(m_mj)
        dw = mjw.put_data(m_mj, mujoco.MjData(m_mj), nworld=N_, nconmax=128 * N_ // max(N_, 1), njmax=600)
        g = lambda x: wp.array(np.asarray(x, np.float32).reshape(N_, -1))
        wp.copy(dw.qpos, g(Q)); wp.copy(dw.qvel, g(V)); wp.copy(dw.qacc_warmstart, g(warm))
        if U.shape[-1]:
            wp.copy(dw.ctrl, g(U))
        for _ in range(sc.substeps):
            mjw.step(mw, dw)
        vw = dw.qvel.numpy().astype(np.float64).reshape(V.shape)
        rw = np.linalg.norm(vw - V1, axis=-1) / np.maximum(np.linalg.norm(V1, axis=-1), 1e-9)
        re = np.linalg.norm(v1 - vw, axis=-1) / np.maximum(np.linalg.norm(vw, axis=-1), 1e-9)
        q_ = lambda x: dict(median=float(np.median(x)), p90=float(np.quantile(x, 0.9)), p99=float(np.quantile(x, 0.99)))
        res["warp"] = dict(version=__import__("importlib").metadata.version("mujoco_warp"), warp_vs_mujoco_c=q_(rw), engine_vs_warp=q_(re))
    except Exception as e:   # noqa: BLE001
        res["warp"] = f"{type(e).__name__}: {e}"[:300]
    print(json.dumps(res, indent=1))
    (out / f"{a.scene}_{a.mode}.json").write_text(json.dumps(res, indent=1) + "\n")
    np.savez(out / f"{a.scene}_{a.mode}.npz", rel=rel, nhf=nhf)


if __name__ == "__main__":
    main()
