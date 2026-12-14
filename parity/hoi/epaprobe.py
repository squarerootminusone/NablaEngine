"""MuJoCo C's EPA face against the engine's, at states where one mesh pair's contact counts differ.

MuJoCo C's side calls libmujoco's own mjc_initCCDObj / mjc_ccd through ctypes (as mjc_Convex does): with one contact
asked for, the objects' support indices after the call are the vertices of EPA's last face; with four, the count. The
engine's side is printed from the device by forest_engine.fp64 when DK_EPA_PROBE="nvert1,nvert2" names the two meshes
by their vertex counts, or "cyl" for cylinder pairs (double and float32 builds), one batch of one state at a time.

  DK_FP64=1 DK_EPA_PROBE=... python -m hoi.epaprobe --scene s4_g1_plasticbox --pair R_index_proximal --n 6
"""
import argparse
import ctypes
import glob
import os
import struct

import mujoco
import numpy as np

from . import mjc, scenes

OBJ_BYTES, CFG_BYTES, ST_BYTES = 1024, 48, 8192
NCP = mujoco.mjMAXCONPAIR
ST_NX = 8 + 8 * NCP * 7   # status: separated, dist[NCP], x1[3 NCP], x2[3 NCP], then nx
ST_ITER = ST_NX + 4 + 4 + 8 + 4 + 4 + 8   # nx, max_iterations, tolerance, max_contacts, (pad), dist_cutoff


def lib():
    path = glob.glob(os.path.join(os.path.dirname(mujoco.__file__), "libmujoco.so*"))[0]
    L = ctypes.CDLL(path)
    L.mjc_ccd.restype = ctypes.c_double
    L.mjc_ccdSize.restype = ctypes.c_size_t
    L.mjc_ccdSize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.mjc_initCCDObj.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
    L.mjc_ccd.argtypes = [ctypes.c_void_p] * 4
    return L


def c_ccd(L, m, d, g1, g2, max_contacts):
    """MuJoCo C's mjc_ccd on geoms g1, g2 at d: (dist, nx, the EPA face's vertex indices on g1 and g2, nsupp, gjk and
    epa iterations, epa status)."""
    o1, o2 = ctypes.create_string_buffer(OBJ_BYTES), ctypes.create_string_buffer(OBJ_BYTES)
    for o, g in ((o1, g1), (o2, g2)):
        L.mjc_initCCDObj(o, ctypes.c_void_p(m._address), ctypes.c_void_p(d._address), int(g), 0.0)
        gg, gt = struct.unpack_from("ii", o.raw, 0)
        pos = np.array(struct.unpack_from("3d", o.raw, 40))
        assert gg == g and gt == m.geom_type[g] and np.allclose(pos, d.geom_xpos[g]), "mjCCDObj layout"
    npm, ndm = int(getattr(m, "npolygonmax", 0) or 64), int(getattr(m, "nmeshdegmax", 0) or 64)
    it = int(m.opt.ccd_iterations)
    buf = ctypes.create_string_buffer(int(L.mjc_ccdSize(npm, ndm, it)) + 64)
    cfg = ctypes.create_string_buffer(CFG_BYTES)
    struct.pack_into("i4xdi4xdPii", cfg, 0, it, float(m.opt.ccd_tolerance), max_contacts, 0.0,
                     ctypes.addressof(buf), npm, ndm)
    st = ctypes.create_string_buffer(ST_BYTES)
    dist = L.mjc_ccd(cfg, st, o1, o2)
    nx, = struct.unpack_from("i", st.raw, ST_NX)
    gi, ei, es = struct.unpack_from("iii", st.raw, ST_ITER)
    s1, s2 = struct.unpack_from("4i", o1.raw, 296), struct.unpack_from("4i", o2.raw, 296)
    n1, = struct.unpack_from("i", o1.raw, 312)
    return dist, nx, s1[:3], s2[:3], n1, gi, ei, es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--pair", required=True, help="part of the pair's name")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--ccd-iterations", type=int, default=200)
    ap.add_argument("--ccd-tolerance", type=float, default=1e-10)
    a = ap.parse_args()
    from .engine import Engine
    from .contacts_check import mj_contacts
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    m.opt.ccd_iterations, m.opt.ccd_tolerance = a.ccd_iterations, a.ccd_tolerance
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) or "" for p in range(m.npair)]
    p = next(i for i, s in enumerate(names) if a.pair in s)
    g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
    nv = [int(m.mesh_vertnum[m.geom_dataid[g]]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else 0 for g in (g1, g2)]
    print(f"pair {p} {names[p]}: geoms {g1} {g2}, types {m.geom_type[g1]} {m.geom_type[g2]}, mesh vertices {nv}; "
          f"ccd {m.opt.ccd_iterations} {m.opt.ccd_tolerance}; DK_FP64={os.environ.get('DK_FP64')} "
          f"DK_EPA_PROBE={os.environ.get('DK_EPA_PROBE')} DK_FP64_DEFINES={os.environ.get('DK_FP64_DEFINES')} "
          f"DK_FP32_DEFINES={os.environ.get('DK_FP32_DEFINES')}", flush=True)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)
    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"))
    libc = ctypes.CDLL(None)
    print("== engine over all states (its probe lines for this pair follow)", flush=True)
    _, _, c = eng.contacts(q, v, w, u)
    libc.fflush(None)
    maxc = c["pair"].shape[1]
    ne = (np.where(c["valid"], c["pair"], -1) == p).sum(1)
    C = mj_contacts(m, q, v, w, u, maxc)
    nc = (C["pair"] == p).sum(1)
    diff = np.nonzero(ne != nc)[0]
    same = np.nonzero((ne == nc) & (nc > 0))[0]
    print(f"\n== {len(diff)} states differ in this pair's count, {len(same)} agree with contact", flush=True)
    L = lib()
    d = mujoco.MjData(m)
    for kind, idx in (("differs", diff[:a.n]), ("agrees", same[:2])):
        for i in idx:
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = q[i], v[i]
            mujoco.mj_forward(m, d)
            r1 = c_ccd(L, m, d, g1, g2, 1)
            r4 = c_ccd(L, m, d, g1, g2, 4)
            print(f"\n-- state {i} ({kind}): MuJoCo {nc[i]} contacts, engine {ne[i]}", flush=True)
            print(f"   C mjc_ccd(1): dist {r1[0]:.17g} face g1 {r1[2]} g2 {r1[3]} nsupp {r1[4]} gjk {r1[5]} epa {r1[6]} "
                  f"status {r1[7]}", flush=True)
            print(f"   C mjc_ccd(4): dist {r4[0]:.17g} nx {r4[1]}", flush=True)
            eng.contacts(q[i:i + 1], v[i:i + 1], w[i:i + 1], u[i:i + 1])
            libc.fflush(None)


if __name__ == "__main__":
    main()
