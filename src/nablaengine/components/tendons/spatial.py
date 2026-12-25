# The tendon path code here (sp_wrap_circle, sp_wrap_inside, sp_wrap_local, the segment rules of sp_compute) follows
# MuJoCo Warp's util_misc.wrap / wrap_circle / wrap_inside and smooth._spatial_site_tendon / _spatial_geom_tendon
# (mujoco_warp 3.17, Copyright 2025 The Newton Developers, Apache License 2.0), which mirror MuJoCo's mju_wrap /
# mju_wrapCircle / mju_wrapInside and mj_tendon; the templated form, the explicit roundings and the derivatives are this
# engine's.
"""Spatial tendons in the forest engine (with forest_engine.tendon): length and Jacobian of site paths with pulleys and
sphere / cylinder wrapping (side sites, inside side sites), forward and adjoint."""
import mujoco
import numpy as np
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

W = mujoco.mjtWrap
KIND_SITE, KIND_SPHERE, KIND_CYL = 0, 1, 2
MAX_KTEN = 32


MAX_TS_WORDS = 6144


def storage_words(m, ts, kten, nact):
    """TS_WORDS of a spatial build (ts the used tendons) with J in KTEN-strided rows."""
    return len(ts) + len(ts) * kten + 2 * nact


def _sizes(m):
    from nablaengine.components.actuators import muscle
    from nablaengine.components.tendons import fixed as TEN
    ts = TEN.used(m)
    return ts, [len(TEN.support_list(m, t)) for t in ts], len(TEN.actuators(m)), muscle.act_words(m)


def compact_on(m):
    """The packed layout (compact()): a spatial build whose KTEN-strided storage exceeds MAX_TS_WORDS."""
    from nablaengine.components.tendons import fixed as TEN
    if not TEN.spatial_build(m):
        return False
    ts, sup, nact, na = _sizes(m)
    return storage_words(m, ts, max(sup), nact) + na > MAX_TS_WORDS


def words(m):
    """TS_WORDS of a spatial build (the activation words included): KTEN-strided J rows, or the packed layout's (each
    tendon's J over its own support) when the strided one exceeds MAX_TS_WORDS."""
    ts, sup, nact, na = _sizes(m)
    if compact_on(m):
        return len(ts) + max(sum(sup), 1) + 2 * nact + na
    return storage_words(m, ts, max(sup), nact) + na


def is_spatial(m, t):
    if t >= m.ntendon:
        return False
    adr, n = int(m.tendon_adr[t]), int(m.tendon_num[t])
    return any(int(m.wrap_type[w]) != int(W.mjWRAP_JOINT) for w in range(adr, adr + n))


def path(m, t):
    """The segments of spatial tendon t: [dict(kind, s0, s1, g (-1), side (-1), scale)] in path order (MuJoCo's rules:
    a pulley sets the scale of what follows and breaks the path; site-site is straight; site-geom-site may wrap).
    Raises ValueError for a path MuJoCo would not compile (kept as a guard)."""
    adr, n = int(m.tendon_adr[t]), int(m.tendon_num[t])
    typ = [int(m.wrap_type[w]) for w in range(adr, adr + n)]
    obj = [int(m.wrap_objid[w]) for w in range(adr, adr + n)]
    prm = [float(m.wrap_prm[w]) for w in range(adr, adr + n)]
    out, scale, j = [], 1.0, 0
    while j < n - 1:
        t0, t1 = typ[j], typ[j + 1]
        if t0 == int(W.mjWRAP_PULLEY):
            scale = 1.0 / prm[j]
            j += 1
            continue
        if t1 == int(W.mjWRAP_PULLEY):
            j += 1
            continue
        if t0 != int(W.mjWRAP_SITE):
            raise ValueError(f"tendon {t}: wrap element {j} of type {t0} where a site is expected")
        if t1 == int(W.mjWRAP_SITE):
            out.append(dict(kind=KIND_SITE, s0=obj[j], s1=obj[j + 1], g=-1, side=-1, scale=scale))
            j += 1
            continue
        if t1 in (int(W.mjWRAP_SPHERE), int(W.mjWRAP_CYLINDER)):
            if j + 2 >= n or typ[j + 2] != int(W.mjWRAP_SITE):
                raise ValueError(f"tendon {t}: a wrap geom not followed by a site")
            g = obj[j + 1]
            gt = int(m.geom_type[g])
            kind = KIND_SPHERE if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE) else (
                KIND_CYL if gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER) else -1)
            if kind < 0:
                raise ValueError(f"tendon {t}: wrap geom {g} is neither a sphere nor a cylinder")
            out.append(dict(kind=kind, s0=obj[j], s1=obj[j + 2], g=g, side=int(round(prm[j + 1])), scale=scale))
            j += 2
            continue
        raise ValueError(f"tendon {t}: wrap element {j + 1} of type {t1}")
    return out


def bodies(m, t):
    """The bodies spatial tendon t's path touches (its sites' and wrap geoms' bodies; side sites only decide)."""
    bs = set()
    for s in path(m, t):
        bs |= {int(m.site_bodyid[s["s0"]]), int(m.site_bodyid[s["s1"]])}
        if s["g"] >= 0:
            bs.add(int(m.geom_bodyid[s["g"]]))
    return bs


def _chain(m, b):
    out = []
    while b > 0:
        out += range(int(m.body_dofadr[b]), int(m.body_dofadr[b]) + int(m.body_dofnum[b]))
        b = int(m.body_parentid[b])
    return out


def support(m, t):
    """The dofs J of spatial tendon t can be nonzero on, ascending: the chains of the bodies its path touches minus the
    chain they all share."""
    chains = [set(_chain(m, b)) for b in bodies(m, t)]
    if not chains:
        return []
    return sorted(set.union(*chains) - set.intersection(*chains))


def check_tendon(m, t):
    """[reason] spatial tendon t is not supported (empty: supported); the reasons start with "spatial tendon"."""
    try:
        p = path(m, t)
    except ValueError as e:
        return [f"spatial tendon: {e}"]
    why = []
    if not p:
        why.append("spatial tendon: an empty path")
    if len(support(m, t)) > MAX_KTEN:
        why.append(f"spatial tendon: Jacobian support of {len(support(m, t))} dofs (at most {MAX_KTEN})")
    for b in bodies(m, t):
        if b > 0 and int(m.body_jntnum[b]) != 1:
            why.append("spatial tendon: a path body without exactly one joint")
            break
    if m.tendon_armature[t] > 0:
        why.append("spatial tendon: armature (not supported on spatial tendons)")
    return why


def _f32(x):
    return f"{float(np.float32(x))!r}f"


def tables(m, ts, kten, acts):
    """The spatial tables' text: ts the used tendons (forest_engine.tendon.used, the table order), kten = KTEN, acts:
    the tendon actuators [(actuator, tendon)]."""
    tix = {t: k for k, t in enumerate(ts)}
    sites, geoms, segs, sg0, sgn = [], [], [], [], []
    for t in ts:
        sg0.append(len(segs))
        if not is_spatial(m, t):
            sgn.append(0)
            continue
        p = path(m, t)
        sgn.append(len(p))
        for s in p:
            for key in ("s0", "s1"):
                if s[key] not in sites:
                    sites.append(s[key])
            if s["side"] >= 0 and s["side"] not in sites:
                sites.append(s["side"])
            if s["g"] >= 0 and s["g"] not in geoms:
                geoms.append(s["g"])
            segs.append(s)
    n1 = lambda n: max(n, 1)
    I = lambda xs: ", ".join(str(int(x)) for x in xs) or "0"
    F = lambda xs: ", ".join(_f32(x) for x in xs) or "0.f"
    tab = lambda typ, nm, n, vals, note="": (f"__device__ const {typ} {nm}[{n}] = {{{vals}}};"
                                            + (f"  // {note}" if note else "") + "\n")
    tpos = []
    from nablaengine.components.tendons import fixed as TEN
    for t in ts:
        sup = [d for d, _ in TEN.support_list(m, t)]
        row = [-1] * m.nv
        for k, d in enumerate(sup):
            row[d] = k
        tpos += row
    nsp = sum(1 for t in ts if is_spatial(m, t))
    return (f"#define NTS_SPATIAL {nsp}  // spatial tendons among the NTEN (forest_engine.spatial)\n"
            f"#define NSPSEG {len(segs)}  // their path segments\n"
            f"#define TS_WORDS (NTEN + NTEN * KTEN + 2 * NTACT)  // per-world storage: L, J (KTEN per tendon), actuator "
            "force and flags\n"
            + tab("int", "c_tsg0", len(ts), I(sg0), "tendon: its first segment")
            + tab("int", "c_tsgn", len(ts), I(sgn), "its number of segments (0: a fixed tendon)")
            + tab("signed char", "c_tpos", len(ts) * m.nv, I(tpos), "dof -> its support entry (-1: none)")
            + tab("int", "c_sgk", n1(len(segs)), I(s["kind"] for s in segs), "segment: 0 site-site, 1 sphere, 2 cylinder")
            + tab("int", "c_sgs0", n1(len(segs)), I(sites.index(s["s0"]) for s in segs), "its first site")
            + tab("int", "c_sgs1", n1(len(segs)), I(sites.index(s["s1"]) for s in segs), "its last site")
            + tab("int", "c_sgg", n1(len(segs)), I(geoms.index(s["g"]) if s["g"] >= 0 else -1 for s in segs),
                  "its wrap geom (-1: none)")
            + tab("int", "c_sgsd", n1(len(segs)), I(sites.index(s["side"]) if s["side"] >= 0 else -1 for s in segs),
                  "its side site (-1: none)")
            + tab("float", "c_sgsc", n1(len(segs)), F(s["scale"] for s in segs), "its scale (1 / the pulley divisor)")
            + tab("int", "c_stb", n1(len(sites)), I(m.site_bodyid[s] for s in sites), "site: body")
            + tab("float", "c_stp", 3 * n1(len(sites)), F(x for s in sites for x in m.site_pos[s]),
                  "its position in the body frame")
            + tab("int", "c_wgb", n1(len(geoms)), I(m.geom_bodyid[g] for g in geoms), "wrap geom: body")
            + tab("float", "c_wgp", 3 * n1(len(geoms)), F(x for g in geoms for x in m.geom_pos[g]), "its position")
            + tab("float", "c_wgq", 4 * n1(len(geoms)), F(x for g in geoms for x in m.geom_quat[g]), "its quaternion")
            + tab("float", "c_wgr", n1(len(geoms)), F(m.geom_size[g, 0] for g in geoms), "its radius")
            + tab("int", "c_tatix", n1(len(acts)), I(tix[t] for _, t in acts), "tendon actuator: its tendon (table)"))


DEVICE = _cu.section("spatial.cuh", "dev")

ADJ_DEVICE = _cu.section("spatial.cuh", "adj")


TEN_LEN_FIXED = """__device__ __forceinline__ float ten_len(const float* qpos, int t) {
  const unsigned char* d = c_tdof + KTEN * t;
  const float* c = c_tco + KTEN * t;
  float L = RMUL(c[0], qpos[c_dqadr[d[0]]]);
  for (int k = 1; k < c_tnd[t]; k++) L = RFMA(c[k], qpos[c_dqadr[d[k]]], L);
  return L;
}
"""
TEN_LEN_SPATIAL = """__device__ __forceinline__ float ten_len(const float* qpos, int t) {  // (forest_engine.spatial: the storage)
  (void)qpos;
  return TS_L(t);
}
"""


def _sub_tcd(b):
    key = "c_tcd[NV * "
    out, pos = [], 0
    while True:
        k = b.find(key, pos)
        if k < 0:
            return "".join(out) + b[pos:]
        j, depth = k + len(key), 1
        while depth:
            depth += {"[": 1, "]": -1}.get(b[j], 0)
            j += 1
        inner = b[k + len(key):j - 1]
        assert inner.endswith(" + i"), inner
        out += [b[pos:k], f"ts_cd({inner[:-4]}, i)"]
        pos = j


def _rewrite(b):
    b = b.replace(TEN_LEN_FIXED, TEN_LEN_SPATIAL)
    b = b.replace("c_tco + KTEN * t", "TS_J(t)")
    b = _sub_tcd(b)
    b = b.replace(", cr = c_tacar[k];", ";")
    b = b.replace("!((s.kvoff[cr >> 5] >> (cr & 31)) & 1u)", "!(s.tfl[k] & 1)")
    b = b.replace("((s.clamp[cr >> 5] >> (cr & 31)) & 1u) ? 0.f : cl", "(s.tfl[k] & 1) ? 0.f : cl")
    b = b.replace("if (((s.clamp[cr >> 5] >> (cr & 31)) & 1u) || ((s.uclamp[cr >> 5] >> (cr & 31)) & 1u)) continue;",
                  "if (s.tfl[k] & 3) continue;")
    b = b.replace("act += tact_qfrc(s.qpos, s.qvel, ctrl, i, &aclamp, &uclamp, &clamp);",
                  "act += sp_tact_qfrc(i);")
    b = b.replace("  tact_implicit(s, h, lane);", "  sp_tact_implicit(s, h, lane);")
    return b


SP_FWD_AT = "  __syncwarp();\n  SUBPROF(17);\n"
SP_FWD = ("  __syncwarp();\n"
          "  if (lane == 0) dk_tsp = ts_base(s);  // the tendons' L, J and actuator forces (forest_engine.spatial)\n"
          "  __syncwarp();\n"
          "  sp_compute(s.Q, s.X, s.qpos, dk_tsp, lane);\n"
          "  __syncwarp();\n"
          "  sp_actuators(s.qvel, ctrl, dk_tsp, rec, lane);\n")
SP_POST_AT = ("__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {\n"
              "  const float h = c_misc[0];\n")
SP_ADJ_MEMBERS_AT = "  int flags;  // union of the records' flags (tape.py), ADJ_ROWS_SKIPPED, ADJ_REPLAY_MISMATCH\n"
SP_ADJ_MEMBERS = ("  float ts_store[TS_WORDS];  // the tendons' L, J (forest_engine.spatial), replayed per substep\n"
                  "  float tw[NTEN * KTEN];  // the spatial tendons' weights W of d/dq [J . W] (adj_spatial)\n"
                  "  float tfrc[NTACT > 0 ? NTACT : 1];  // the record's tendon actuator forces\n"
                  "  int tfl[NTACT > 0 ? NTACT : 1];  // and flags (bit 0 force clamped, bit 1 ctrl clamped)\n")
SP_INIT_AT = "__device__ void adj_init(Adj& s, int lane) {\n"
SP_POSES_AT = "  adj_poses(s, lane);  // A3: poses and channel 1\n  APROF(APROF_POSES);\n"
SP_POSES = ("  if (lane == 0) dk_tsp = s.ts_store;  // the tendons' L, J from the replayed poses (forest_engine.spatial)\n"
            "  __syncwarp();\n"
            "  sp_compute(s.Q, s.X, s.q, s.ts_store, lane);\n"
            "  for (int k = lane; k < NTACT; k += 32) {\n"
            "    s.tfrc[k] = __ldcs(rec + OFF_TACT + k);\n"
            "    s.tfl[k] = __float_as_int(__ldcs(rec + OFF_TACT + NTACT + k));\n"
            "  }\n"
            "  __syncwarp();\n")
SP_ROW_AT = "        limit_row_vjp(sg, pos, ca, cv, cl, ri[0], ri[1], ri[2], ri[3], ri[4], ri[5], &pq, &pv);\n"
SP_ROW = "        sp_row_w(s, t, ri[4], cl, sg * ca + ri[0] * ri[2] * pos + ri[1] * (sg * cv), ri[1], sg);\n"


def transform(m, pairs, conj_at, conj_extra, dev_at):
    """forest_engine.tendon's (anchor, replacement) edits for a spatial build: the replacements rewritten (_rewrite),
    this module's device text ahead of the tendon text (dev_at: the anchor whose replacement carries it), the storage
    after the connect rows' J (conj_at: the struct Sim / Hand anchor, conj_extra its line), and the spatial edits
    (sp_compute after the mass matrix, dk_tsp in substep_post and the adjoint, the adjoint's members, replay and
    adj_spatial)."""
    out = [(SP_FWD_AT, SP_FWD + SP_FWD_AT)]
    for a, b in pairs:
        b = _rewrite(b)
        if a == conj_at:
            b = b + conj_extra
        if a == dev_at:
            mark = "// fixed tendons (forest_engine.tendon): L = sum c_i q_i"
            assert b.count(mark) == 1
            b = b.replace(mark, DEVICE + mark, 1)
        if "__device__ __noinline__ void adj_tendon(Adj& s, int lane, bool jtf)" in b:
            assert b.count(SP_ROW_AT) == 1
            b = b.replace(SP_ROW_AT, SP_ROW_AT + SP_ROW)
            b = b.replace("// A5 / A6, tendon rows (forest_engine.tendon)", ADJ_DEVICE + "// A5 / A6, tendon rows "
                          "(forest_engine.tendon)", 1)
            assert "  adj_tendon(s, lane, jtf);\n}\n" in b
            b = b.replace("  adj_tendon(s, lane, jtf);\n}\n", "  adj_tendon(s, lane, jtf);\n  adj_spatial(s, lane);\n}\n")
        out.append((a, b))
    out.append((SP_POST_AT, SP_POST_AT + "  if (lane == 0) dk_tsp = ts_base(s);  // (forest_engine.spatial)\n"
                "  __syncwarp();\n"))
    return out


def adj_extra():
    """The adjoint's own spatial edits (with transform's)."""
    return [(SP_ADJ_MEMBERS_AT, SP_ADJ_MEMBERS_AT + SP_ADJ_MEMBERS),
            (SP_INIT_AT, SP_INIT_AT + "  for (int i = lane; i < NTEN * KTEN; i += 32) s.tw[i] = 0.f;  // "
             "(forest_engine.spatial)\n"),
            (SP_POSES_AT, SP_POSES_AT + SP_POSES)]


PACK = (
    ("#define TS_WORDS (NTEN + NTEN * KTEN + 2 * NTACT", "#define TS_WORDS (NTEN + TS_JW + 2 * NTACT", 1),
    ("#define TS_J(t) (dk_tsp + NTEN + KTEN * (t))", "#define TS_J(t) (dk_tsp + NTEN + c_tjo[t])", 1),
    ("per-world storage: L, J (KTEN per tendon)", "per-world storage: L, J (packed: c_tjo)", 1),
    ("L[NTEN], J[NTEN][KTEN] (over the tendon's support)", "L[NTEN], J[TS_JW] (packed: each tendon's support)", 1),
    ("T + NTEN + KTEN * t", "T + NTEN + c_tjo[t]", None),
    ("NTEN + NTEN * KTEN", "NTEN + TS_JW", None),
    ("s.tw + KTEN * t", "s.tw + c_tjo[t]", None),
    ("  float tw[NTEN * KTEN];", "  float tw[TS_JW];", None),
    ("for (int i = lane; i < NTEN * KTEN; i += 32) s.tw[i] = 0.f;", "for (int i = lane; i < TS_JW; i += 32) s.tw[i] = 0.f;",
     None),
    ("      for (int k = 0; k < KTEN; k++) J[k] = c[k];\n", "      for (int k = 0; k < c_tnd[t]; k++) J[k] = c[k];\n", 1),
    ("    for (int k = 0; k < KTEN; k++) J[k] = 0.f;\n", "    for (int k = 0; k < c_tnd[t]; k++) J[k] = 0.f;\n", 1),
    ("    for (int q = lane; q < KTEN; q += 32) w[q] = 0.f;\n", "    for (int q = lane; q < c_tnd[t]; q += 32) w[q] = 0.f;\n", None),
)


def compact(src, m):
    """src (a spatial build's unit text, after forest_engine.tendon / spatial / muscle) in the packed layout: TS_JW (the
    J words: the used tendons' support sizes summed) and c_tjo (each tendon's first J word) ahead of TS_WORDS."""
    ts, sup, _, _ = _sizes(m)
    jo = np.concatenate([[0], np.cumsum(sup)[:-1]]).astype(int) if sup else [0]
    key = "#define TS_WORDS (NTEN + NTEN * KTEN + 2 * NTACT"
    if src.count(key) != 1:
        raise RuntimeError(f"forest spatial (packed layout): {src.count(key)} x {key!r}")
    head = (f"#define TS_JW {max(sum(sup), 1)}  // the J words of the packed layout (forest_engine.spatial.compact: each "
            "tendon's J over its own support)\n"
            f"__device__ const int c_tjo[{len(ts)}] = {{{', '.join(str(int(x)) for x in jo)}}};  // tendon: its first J "
            "word\n")
    src = src.replace(key, head + key, 1)
    for a, b, n in PACK:
        k = src.count(a)
        if (n is not None and k != n) or k == 0:
            raise RuntimeError(f"forest spatial (packed layout): {k} x {a!r}")
        src = src.replace(a, b)
    for left in ("NTEN * KTEN", "NTEN + KTEN", "tw + KTEN", "k < KTEN; k++) J[k]", "q < KTEN; q++) w[q]"):
        if left in src:
            raise RuntimeError(f"forest spatial (packed layout): {left!r} left in the text")
    return src
