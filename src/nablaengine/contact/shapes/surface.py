"""Smooth surfaces: one shape for a whole link, such as a fingertip or a palm, as a signed-distance grid (surface.cuh).

MuJoCo has no contact shape like it that the engine could be compared with. In the MJCF it is a box geom that encloses the skin (so
every bound and the bounding-box test hold; margin 0) and a custom text nablaengine_surface_<geom name> with "FILE.npz LINK 1", or
"FILE.npz LINK -1" for the mirror image in y. The file holds per link, in mm in the link's frame: LINK/grid (int16 coefficients of a
quadratic B-spline), LINK/seeds (points spread over the skin) and LINK/meta = the grid's origin (3), cell and unit, the seeds' widest
gap, the geom's centre (3) and half sizes (3). The geom sits at that centre (mirrored: y turned round), its axes along the link's.
A surface collides with capsules and boxes (up to 4 contacts each). A model without surfaces gets the engine's text unchanged."""
import re

import numpy as np

from nablaengine.codegen.text import cuh as _cuh
from nablaengine.codegen.text import patch as _patch
from nablaengine.contact.shapes import slab
_cu = _cuh.here(__file__)

PREFIX = "nablaengine_surface_"
DEVICE = _cu.section("surface.cuh", "device")
FEATURES = 20  # surface.cuh: SURF_FEAT
DIRS = 32  # surface.cuh: SURF_DIRS


def surfaces(m):
    """{geom id: (file, link, 1 or -1)} from the custom texts."""
    import mujoco
    out = {}
    for i in range(m.ntext):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXT, i) or ""
        if name.startswith(PREFIX):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name[len(PREFIX):])
            a = int(m.text_adr[i])
            w = bytes(m.text_data[a:a + int(m.text_size[i])]).decode().rstrip("\0").rsplit(" ", 2)
            if g < 0 or len(w) != 3 or w[2] not in ("1", "-1"):
                raise ValueError(f"custom text {name}: no such geom, or not FILE LINK 1 (or -1)")
            out[g] = (w[0], w[1], int(w[2]))
    return out


def on(m):
    """Whether a collision geom of the model is a surface."""
    su = surfaces(m)
    if not su:
        return False
    from nablaengine.model import topology
    return any(g in su for g in topology.collision_geoms(m))


def check(m, terrain=None):
    """ValueError where a surface is not an enclosing box, or meets a shape it does not collide with."""
    import mujoco
    su = surfaces(m)
    if not su:
        return
    B, C = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if terrain is not None or slab.slabs(m):
        raise ValueError("smooth surfaces: not with terrain or curved slabs")
    if not m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD:
        raise ValueError("smooth surfaces: need nativeccd disabled (box-box through the primitive)")
    for g, (f, l, _) in su.items():
        with np.load(f) as z:
            half, seeds = z[f"{l}/meta"][9:12] * 1e-3, len(z[f"{l}/seeds"])
        if int(m.geom_type[g]) != B or (m.geom_size[g] < half - 1e-6).any():
            raise ValueError(f"smooth surface {name(g)}: not a box geom of at least the half sizes {half}")
        if FEATURES + seeds > 255 or seeds % 8:
            raise ValueError(f"smooth surface {name(g)}: {seeds} seeds, not a multiple of 8 up to {255 - FEATURES}")
    for p in range(m.npair):
        a, b = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        if a not in su and b not in su:
            continue
        o = b if a in su else a
        if o in su or int(m.geom_type[o]) not in (B, C) or float(m.pair_margin[p]) != 0:
            raise ValueError(f"smooth surface: pair ({name(a)}, {name(b)}): only capsules and boxes, without a margin")


def _groups(s):
    """The seeds in an order in which every 8 in a row lie next to each other (halved along the longest side)."""
    if len(s) <= 8:
        return s
    s = s[np.argsort(s[:, np.argmax(np.ptp(s, axis=0))], kind="stable")]
    k = 8 * ((len(s) // 8 + 1) // 2)
    return np.concatenate([_groups(s[:k]), _groups(s[k:])])


def _ball(g):
    """Centre and radius of a ball around each group."""
    c = 0.5 * (g.min(1) + g.max(1))
    return np.concatenate([c, np.linalg.norm(g - c[:, None], axis=2).max(1, keepdims=True) + 1e-6], 1)


def _skin(a, lo, h):
    """Points of the spline's zero surface: where the edges of a lattice at half the grid's spacing cross it."""
    for k in range(3):  # (the coefficients to values, at the grid's points and half way between them)
        a = np.moveaxis(a, k, 0)
        v = np.empty((2 * len(a) - 1, *a.shape[1:]))
        v[2:-1:2] = 0.125 * (a[:-2] + a[2:]) + 0.75 * a[1:-1]
        v[0], v[-1], v[1::2] = a[0], a[-1], 0.5 * (a[:-1] + a[1:])
        a = np.moveaxis(v, 0, k)
    out = []
    for k in range(3):
        v = np.moveaxis(a, k, 0)
        i = np.argwhere((v[:-1] < 0) != (v[1:] < 0))
        v0, v1 = v[tuple(i.T)], v[1:][tuple(i.T)]
        x = i.astype(float)
        x[:, 0] += v0 / (v0 - v1)
        out.append(x[:, {0: (0, 1, 2), 1: (1, 0, 2), 2: (1, 2, 0)}[k]])
    return np.concatenate(out) * 0.5 * h + lo


def _reach(p):
    """How far the points p (m) reach from the geom's centre, by direction, in 0.01 mm: per cell of an octahedral map the largest reach
    along v, |v|_1 = 1. The reach is convex in v and v linear over a cell (or its half), so the largest is at a corner. 0.05 mm more for
    the skin's curvature between the points."""
    a, b = np.meshgrid(*2 * [np.linspace(-1, 1, DIRS + 1)], indexing="ij")
    z = 1 - abs(a) - abs(b)
    v = np.stack([np.where(z < 0, np.copysign(1 - abs(b), a), a), np.where(z < 0, np.copysign(1 - abs(a), b), b), z], -1)
    r = np.max([(v @ q.T).max(-1) for q in np.array_split(p, len(p) // 4096 + 1)], 0)
    r = np.maximum(np.maximum(r[:-1, :-1], r[1:, :-1]), np.maximum(r[:-1, 1:], r[1:, 1:]))
    return np.ceil(1e5 * (r + 5e-5)).astype(int).ravel()


def tables(m, geoms):
    """The engine text of the constants, and {geom id: its row}; a link and its mirror image share a grid."""
    su, lit = surfaces(m), lambda x: f"{float(np.float32(x)):.9e}f"
    grids, seeds, balls, reach, rows, at, ids = [], [], [], [], [], {}, {}
    for g in (g for g in geoms if g in su):
        f, l, flip = su[g]
        if (f, l) not in at:
            with np.load(f) as z:
                e, s, a = z[f"{l}/meta"], z[f"{l}/seeds"], z[f"{l}/grid"]
            s = _groups(s)
            o = (*(1e-3 * (e[:3] - e[6:9])), 1e-3 * e[3], 1e3 / e[3], 1e-3 * e[4])
            at[f, l] = (f"{sum(map(len, grids))}, {a.shape[0]}, {a.shape[1]}, {a.shape[2]}, {', '.join(map(lit, o))}, "
                        f"{sum(map(len, seeds))}, {len(s)}, {lit(1e-3 * e[5])}, @G{sum(map(len, balls))}@, {DIRS ** 2 * len(reach)}")
            grids.append(a.ravel())
            seeds.append(1e-3 * (s - e[6:9]))
            balls.append(_ball(seeds[-1].reshape(-1, 8, 3)))
            reach.append(_reach(_skin(a.astype(float), np.array(o[:3]), o[3])))
        ids[g] = len(rows)
        rows.append("{%s, %s}" % (at[f, l], lit(flip)))
    n = sum(map(len, seeds))
    n += -n % 4  # (3 n words of seeds, then 4 per group: its row counts from there)
    S = np.concatenate([np.concatenate(seeds).ravel(), np.zeros(3 * n - 3 * sum(map(len, seeds))), np.concatenate(balls).ravel()])
    rows = [re.sub(r"@G(\d+)@", lambda k: str(3 * n // 4 + int(k[1])), r) for r in rows]
    G = np.concatenate(grids)
    return (f"DKC short c_surfg[{len(G)}] = {{{','.join(map(str, G.tolist()))}}};\n"
            f"DKC float c_surfs[{len(S)}] = {{{', '.join(lit(x) for x in S)}}};\n"
            f"DKC short c_surfr[{DIRS ** 2 * len(reach)}] = {{{','.join(map(str, np.concatenate(reach).tolist()))}}};\n"
            f"DKC SurfLink c_surf[{len(rows)}] = {{{', '.join(rows)}}};"), ids


_OF = """DKC int c_gsurf[@NG@] = {@ROWS@};  // a collision geom's surface (-1: none)
// a surface from its geom's size pointer (-1: another geom; object_size's pointers are not in c_gsize)
__device__ __forceinline__ int surf_of(const float* sz) {
  const long long k = sz - c_gsize;
  return k >= 0 && k < @NG3@ ? c_gsurf[(int)k / 3] : -1;
}
"""
_SLOT = """  const int sc = surf_of(@SB@);
  if (sc >= 0) {  // (contact.shapes.surface)
    const int ok = surf_slot<T, RF>(sc, @TY@, slot, p1, @X1@, @SA@, p2, R2, dist, pos, nrm);
    for (int k = 0; k < 3; k++) nrm[k] = -nrm[k];
    return ok;
  }
"""
_BB2 = "  if (const int s0 = surf_of(s1); s0 >= 0) return surf_slot<T, RF>(s0, 3, slot, p2, R2, s2, p1, R1, dist, pos, nrm);\n"
_PAIR = """// capsule-surface (t1 2) or box-surface contacts into o; the normal from geom 1 to geom 2
__device__ __noinline__ void surf_pair(int sc, bool first, int t1, const float* p1, const float* q1, const float* sz1,
                                       const float* ps, const float* qs, CSink& o) {
  float Rs[9], X[9], dist[SURF_MAXC], pos[SURF_MAXC][3], nrm[SURF_MAXC][3];
  int slot[SURF_MAXC];
  quat2mat(qs, Rs);
  if (t1 == 2) zaxis_rn(q1, X); else quat2mat(q1, X);
  const int n = surf_contacts<RF>(sc, t1, p1, X, sz1, ps, Rs, 0.f, slot, dist, pos, nrm);
  for (int i = 0; i < n; i++) {
    float fr[9];
    if (!first) for (int k = 0; k < 3; k++) nrm[i][k] = -nrm[i][k];
    make_frame(nrm[i], fr);
    add_contact(o, 0, slot[i], dist[i], pos[i], fr);
  }
}
"""


# before a pair is queued: whether surf_beyond keeps it apart
_APART = """__device__ __noinline__ bool surf_apart(@OSZ@int g1, int t1, const float* p1, const float* q1, int g2, const float* p2, const float* q2) {
  const int s2 = surf_of(@S2@), sc = s2 >= 0 ? s2 : surf_of(@S1@);
  if (sc < 0) return false;
  const float *ps = s2 >= 0 ? p2 : p1, *qs = s2 >= 0 ? q2 : q1, *p = s2 >= 0 ? p1 : p2, *q = s2 >= 0 ? q1 : q2, *sz = s2 >= 0 ? @S1@ : @S2@;
  const bool cap = s2 >= 0 && t1 == 2;
  const float d[3] = {SA(p[0], -ps[0]), SA(p[1], -ps[1]), SA(p[2], -ps[2])};
  float X[9], e[3], x[3];
  if (cap) {
    zaxis_rn(q, X);
    const float u = fminf(fmaxf(-surf_dot(d, X), -sz[1]), sz[1]);
    for (int k = 0; k < 3; k++) e[k] = SF(u, X[k], d[k]);
  } else {
    quat2mat(q, X);
    for (int k = 0; k < 3; k++) e[k] = d[k];
    for (int j = 0; j < 3; j++) {
      const float u = fminf(fmaxf(-SF(d[0], X[j], SF(d[1], X[3 + j], SM(d[2], X[6 + j]))), -sz[j]), sz[j]);
      for (int k = 0; k < 3; k++) e[k] = SF(u, X[3 * k + j], e[k]);
    }
  }
  quat2mat(qs, X);
  for (int j = 0; j < 3; j++) x[j] = SF(e[0], X[j], SF(e[1], X[3 + j], SM(e[2], X[6 + j])));
  x[1] = SM(x[1], c_surf[sc].flip);
  return surf_beyond(sc, x, cap ? sz[0] : 0.f);
}
"""
# a pair for k_ccd that SURF_LANES lanes search together: this lane's contact into o
_LANES = """__device__ __noinline__ void surf_ccd(@OSZ@int g1, int t1, const float* p1, const float* q1, int g2, const float* p2,
                                      const float* q2, CSink& o, float* sp) {
  o.n = 0; o.unsupported = 0;
  const int s2 = surf_of(@S2@), sc = s2 >= 0 ? s2 : surf_of(@S1@);
  const float *ps = s2 >= 0 ? p2 : p1, *qs = s2 >= 0 ? q2 : q1, *p = s2 >= 0 ? p1 : p2, *q = s2 >= 0 ? q1 : q2, *sz = s2 >= 0 ? @S1@ : @S2@;
  const int t = s2 >= 0 ? t1 : 3;
  float Rs[9], X[9], dist, pos[3], nrm[3], fr[9];
  int slot;
  quat2mat(qs, Rs);
  if (t == 2) zaxis_rn(q, X); else quat2mat(q, X);
  if (!surf_lanes<RF>(sc, t, p, X, sz, ps, Rs, 0.f, &slot, &dist, pos, nrm, sp)) return;
  if (s2 >= 0) for (int k = 0; k < 3; k++) nrm[k] = -nrm[k];
  make_frame(nrm, fr);
  add_contact(o, 0, slot, dist, pos, fr);
}
"""
# the fused forward's tape: its contacts' points by the same walks again (k_ccd hands the split forward's on)
_AGAIN = """#ifdef OFF_SPOINT
template <class S>
__device__ __noinline__ void tape_spoint(S& s, float* rec, int lane) {
@OSZ@  for (int c = lane; c < MAXCON; c += 32) {
    const int pair = c < min(s.ncon, MAXCON) ? s.con_pair[c] : 0, g1 = PG1(pair), g2 = PG2(pair);
    const int s2 = surf_of(@S2@), sc = c < min(s.ncon, MAXCON) ? (s2 >= 0 ? s2 : surf_of(@S1@)) : -1;
    float sp[4] = {0.f, 0.f, 0.f, 0.f};
    if (sc >= 0) {
      const int gs = s2 >= 0 ? g2 : g1, go = s2 >= 0 ? g1 : g2, t = c_gtype[go];
      float Rs[9], X[9], y[6];
      quat2mat(s.gq[gs], Rs);
      if (t == 3) quat2mat(s.gq[go], X); else zaxis_rn(s.gq[go], X);
      RF p[3], A[9], q[3], Q[9], P[3], M[9];
      for (int k = 0; k < 3; k++) { p[k] = RF(s.gx[go][k]); q[k] = RF(s.gx[gs][k]); }
      for (int k = 0; k < 9; k++) Q[k] = RF(Rs[k]);
      for (int k = 0; k < (t == 3 ? 9 : 3); k++) A[k] = RF(X[k]);
      SurfPose o;
      surf_pose(sc, t, p, A, s2 >= 0 ? @S1@ : @S2@, q, Q, P, M, &o);
      surf_walk_from(sc, o, s.con_slot[c], 0.f, y);
      for (int k = 0; k < 4; k++) sp[k] = y[o.r > 0.f ? 2 + k : k];
    }
    for (int k = 0; k < 4; k++) __stcs(rec + OFF_SPOINT + 4 * c + k, sp[k]);
  }
}
#endif
"""
_HOST = (
    ("  const int q = CVQ_OF(c_gtype[PG1(pair)], c_gtype[PG2(pair)]),",
     "  const int q = c_gsurf[PG1(pair)] >= 0 || c_gsurf[PG2(pair)] >= 0 ? CVQ_N - 1 : CVQ_OF(c_gtype[PG1(pair)], c_gtype[PG2(pair)]),"),
    ("  for (int j = 0; j < CVQ_N; j++) total += min(cvn[j], cap);\n", "  for (int j = 0; j < CVQ_N - 1; j++) total += min(cvn[j], cap);\n"),
    ("  if ((i & 31) >= L) return;\n  i = (i >> 5) * L + (i & 31);\n  for (; q < CVQ_N - 1; q++) {",
     """  // (contact.shapes.surface) the last queue, pairs with a smooth surface: in the warps after the others', SURF_LANES lanes each.
  // Always as many: with more a pair could find other contacts, and which it gets must not depend on the other worlds
  int first = 0;
  for (int j = 0; j < CVQ_N - 1; j++) first += (min(cvn[j], cap) + L - 1) / L;
  const int need = first + (min(cvn[CVQ_N - 1], cap) * SURF_LANES + 31) / 32;  // (warps with work: dk_ccd_blocks)
  for (int i0 = i; (i0 >> 5) < need; i0 += gridDim.x * blockDim.x) {
  i = i0; q = 0;
  const bool surf = (i >> 5) >= first;
  if (surf) {
    q = CVQ_N - 1;
    i = (i - 32 * first) / SURF_LANES;
  } else {
    if ((i & 31) >= L) continue;
    i = (i >> 5) * L + (i & 31);
  }
  for (; q < CVQ_N - 2; q++) {"""),
    ("  if (t2 == 3) box_pair(g1, t1, g.gx[g1], g.gq[g1], g2, g.gx[g2], g.gq[g2], o);\n",
     "  float sp[4];\n  if (surf) surf_ccd(g1, t1, g.gx[g1], g.gq[g1], g2, g.gx[g2], g.gq[g2], o, sp);\n"
     "  else if (t2 == 3) box_pair(g1, t1, g.gx[g1], g.gq[g1], g2, g.gx[g2], g.gq[g2], o);\n"),
    ("    g.con_dist[c] = o.dist[j];\n", "    g.con_dist[c] = o.dist[j];\n#ifdef OFF_SPOINT\n    if (surf) for (int t = 0; t < 4; t++) g.con_sp[c][t] = sp[t];\n#endif\n"),
    ("  if (i >= min(cvn[q], cap)) return;\n", "  if (i >= min(cvn[q], cap)) continue;\n"),
    ("  if (!o.n) return;\n  const int c0 = atomicAdd(&g.ncon, o.n);\n", "  if (!o.n) continue;\n  const int c0 = atomicAdd(&g.ncon, o.n);\n"),
    ("    for (int t = 0; t < 9; t++) g.con_frame[c][t] = o.fr[j][t];\n  }\n}\n", "    for (int t = 0; t < 9; t++) g.con_frame[c][t] = o.fr[j][t];\n  }\n  }\n}\n"),
    ("static inline cudaError_t dk_forward_split(", '''// k_ccd's blocks (2 warps each) with smooth surfaces: at most CCD_FIT warps per SM, which fit there at once, so that none waits for
// a place and k_pre can start; a longer queue goes round (k_ccd's loop). Not one per possible pair: the empty ones take places too
#ifndef CCD_FIT
#define CCD_FIT 12
#endif
static inline int dk_ccd_blocks(int cap) {
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return min((cap + 63) / 64 * (2 * CVQ_N + 2), CCD_FIT / 2 * sms);
}
static inline cudaError_t dk_forward_split('''),
    ("k_ccd, (cvcap + 63) / 64, 64 * CVQ_N,", "k_ccd, dk_ccd_blocks(cvcap), 64,"),
)


def host(src, m):
    """The host kernels' text (k_ccd) with a queue of its own for the model's surfaces; unchanged without them."""
    if not surfaces(m):
        return src
    for a, b in _HOST:
        src = _patch.sub(src, a, b, what=f"k_ccd's {a[:40]!r}")
    return src


def _pool(src):
    """adj_geom_pool's text for surfaces: a contact's record also holds its point, from the tape; unchanged without the pool."""
    if "k_agp_prep(int nrec" not in src:
        return src
    src = _patch.sub(src, "#define AGP_RW 100 ", "#define AGP_RW 104 ", what="the pool's records")
    src = _patch.sub(src, "#define SURF_RW 4\n", "#define SURF_RW 104\n", what="the surfaces' records")
    src = _patch.sub(src, "{ g_agp = p; ", "{ g_agp = p; g_surfy = p.res + 100; ", what="k_agp_set")
    job = "const int wk = J[0], pair = J[1], slot = J[2], rslot = J[3];"
    return _patch.sub(src, job, "const int wk = J[0], pair = J[1], rslot = J[3];\n"
                      "  const int slot = c_gsurf[PG1(pair)] >= 0 || c_gsurf[PG2(pair)] >= 0 ? J[2] | (rslot + 1) << 8 : J[2];",
                      src.count(job), what="the pool's slots")


def engine(src, m):
    """The final engine text with the model's surfaces; unchanged without them."""
    if not on(m):
        return src
    from nablaengine.model import topology
    geoms = topology.collision_geoms(m)
    text, ids = tables(m, geoms)
    of = slab._fill(_OF, NG=str(len(geoms)), NG3=str(3 * len(geoms)), ROWS=", ".join(str(ids.get(g, -1)) for g in geoms))
    src = _patch.sub(src, slab._BB_HEAD, DEVICE.replace("@TABLES@", text) + of + slab._BB_HEAD, what="bb_slot_t")
    src = _patch.sub(src, slab._BB_BODY, slab._BB_BODY + slab._fill(_SLOT, SB="s2", TY="3", X1="R1", SA="s1") + _BB2, what="bb_slot_t's body")
    src = _patch.sub(src, slab._CB_BODY, slab._CB_BODY + slab._fill(_SLOT, SB="sz2", TY="t1", X1="a1", SA="sz1"), what="cb_slot_t's body")
    s1, s2 = ("GSZ(g1)", "GSZ(g2)") if "#define GSZ(g)" in src else ("c_gsize + 3 * g1", "c_gsize + 3 * g2")
    lanes = slab._fill(_LANES, OSZ="const float* osz, " if s1[0] == "G" else "", S1=s1, S2=s2)
    apart = slab._fill(_APART, OSZ="const float* osz, " if s1[0] == "G" else "", S1=s1, S2=s2)
    again = slab._fill(_AGAIN, OSZ="  const float* osz = s.pw + PW_OSIZE;\n" if s1[0] == "G" else "", S1=s1, S2=s2)
    src = _patch.sub(src, slab._BOX_PAIR, _PAIR + lanes + again + apart + slab._BOX_PAIR, what="box_pair")
    src = _patch.sub(src, "(DEFER_BOX && cv_defer(s, pair))", f"surf_apart({'osz, ' if s1[0] == 'G' else ''}g1, t1, p1, q1, g2, p2, q2) || "
                     "((DEFER_BOX || c_gsurf[g1] >= 0 || c_gsurf[g2] >= 0) && cv_defer(s, pair))", what="the pairs for k_ccd")
    new = slab._fill(slab._BOX_NEW, S1=s1, S2=s2).replace("slab_", "surf_").replace("shapes.slab", "shapes.surface")
    src = _pool(src)
    src = _patch.sub(src, slab._BOX_BODY, new + slab._BOX_BODY.split("\n", 1)[1], what="box_pair's body")
    return _patch.sub(src, "<< 5 | s.con_slot[", "<< 8 | s.con_slot[", 2, what="sort_contacts' keys")  # (slots up to 255)
