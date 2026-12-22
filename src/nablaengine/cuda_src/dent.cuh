// @section decl

// (forest_engine.dent) deformable objects: whole-body modes (zero-axis slide dofs) and a soft law per contact
DKC int c_gdent[NGEOMC > 0 ? NGEOMC : 1], c_gdentn[NGEOMC > 0 ? NGEOMC : 1];  // geom: first mode dof (-1), count
DKC int c_bdent[NB];  // body: carries a dent geom
DKC int c_dentk[NV], c_dentg[NV];  // dof: its mode (-1: none) and that mode's geom
DKC float c_plaw[2 * (NPAIR > 0 ? NPAIR : 1)];  // pair: a, p of F = a delta^p (a = 0: none)
DKC float c_plawe[3 * (NPAIR > 0 ? NPAIR : 1)];  // pair: a, p of its end-face law (a = 0: none), the axis geom
DKC float c_tube[NGEOMC > 0 ? NGEOMC : 1];  // geom: a tube's bore radius (-1: not a tube)
DKC float c_pbend[2 * (NPAIR > 0 ? NPAIR : 1)];  // pair: d1, qx of its flat law's bend over (d1 = 0: none)
DKC float c_gdentb[NGEOMC > 0 ? NGEOMC : 1];  // geom: a kind-2 (tube) geom's bore ring amplitude b
#define DENT_LAW(pr) (c_plaw[2 * (pr)] > 0.f)
#define DENT_TUBE(pr) (c_tube[PG2(pr)] >= 0.f && (c_gtype[PG1(pr)] == 1 || c_gtype[PG1(pr)] == 2))
#define DENT_TUBE_BOX(pr) (c_tube[PG1(pr)] >= 0.f && c_gtype[PG2(pr)] == 3)  // a tube against a box
#define DENT_PAIR(pr) (c_gdent[PG1(pr)] >= 0 || c_gdent[PG2(pr)] >= 0)
#define CS_DENT (HAS_CONDIM4 ? 33 : 24)  // adj_contact_one's words: the normal (3) and d bar (1) for the mode dofs
// @section funcs

// (forest_engine.dent) the modes' device functions
// the real orthonormal harmonic k (0: Y00, 1: xy, 2: yz, 3: Y20, 4: xz, 5: x^2 - y^2) at the unit vector e, and its
// polynomial's gradient gr (explicit roundings: the forward and the adjoint's replay give the same bits)
__device__ __forceinline__ float dent_sh(int k, const float* e, float* gr) {
  const float c = 1.0925484305920792f, c20 = 0.31539156525252005f, y00 = 0.28209479177387814f;
  const float x = e[0], y = e[1], z = e[2];
  if (k == 0) { gr[0] = gr[1] = gr[2] = 0.f; return y00; }
  if (k == 1) { gr[0] = RMUL(c, y); gr[1] = RMUL(c, x); gr[2] = 0.f; return RMUL(RMUL(c, x), y); }
  if (k == 2) { gr[0] = 0.f; gr[1] = RMUL(c, z); gr[2] = RMUL(c, y); return RMUL(RMUL(c, y), z); }
  if (k == 3) { gr[0] = gr[1] = 0.f; gr[2] = RMUL(RMUL(6.f, c20), z); return RMUL(c20, RFMA(RMUL(3.f, z), z, -1.f)); }
  if (k == 4) { gr[0] = RMUL(c, z); gr[1] = 0.f; gr[2] = RMUL(c, x); return RMUL(RMUL(c, x), z); }
  gr[0] = RMUL(c, x); gr[1] = -RMUL(c, y); gr[2] = 0.f;
  return RMUL(RMUL(0.5f, c), RSUB(RMUL(x, x), RMUL(y, y)));
}
// a law pair's row D at distance d < 0: the rows keep the pair's solref reference dynamics (k imp, b; refsafe
// timeconst >= 2 h: stable at the step), D sets their static compliance, so that the contact's force at rest is the
// law's a x^p, x = -d (at rest R f = aref per row: nr rows of f = k imp x D); x floored at DENT_XMIN
#define DENT_XMIN 1e-6f
__device__ __forceinline__ float dent_D(float a, float p, float d, float kimp, int nr) {
  return RMUL(a, powf(fmaxf(-d, DENT_XMIN), RSUB(p, 1.f))) / RMUL((float)nr, kimp);
}
// the law (a, p) of a contact of pair pr with normal n: the end-face law where the pair has one and n is within 45 deg
// of the axis geom's z axis (ax: that axis, computed by the caller from the geom's pose), else the side law
__device__ __forceinline__ bool dent_ap(int pr, const float* n, const float* ax, float* a, float* p) {
  const bool end = c_plawe[3 * pr] > 0.f && fabsf(dot3_rn(n, ax)) > 0.70710678f;
  *a = end ? c_plawe[3 * pr] : c_plaw[2 * pr];
  *p = end ? c_plawe[3 * pr + 1] : c_plaw[2 * pr + 1];
  return end;
}
// the side law's bend over (dent_bend, a flat partner): g = 1 + r, r = (x / d1)^(p - qx), F = a x^p / g (g = 1, r = 0
// without one); x = -d floored at DENT_XMIN
__device__ __forceinline__ float dent_g(int pr, bool end, float p, float d, float* r) {
  const float d1 = end ? 0.f : c_pbend[2 * pr];
  *r = 0.f;
  if (!(d1 > 0.f)) return 1.f;
  *r = powf(fmaxf(-d, DENT_XMIN) / d1, RSUB(p, c_pbend[2 * pr + 1]));
  return RADD(1.f, *r);
}

// The tube primitive: a cylinder geom 2 (radius R = sz2[0], half-height h = sz2[1]) with a bore of radius rin (0: solid)
// against a sphere (t1 1, radius sz1[0]) or a capsule (t1 2, radius sz1[0], half-length sz1[1], axis q1 e_z): a body of
// revolution, so its distance field is its (rho, z) cross-section's, the rectangle [rc - w, rc + w] x [-h, h] (rc, w =
// (R + rin) / 2, (R - rin) / 2; 0, R when solid): exact on the outer side, the end faces, the bore and the rims
// (MuJoCo's CCD gives the same for a solid cylinder, through GJK / EPA and, in the adjoint, a dual-number replay).
// A sphere at P: dist = sdf(P) - r, the normal from geom 1 to 2 = -grad sdf, pos = P + n (r + dist / 2). A capsule's
// candidates: its two ends and, when its axis is not along the tube's, its point nearest the axis (the outer side's
// least distance); slot 0 takes the candidate of least sdf, slot 1 the other end when slot 0 is an end (a finger
// lying along the side, on an end face or in the bore touches with both ends), none when slot 0 is the free point
// (a finger across the side touches once). Explicit roundings: the adjoint's replay gives the same bits.
// sdf at local point P (tube frame), the outward normal nl (local), reg 0: a side (outer or bore), 1: an end face, 2: a rim
__device__ __forceinline__ float dent_tube_sdf(const float* P, float R, float h, float rin, float* nl, int* reg) {
  const float rho = sqrtf(RFMA(P[0], P[0], RMUL(P[1], P[1])));
  float ex = 1.f, ey = 0.f;
  if (rho > 1e-12f) { ex = P[0] / rho; ey = P[1] / rho; }
  const float rc = rin > 0.f ? RMUL(0.5f, RADD(R, rin)) : 0.f, w = rin > 0.f ? RMUL(0.5f, RSUB(R, rin)) : R;
  const float dr = RSUB(rho, rc), sr = dr >= 0.f ? 1.f : -1.f, sz = P[2] >= 0.f ? 1.f : -1.f;
  const float qx = RSUB(fabsf(dr), w), qy = RSUB(fabsf(P[2]), h);
  float gr, gz, sd;
  if (qx > 0.f && qy > 0.f) {
    sd = sqrtf(RFMA(qx, qx, RMUL(qy, qy)));
    gr = sr * (qx / sd); gz = sz * (qy / sd); *reg = 2;
  } else if (qx >= qy) { sd = qx; gr = sr; gz = 0.f; *reg = 0; }
  else { sd = qy; gr = 0.f; gz = sz; *reg = 1; }
  nl[0] = RMUL(gr, ex); nl[1] = RMUL(gr, ey); nl[2] = gz;
  return sd;
}
// point p in geom g's frame: u = p - x_g (world), P = R_g^T u (local, not normalised)
__device__ __forceinline__ void dent_local(const float (*gx)[3], const float (*gq)[4], int g, const float* p, float* u,
                                           float* P) {
  for (int t = 0; t < 3; t++) u[t] = RSUB(p[t], gx[g][t]);
  const float qc[4] = {gq[g][0], -gq[g][1], -gq[g][2], -gq[g][3]};
  qrot_rn(qc, u, P);
}
// mode k of geom g at local point P with the geom's outward normal ng there (local; only kind 2 reads it), and (gP,
// gN not null) its gradients in P and ng (local):
// kind 1 (a sphere): Y_k(e), e = P / |P|; gP = (gr - (gr . e) e) / |P|, gN = 0
// kind 2 (a tube, the ring's two n = 2 shapes along the whole length): W (cos 2 theta, sin 2 theta)_k, theta about the
// axis, W = f n_rho, n_rho = ng . e_rho the radial part of the contact's outward normal (1 on the outer side, -1 on the
// bore, 0 on the end faces, between on the rims and for tilted partners: continuous, unlike the distance field's
// region inside the body), f = 1 (n_rho >= 0) or b = c_gdentb (the bore's ring amplitude): the outward normal
// displacement of a ring mode whose radial motion is cos 2 theta outside and b cos 2 theta at the bore
// (explicit roundings in the value: the forward and the adjoint's replay give the same bits)
__device__ __forceinline__ float dent_basis(int g, int k, const float* P, const float* ng, float* gP, float* gN) {
  if (c_tube[g] < 0.f) {
    const float n = sqrtf(dot3_rn(P, P)), inv = n > 1e-12f ? 1.f / n : 0.f;
    float e[3], gr[3];
    for (int t = 0; t < 3; t++) e[t] = RMUL(P[t], inv);
    const float ph = dent_sh(k, e, gr);
    if (gP) {
      const float ge = dot3(gr, e);
      for (int t = 0; t < 3; t++) { gP[t] = (gr[t] - ge * e[t]) * inv; gN[t] = 0.f; }
    }
    return ph;
  }
  const float rho2 = RFMA(P[0], P[0], RMUL(P[1], P[1]));
  if (!(rho2 > 1e-24f)) {
    if (gP) for (int t = 0; t < 3; t++) gP[t] = gN[t] = 0.f;
    return 0.f;
  }
  const float rho = sqrtf(rho2);
  const float c2 = RSUB(RMUL(P[0], P[0]), RMUL(P[1], P[1])) / rho2, s2 = RMUL(2.f, RMUL(P[0], P[1])) / rho2;
  const float nr = RFMA(ng[0], P[0], RMUL(ng[1], P[1])) / rho, f = nr >= 0.f ? 1.f : c_gdentb[g];
  const float W = RMUL(f, nr), tr = k == 0 ? c2 : s2;
  if (gP) {
    const float er0 = P[0] / rho, er1 = P[1] / rho;
    float gt0, gt1;
    if (k == 0) { gt0 = 2.f * P[0] * (1.f - c2) / rho2; gt1 = -2.f * P[1] * (1.f + c2) / rho2; }
    else { gt0 = 2.f * (P[1] - P[0] * s2) / rho2; gt1 = 2.f * (P[0] - P[1] * s2) / rho2; }
    const float tf = tr * f;
    gP[0] = W * gt0 + tf * (ng[0] - nr * er0) / rho;   // d n_rho / dP = (ng_perp - n_rho e_rho) / rho
    gP[1] = W * gt1 + tf * (ng[1] - nr * er1) / rho;
    gP[2] = 0.f;
    gN[0] = tf * er0; gN[1] = tf * er1; gN[2] = 0.f;
  }
  return RMUL(W, tr);
}
// geom g's outward normal sg n (world) in its frame, for kind 2 (kind 1: unused)
__device__ __forceinline__ void dent_nlocal(const float (*gq)[4], int g, const float* n, float sg, float* ng) {
  if (c_tube[g] < 0.f) { ng[0] = ng[1] = ng[2] = 0.f; return; }
  const float qc[4] = {gq[g][0], -gq[g][1], -gq[g][2], -gq[g][3]}, nw[3] = {sg * n[0], sg * n[1], sg * n[2]};
  qrot_rn(qc, nw, ng);
}
// mode k of geom g at point p, the geom's outward normal sg n (n the contact's normal, world)
__device__ __forceinline__ float dent_phi(const float (*gx)[3], const float (*gq)[4], int g, int k, const float* p,
                                          const float* n, float sg) {
  float u[3], P[3], ng[3];
  dent_local(gx, gq, g, p, u, P);
  dent_nlocal(gq, g, n, sg, ng);
  return dent_basis(g, k, P, ng, nullptr, nullptr);
}
// the modes' outward displacement at p on geom g (0: a rigid geom), sum_k phi_k q_k, its outward normal sg n
__device__ __forceinline__ float dent_offset_g(const float (*gx)[3], const float (*gq)[4], const float* qpos, int g,
                                               const float* p, const float* n, float sg) {
  const int d0 = c_gdent[g];
  if (d0 < 0) return 0.f;
  float u[3], P[3], ng[3], off = 0.f;
  dent_local(gx, gq, g, p, u, P);
  dent_nlocal(gq, g, n, sg, ng);
  for (int k = 0; k < c_gdentn[g]; k++) off = RFMA(dent_basis(g, k, P, ng, nullptr, nullptr), qpos[DQADR(d0 + k)], off);
  return off;
}
// a contact of pair at p with normal n (geom 1 to 2: geom 1's outward normal, geom 2's inward)
__device__ __forceinline__ float dent_offset(const float (*gx)[3], const float (*gq)[4], const float* qpos, int pair,
                                             const float* p, const float* n) {
  return RADD(dent_offset_g(gx, gq, qpos, PG1(pair), p, n, 1.f), dent_offset_g(gx, gq, qpos, PG2(pair), p, n, -1.f));
}
struct DentTube {  // a tube contact's replay state for the VJP
  float u, x1l[3], a1l[3], Pl[3], P[3], nl[3], nw[3], sd;
  int cand, reg;  // cand 0, 1: the capsule's end -1, +1 (a sphere: 0), 2: the free point
};
// the contact of `slot` (false: none) into dist, pos, fr, and T
__device__ __forceinline__ bool dent_tube_fwd(int t1, int slot, const float* p1, const float* q1, const float* sz1,
                                              const float* p2, const float* q2, const float* sz2, float rin,
                                              float* dist, float* pos, float* fr, DentTube& T) {
  const float qc[4] = {q2[0], -q2[1], -q2[2], -q2[3]}, r1 = sz1[0], R = sz2[0], h = sz2[1];
  const float d1[3] = {RSUB(p1[0], p2[0]), RSUB(p1[1], p2[1]), RSUB(p1[2], p2[2])};
  qrot_rn(qc, d1, T.x1l);
  int cand = 0, rt;
  float u = 0.f, nt[3];
  if (t1 != 2) {
    if (slot != 0) return false;
    for (int k = 0; k < 3; k++) { T.a1l[k] = 0.f; T.Pl[k] = T.x1l[k]; T.P[k] = p1[k]; }
  } else {
    float a1[3], la[3], Pm[3], Pp[3];
    zaxis_rn(q1, a1);
    qrot_rn(qc, a1, T.a1l);
    const float l = sz1[1];
    for (int k = 0; k < 3; k++) {
      la[k] = RMUL(l, T.a1l[k]);
      Pm[k] = RSUB(T.x1l[k], la[k]);
      Pp[k] = RADD(T.x1l[k], la[k]);
    }
    const float sm = dent_tube_sdf(Pm, R, h, rin, nt, &rt), sp = dent_tube_sdf(Pp, R, h, rin, nt, &rt);
    int best = sp < sm ? 1 : 0;
    float sb = fminf(sm, sp), ui = 0.f;
    const float D2 = RFMA(T.a1l[0], T.a1l[0], RMUL(T.a1l[1], T.a1l[1]));
    if (D2 > 1e-6f) {
      ui = -RFMA(T.x1l[0], T.a1l[0], RMUL(T.x1l[1], T.a1l[1])) / RMUL(l, D2);
      if (ui > -1.f && ui < 1.f) {
        float Pi[3];
        for (int k = 0; k < 3; k++) Pi[k] = RFMA(ui, la[k], T.x1l[k]);
        if (dent_tube_sdf(Pi, R, h, rin, nt, &rt) < sb) best = 2;
      }
    }
    if (slot == 0) cand = best;
    else if (slot == 1 && best != 2) cand = 1 - best;
    else return false;
    u = cand == 0 ? -1.f : cand == 1 ? 1.f : ui;
    for (int k = 0; k < 3; k++) {
      const float lw = RMUL(l, a1[k]);
      T.Pl[k] = cand == 0 ? Pm[k] : cand == 1 ? Pp[k] : RFMA(u, la[k], T.x1l[k]);
      T.P[k] = cand == 0 ? RSUB(p1[k], lw) : cand == 1 ? RADD(p1[k], lw) : RFMA(u, lw, p1[k]);
    }
  }
  T.u = u; T.cand = cand;
  T.sd = dent_tube_sdf(T.Pl, R, h, rin, T.nl, &T.reg);
  qrot_rn(q2, T.nl, T.nw);
  const float n[3] = {-T.nw[0], -T.nw[1], -T.nw[2]};
  *dist = RSUB(T.sd, r1);
  const float hp = RFMA(0.5f, *dist, r1);
  for (int k = 0; k < 3; k++) pos[k] = RFMA(n[k], hp, T.P[k]);
  make_frame(n, fr);
  return true;
}
// A tube (geom 1: R = sz1[0], half-height h = sz1[1], bore rin) against a box (geom 2, half sizes sz2): 19 slots.
// Slots 0..9, the tube's points against the box's exact distance field, five per end face e (slot / 5; 0: -h): four
// fixed in the tube at azimuths 0, 90, 180, 270 deg and the annulus' mid radius (they carry a tube standing on a face
// and lift off once it tilts past ~0.1 deg) and the rim point nearest the box face f the tube's centre lies beyond,
// along f's normal's part across the axis normalised softly (n_perp / sqrt(|n_perp|^2 + eps^2)): the rim's lowest point
// once tilted or lying, the face's centre upright, where MuJoCo's lowest-rim-point direction is undefined (its points
// spin with the tilt's direction). Slot 10, the side's point nearest f the same way at the height of the box's centre
// along the axis, clamped to +-h / 2 (a face pressed on the side touches along a line). Slots 11..18, the box's corners
// against the tube's distance field (a small box, a palm, pressed on the tube). The normal from geom 1 to 2, pos the overlap's midpoint. For the VJP: P (the point),
// lp (a fixed point in the tube frame), nf (f's normal), the side's normal nl (local to the field's geom), its region
#define DENT_SLAB_EPS 0.01f
// the box's distance field at local point P, outside exact; inside, the depth below face kf (sign sf), the face the
// tube's centre lies beyond: the nearest face would flip the normal once a point is past half a thin box's thickness
// (a plate pressed 4 mm into the roll pushed it through)
__device__ __forceinline__ float dent_box_sdf(const float* P, const float* sz, int kf, float sf, float* nl, int* np) {
  float q[3], m[3];
  int n = 0;
  for (int k = 0; k < 3; k++) q[k] = RSUB(fabsf(P[k]), sz[k]);
  for (int k = 0; k < 3; k++) {
    m[k] = q[k] > 0.f ? (P[k] >= 0.f ? q[k] : -q[k]) : 0.f;
    n += q[k] > 0.f;
  }
  *np = n;
  if (n == 0) {
    for (int k = 0; k < 3; k++) nl[k] = k == kf ? sf : 0.f;
    return RSUB(RMUL(sf, P[kf]), sz[kf]);
  }
  const float L = sqrtf(dot3_rn(m, m));
  for (int k = 0; k < 3; k++) nl[k] = m[k] / L;
  return L;
}
struct DentTBox { float P[3], lp[3], nf[3], nl[3], nw[3], Pl[3]; int reg, kf; };
__device__ __forceinline__ void dent_tbox_fwd(int slot, const float* p1, const float* q1, const float* sz1, float rin,
                                              const float* p2, const float* q2, const float* sz2, float* dist, float* pos,
                                              float* fr, DentTBox& T) {
  const float R = sz1[0];
  float m[3];
  if (slot < 11) {
    const float qc[4] = {q2[0], -q2[1], -q2[2], -q2[3]};
    const float d1[3] = {RSUB(p1[0], p2[0]), RSUB(p1[1], p2[1]), RSUB(p1[2], p2[2])};
    float dl[3], nfl[3] = {0.f, 0.f, 0.f}, a[3], dp[3];
    qrot_rn(qc, d1, dl);
    int k = 0;
    float best = fabsf(dl[0]) / sz2[0];
    for (int j = 1; j < 3; j++) {
      const float r = fabsf(dl[j]) / sz2[j];
      if (r > best) { best = r; k = j; }
    }
    nfl[k] = dl[k] >= 0.f ? 1.f : -1.f;
    T.kf = k;
    qrot_rn(q2, nfl, T.nf);
    const int e = slot / 5, j = slot < 10 ? slot % 5 : 4;
    zaxis_rn(q1, a);
    const float hh = RMUL(0.5f, sz1[1]), zb = fminf(fmaxf(-dot3_rn(d1, a), -hh), hh);
    const float zz = slot == 10 ? zb : e ? sz1[1] : -sz1[1];
    if (j < 4) {
      const float rf = RMUL(0.5f, RADD(R, rin)), c4[4] = {1.f, 0.f, -1.f, 0.f}, s4[4] = {0.f, 1.f, 0.f, -1.f};
      float w[3];
      T.lp[0] = RMUL(rf, c4[j]); T.lp[1] = RMUL(rf, s4[j]); T.lp[2] = zz;
      qrot_rn(q1, T.lp, w);
      for (int t = 0; t < 3; t++) T.P[t] = RADD(p1[t], w[t]);
    } else {
      const float na = dot3_rn(T.nf, a);
      float np[3];
      for (int t = 0; t < 3; t++) np[t] = RFMS(na, a[t], T.nf[t]);
      const float sq = sqrtf(RFMA(DENT_SLAB_EPS, DENT_SLAB_EPS, dot3_rn(np, np)));
      for (int t = 0; t < 3; t++) T.P[t] = RSUB(RFMA(zz, a[t], p1[t]), RMUL(R, np[t] / sq));
    }
    for (int t = 0; t < 3; t++) dp[t] = RSUB(T.P[t], p2[t]);
    qrot_rn(qc, dp, T.Pl);
    *dist = dent_box_sdf(T.Pl, sz2, T.kf, nfl[T.kf], T.nl, &T.reg);
    qrot_rn(q2, T.nl, T.nw);  // the box's outward normal at P; the tube's points: normal -nw
    for (int t = 0; t < 3; t++) m[t] = -T.nw[t];
  } else {
    const int k = slot - 11;
    const float v[3] = {(k & 1) ? sz2[0] : -sz2[0], (k & 2) ? sz2[1] : -sz2[1], (k & 4) ? sz2[2] : -sz2[2]};
    const float qc[4] = {q1[0], -q1[1], -q1[2], -q1[3]};
    float w[3], dp[3];
    for (int t = 0; t < 3; t++) T.lp[t] = v[t];
    qrot_rn(q2, v, w);
    for (int t = 0; t < 3; t++) { T.P[t] = RADD(p2[t], w[t]); dp[t] = RSUB(T.P[t], p1[t]); }
    qrot_rn(qc, dp, T.Pl);
    *dist = dent_tube_sdf(T.Pl, R, sz1[1], rin, T.nl, &T.reg);
    qrot_rn(q1, T.nl, T.nw);  // the tube's outward normal at the corner: the normal
    for (int t = 0; t < 3; t++) m[t] = T.nw[t];
  }
  const float hd = RMUL(0.5f, *dist);
  for (int t = 0; t < 3; t++) pos[t] = RFMS(hd, m[t], T.P[t]);
  make_frame(m, fr);
}
// @section tube_adj

// (forest_engine.dent) the tube primitive's replay and VJP (adj_contact_geom's contract: cot = (d bar, p bar, frame
// bar), gb = (x bar 1, tau bar 1, x bar 2, tau bar 2), world, torque form); -1 when the slot has no contact
// nl's Jacobian at local point P transposed onto nlb, added to Pb (side: nl = s e_rho; rim: nl = v / |v|, v = P - Q,
// Q = (rr e_rho, s_z h) on the rim's circle; an end face: constant)
__device__ __forceinline__ void dent_tube_nl_vjp(const float* P, float R, float h, float rin, int reg, const float* nlb,
                                                 float* Pb) {
  const float rho = sqrtf(P[0] * P[0] + P[1] * P[1]);
  if (reg == 1 || !(rho > 1e-12f)) return;
  const float ex = P[0] / rho, ey = P[1] / rho;
  const float rc = rin > 0.f ? 0.5f * (R + rin) : 0.f, w = rin > 0.f ? 0.5f * (R - rin) : R;
  const float sr = rho - rc >= 0.f ? 1.f : -1.f;
  if (reg == 0) {
    const float b0 = sr * nlb[0], b1 = sr * nlb[1], be = b0 * ex + b1 * ey;
    Pb[0] += (b0 - be * ex) / rho;
    Pb[1] += (b1 - be * ey) / rho;
    return;
  }
  const float rr = rc + sr * w, sz = P[2] >= 0.f ? 1.f : -1.f;
  const float v[3] = {(rho - rr) * ex, (rho - rr) * ey, P[2] - sz * h};
  const float L = sqrtf(dot3(v, v)), nl[3] = {v[0] / L, v[1] / L, v[2] / L}, nn = dot3(nl, nlb);
  float vb[3];
  for (int k = 0; k < 3; k++) vb[k] = (nlb[k] - nl[k] * nn) / L;
  const float ve = vb[0] * ex + vb[1] * ey, f = (rho - rr) / rho;
  Pb[0] += ve * ex + f * (vb[0] - ve * ex);
  Pb[1] += ve * ey + f * (vb[1] - ve * ey);
  Pb[2] += vb[2];
}
__device__ __noinline__ int dent_tube_geom(int t1, int slot, const float* p1, const float* q1, const float* sz1,
                                           const float* p2, const float* q2, const float* sz2, float rin, float* dist,
                                           float* pos, float* fr, float* nu, const float* cot, float* gb) {
  DentTube T;
  *nu = __int_as_float(0x7f800000);
  if (cot)
    for (int k = 0; k < 12; k++) gb[k] = 0.f;
  if (!dent_tube_fwd(t1, slot, p1, q1, sz1, p2, q2, sz2, rin, dist, pos, fr, T)) {
    *dist = __int_as_float(0x7f800000);
    return -1;
  }
  const int br = (-0.5f < fr[1] && fr[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
  if (!cot) return br;
  const float r1 = sz1[0], *pb = cot + 1, hp = r1 + 0.5f * (*dist);
  const float n[3] = {-T.nw[0], -T.nw[1], -T.nw[2]};
  float nb[3], nwb[3], nlb[3], Plb[3], t[3], w[3];
  make_frame_vjp(fr, cot + 4, nb);
  const float sdb = cot[0] + 0.5f * dot3(n, pb);  // pos = P + n (r1 + dist / 2), dist = sdf - r1
  for (int k = 0; k < 3; k++) nwb[k] = -(nb[k] + hp * pb[k]);  // n = -nw
  qrot_inv(q2, nwb, nlb);  // nw = R2 nl: tau bar 2 += nw x nw bar
  cross(T.nw, nwb, t);
  for (int k = 0; k < 3; k++) { gb[9 + k] += t[k]; Plb[k] = sdb * T.nl[k]; }  // grad sdf = nl
  dent_tube_nl_vjp(T.Pl, sz2[0], sz2[1], rin, T.reg, nlb, Plb);
  float x1lb[3], a1lb[3], a1b[3] = {0.f, 0.f, 0.f};
  for (int k = 0; k < 3; k++) gb[k] += pb[k];  // pos's P = p1 + u l a1 (world)
  if (t1 == 2) {  // Pl = x1l + u l a1l
    const float l = sz1[1];
    float a1[3];
    zaxis_rn(q1, a1);
    float ub = l * (dot3(T.a1l, Plb) + dot3(a1, pb));
    for (int k = 0; k < 3; k++) { x1lb[k] = Plb[k]; a1lb[k] = T.u * l * Plb[k]; a1b[k] = T.u * l * pb[k]; }
    if (T.cand == 2) {  // the free point u = -N / (l D2), N = x1l_xy . a1l_xy, D2 = |a1l_xy|^2
      const float D2 = T.a1l[0] * T.a1l[0] + T.a1l[1] * T.a1l[1], N = T.x1l[0] * T.a1l[0] + T.x1l[1] * T.a1l[1];
      const float Nb = -ub / (l * D2), D2b = ub * N / (l * D2 * D2);
      for (int k = 0; k < 2; k++) { x1lb[k] += Nb * T.a1l[k]; a1lb[k] += Nb * T.x1l[k] + 2.f * D2b * T.a1l[k]; }
    }
    qrot(q2, a1lb, w);  // a1l = R2' a1: a1 bar += R2 a1l bar, tau bar 2 += (R2 a1l bar) x a1
    cross(w, a1, t);
    for (int k = 0; k < 3; k++) { a1b[k] += w[k]; gb[9 + k] += t[k]; }
    cross(a1, a1b, t);  // a1 = R1 e_z: tau bar 1 += a1 x a1 bar
    for (int k = 0; k < 3; k++) gb[3 + k] += t[k];
  } else {
    for (int k = 0; k < 3; k++) x1lb[k] = Plb[k];
  }
  float r[3];  // x1l = R2' (p1 - p2): w = R2 x1l bar; x bar 1 += w, x bar 2 -= w, tau bar 2 += w x (p1 - p2)
  qrot(q2, x1lb, w);
  for (int k = 0; k < 3; k++) { gb[k] += w[k]; gb[6 + k] -= w[k]; r[k] = p1[k] - p2[k]; }
  cross(w, r, t);
  for (int k = 0; k < 3; k++) gb[9 + k] += t[k];
  return br;
}
// the tube-box replay and VJP (dent_tbox_fwd); stat: the box is static (its cotangent 0)
__device__ __forceinline__ void dent_box_nl_vjp(const float* P, const float* sz, int np, const float* nl,
                                                const float* nlb, float* Pb) {
  if (np < 2) return;  // inside or a face: constant
  float m[3], L = 0.f;
  for (int k = 0; k < 3; k++) { const float q = fabsf(P[k]) - sz[k]; m[k] = q > 0.f ? q : 0.f; L += m[k] * m[k]; }
  L = sqrtf(L);
  const float nn = dot3(nl, nlb);
  for (int k = 0; k < 3; k++) if (m[k] > 0.f) Pb[k] += (nlb[k] - nl[k] * nn) / L;
}
__device__ __noinline__ int dent_tbox_geom(int slot, const float* p1, const float* q1, const float* sz1, float rin,
                                           const float* p2, const float* q2, const float* sz2, bool stat, float* dist,
                                           float* pos, float* fr, float* nu, const float* cot, float* gb) {
  DentTBox T;
  *nu = __int_as_float(0x7f800000);
  dent_tbox_fwd(slot, p1, q1, sz1, rin, p2, q2, sz2, dist, pos, fr, T);
  const int br = (-0.5f < fr[1] && fr[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
  if (!cot) return br;
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
  const bool tp = slot < 11;
  const float sg = tp ? -1.f : 1.f, *pb = cot + 1, sd = *dist;  // the normal m = sg nw
  float m[3], nb[3], mb[3], nwb[3], nlb[3], Plb[3], Pb[3], w[3], t[3], r[3];
  for (int k = 0; k < 3; k++) m[k] = sg * T.nw[k];
  make_frame_vjp(fr, cot + 4, nb);
  const float sdb = cot[0] - 0.5f * dot3(m, pb);  // pos = P - m sd / 2
  for (int k = 0; k < 3; k++) { mb[k] = nb[k] - 0.5f * sd * pb[k]; nwb[k] = sg * mb[k]; Pb[k] = pb[k]; }
  // the field's geom G (the box for the tube's points, the tube for the box's corners): nw = R_G nl, Pl = R_G' (P - p_G)
  const float *pG = tp ? p2 : p1, *qG = tp ? q2 : q1;
  float* gG = tp ? gb + 6 : gb;
  qrot_inv(qG, nwb, nlb);
  cross(T.nw, nwb, t);
  for (int k = 0; k < 3; k++) { gG[3 + k] += t[k]; Plb[k] = sdb * T.nl[k]; }
  if (tp) dent_box_nl_vjp(T.Pl, sz2, T.reg, T.nl, nlb, Plb);
  else dent_tube_nl_vjp(T.Pl, sz1[0], sz1[1], rin, T.reg, nlb, Plb);
  qrot(qG, Plb, w);
  for (int k = 0; k < 3; k++) { Pb[k] += w[k]; gG[k] -= w[k]; r[k] = T.P[k] - pG[k]; }
  cross(w, r, t);
  for (int k = 0; k < 3; k++) gG[3 + k] += t[k];
  if (!tp) {  // the corner P = p2 + R2 v
    qrot(q2, T.lp, w);
    cross(w, Pb, t);
    for (int k = 0; k < 3; k++) { gb[6 + k] += Pb[k]; gb[9 + k] += t[k]; }
  } else if (slot < 10 && slot % 5 < 4) {  // a fixed point P = p1 + R1 lp
    qrot(q1, T.lp, w);
    cross(w, Pb, t);
    for (int k = 0; k < 3; k++) { gb[k] += Pb[k]; gb[3 + k] += t[k]; }
  } else {  // the soft rim point P = p1 + zz a - R np / s, np = nf - (nf . a) a
    float a[3], np[3], npb[3], eb[3], ab[3], nfb[3];
    zaxis_rn(q1, a);
    const float d12[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]}, hh = 0.5f * sz1[1], z0 = dot3(d12, a);
    const float zz = slot == 10 ? fminf(fmaxf(z0, -hh), hh) : slot / 5 ? sz1[1] : -sz1[1];
    const float R = sz1[0], na = dot3(T.nf, a);
    for (int k = 0; k < 3; k++) np[k] = T.nf[k] - na * a[k];
    const float sq = sqrtf(DENT_SLAB_EPS * DENT_SLAB_EPS + dot3(np, np));
    for (int k = 0; k < 3; k++) eb[k] = -R * Pb[k];
    const float ne = dot3(np, eb);
    for (int k = 0; k < 3; k++) npb[k] = eb[k] / sq - np[k] * ne / (sq * sq * sq);
    const float pa = dot3(npb, a);
    for (int k = 0; k < 3; k++) {
      ab[k] = zz * Pb[k] - pa * T.nf[k] - na * npb[k];
      nfb[k] = npb[k] - a[k] * pa;  // nf = R2 nf_l
      gb[k] += Pb[k];
    }
    if (slot == 10 && z0 > -hh && z0 < hh) {  // zz = (p2 - p1) . a, free
      const float zb = dot3(a, Pb);
      for (int k = 0; k < 3; k++) { gb[6 + k] += zb * a[k]; gb[k] -= zb * a[k]; ab[k] += zb * d12[k]; }
    }
    cross(a, ab, t);
    for (int k = 0; k < 3; k++) gb[3 + k] += t[k];
    cross(T.nf, nfb, t);
    for (int k = 0; k < 3; k++) gb[9 + k] += t[k];
  }
  if (stat)
    for (int k = 6; k < 12; k++) gb[k] = 0.f;
  return br;
}
// @section collide_tube
  if (DENT_TUBE(pair)) {  // (forest_engine.dent) a sphere or capsule against a tube: dent_tube_fwd
    for (int sl = 0; sl < 2; sl++) {
      float dist, pos[3], fr[9];
      DentTube T;
      if (!dent_tube_fwd(t1, sl, p1, q1, sz1, p2, q2, sz2, c_tube[g2], &dist, pos, fr, T)) continue;
#ifdef PMARGIN
      if (dist < PMARGIN(pair)) add_contact(s, pair, sl, dist, pos, fr);
#else
      if (dist < 0.f) add_contact(s, pair, sl, dist, pos, fr);
#endif
    }
    return;
  }
  if (DENT_TUBE_BOX(pair)) {  // (forest_engine.dent) a tube against a box: dent_tbox_fwd
    for (int sl = 0; sl < 19; sl++) {
      float dist, pos[3], fr[9];
      DentTBox T;
      dent_tbox_fwd(sl, p1, q1, sz1, c_tube[g1], p2, q2, sz2, &dist, pos, fr, T);
#ifdef PMARGIN
      if (dist < PMARGIN(pair)) add_contact(s, pair, sl, dist, pos, fr);
#else
      if (dist < 0.f) add_contact(s, pair, sl, dist, pos, fr);
#endif
    }
    return;
  }
