__device__ __forceinline__ void normalize3_rn(float* v) {
  float n = sqrtf(dot3_rn(v, v));
  if (n > 0.f) { v[0] /= n; v[1] /= n; v[2] /= n; }
}

// MuJoCo's orthogonals(a) / make_frame(a): rows n, b, c (explicit roundings, as all of the contact geometry below:
// the adjoint's replay computes the same bits, see source.DEVICE)
__device__ __forceinline__ void make_frame(const float* n, float* fr) {
  const bool uy = -0.5f < n[1] && n[1] < 0.5f;
  float b[3] = {0.f, uy ? 1.f : 0.f, uy ? 0.f : 1.f};
  const float d = uy ? n[1] : n[2];
  for (int k = 0; k < 3; k++) b[k] = RFMS(n[k], d, b[k]);
  normalize3_rn(b);
  float c[3];
  cross_rn(n, b, c);
  for (int k = 0; k < 3; k++) { fr[k] = n[k]; fr[3 + k] = b[k]; fr[6 + k] = c[k]; }
}

// @slot terrain_mat_decl
// slot: which contact of the pair this is (the tape's contact table, tape.py): the end e of a plane-capsule pair
// (0: +axis, 1: -axis), the candidate e = 0..3 of a parallel capsule-capsule pair, a box corner / clip point; else 0.
// (The atomicAdd's result in divergent code: see UNIFORM)
#if FEAT_CAPACITY_DIAG
#ifdef ELLIPTIC
#define CAP_ROWS(d) ((d) >= 3 ? ((d) == 4 ? 4 : 3) : 1)
#else
#define CAP_ROWS(d) ((d) >= 3 ? ((d) == 4 ? 6 : 4) : 1)
#endif
#endif
// @slot foot_offset_dev
template <class S>
__device__ __forceinline__ bool add_contact(S& s, int pair, int slot, float dist, const float* pos,
                                            const float* frame) {
  int c = atomicAdd(&s.ncon, 1);
#if FEAT_CAPACITY_DIAG
  if (c >= MAXCON) {
    atomicAdd(&s.cap_xrows, CAP_ROWS(PDIM(pair)) ROLL_NR(pair));
    return false;
  }
#else
  if (c >= MAXCON) return false;
#endif
  s.con_pair[c] = pair;
  s.con_slot[c] = (unsigned char)slot;
#if HAS_TERRAIN
  s.con_elem[c] = (unsigned short)(slot >> 8);
#if TERRAIN_HF_NATIVE
  s.con_aux[c] = 0u;
#endif
#endif
  s.con_dim[c] = PDIM(pair);
  s.con_dist[c] = dist;
  for (int k = 0; k < 3; k++) s.con_pos[c][k] = pos[k];
  for (int k = 0; k < 9; k++) s.con_frame[c][k] = frame[k];
  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);
  return true;
}

// a contact from the sphere core (sphere-sphere, sphere-capsule, capsule-capsule): frame from the normal n, and the tape's
// min_nu (nu: the centre or axis distance)
template <class S>
__device__ __forceinline__ void add_sphere_contact(S& s, int pair, int slot, float nu, float dist, const float* pos,
                                                   const float* n) {
  float fr[9];
  make_frame(n, fr);
  if (add_contact(s, pair, slot, dist, pos, fr)) atomicMin(&s.min_nu_bits, __float_as_int(nu));
}

// A pair's contacts collected before they enter a world's table: the narrow phases of the pairs the split forward
// computes in k_ccd (box-box, capsule-box, convex) write into a CSink in every path (one instantiation: the fused and
// the split forward run the same code), then sink_flush (or k_ccd) adds them
#ifndef CSINK_DEFINED
#define CSINK_DEFINED
#define SINK_MAX 8
struct CSink {
  int n, unsupported;
  int slot[SINK_MAX];
  float dist[SINK_MAX], pos[SINK_MAX][3], fr[SINK_MAX][9];
};
#endif
__device__ __forceinline__ bool add_contact(CSink& o, int pair, int slot, float dist, const float* pos,
                                            const float* frame) {
  (void)pair;
  if (o.n >= SINK_MAX) { o.unsupported |= 4; return false; }
  o.slot[o.n] = slot;
  o.dist[o.n] = dist;
  for (int k = 0; k < 3; k++) o.pos[o.n][k] = pos[k];
  for (int k = 0; k < 9; k++) o.fr[o.n][k] = frame[k];
  o.n++;
  return true;
}
template <class S>
__device__ __forceinline__ void flag_unsupported(S& s, int bits) { atomicOr(&s.unsupported, bits); }
__device__ __forceinline__ void flag_unsupported(CSink& o, int bits) { o.unsupported |= bits; }
template <class S>
__device__ __forceinline__ void sink_flush(S& s, int pair, const CSink& o) {
  for (int i = 0; i < o.n; i++) add_contact(s, pair, o.slot[i], o.dist[i], o.pos[i], o.fr[i]);
  if (o.unsupported) atomicOr(&s.unsupported, o.unsupported);
}

// world pose (centre gx, rotation quaternion gq) of collision geom g on its body's pose (Qb, Xb): the forward's
// geom_poses and the adjoint's replay (adjoint.py adj_contacts)
__device__ __forceinline__ void geom_pose(int g, const float* Qb, const float* Xb, float* gx, float* gq) {
  float t[3];
  qrot_rn(Qb, c_gpos + 3 * g, t);
  for (int i = 0; i < 3; i++) gx[i] = RADD(Xb[i], t[i]);
  qmul_rn(Qb, c_gquat + 4 * g, gq);
}

// the broad phase's per-pair test: collide_pair's first test (bounding spheres, a plane against the other geom's sphere)
// with a relative slack of 1e-5, so that it keeps every pair collide_pair keeps; fn: the only plane's normal (FLOOR_G)
template <class S>
__device__ __forceinline__ bool pair_bound(const S& s, int pr, const float* fn) {
  int g1 = PG1(pr), g2 = PG2(pr);
  float dif[3] = {RSUB(s.gx[g2][0], s.gx[g1][0]), RSUB(s.gx[g2][1], s.gx[g1][1]), RSUB(s.gx[g2][2], s.gx[g1][2])};
  if (PPLANE(pr)) {
#if HAS_TERRAIN && !TERRAIN_FLOOR
    return false;  // (terrain build: the terrain replaces the floor)
#endif
#if FLOOR_G >= 0
    const float* n = fn;
#else
    float n[3];
    zaxis_rn(s.gq[g1], n);
#endif
    return dot3(dif, n) <= RFMA(c_grbound[g2], 1.f + 1e-5f, 1e-6f);
  }
  float rb = RADD(c_grbound[g1], c_grbound[g2]);
  return dot3(dif, dif) <= RFMA(RMUL(rb, rb), 1.f + 1e-5f, 1e-12f);
}

// @slot body_params_geom
// world poses of the collision geoms (position, rotation quaternion) from the body poses
template <class S>
__device__ __forceinline__ void geom_poses(S& s, int lane) {
  for (int g = lane; g < NGEOMC; g += 32) {
    int b = c_gbody[g];
#if NFIX
    if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.gx[g], s.gq[g]); continue; }
#endif
#if FEAT_SOLE
    geom_pose_sole(g, s.Q[b], s.X[b], s.gx[g], s.gq[g], s.pw[PW_SOLE]);  // (body_params)
#else
    geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);
#endif
  }
}

// a fixture's placement from its 7 com words (translation, quaternion; an all-zero quaternion: identity)
__device__ __forceinline__ void fix_load(const float* c, float* q, float* x) {
  for (int k = 0; k < 3; k++) x[k] = c[k];
  float n = c[3] * c[3] + c[4] * c[4] + c[5] * c[5] + c[6] * c[6];
  if (n == 0.f) { q[0] = 1.f; q[1] = q[2] = q[3] = 0.f; return; }
  n = rsqrtf(n);
  for (int k = 0; k < 4; k++) q[k] = c[3 + k] * n;
}
template <class S>
__device__ __forceinline__ void load_fixtures(S& s, const float* com, int w, int lane) {
#if NFIX
  for (int i = lane; i < NFIX; i += 32) fix_load(com + (size_t)w * COM_WORDS + 3 + 7 * i, s.fixq[i], s.fixx[i]);
#endif
}

// returns the centre distance nu = |p2 - p1| (the tape's min_nu: the contact normal's derivative is of order 1 / nu)
__device__ __forceinline__ float sphere_sphere(const float* p1, float r1, const float* p2, float r2, float* dist,
                                               float* pos, float* n) {
  float dir[3] = {RSUB(p2[0], p1[0]), RSUB(p2[1], p1[1]), RSUB(p2[2], p1[2])};
  float d = sqrtf(dot3_rn(dir, dir));
  if (d == 0.f) { n[0] = 1.f; n[1] = 0.f; n[2] = 0.f; } else { for (int k = 0; k < 3; k++) n[k] = dir[k] / d; }
  *dist = RSUB(d, RADD(r1, r2));
  float hp = RFMA(0.5f, *dist, r1);
  for (int k = 0; k < 3; k++) pos[k] = RFMA(n[k], hp, p1[k]);
  return d;
}

// The contact geometry of the mjlab model's primitives (MuJoCo Warp's collision_primitive_core), shared by the
// forward's collide_pair and the adjoint's replay (adjoint_contact.adj_contact_geom): the intermediates the VJP needs
// are outputs (the forward drops them).

// a sphere of radius r at c on the plane through p1 with normal n (plane-sphere; plane-capsule: an end of the
// capsule): the distance, and the contact point pos, midway in the penetration
__device__ __forceinline__ float plane_point(const float* p1, const float* n, const float* c, float r, float* pos) {
  float dist = RSUB(RSUB(dot3_rn(c, n), dot3_rn(p1, n)), r), hp = RFMA(0.5f, dist, r);
  for (int k = 0; k < 3; k++) pos[k] = RFMS(n[k], hp, c[k]);
  return dist;
}

// the frame of a plane-capsule contact: rows n, b = the capsule axis projected on the plane and normalized, n x b;
// returns the projection's length. MuJoCo C (mjc_PlaneCapsule, mju_makeFrame) keeps the projected axis at every tilt:
// its 0.5 test is on the axis before the projection, which has length 1. MuJoCo Warp tests the projection and falls
// back to make_frame's basis below 0.5, which turns the friction pyramid of a capsule tilted more than 60 degrees.
// Below 1e-6 the projection has no direction in float32 (an upright capsule) and make_frame's basis is used.
__device__ __forceinline__ float plane_capsule_frame(const float* n, const float* axis, float* fr) {
  float na = dot3_rn(n, axis), b[3];
  for (int k = 0; k < 3; k++) b[k] = RFMS(n[k], na, axis[k]);
  float bn = sqrtf(dot3_rn(b, b));
  if (bn > 0.f) for (int k = 0; k < 3; k++) b[k] /= bn;
  if (bn < 1e-6f) {
    b[0] = 0.f; b[1] = 0.f; b[2] = 0.f;
    if (-0.5f < n[1] && n[1] < 0.5f) b[1] = 1.f; else b[2] = 1.f;
  }
  float c[3];
  cross_rn(n, b, c);
  for (int k = 0; k < 3; k++) { fr[k] = n[k]; fr[3 + k] = b[k]; fr[6 + k] = c[k]; }
  return bn;
}

// end e of a capsule (centre p, unit axis, half length hl): e = 0 the +axis end, 1 the -axis end
__device__ __forceinline__ void capsule_end(const float* p, const float* axis, float hl, int e, float* ce) {
  for (int k = 0; k < 3; k++) {
    float l = RMUL(axis[k], hl);
    ce[k] = e == 0 ? RADD(p[k], l) : RSUB(p[k], l);
  }
}

@@PRIM_COLLIDE_DEVICE@@  if (n > 8) { flag_unsupported(s, 2); n = 8; }
  {  // no point deeper than the separating-axis overlap sep (the boxes' largest penetration): near-parallel faces
     // can select an edge-edge axis from a nearly vanishing cross product (float32), whose clipping then reports
     // corner distances (4.7 cm) as depths. MuJoCo C gives the face's 4 points there; MuJoCo Warp has the same issue
    const float tol = 1e-4f * fmaxf(fmaxf(fmaxf(s1[0], s1[1]), s1[2]), fmaxf(fmaxf(s2[0], s2[1]), s2[2]));
    int k = 0;
    for (int i = 0; i < n; i++) {
      if (depth[i] < -(sep + tol)) continue;
      if (k != i) { depth[k] = depth[i]; for (int t = 0; t < 3; t++) pts[k][t] = pts[i][t]; }
      k++;
    }
    n = k;
  }
  float fr[9];
  make_frame(nrm, fr);
#if BOX_BOX_CCD
  // MuJoCo Warp collides box-box with GJK/EPA (native CCD): one contact at the minimum-penetration axis, which is the
  // separating-axis result above, unless multiccd finds two faces within 0.0889 rad of facing each other or an edge
  // within that angle of lying on a face; those near-aligned cases are flagged (bit 8), not emulated
  const float ftol = 0.99605107f, etol = 0.08878297f;  // cos(0.0889), sin(0.0889)
  bool multi = false;
  if (code < 12) {  // face of one box against a vertex of the other: any axis of the vertex box near-perpendicular to n
    const float* Rv = (code / 6) ? R1 : R2;
    for (int k = 0; k < 3; k++) {
      float c = fabsf(Rv[k] * nrm[0] + Rv[3 + k] * nrm[1] + Rv[6 + k] * nrm[2]);
      if (c > ftol || c < etol) multi = true;
    }
    int best = -1;
    for (int i = 0; i < n; i++) if (depth[i] < 0.f && (best < 0 || depth[i] < depth[best])) best = i;
    if (multi) flag_unsupported(s, 8);
    if (best < 0) return;
    float pl[3] = {pts[best][0], pts[best][1], pts[best][2] + hz}, pc[3];
    mv3(rw, pl, pc);
    for (int k = 0; k < 3; k++) pc[k] += pw[k];
    add_contact(s, pair, 0, depth[best], pc, fr);
  } else {  // edge-edge: the midpoint of the two edges' closest points
    int e1 = (code - 12) / 3, e2 = (code - 12) % 3;
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        float c = fabsf(R1[a] * R2[b] + R1[3 + a] * R2[3 + b] + R1[6 + a] * R2[6 + b]);
        if (a != e1 && b != e2 && c > ftol) multi = true;      // adjacent faces facing each other
        if (a == e1 && b != e2 && c < etol) multi = true;      // edge 1 lying on a face of box 2
        if (b == e2 && a != e1 && c < etol) multi = true;      // edge 2 lying on a face of box 1
      }
    if (multi) flag_unsupported(s, 8);
    float l1[3], l2[3], c1[3], c2[3], d1[3], d2[3];
    for (int k = 0; k < 3; k++) {
      l1[k] = k == e1 ? 0.f : ((cle1 & (1 << k)) ? s1[k] : -s1[k]);
      l2[k] = k == e2 ? 0.f : ((cle2 & (1 << k)) ? s2[k] : -s2[k]);
    }
    mv3(R1, l1, c1);
    mv3(R2, l2, c2);
    for (int k = 0; k < 3; k++) {
      c1[k] += p1[k]; c2[k] += p2[k];
      d1[k] = R1[3 * k + e1] * s1[e1]; d2[k] = R2[3 * k + e2] * s2[e2];
    }
    // closest points of the segments c1 + t1 d1, c2 + t2 d2 with t in [-1, 1]
    float r[3] = {c1[0] - c2[0], c1[1] - c2[1], c1[2] - c2[2]};
    float a11 = dot3(d1, d1), a12 = dot3(d1, d2), a22 = dot3(d2, d2), b1 = dot3(d1, r), b2 = dot3(d2, r);
    float det = a11 * a22 - a12 * a12, t1 = 0.f, t2 = 0.f;
    if (det > 1e-12f) t1 = fminf(fmaxf((a12 * b2 - a22 * b1) / det, -1.f), 1.f);
    t2 = fminf(fmaxf((b2 + a12 * t1) / a22, -1.f), 1.f);
    t1 = fminf(fmaxf((a12 * t2 - b1) / a11, -1.f), 1.f);
    float pc[3];
    for (int k = 0; k < 3; k++) pc[k] = 0.5f * (c1[k] + t1 * d1[k] + c2[k] + t2 * d2[k]);
    if (sep > 0.f) add_contact(s, pair, 0, -sep, pc, fr);
  }
#else
  for (int i = 0; i < n; i++) {
    if (!(depth[i] < 0.f)) continue;
    float pl[3] = {pts[i][0], pts[i][1], pts[i][2] + hz}, pc[3];
    mv3(rw, pl, pc);
    for (int k = 0; k < 3; k++) pc[k] += pw[k];
    add_contact(s, pair, i, depth[i], pc, fr);
  }
#endif
}

// @slot surf_pairs
#if HAS_BOX
// capsule-box (t1 2) or box-box (t1 3) into o: inlined into k_ccd to eliminate ABI spills
__device__ __forceinline__ void box_pair(int g1, int t1, const float* p1, const float* q1, int g2, const float* p2,
                                         const float* q2, CSink& o) {
  o.n = 0; o.unsupported = 0;
#if FEAT_SURFACES
  if (const int sc = surf_of(c_gsize + 3 * g2); sc >= 0) { surf_pair(sc, false, t1, p1, q1, c_gsize + 3 * g1, p2, q2, o); return; }
  if (t1 == 3)
    if (const int sc = surf_of(c_gsize + 3 * g1); sc >= 0) { surf_pair(sc, true, 3, p2, q2, c_gsize + 3 * g2, p1, q1, o); return; }
#endif
  float R2[9];
  quat2mat(q2, R2);
  if (t1 == 2) {
    float a1[3];
    zaxis_rn(q1, a1);
    capsule_box(o, 0, p1, a1, c_gsize[3 * g1], c_gsize[3 * g1 + 1], p2, R2, c_gsize + 3 * g2);
  } else {
    float R1[9];
    quat2mat(q1, R1);
    box_box(o, 0, p1, R1, c_gsize + 3 * g1, p2, R2, c_gsize + 3 * g2);
  }
}
#endif
@@OBB_DEVICE@@
@@CONVEX_DEVICE@@
// the split forward's k_pre_a queues a convex pair for k_ccd (host.py: its overload for SimP); else computed here
template <class S>
__device__ __forceinline__ bool cv_defer(S&, int) { return false; }

#if FEAT_SURFACES
#define SLOT_BITS 8  // (a surface has up to 256 slots)
#else
#define SLOT_BITS 5
#endif
// the contacts in canonical order: by (pair, slot) (unique keys), so that the order does not depend on the order in
// which they were found (k_ccd's atomics); lane l moves its contacts l, l + 32, .. through registers in 3 passes
// (scalars, pos + frame[0..2], frame[3..8]: <= 6*CPL regs live at once, 3 barriers instead of 152 regs or 34 barriers)
template <class S>
__device__ void sort_contacts(S& s, int lane, [[maybe_unused]] float* rec = nullptr, [[maybe_unused]] const float (*sp)[4] = nullptr) {
  const int n = min(s.ncon, MAXCON);
  int key[CPL], rank[CPL];
#pragma unroll
  for (int h = 0; h < CPL; h++) {
    const int c = lane + 32 * h;
    key[h] = c < n ? (s.con_pair[c] << SLOT_BITS | s.con_slot[c]) : 0x7fffffff;
    rank[h] = 0;
  }
  for (int j = 0; j < n; j++) {
    const int kj = s.con_pair[j] << SLOT_BITS | s.con_slot[j];
#pragma unroll
    for (int h = 0; h < CPL; h++) rank[h] += (kj < key[h] || (kj == key[h] && j < lane + 32 * h)) ? 1 : 0;
  }
#ifdef OFF_SPOINT
  if (rec && sp)  // tape: the points of the contacts on smooth surfaces, in the sorted order (0: another contact)
    for (int c = lane, h = 0; c < MAXCON; c += 32, h++) {
      const bool on = c < n && (c_gsurf[PG1(s.con_pair[c])] >= 0 || c_gsurf[PG2(s.con_pair[c])] >= 0);
      for (int t = 0; t < 4; t++) __stcs(rec + OFF_SPOINT + 4 * (c < n ? rank[h] : c) + t, on ? sp[c][t] : 0.f);
    }
#endif
  {
    int pr[CPL], dm[CPL];
    unsigned char sl[CPL];
    float mu[CPL], ds[CPL];
#if HAS_TERRAIN
    unsigned short el[CPL];  // (forest_engine.terrain: the terrain element)
#if TERRAIN_HF_NATIVE
    unsigned ax[CPL];  // (the native candidate id)
#endif
#endif
#pragma unroll
    for (int h = 0; h < CPL; h++) {
      const int c = lane + 32 * h;
      if (c < n) {
        pr[h] = s.con_pair[c]; sl[h] = s.con_slot[c]; dm[h] = s.con_dim[c]; mu[h] = s.con_mu[c]; ds[h] = s.con_dist[c];
#if HAS_TERRAIN
        el[h] = s.con_elem[c];
#if TERRAIN_HF_NATIVE
        ax[h] = s.con_aux[c];
#endif
#endif
      }
    }
    __syncwarp();
#pragma unroll
    for (int h = 0; h < CPL; h++) {
      if (lane + 32 * h < n) {
        const int r = rank[h];
        s.con_pair[r] = pr[h]; s.con_slot[r] = sl[h]; s.con_dim[r] = dm[h]; s.con_mu[r] = mu[h]; s.con_dist[r] = ds[h];
#if HAS_TERRAIN
        s.con_elem[r] = el[h];
#if TERRAIN_HF_NATIVE
        s.con_aux[r] = ax[h];
#endif
#endif
      }
    }
  }
  {
    float buf[CPL][6];
#pragma unroll
    for (int h = 0; h < CPL; h++) {
      const int c = lane + 32 * h;
      if (c < n) {
        for (int k = 0; k < 3; k++) buf[h][k] = s.con_pos[c][k];
        for (int k = 0; k < 3; k++) buf[h][3 + k] = s.con_frame[c][k];
      }
    }
    __syncwarp();
#pragma unroll
    for (int h = 0; h < CPL; h++) {
      if (lane + 32 * h < n) {
        const int r = rank[h];
        for (int k = 0; k < 3; k++) s.con_pos[r][k] = buf[h][k];
        for (int k = 0; k < 3; k++) s.con_frame[r][k] = buf[h][3 + k];
      }
    }
  }
  {
    float buf[CPL][6];
#pragma unroll
    for (int h = 0; h < CPL; h++) {
      const int c = lane + 32 * h;
      if (c < n) for (int k = 0; k < 6; k++) buf[h][k] = s.con_frame[c][3 + k];
    }
    __syncwarp();
#pragma unroll
    for (int h = 0; h < CPL; h++) {
      if (lane + 32 * h < n) {
        const int r = rank[h];
        for (int k = 0; k < 6; k++) s.con_frame[r][3 + k] = buf[h][k];
      }
    }
  }
  __syncwarp();
}

// @slot terrain_dev
template <class S>
__device__ DK_INL_COLLIDE void collide_pair(S& s, int pair) {
  int g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1], t2 = c_gtype[g2];
  float p1[3], q1[4], p2[3], q2[4];
  for (int k = 0; k < 3; k++) { p1[k] = s.gx[g1][k]; p2[k] = s.gx[g2][k]; }
  for (int k = 0; k < 4; k++) { q1[k] = s.gq[g1][k]; q2[k] = s.gq[g2][k]; }
  const float* sz1 = c_gsize + 3 * g1;
  const float* sz2 = c_gsize + 3 * g2;
  if (t1 == 0) {  // plane (the floor): normal = its z axis
    float n[3];
    zaxis_rn(q1, n);
    float dif[3] = {RSUB(p2[0], p1[0]), RSUB(p2[1], p1[1]), RSUB(p2[2], p1[2])};
    if (dot3_rn(dif, n) > c_grbound[g2]) return;  // the other geom's bounding sphere is above the plane
    if (t2 == 1) {
      float pos[3], fr[9];
      float dist = plane_point(p1, n, p2, sz2[0], pos);
      make_frame(n, fr);
      if (dist < 0.f) add_contact(s, pair, 0, dist, pos, fr);
    } else if (t2 == 2) {
      float axis[3], fr[9];
      zaxis_rn(q2, axis);
      plane_capsule_frame(n, axis, fr);
      for (int e = 0; e < 2; e++) {
        float ce[3], pos[3];
        capsule_end(p2, axis, sz2[1], e, ce);
        float dist = plane_point(p1, n, ce, sz2[0], pos);
        if (dist < 0.f) add_contact(s, pair, e, dist, pos, fr);
      }
    }
#if HAS_BOX
    else if (t2 == 3) {
      float fr[9], R2[9], cd = dot3(p2, n) - dot3(p1, n);
      make_frame(n, fr);
      quat2mat(q2, R2);
      const float ax0[3] = {R2[0] * sz2[0], R2[3] * sz2[0], R2[6] * sz2[0]};
      const float ax1[3] = {R2[1] * sz2[1], R2[4] * sz2[1], R2[7] * sz2[1]};
      const float ax2[3] = {R2[2] * sz2[2], R2[5] * sz2[2], R2[8] * sz2[2]};
      // (NablaMimic, as MuJoCo C's mjc_PlaneBox) a corner on the far side of the box's centre from the plane is
      // skipped, and at most 4 corners are taken, in corner order: they differ from all 8 only when the box has sunk
      // past its centre (a thin plate under a load), where MuJoCo Warp's rule gives 5 to 8
      int pb_n = 0;
      for (int i = 0; i < 8 && pb_n < 4; i++) {
        const float s0 = (i & 1) ? 1.f : -1.f, s1 = (i & 2) ? 1.f : -1.f, s2 = (i & 4) ? 1.f : -1.f;
        float cw[3] = {s0 * ax0[0] + s1 * ax1[0] + s2 * ax2[0],
                       s0 * ax0[1] + s1 * ax1[1] + s2 * ax2[1],
                       s0 * ax0[2] + s1 * ax1[2] + s2 * ax2[2]};
        float ld = dot3(n, cw);
        if (ld > 0.f) continue;
        float dist = cd + ld, pos[3];
        for (int k = 0; k < 3; k++) pos[k] = cw[k] + p2[k] - 0.5f * n[k] * dist;
        if (dist < 0.f) { add_contact(s, pair, i, dist, pos, fr); pb_n++; }
      }
    }
#endif
#if HAS_MESH
    else if (t2 == 4 && !cv_defer(s, pair)) {
      CSink o;
      CV_PLANE(p1, n, g2, p2, q2, o);
      sink_flush(s, pair, o);
    }
#endif
    return;
  }
  {  // bounding spheres (geom_rbound) do not overlap: no contact at zero margin
    float dif[3] = {RSUB(p2[0], p1[0]), RSUB(p2[1], p1[1]), RSUB(p2[2], p1[2])}, rb = RADD(c_grbound[g1], c_grbound[g2]);
    if (dot3_rn(dif, dif) > RMUL(rb, rb)) return;
  }
  if (t1 == 1 && t2 == 1) {  // sphere-sphere
    float dist, pos[3], n[3];
    float nu = sphere_sphere(p1, sz1[0], p2, sz2[0], &dist, pos, n);
    if (dist < 0.f) add_sphere_contact(s, pair, 0, nu, dist, pos, n);
    return;
  }
  if (t1 == 1 && t2 == 2) {  // sphere-capsule (MuJoCo Warp's sphere_capsule: closest point of the segment)
    float axis[3], a[3], ab[3], ap[3], gam, t, pt[3], dist, pos[3], n[3];
    zaxis_rn(q2, axis);
    segment_point(p1, p2, axis, sz2[1], a, ab, ap, &gam, &t, pt);
    float nu = sphere_sphere(p1, sz1[0], pt, sz2[0], &dist, pos, n);
    if (dist < 0.f) add_sphere_contact(s, pair, 0, nu, dist, pos, n);
    return;
  }
  if (t1 == 2 && t2 == 2) {  // capsule-capsule
    CapCap cc;
    capcap_setup(p1, q1, sz1[1], p2, q2, sz2[1], cc);
    float dist, pos[3], n[3], x1, x2, raw;
    bool f1, f2;
    if (fabsf(cc.det) >= 1e-15f) {
      capcap_params(cc, &x1, &x2, &f1, &f2, &raw);
      float nu = capcap_core(p1, p2, cc, x1, x2, sz1[0], sz2[0], &dist, pos, n);
      if (dist < 0.f) add_sphere_contact(s, pair, 0, nu, dist, pos, n);
    } else {
      int cnt = 0;
      for (int e = 0; e < 4 && cnt < 2; e++) {
        capcap_candidate(cc, e, &x1, &x2, &f1, &f2, &raw);
        float nu = capcap_core(p1, p2, cc, x1, x2, sz1[0], sz2[0], &dist, pos, n);
        if (dist <= 0.f) {
          cnt++;
          if (dist < 0.f) add_sphere_contact(s, pair, e, nu, dist, pos, n);
        }
      }
    }
    return;
  }
#if HAS_BOX
  if ((t1 == 2 || t1 == 3) && t2 == 3) {  // capsule-box, box-box: past the OBB test, in k_ccd (the split forward)
#if FEAT_SURFACES  // (always in k_ccd, past a test with the skin's reach)
    if (SURF_PAIR(pair) && (obb_separated(g1, p1, q1, g2, p2, q2) || surf_apart(g1, t1, p1, q1, g2, p2, q2) || cv_defer(s, pair))) return;
#endif
    if (obb_separated(g1, p1, q1, g2, p2, q2) || (DEFER_BOX && cv_defer(s, pair))) return;
    CSink o;
    box_pair(g1, t1, p1, q1, g2, p2, q2, o);
    sink_flush(s, pair, o);
    return;
  }
#endif
#if HAS_MESH
  if (t2 == 4) {  // a convex mesh against a sphere, capsule, box or mesh (forest_engine.convex), past an OBB test
    if (obb_separated(g1, p1, q1, g2, p2, q2) || cv_defer(s, pair)) return;  // (the split forward: k_ccd)
    CSink o;
    CV_PAIR(g1, t1, p1, q1, g2, t2, p2, q2, o);
    sink_flush(s, pair, o);
    return;
  }
#endif
  atomicOr(&s.unsupported, 1);  // other type combinations do not occur in the G1 model
}

// x^p for the solimp power: the integer powers 1 and 2 (both G1 models use 2) without powf (x * x is the correctly
// rounded square, powf(x, 2) is within 1 ulp of it)
__device__ __forceinline__ float pow_imp(float x, float p) { return p == 2.f ? RMUL(x, x) : (p == 1.f ? x : powf(x, p)); }

// the impedance curve's raw (unclamped) value for 0 < x < 1 and a power p != 1, on the branch lo = (x <= mid): the
// forward's kbimp and the adjoint's kbimp_d (its clamp test) compute the same bits
__device__ __forceinline__ float imp_raw(float x, float dmin, float dmax, float mid, float p, bool lo) {
  return lo ? RFMA(pow_imp(x, p) / pow_imp(mid, p - 1.f), RSUB(dmax, dmin), dmin)
            : RFMA(RSUB(1.f, pow_imp(RSUB(1.f, x), p) / pow_imp(RSUB(1.f, mid), p - 1.f)), RSUB(dmax, dmin), dmin);
}

