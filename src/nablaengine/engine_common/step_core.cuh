// @section dev_head

// NEWTON_REUSE: a Newton iteration whose rows all kept their zones (a third of them on a 4096-state corpus) re-uses
// the last factor (chol_resolve). Split forward, ms per control step (that corpus, 10 iterations): RTX 3090 3.07
// against 3.34 without (1.66 / 1.77 at 1787 worlds, the waves of 4096 worlds on the target GPUs); V100 2% slower
// (6.34 / 6.20)
#ifndef NEWTON_REUSE
#define NEWTON_REUSE (NV > 32 && NV <= 35)
#endif
// @if FOREST
// NEWTON_REUSE_WIDE: the same for 36 <= NV <= 48 with chol_solve_bcast_wide's factor (on with CHOL_BCAST_WIDE)
#ifndef NEWTON_REUSE_WIDE
#define NEWTON_REUSE_WIDE CHOL_BCAST_WIDE
#endif
// @else
#define KVI(i) c_kv[i]
// @endif
// @section dev_collide


// a condition that is the same on every lane (from warp_sum or the like), as a vote: the compiler then knows the branch
// is uniform. Without it the Newton loop counts as divergent control flow and every shuffle and __syncwarp() in it, and
// in the functions it calls (CHOL_SOLVE), gets a divergence check (BRA.DIV / BRA.CONV, and no scheduling across it):
// chol_solve_bcast 8.2k cycles from a uniform caller, 12.9k from a divergent one (V100). The other source of such
// checks is add_contact's shared atomicAdd, whose result is used in the divergent collision code: in k_substep it costs
// the whole kernel its convergence, in the split forward only k_pre. Split forward, ms per control step (a 4096-state
// corpus, 10 iterations, alternating runs): V100 6.34 against 7.27 without (-DDK_UNIFORM=0), RTX 3090 3.07 against
// 3.14
#ifndef DK_UNIFORM
#define DK_UNIFORM 1
#endif
#if DK_UNIFORM
#define UNIFORM(c) __all_sync(0xffffffffu, (c))
#else
#define UNIFORM(c) (c)
#endif
// the same for an integer that is the same on every lane (a count in shared memory): its bits through votes, for loop
// bounds around shuffles and ballots
__device__ __forceinline__ int uniform_int(int x, int bits) {
#if DK_UNIFORM
  int u = 0;
#pragma unroll
  for (int b = 0; b < bits; b++) u |= (int)__any_sync(0xffffffffu, (x >> b) & 1) << b;
  return u;
#else
  return x;
#endif
}

// phase boundary: a __syncwarp() in every build (the code relies on it), plus per-phase cycle counters of one world
// (lane 0) with -DDK_PROFILE; phases: PROF_PHASES in step.py
#ifdef DK_PROFILE
#define PROF_START() do { __syncwarp(); if (lane == 0) s.prof_t = s.prof_u = clock64(); } while (0)
#define PROF(k) do { __syncwarp(); if (lane == 0) { long long t_ = clock64(); s.prof[k] += t_ - s.prof_t; s.prof_t = s.prof_u = t_; } __syncwarp(); } while (0)
#define SUBPROF(k) do { __syncwarp(); if (lane == 0) { long long t_ = clock64(); s.prof[k] += t_ - s.prof_u; s.prof_u = t_; } __syncwarp(); } while (0)
#else
#define SUBPROF(k)
#define PROF_START() __syncwarp()
#define PROF(k) __syncwarp()
#endif

// inlining of the larger helpers: code size (instruction fetch) against call overhead (an A / B switch, e.g.
// -DDK_INL_MATVEC=__noinline__). newton_grad not inlined (one copy instead of two): RTX 3090 1.3% faster, V100 0.2%;
// matvec, total_cost or refresh not inlined: no gain beyond the noise on the RTX 3090
// DK_JTF_GATHER: rows_jtf's contact part J' f as a per-dof gather over the contacts' support masks (con_mask, written
// by substep_pre), in registers and without a __syncwarp() per contact, instead of a scatter of each contact over its
// support (0). Split forward, ms per control step (a 4096-state corpus, 10 iterations, alternating runs, the other
// switches of this group on):
// V100 6.22 against 6.31 for the scatter (1787 worlds 2.60 / 2.64), RTX 3090 -1.3% (1787 worlds -0.7%)
#ifndef DK_JTF_GATHER
#define DK_JTF_GATHER 1
#endif
// DK_JV_VEC: con_jv reads a contact row's Jacobian entries and support dofs from Hand with 128-bit loads (con_J,
// con_dof 16-byte aligned; RTX 3090 -1.2 to -1.5%, V100 -0.4%); DK_GRAD_COST: the line search's new cost is summed
// in newton_grad's |grad| reduction (one interleaved butterfly; -0.1 to -0.2%); DK_HESS_DOFPAR: the Hessian's dof-row
// curvatures added to L by one lane per row (the dof rows' diagonals are distinct when there are no frictionloss rows:
// one limit row per dof) instead of one row at a time with two shuffles each (RTX 3090 -0.6%, V100 -0.3%)
#ifndef DK_JV_VEC
#define DK_JV_VEC 1
#endif
#ifndef DK_GRAD_COST
#define DK_GRAD_COST 1
#endif
#ifndef DK_HESS_DOFPAR
#define DK_HESS_DOFPAR 1
#endif
#ifndef DK_INL_COLLIDE
#define DK_INL_COLLIDE
#endif
#ifndef DK_INL_ROWSJV
#define DK_INL_ROWSJV
#endif
#ifndef DK_INL_GRAD
#define DK_INL_GRAD __noinline__
#endif
#ifndef DK_INL_MATVEC
#define DK_INL_MATVEC __forceinline__
#endif
#ifndef DK_INL_COST
#define DK_INL_COST
#endif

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

// @if FOREST
// @slot terrain_mat_decl
// @endif
// slot: which contact of the pair this is (the tape's contact table, tape.py): the end e of a plane-capsule pair
// (0: +axis, 1: -axis), the candidate e = 0..3 of a parallel capsule-capsule pair, a box corner / clip point; else 0.
// (The atomicAdd's result in divergent code: see UNIFORM)
// @if FOREST
#if FEAT_CAPACITY_DIAG
#ifdef ELLIPTIC
#define CAP_ROWS(d) ((d) >= 3 ? ((d) == 4 ? 4 : 3) : 1)
#else
#define CAP_ROWS(d) ((d) >= 3 ? ((d) == 4 ? 6 : 4) : 1)
#endif
#endif
// @slot foot_offset_dev
// @endif
template <class S>
__device__ __forceinline__ bool add_contact(S& s, int pair, int slot, float dist, const float* pos,
                                            const float* frame) {
  int c = atomicAdd(&s.ncon, 1);
// @if FOREST
#if FEAT_CAPACITY_DIAG
  if (c >= MAXCON) {
    atomicAdd(&s.cap_xrows, CAP_ROWS(PDIM(pair)));
    return false;
  }
#else
// @endif
  if (c >= MAXCON) return false;
// @if FOREST
#endif
// @endif
  s.con_pair[c] = pair;
  s.con_slot[c] = (unsigned char)slot;
// @if FOREST
#if HAS_TERRAIN
  s.con_elem[c] = (unsigned short)(slot >> 8);
#if TERRAIN_HF_NATIVE
  s.con_aux[c] = 0u;
#endif
#endif
// @endif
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

// @if FOREST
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

// @endif
// world pose (centre gx, rotation quaternion gq) of collision geom g on its body's pose (Qb, Xb): the forward's
// geom_poses and the adjoint's replay (adjoint.py adj_contacts)
__device__ __forceinline__ void geom_pose(int g, const float* Qb, const float* Xb, float* gx, float* gq) {
  float t[3];
  qrot_rn(Qb, c_gpos + 3 * g, t);
  for (int i = 0; i < 3; i++) gx[i] = RADD(Xb[i], t[i]);
  qmul_rn(Qb, c_gquat + 4 * g, gq);
}

// @if FOREST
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

// @endif
// @if FOREST
// @slot body_params_geom
// @endif
// world poses of the collision geoms (position, rotation quaternion) from the body poses
template <class S>
__device__ __forceinline__ void geom_poses(S& s, int lane) {
  for (int g = lane; g < NGEOMC; g += 32) {
    int b = c_gbody[g];
// @if FOREST
#if NFIX
    if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.gx[g], s.gq[g]); continue; }
#endif
#if FEAT_SOLE
    geom_pose_sole(g, s.Q[b], s.X[b], s.gx[g], s.gq[g], s.pw[PW_SOLE]);  // (body_params)
#else
    geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);
#endif
// @else
    geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);
// @endif
  }
// @if FOREST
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
// @endif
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

// @if FOREST
// the frame of a plane-capsule contact: rows n, b = the capsule axis projected on the plane and normalized, n x b;
// returns the projection's length. MuJoCo C (mjc_PlaneCapsule, mju_makeFrame) keeps the projected axis at every tilt:
// its 0.5 test is on the axis before the projection, which has length 1. MuJoCo Warp tests the projection and falls
// back to make_frame's basis below 0.5, which turns the friction pyramid of a capsule tilted more than 60 degrees.
// Below 1e-6 the projection has no direction in float32 (an upright capsule) and make_frame's basis is used.
// @else
// the frame of a plane-capsule contact: rows n, b = the capsule axis projected on the plane and normalized (make_frame's
// basis vector where the projection is shorter than 0.5), n x b; returns the projection's length
// @endif
__device__ __forceinline__ float plane_capsule_frame(const float* n, const float* axis, float* fr) {
  float na = dot3_rn(n, axis), b[3];
  for (int k = 0; k < 3; k++) b[k] = RFMS(n[k], na, axis[k]);
  float bn = sqrtf(dot3_rn(b, b));
  if (bn > 0.f) for (int k = 0; k < 3; k++) b[k] /= bn;
// @if FOREST
  if (bn < 1e-6f) {
// @else
  if (bn < 0.5f) {
// @endif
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

// @if FOREST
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
// @else
@@PRIM_COLLIDE_DEVICE@@  if (n > 8) { atomicOr(&s.unsupported, 2); n = 8; }
// @endif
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
// @if FOREST
    if (multi) flag_unsupported(s, 8);
// @else
    if (multi) atomicOr(&s.unsupported, 8);
// @endif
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
// @if FOREST
    if (multi) flag_unsupported(s, 8);
// @else
    if (multi) atomicOr(&s.unsupported, 8);
// @endif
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
// @if FOREST
}

#if HAS_BOX
// capsule-box (t1 2) or box-box (t1 3) into o: one non-template function (the fused and the split forward's k_ccd)
__device__ __noinline__ void box_pair(int g1, int t1, const float* p1, const float* q1, int g2, const float* p2,
                                      const float* q2, CSink& o) {
  o.n = 0; o.unsupported = 0;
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

// the contacts in canonical order: by (pair, slot) (unique keys), so that the order does not depend on the order in
// which they were found (k_ccd's atomics); lane l moves its contacts l, l + 32, .. through registers in 3 passes
// (scalars, pos + frame[0..2], frame[3..8]: <= 6*CPL regs live at once, 3 barriers instead of 152 regs or 34 barriers)
template <class S>
__device__ void sort_contacts(S& s, int lane) {
  const int n = min(s.ncon, MAXCON);
  int key[CPL], rank[CPL];
#pragma unroll
  for (int h = 0; h < CPL; h++) {
    const int c = lane + 32 * h;
    key[h] = c < n ? (s.con_pair[c] << 5 | s.con_slot[c]) : 0x7fffffff;
    rank[h] = 0;
  }
  for (int j = 0; j < n; j++) {
    const int kj = s.con_pair[j] << 5 | s.con_slot[j];
#pragma unroll
    for (int h = 0; h < CPL; h++) rank[h] += (kj < key[h] || (kj == key[h] && j < lane + 32 * h)) ? 1 : 0;
  }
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
// @endif
}

// @if FOREST
// @slot terrain_dev
// @endif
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
// @if FOREST
      // (NablaMimic, as MuJoCo C's mjc_PlaneBox) a corner on the far side of the box's centre from the plane is
      // skipped, and at most 4 corners are taken, in corner order: they differ from all 8 only when the box has sunk
      // past its centre (a thin plate under a load), where MuJoCo Warp's rule gives 5 to 8
      int pb_n = 0;
      for (int i = 0; i < 8 && pb_n < 4; i++) {
// @else
      for (int i = 0; i < 8; i++) {
// @endif
        const float s0 = (i & 1) ? 1.f : -1.f, s1 = (i & 2) ? 1.f : -1.f, s2 = (i & 4) ? 1.f : -1.f;
        float cw[3] = {s0 * ax0[0] + s1 * ax1[0] + s2 * ax2[0],
                       s0 * ax0[1] + s1 * ax1[1] + s2 * ax2[1],
                       s0 * ax0[2] + s1 * ax1[2] + s2 * ax2[2]};
        float ld = dot3(n, cw);
// @if FOREST
        if (ld > 0.f) continue;
// @endif
        float dist = cd + ld, pos[3];
        for (int k = 0; k < 3; k++) pos[k] = cw[k] + p2[k] - 0.5f * n[k] * dist;
// @if FOREST
        if (dist < 0.f) { add_contact(s, pair, i, dist, pos, fr); pb_n++; }
// @else
        if (dist < 0.f && ld <= 0.f) add_contact(s, pair, i, dist, pos, fr);  // MuJoCo's mjc_PlaneBox: the bottom 4 (corners pointing up skipped)
// @endif
      }
// @if FOREST
    }
#endif
#if HAS_MESH
    else if (t2 == 4 && !cv_defer(s, pair)) {
      CSink o;
      CV_PLANE(p1, n, g2, p2, q2, o);
      sink_flush(s, pair, o);
// @endif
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
// @if FOREST
  if ((t1 == 2 || t1 == 3) && t2 == 3) {  // capsule-box, box-box: past the OBB test, in k_ccd (the split forward)
    if (obb_separated(g1, p1, q1, g2, p2, q2) || (DEFER_BOX && cv_defer(s, pair))) return;
    CSink o;
    box_pair(g1, t1, p1, q1, g2, p2, q2, o);
    sink_flush(s, pair, o);
// @else
  if (t1 == 2 && t2 == 3) {  // capsule-box
    float a1[3], R2[9];
    zaxis_rn(q1, a1);
    quat2mat(q2, R2);
    capsule_box(s, pair, p1, a1, sz1[0], sz1[1], p2, R2, sz2);
// @endif
    return;
  }
// @if FOREST
#endif
#if HAS_MESH
  if (t2 == 4) {  // a convex mesh against a sphere, capsule, box or mesh (forest_engine.convex), past an OBB test
    if (obb_separated(g1, p1, q1, g2, p2, q2) || cv_defer(s, pair)) return;  // (the split forward: k_ccd)
    CSink o;
    CV_PAIR(g1, t1, p1, q1, g2, t2, p2, q2, o);
    sink_flush(s, pair, o);
// @else
  if (t1 == 3 && t2 == 3) {  // box-box
    float R1[9], R2[9];
    quat2mat(q1, R1);
    quat2mat(q2, R2);
    box_box(s, pair, p1, R1, sz1, p2, R2, sz2);
// @endif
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

// @section dev_pre_conjv


// the invweight of a contact of pair pr (friction mu): body 1's + body 2's, for condim 3 MuJoCo's pyramid scaling
__device__ __forceinline__ float contact_invw(int pr, float mu) {
  float iw = RADD(c_binvw[c_gbody[PG1(pr)]], c_binvw[c_gbody[PG2(pr)]]);
// @if FOREST
  if (PDIM(pr) >= 3) iw = RMUL(RMUL(RMUL(RFMA(RMUL(mu, mu), iw, iw), 2.f), mu), mu) / c_sopt[0];
// @else
  if (PDIM(pr) == 3) iw = RMUL(RMUL(RMUL(RFMA(RMUL(mu, mu), iw, iw), 2.f), mu), mu) / c_sopt[0];
// @endif
  return iw;
}

// @section dev_pre_roweval


// J v for every row (v a shared NV vector) into out[] (NEFC entries); contact rows from con_jv
template <class S>
__device__ DK_INL_ROWSJV void rows_jv(S& s, const float* v, float* out, int lane) {
  con_jv(s, v, lane);
  for (int r = lane; r < s.nefc; r += 32) {
    int kind = s.efc_kind[r], a = s.efc_a[r], b = s.efc_b[r];
    float val;
    if (kind == 0) val = v[a];
    else if (kind == 1) val = b * v[a];
    else if (kind == 2) {
      float mu = s.con_mu[a], sg = (b & 1) ? -1.f : 1.f;
// @if FOREST
#if HAS_CONDIM4
      if (b >= 4) val = s.con_dot[a][0] + sg * PMUS(s.con_pair[a]) * s.con_dot[a][3];  // (the spin rows)
      else
#endif
// @endif
      val = s.con_dot[a][0] + sg * mu * s.con_dot[a][1 + (b >> 1)];
    } else val = s.con_dot[a][0];
    out[r] = val;
  }
  __syncwarp();
}

// @section dev_hess


// J^T f into out (f per row): a contact's rows combined into one force per frame direction (pyramid rows
// n +- mu t1, n +- mu t2), then per dof the dof rows plus the contacts
template <class S>
__device__ __forceinline__ void con_force(const S& s, const float* f, int c, float* g) {  // contact c's, per direction
  const float* fr = f + s.con_row[c];
  int nr = s.con_nrow[c];
  float f0 = nr > 0 ? fr[0] : 0.f, f1 = nr > 1 ? fr[1] : 0.f, f2 = nr > 2 ? fr[2] : 0.f, f3 = nr > 3 ? fr[3] : 0.f;
// @if FOREST
  float mu = s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f;
// @else
  float mu = s.con_dim[c] == 3 ? s.con_mu[c] : 0.f;
// @endif
  g[0] = f0 + f1 + f2 + f3; g[1] = mu * (f0 - f1); g[2] = mu * (f2 - f3);
// @if FOREST
#if HAS_CONDIM4
  float f4 = nr > 4 ? fr[4] : 0.f, f5 = nr > 5 ? fr[5] : 0.f;
  g[0] += f4 + f5; g[3] = PMUS(s.con_pair[c]) * (f4 - f5);
#endif
// @endif
}
template <class S>
__device__ void rows_jtf(S& s, const float* f, float* out, int lane) {
// @if FOREST
  int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
// @else
  int ncon = uniform_int(min(s.ncon, MAXCON), 7);
// @endif
#if DK_JTF_GATHER
  // per dof in registers (lane l: dofs l and l + 32): the dof rows, then the contacts in contact order (the sums of the
  // scatter below, bitwise). Lane i of a block of 32 contacts holds contact c0 + i's forces and support mask
  // (con_mask), shuffled to all lanes per contact; dof d is in contact c's support when bit d of the mask is set, at
  // support position k = the set bits below d. No __syncwarp() between the contacts and no shared memory
  float acc[2];
#pragma unroll
  for (int t = 0; t < 2; t++) {
    const int i = lane + 32 * t;
    acc[t] = 0.f;
    if (i < NV)
      for (int r = 0; r < s.nefc_dof; r++) {
        if (s.efc_a[r] != i) continue;
        acc[t] += r < NFLOSS ? f[r] : s.efc_b[r] * f[r];  // frictionloss rows (kind 0) first, then limits (kind 1)
      }
  }
  SUBPROF(21);
  SUBPROF(22);
  const unsigned below = (1u << lane) - 1u;
  const auto CJ = s.con_J;  // (SimP / SimN: the pointer into Hand, loaded once)
  for (int c0 = 0; c0 < ncon; c0 += 32) {
// @if FOREST
    float g[CD] = {};
// @else
    float g[3] = {0.f, 0.f, 0.f};
// @endif
    unsigned glo = 0u, ghi = 0u;
    if (c0 + lane < ncon) {
      con_force(s, f, c0 + lane, g);
      const unsigned long long m = s.con_mask[c0 + lane];
      glo = (unsigned)m; ghi = (unsigned)(m >> 32);
    }
    const int n = min(32, ncon - c0);
// @if FOREST
    int i0 = 0;
#if MAXCON > 64
    // many contacts (tabletop scenes): the loads of JTF_BATCH contacts first, then their sums in contact order (the
    // loop below waits on each contact's loads from Hand: some 550 cycles per contact on V100)
    constexpr int JTF_BATCH = 8;
// @endif
#pragma unroll 1
// @if FOREST
    for (; i0 + JTF_BATCH <= n; i0 += JTF_BATCH) {
      float jv[JTF_BATCH][CD], fv[JTF_BATCH][CD];
      bool on[JTF_BATCH];
#pragma unroll
      for (int u = 0; u < JTF_BATCH; u++) {
        const int i = i0 + u;
        const unsigned lo = __shfl_sync(0xffffffffu, glo, i);
        fv[u][0] = __shfl_sync(0xffffffffu, g[0], i); fv[u][1] = __shfl_sync(0xffffffffu, g[1], i);
        fv[u][2] = __shfl_sync(0xffffffffu, g[2], i);
#if HAS_CONDIM4
        fv[u][3] = __shfl_sync(0xffffffffu, g[3], i);
#endif
        on[u] = (lo >> lane) & 1u;
        const int k = on[u] ? __popc(lo & below) : 0;
        const float* J = CJ[c0 + i][0];
        jv[u][0] = J[k]; jv[u][1] = J[KDOF + k]; jv[u][2] = J[2 * KDOF + k];
#if HAS_CONDIM4
        jv[u][3] = J[3 * KDOF + k];
#endif
      }
#pragma unroll
      for (int u = 0; u < JTF_BATCH; u++)
        if (on[u]) acc[0] += fv[u][0] * jv[u][0] + fv[u][1] * jv[u][1] + fv[u][2] * jv[u][2]
#if HAS_CONDIM4
                             + fv[u][3] * jv[u][3]
#endif
            ;
    }
#endif
#pragma unroll 1
    for (int i = i0; i < n; i++) {  // the dofs 0-31 (not unrolled: 2 / 4 times were 1.7% / 4.8% slower on V100)
// @else
    for (int i = 0; i < n; i++) {  // the dofs 0-31 (not unrolled: 2 / 4 times were 1.7% / 4.8% slower on V100)
// @endif
      const unsigned lo = __shfl_sync(0xffffffffu, glo, i);
      const float f0 = __shfl_sync(0xffffffffu, g[0], i), f1 = __shfl_sync(0xffffffffu, g[1], i),
                  f2 = __shfl_sync(0xffffffffu, g[2], i);
// @if FOREST
#if HAS_CONDIM4
      const float f3 = __shfl_sync(0xffffffffu, g[3], i);
#endif
// @endif
      const float* J = CJ[c0 + i][0];
      if ((lo >> lane) & 1u) {
        const int k = __popc(lo & below);
// @if FOREST
        acc[0] += f0 * J[k] + f1 * J[KDOF + k] + f2 * J[2 * KDOF + k]
#if HAS_CONDIM4
                  + f3 * J[3 * KDOF + k]
#endif
            ;
// @else
        acc[0] += f0 * J[k] + f1 * J[KDOF + k] + f2 * J[2 * KDOF + k];
// @endif
      }
    }
    // the dofs 32.. (lanes 0 ..): only the contacts with support there (few: a right wrist), in contact order. In the
    // loop above they cost every contact 3 predicated loads and 7 more instructions (ptxas if-converts a uniform
    // branch around them), and the gather was then 1-2% slower than the scatter on the RTX 3090
    if (NV > 32)
      for (unsigned hm = __ballot_sync(0xffffffffu, ghi != 0u); hm; hm &= hm - 1u) {
        const int i = __ffs(hm) - 1;
        const unsigned lo = __shfl_sync(0xffffffffu, glo, i), hi = __shfl_sync(0xffffffffu, ghi, i);
        const float f0 = __shfl_sync(0xffffffffu, g[0], i), f1 = __shfl_sync(0xffffffffu, g[1], i),
                    f2 = __shfl_sync(0xffffffffu, g[2], i);
// @if FOREST
#if HAS_CONDIM4
        const float f3 = __shfl_sync(0xffffffffu, g[3], i);
#endif
// @endif
        const float* J = CJ[c0 + i][0];
        if ((hi >> lane) & 1u) {
          const int k = __popc(lo) + __popc(hi & below);
// @if FOREST
          acc[1] += f0 * J[k] + f1 * J[KDOF + k] + f2 * J[2 * KDOF + k]
#if HAS_CONDIM4
                    + f3 * J[3 * KDOF + k]
#endif
              ;
// @else
          acc[1] += f0 * J[k] + f1 * J[KDOF + k] + f2 * J[2 * KDOF + k];
// @endif
        }
      }
  }
#pragma unroll
  for (int t = 0; t < 2; t++)
    if (lane + 32 * t < NV) out[lane + 32 * t] = acc[t];
  __syncwarp();
#else
  for (int c = lane; c < ncon; c += 32) con_force(s, f, c, s.con_f[c]);
  __syncwarp();
  SUBPROF(21);
  for (int i = lane; i < NV; i += 32) {
    float acc = 0.f;
    for (int r = 0; r < s.nefc_dof; r++) {
      if (s.efc_a[r] != i) continue;
      acc += r < NFLOSS ? f[r] : s.efc_b[r] * f[r];  // frictionloss rows (kind 0) first, then limits (kind 1)
    }
    out[i] = acc;
  }
  __syncwarp();
  SUBPROF(22);
  for (int c = 0; c < ncon; c++) {  // scatter each contact over its support (one dof per lane)
    if (lane < s.con_nd[c])
      out[s.con_dof[c][lane]] += s.con_f[c][0] * s.con_J[c][0][lane] + s.con_f[c][1] * s.con_J[c][1][lane]
// @if FOREST
                                 + s.con_f[c][2] * s.con_J[c][2][lane]
#if HAS_CONDIM4
                                 + s.con_f[c][3] * s.con_J[c][3][lane]
#endif
          ;
// @else
                                 + s.con_f[c][2] * s.con_J[c][2][lane];
// @endif
    __syncwarp();
  }
#endif
  SUBPROF(23);
}

// @section dev_tail


// total cost at the current qacc (needs Ma and efc_jar)
template <class S>
__device__ DK_INL_COST float total_cost(S& s, int lane) {
  float g = 0.f;
  for (int i = lane; i < NV; i += 32) g += 0.5f * (s.Ma[i] - s.qsm[i]) * (s.qacc[i] - s.qacc0[i]);
  for (int r = lane; r < s.nefc; r += 32) {
    float ds, dd, c;
    row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
    g += c;
  }
  return warp_sum(g);
}

template <class S>
__device__ void refresh(S& s, int lane) {  // Ma, jar at the current qacc
  matvec(s.M, s.qacc, s.Ma, lane);
  SUBPROF(18);
  rows_jv(s, s.qacc, s.efc_jar, lane);
  SUBPROF(19);
  for (int r = lane; r < s.nefc; r += 32) s.efc_jar[r] -= s.efc_aref[r];
  __syncwarp();
}

// the free joint (lane 0): position, then the orientation rotated by h times the angular velocity. Not inlined: ptxas
// fuses some of its mul / add pairs depending on the surrounding code, and k_substep and k_post must agree bitwise
__device__ __noinline__ void integrate_root(float* qpos, const float* qvel, float h) {
  for (int k = 0; k < 3; k++) qpos[k] += h * qvel[k];
  float w[3] = {qvel[3], qvel[4], qvel[5]}, nw = sqrtf(dot3(w, w));
  if (nw > 0.f) {
    float ang = h * nw, sa, ca;
    sincosf(0.5f * ang, &sa, &ca);
    float dq[4] = {ca, sa * w[0] / nw, sa * w[1] / nw, sa * w[2] / nw};
    float q[4] = {qpos[3], qpos[4], qpos[5], qpos[6]}, o[4];
    qmul(q, dq, o);
    float on = rsqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]);
    for (int k = 0; k < 4; k++) qpos[3 + k] = o[k] * on;
  }
}
// @section kern_pre

// a contact's support as dof bits (con_mask) from x = the body mask of its two chains' symmetric difference (bit b:
// body b on exactly one of them): the dofs whose body is in x
__device__ __forceinline__ unsigned long long support_mask(unsigned x) {
#if DOF_BODY_ROOT6
  return (unsigned long long)(x >> 2) << 6 | ((x & 2u) ? 0x3full : 0ull);
#else
  unsigned long long m = 0ull;
  for (int i = 0; i < NV; i++)
    if ((x >> c_dofbody[i]) & 1u) m |= 1ull << i;
  return m;
#endif
}
// @if FOREST
// the Newton Hessian into s.L (see below); world, grp: the contacts against the world and their groups by body, per 32
// contacts (substep_post)
// @else
// the Newton Hessian into s.L (see below); world, grp0, grp1: the contacts against the world and their groups by body
// (substep_post)
// @endif
template <class S>
// @if FOREST
__device__ __forceinline__ void hessian(S& s, int ncon, const unsigned (&world)[CPL], const unsigned (&grp)[CPL],
// @else
__device__ __forceinline__ void hessian(S& s, int ncon, unsigned long long world, unsigned grp0, unsigned grp1,
// @endif
                                        int lane) {
  // H = M + J' D J on the quadratic rows (lower triangle into L), curvatures D from the rows' zones at jar. The pyramid
  // rows of a contact, u_k = n +- mu t1, n +- mu t2, add C_nn n n' + C_n1 (n t1' + t1 n') + C_11 t1 t1' + (same for t2)
  // = J' C J with C = [C_nn C_n1 C_n2; C_n1 C_11 0; C_n2 0 C_22] (only C_nn for condim 1) and J the frame rows
  float mv[(NTRI + 31) / 32];  // L = M: all loads first (entry e by lane e mod 32)
#pragma unroll
  for (int k = 0; k < (NTRI + 31) / 32; k++) if (lane + 32 * k < NTRI) mv[k] = s.M[lane + 32 * k];
  int ha[HSETS][3], hb[HSETS], hthr[HSETS][3];  // this lane's support pairs (ha, hb) of one column hb per set, the
#pragma unroll                                   // same for every contact, valid when nd > hthr (step.hess_columns)
  for (int k = 0; k < HSETS; k++)
#pragma unroll
    for (int t = 0; t < 3; t++) {
      unsigned e = c_hcol[(3 * k + t) * 32 + lane];
      ha[k][t] = e & 255; hb[k] = (e >> 8) & 255; hthr[k][t] = e >> 16;
    }
// @if FOREST
#ifndef DK_FOREST_HESS_UNROLL  // forest hessian(): unrolled contact-mask loops (nablaengine.forest_engine.step; 0 on the
#define DK_FOREST_HESS_UNROLL 1  // build targets sm_90 / sm_90a by default: nablaengine.cuda.forest_hold_defines)
#endif
#ifndef DK_HESS_UNROLLED
#define DK_HESS_UNROLLED DK_FOREST_HESS_UNROLL
#endif
#if DK_HESS_UNROLLED
  unsigned act[CPL];  // contacts with a quadratic row
#pragma unroll
  for (int q = 0; q < CPL; q++) {
    const int c0 = 32 * q;
    int c = c0 + lane;
#else
  unsigned act[CPL];  // contacts with a quadratic row
#pragma unroll
  for (int q = 0; q < CPL; q++) act[q] = 0u;
// @else
  unsigned long long act = 0ull;  // contacts with a quadratic row
// @endif
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    int c = c0 + lane;
// @if FOREST
#endif
// @endif
    bool on = false;
    if (c < ncon) {
      int r0 = s.con_row[c], nr = s.con_nrow[c];
// @if FOREST
      float d[2 * CD - 2];
// @else
      float d[4];
// @endif
#pragma unroll
// @if FOREST
      for (int k = 0; k < 2 * CD - 2; k++) {  // curvatures; the loads read a valid row either way (con_row is set only when
// @else
      for (int k = 0; k < 4; k++) {  // curvatures; the loads read a valid row either way (con_row is set only when
// @endif
        int r = nr > k ? r0 + k : 0;  // nr > 0), so there are no branches
        float jar = s.efc_jar[r], D = s.efc_D[r];
        d[k] = nr > k && jar < 0.f ? D : 0.f;
      }
// @if FOREST
      float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3], mu = s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f;
// @else
      float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3], mu = s.con_dim[c] == 3 ? s.con_mu[c] : 0.f;
// @endif
      s.con_C[c][0] = d0 + d1 + d2 + d3;
      s.con_C[c][1] = mu * (d0 - d1); s.con_C[c][2] = mu * mu * (d0 + d1);
      s.con_C[c][3] = mu * (d2 - d3); s.con_C[c][4] = mu * mu * (d2 + d3);
// @if FOREST
#if HAS_CONDIM4  // the spin rows n +- mus r (r: the normal's angular row)
      {
        const float mus = s.con_dim[c] == 4 ? PMUS(s.con_pair[c]) : 0.f;
        s.con_C[c][0] += d[4] + d[5];
        s.con_C[c][5] = mus * (d[4] - d[5]); s.con_C[c][6] = mus * mus * (d[4] + d[5]);
      }
#endif
      on = s.con_C[c][0] != 0.f;  // C_nn is the sum of the curvatures
// @else
      on = d0 + d1 + d2 + d3 != 0.f;  // C_nn is the sum of the curvatures
// @endif
    }
// @if FOREST
#if DK_HESS_UNROLLED
    act[q] = __ballot_sync(0xffffffffu, on);
// @else
    act |= (unsigned long long)__ballot_sync(0xffffffffu, on) << c0;
// @endif
  }
// @if FOREST
#else
    unsigned b = __ballot_sync(0xffffffffu, on);
#pragma unroll
    for (int q = 0; q < CPL; q++)
      if (c0 >> 5 == q) act[q] = b;
  }
#endif
// @endif
  SUBPROF(27);
#pragma unroll
  for (int k = 0; k < (NTRI + 31) / 32; k++) if (lane + 32 * k < NTRI) s.L[lane + 32 * k] = mv[k];
  const int ndof = uniform_int(s.nefc_dof, 8);
#if DK_HESS_DOFPAR
  if (NFLOSS == 0) {  // limit rows only: one per dof, distinct diagonal entries, each added by its row's lane
    __syncwarp();     // (after the copy)
    for (int r = lane; r < ndof; r += 32) {
      float ds, dd, c;
      row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
      s.L[TRI(s.efc_a[r], s.efc_a[r])] += dd;
    }
  } else
#endif
  for (int r0 = 0; r0 < ndof; r0 += 32) {  // dof rows on the diagonal: frictionloss (quadratic zone) and limits, each
    int r = r0 + lane, e = 0;              // added in row order by the lane that copied its entry
    float dd = 0.f;
    if (r < ndof) {
      float ds, c;
      row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
      e = TRI(s.efc_a[r], s.efc_a[r]);
    }
    for (int k = 0; k < min(32, ndof - r0); k++) {
      int ek = __shfl_sync(0xffffffffu, e, k);
      float dk = __shfl_sync(0xffffffffu, dd, k);
      if ((ek & 31) == lane) s.L[ek] += dk;
    }
  }
  __syncwarp();
  SUBPROF(28);
  // the contacts on the lower triangles of their supports (dofs ascending: dof[a] >= dof[b]): first the world
  // contacts, a group (one body, one support) at a time, then each contact between two bodies. Per lane and set: the
  // pairs (a, b) of one column b, H_ab = J_a' G_b with G_b = C J_b once per contact, summed over the group before the
  // update of L
// @if FOREST
  for (int pass = 0; pass < 2; pass++)  // the world contacts (all of them), then the others
#if DK_HESS_UNROLLED
#pragma unroll
#else
#pragma unroll 1
#endif
  for (int q = 0; q < CPL; q++)
  for (unsigned m = act[q] & (pass ? ~world[q] : world[q]); m;) {
    const bool w = pass == 0;
    const int c0 = 32 * q;  // contacts c0 + i, i in gm
// @else
  for (unsigned long long todo = act & world, rest = act & ~world; todo | rest;) {
    bool w = todo != 0ull;
    unsigned long long m64 = w ? todo : rest;
    int c0 = (unsigned)m64 ? 0 : 32;  // contacts c0 + i, i in gm (32-bit masks: a cheap __ffs)
    unsigned m = (unsigned)(m64 >> c0);
// @endif
    int c = __ffs(m) - 1;
// @if FOREST
    unsigned gw = __ballot_sync(0xffffffffu, (grp[q] >> c) & 1u), gm = w ? m & gw : 1u << c;  // c's group
    m &= ~gm;
    if (!w) __syncwarp();  // between two bodies: fenced
// @else
    unsigned gw = __ballot_sync(0xffffffffu, ((c0 ? grp1 : grp0) >> c) & 1u), gm = w ? m & gw : 1u << c;  // c's group
    if (w) todo &= ~((unsigned long long)gm << c0);
    else {
      rest &= ~((unsigned long long)gm << c0);
      __syncwarp();  // between two bodies: fenced
    }
// @endif
    int nd = s.con_nd[c0 + c];
    const unsigned char* dof = s.con_dof[c0 + c];
    constexpr int hlo[HSETS] = HSET_LO;
#pragma unroll
    for (int k = 0; k < HSETS; k++) {
      if (nd <= hlo[k]) break;  // no rows of this set in the support
      int db = dof[hb[k]], he[3];
      float hv[3], lv[3];
#pragma unroll
      for (int t = 0; t < 3; t++) {  // the entries of one support are distinct: loads first, stores after the sum
        int da = dof[ha[k][t]];
        he[t] = da * (da + 1) / 2 + db;
        hv[t] = 0.f;
        if (nd > hthr[k][t]) lv[t] = s.L[he[t]];
      }
      unsigned mm = gm;
      int in = __ffs(mm) - 1;  // the next contact, found one iteration ahead
      mm &= mm - 1u;
      for (int i = in; i >= 0; i = in) {
        in = __ffs(mm) - 1;
        mm &= mm - 1u;
        int cc = c0 + i, b = hb[k];
        const float *C = s.con_C[cc], *Jn = s.con_J[cc][0], *Ja = s.con_J[cc][1], *Jb = s.con_J[cc][2];
        float j0 = Jn[b], j1 = Ja[b], j2 = Jb[b];  // G_b (condim 1: C_nn only, the rest adds exact zeros)
        float g0 = C[0] * j0 + C[1] * j1 + C[3] * j2, g1 = C[1] * j0 + C[2] * j1, g2 = C[3] * j0 + C[4] * j2;
// @if FOREST
#if HAS_CONDIM4
        const float* Jr = s.con_J[cc][3];
        const float j3 = Jr[b], g3 = C[5] * j0 + C[6] * j3;
        g0 += C[5] * j3;
#endif
// @endif
#pragma unroll
        for (int t = 0; t < 3; t++) {
          int a = ha[k][t];
          hv[t] = fmaf(Jb[a], g2, fmaf(Ja[a], g1, fmaf(Jn[a], g0, hv[t])));
// @if FOREST
#if HAS_CONDIM4
          hv[t] = fmaf(Jr[a], g3, hv[t]);
#endif
// @endif
        }
      }
#pragma unroll
      for (int t = 0; t < 3; t++) if (nd > hthr[k][t]) s.L[he[t]] = lv[t] + hv[t];
    }
  }
}

// one substep for the world in s (qpos, qvel, qacc warm start, com, fric set); ctrl: this world's NV-6 setpoints.
// Two halves (substep_pre: smooth dynamics, collision, Jacobians, rows; substep_post: Newton, implicitfast) so that they can
// also run as separate kernels with the state in global memory (engine_step_check.py --split).
// rec: this world's tape record of the substep (tape.py), or null (no tape); the same
// pointer goes to both halves. The record is written at five points: the input state (here), the actuator clamp mask,
// the contact table (end of substep_pre), the final zones with their Hessian factor L_H, and after the implicitfast
// solve L_Q, a*, a_adv and the header (substep_post). The forward results do not depend on rec.
// @if FOREST
// PHASE (the split forward with deferred pairs, host.py): 0 everything (k_substep, k_pre); 1 the kinematics and the
// collision only, the deferred pairs queued for k_ccd (k_pre_a; no tape); 2 everything, the collision's contacts read
// from the handoff instead (k_pre after k_ccd: the caller loads them; the smooth phase recomputed: the same bits, where
// handing k_pre_a's smooth state on was 2-4% faster but not bitwise k_substep's)
#if FEAT_WORLD_FORCES && PW_XFRC >= 0
// world_forces: the external wrench of body b (its xfrc slot; none: unchanged) on the body's RNE force about its origin:
// F -= f, N -= t + (R p) x f (f, t world frame, p body frame)
__device__ __forceinline__ void xfrc_apply(const float* pw, int b, const float* Q, float* F, float* N) {
  const int k = XFRC_SLOT(b);
  if (k < 0) return;
  const float* x = pw + (PW_XFRC >= 0 ? PW_XFRC : 0) + 9 * k;
  float e[3], u[3];
  qrot(Q, x + 6, e);
  cross(e, x, u);
  for (int i = 0; i < 3; i++) { F[i] -= x[i]; N[i] -= x[3 + i] + u[i]; }
}
#endif
// @slot body_params_iw
template <int PHASE = 0, class S>
// @else
template <class S>
// @endif
__device__ void substep_pre(S& s, const float* ctrl, int lane, float* rec) {
  const float h = c_misc[0];
  int b = lane, d = (b < NB) ? c_depth[b] : -1, p = (b < NB) ? c_parent[b] : 0;
// @if FOREST
  {
// @endif
  if (rec) {  // tape: the substep's input state
    tape_put(rec + OFF_QPOS, s.qpos, NQ, NQ, lane);
    tape_put(rec + OFF_QVEL, s.qvel, NV, NV, lane);
  }
  if (lane == 0) {
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
// @if FOREST
#if FEAT_WORLD_FORCES && PW_GRAV >= 0
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -s.pw[(PW_GRAV >= 0 ? PW_GRAV : 0) + k]; }
#else
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -c_grav[k]; }  // gravity
#endif
    // as the world's acceleration: the trees with a hinge / slide root
    s.nefc = 0;  // s.unsupported accumulates over substeps; the caller clears it
    if (PHASE != 2) {  // (PHASE 2: the caller loaded the collision's contacts)
      s.ncon = 0;
#if FEAT_CAPACITY_DIAG
      s.cap_xrows = 0;
#endif
      s.min_nu_bits = 0x7f800000;  // +inf
    }
// @else
    for (int k = 0; k < 3; k++) s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = s.A[0][k] = 0.f;
    s.ncon = 0; s.nefc = 0;  // s.unsupported accumulates over substeps; the caller clears it
    s.min_nu_bits = 0x7f800000;  // +inf
// @endif
  }
  for (int i = lane; i < NV; i += 32) s.zero[i] = 0.f;
  for (int i = lane; i < NTRI; i += 32) s.M[i] = 0.f;
  PROF_START();
  // The tree passes below read what they need from shared memory into registers before they store anything: the
  // compiler cannot tell a body's arrays from its parent's or children's (same arrays, variable indices), so a load
  // after a store would wait for it (one shared-memory latency per element). The arithmetic is unchanged
  for (int L = 1; L <= MAXD; L++) {  // kinematics and velocities (zero acceleration: RNE gives the bias forces)
    if (d == L) {
      float Qp[4], Xp[3], Wp[3], Vp[3], ALp[3], Ap[3], Qb[4], Xb[3], Wb[3], Vb[3], ALb[3], Ab[3];
      for (int k = 0; k < 4; k++) Qp[k] = s.Q[p][k];
      for (int k = 0; k < 3; k++) {
        Xp[k] = s.X[p][k]; Wp[k] = s.W[p][k]; Vp[k] = s.V[p][k]; ALp[k] = s.AL[p][k]; Ap[k] = s.A[p][k];
      }
// @if FOREST
#if NFIX
      if (c_fixb[b] >= 0) {  // a fixture's moving part: its parent frame is the fixture's placement (at rest)
        for (int k = 0; k < 4; k++) Qp[k] = s.fixq[c_fixb[b]][k];
        for (int k = 0; k < 3; k++) Xp[k] = s.fixx[c_fixb[b]][k];
      }
#endif
// @endif
      fwd_body(b, Qp, Xp, Wp, Vp, ALp, Ap, s.qpos, s.qvel, s.zero, Qb, Xb, Wb, Vb, ALb, Ab);
      for (int k = 0; k < 4; k++) s.Q[b][k] = Qb[k];
      for (int k = 0; k < 3; k++) {
        s.X[b][k] = Xb[k]; s.W[b][k] = Wb[k]; s.V[b][k] = Vb[k]; s.AL[b][k] = ALb[k]; s.A[b][k] = Ab[k];
      }
    }
    __syncwarp();
  }
  SUBPROF(14);
// @if FOREST
  }
  if constexpr (PHASE != 1) {  // (PHASE 1: kinematics and collision only)
  {
  const int rt = (b >= 1 && b < NB) ? c_root[b] : 1;  // the body's tree root, whose origin is the tree's point O
  const float O[3] = {s.X[rt][0], s.X[rt][1], s.X[rt][2]};
// @else
  const float O[3] = {s.X[1][0], s.X[1][1], s.X[1][2]};  // the root's origin: the point of the mass matrix
// @endif
  if (b >= 1 && b < NB) {
    float ip[3], Qb[4], Xb[3], Wb[3], ALb[3], Ab[3], Fb[3], Nb[3], Jb[10];
    for (int k = 0; k < 4; k++) Qb[k] = s.Q[b][k];
    for (int k = 0; k < 3; k++) { Xb[k] = s.X[b][k]; Wb[k] = s.W[b][k]; ALb[k] = s.AL[b][k]; Ab[k] = s.A[b][k]; }
    body_ipos(b, s.com, ip);
    body_force(b, Qb, Wb, ALb, Ab, ip, Fb, Nb);
// @if FOREST
#if FEAT_WORLD_FORCES && PW_XFRC >= 0
    xfrc_apply(s.pw, b, Qb, Fb, Nb);
#endif
// @endif
    body_inertia(b, Qb, Xb, O, ip, Jb);
    for (int k = 0; k < 3; k++) { s.F[b][k] = Fb[k]; s.N[b][k] = Nb[k]; }
    for (int k = 0; k < 10; k++) s.J[b][k] = Jb[k];
// @if FOREST
    if (JT_OF(b) != JFREE) {  // the joint's motion subspace about O into W, V (no longer needed), for the mass matrix and the
// @else
    if (b >= 2) {  // the hinge's motion subspace about O into W, V (no longer needed), for the mass matrix and the
// @endif
      float w[3], v[3];  // contact Jacobians
      dof_motion(b, 0, Qb, Xb, O, w, v);
      for (int k = 0; k < 3; k++) { s.W[b][k] = w[k]; s.V[b][k] = v[k]; }
    }
  }
  __syncwarp();
  SUBPROF(15);
  for (int L = MAXD - 1; L >= 1; L--) {
    if (d == L && c_nchild[b] > 0) {
      int nch = c_nchild[b];
      float Xb[3], Fb[3], Nb[3], Jb[10];
      for (int k = 0; k < 3; k++) { Xb[k] = s.X[b][k]; Fb[k] = s.F[b][k]; Nb[k] = s.N[b][k]; }
      for (int k = 0; k < 10; k++) Jb[k] = s.J[b][k];
      for (int i = 0; i < nch; i++) {
// @if FOREST
        int c = c_child[NCH * b + i];
// @else
        int c = c_child[3 * b + i];
// @endif
        float Xc[3], Fc[3], Nc[3];
        for (int k = 0; k < 3; k++) { Xc[k] = s.X[c][k]; Fc[k] = s.F[c][k]; Nc[k] = s.N[c][k]; }
        accumulate(Xb, Xc, Fc, Nc, Fb, Nb);
        for (int k = 0; k < 10; k++) Jb[k] += s.J[c][k];
      }
      for (int k = 0; k < 3; k++) { s.F[b][k] = Fb[k]; s.N[b][k] = Nb[k]; }
      for (int k = 0; k < 10; k++) s.J[b][k] = Jb[k];
    }
    __syncwarp();
  }
  SUBPROF(16);
  if (b >= 1 && b < NB) torques(b, s.Q[b], s.F[b], s.N[b], s.qsm);  // qsm holds the bias for now
  float sw[3], sv[3], kw[3], kv[3], n[3], f[3];
// @if FOREST
  const float q1[4] = {s.Q[rt][0], s.Q[rt][1], s.Q[rt][2], s.Q[rt][3]};  // the root's rotation (its dofs' subspace)
  const bool rfree = b >= 1 && b < NB && JT_OF(rt) == JFREE;
  if (b >= 1 && b < NB && JT_OF(b) != JFREE) {
// @else
  const float q1[4] = {s.Q[1][0], s.Q[1][1], s.Q[1][2], s.Q[1][3]};  // the root's rotation (its dofs' subspace)
  if (b >= 2 && b < NB) {
// @endif
    int j = c_dadr[b], na = c_nanc[b], ad[12];
    float Jb[10], aw[12][3], av[12][3];
    for (int k = 0; k < 10; k++) Jb[k] = s.J[b][k];
    for (int k = 0; k < 3; k++) { sw[k] = s.W[b][k]; sv[k] = s.V[b][k]; }
#pragma unroll
    for (int a = 0; a < 12; a++)  // the hinge ancestors' motion subspaces, all loaded before the first store
      if (a < na) {
        int k = c_anc[12 * b + a];
        ad[a] = c_dadr[k];
        for (int t = 0; t < 3; t++) { aw[a][t] = s.W[k][t]; av[a][t] = s.V[k][t]; }
      }
    apply_inertia(Jb, sw, sv, n, f);
    s.M[TRI(j, j)] = dot3(sw, n) + dot3(sv, f) + c_armature[j];
#pragma unroll
    for (int a = 0; a < 12; a++)
      if (a < na) s.M[TRI(j, ad[a])] = dot3(aw[a], n) + dot3(av[a], f);
// @if FOREST
    if (rfree) {
      const int r0 = c_dadr[rt];
      float R1[9];
      q2m_fma(q1, R1);
      for (int t = 0; t < 3; t++) {
        s.M[TRI(j, r0 + t)] = f[t];
        s.M[TRI(j, r0 + 3 + t)] = R1[t] * n[0] + R1[3 + t] * n[1] + R1[6 + t] * n[2];
      }
// @else
    float R1[9];
    q2m_fma(q1, R1);
    for (int t = 0; t < 3; t++) {
      s.M[TRI(j, t)] = f[t];
      s.M[TRI(j, 3 + t)] = R1[t] * n[0] + R1[3 + t] * n[1] + R1[6 + t] * n[2];
// @endif
    }
  }
// @if FOREST
  if (b >= 1 && b < NB && JT_OF(b) == JFREE) {
    float J1[10];
    float R1[9];
    const int r0 = c_dadr[b];
    for (int k = 0; k < 10; k++) J1[k] = s.J[b][k];
// @else
  if (b == 1) {
    float J1[10], R1[9];
    for (int k = 0; k < 10; k++) J1[k] = s.J[1][k];
// @endif
    q2m_fma(q1, R1);
    for (int j = 0; j < 6; j++) {
      for (int k = 0; k < 3; k++) {
        sw[k] = j >= 3 ? R1[3 * k + j - 3] : 0.f;
        sv[k] = j < 3 && k == j ? 1.f : 0.f;
      }
      apply_inertia(J1, sw, sv, n, f);
      for (int i = 0; i <= j; i++) {
        for (int k = 0; k < 3; k++) {
          kw[k] = i >= 3 ? R1[3 * k + i - 3] : 0.f;
          kv[k] = i < 3 && k == i ? 1.f : 0.f;
        }
// @if FOREST
        s.M[TRI(r0 + j, r0 + i)] = dot3(kw, n) + dot3(kv, f) + (i == j ? c_armature[r0 + j] : 0.f);
// @else
        s.M[TRI(j, i)] = dot3(kw, n) + dot3(kv, f) + (i == j ? c_armature[j] : 0.f);
// @endif
      }
    }
  }
  __syncwarp();
  SUBPROF(17);
  for (int i0 = 0; i0 < NV; i0 += 32) {  // qfrc_smooth = clamped actuator force - bias
    int i = i0 + lane;
    bool clamp = false;
// @if FOREST
    bool aclamp = false, uclamp = false;
// @endif
    if (i < NV) {
      float act = 0.f;
// @if FOREST
      const int a = ACT_OF(i);
      if (a >= 0) {  // MuJoCo Warp's order: ctrl clamped to ctrlrange, gain ctrl + bias, actuator forcerange, then the
        // joint's actfrcrange
        float u = fminf(fmaxf(ctrl[a], c_ctrlr[2 * i]), c_ctrlr[2 * i + 1]);
        uclamp = u != ctrl[a];  // (the adjoint: no ctrl gradient)
        act = c_kp[i] * u - c_kq[i] * s.qpos[DQADR(i)] - c_kv[i] * s.qvel[i];
        aclamp = act <= -c_afrc[i] || act >= c_afrc[i];  // MuJoCo Warp: no implicit kv at the forcerange
        act = fminf(fmaxf(act, -c_afrc[i]), c_afrc[i]);
        clamp = aclamp || act <= -c_frclim[i] || act >= c_frclim[i];  // at the limit: MuJoCo Warp's actuator_lam test
// @else
      if (i >= 6) {
        act = c_kp[i] * (ctrl[i - 6] - s.qpos[i + 1]) - c_kv[i] * s.qvel[i];
// @endif
        act = fminf(fmaxf(act, -c_frclim[i]), c_frclim[i]);
// @if !FOREST
        clamp = act <= -c_frclim[i] || act >= c_frclim[i];  // at the limit: MuJoCo Warp's actuator_lam test
// @endif
      }
// @if FOREST
      s.qsm[i] = act - c_damp[i] * s.qvel[i] - s.qsm[i];
    }
    {  // the dofs whose implicit kv is off (actuator force at its forcerange), for substep_post; tape: that mask and
       // the ctrl-clamp mask
      unsigned bal = __ballot_sync(0xffffffffu, aclamp), ubal = __ballot_sync(0xffffffffu, uclamp);
      if (lane == 0) s.kvoff[i0 >> 5] = bal;
      if (rec && lane == 0) {
        __stcs(rec + OFF_KVOFF + (i0 >> 5), __uint_as_float(bal));
        __stcs(rec + OFF_UCLAMP + (i0 >> 5), __uint_as_float(ubal));
      }
// @else
      s.qsm[i] = act - s.qsm[i];
// @endif
    }
    if (rec) {  // tape: the clamp mask (dof bits), stored rather than recomputed: the adjoint's FMA contraction of the
      unsigned bal = __ballot_sync(0xffffffffu, clamp);  // force could differ and flip a dof at the limit
      if (lane == 0) __stcs(rec + OFF_CLAMP + (i0 >> 5), __uint_as_float(bal));
    }
  }
  PROF(0);
  for (int i = lane; i < NV; i += 32) s.qacc0[i] = s.qsm[i];
  __syncwarp();
// @if FOREST
  CHOL_M_SOLVE(s.M, s.L, s.qacc0, lane, s.cbuf);
// @else
  CHOL_SOLVE(s.M, s.L, s.qacc0, lane, s.cbuf);
// @endif
  PROF(1);
// @if FOREST
  }
// @endif

// @if FOREST
  }  // PHASE != 1

  {
// @endif
  // collision
// @if FOREST
  if constexpr (PHASE == 2) {  // the contacts of k_pre_a and k_ccd (the caller loaded them), in canonical order
    __syncwarp();
    sort_contacts(s, lane);
  } else {
// @endif
  geom_poses(s, lane);
  __syncwarp();
  SUBPROF(26);
  {  // broad phase: the pairs whose bounding test passes (collide_pair's first test, here with a relative slack of 1e-5
     // so that it keeps every pair collide_pair keeps), in pair order into s.cand; then collide_pair on them, one per
     // lane (rather than 16 pairs per lane, most of them rejected and the narrow phases of the others diverging)
    static_assert(NPAIR < 65536, "candidate pairs as 16-bit indices");
    const unsigned lanes_below = (1u << lane) - 1u;
#if FLOOR_G >= 0
    float fn[3];  // the only plane's normal
    zaxis_rn(s.gq[FLOOR_G], fn);
// @if FOREST
#define FN fn
#else
#define FN nullptr
// @endif
#endif
    int ncand = 0;
// @if FOREST
#if BROAD_GROUPS
    // first the pair groups (step.broad_groups: one geom against the bounding sphere of a body), the passing ones into
    // s.gcand; then their pairs in pair order, 32 groups at a time (lane j: the group's pairs at stream positions
    // exc_j .. inc_j - 1), with the per-pair test below
    int ngc = 0;
    for (int k = 0; k < (NGRP + 31) / 32; k++) {
      int gi = lane + 32 * k;
// @else
#pragma unroll 4
    for (int k = 0; k < (NPAIR + 31) / 32; k++) {
      int pr = lane + 32 * k;
// @endif
      bool keep = false;
// @if FOREST
      if (gi < NGRP) {
        const unsigned e = c_grp[gi];
        const int g1 = e & ((1u << GW_SHIFT) - 1u), b = (e >> GW_SHIFT) & 255u;
        float dif[3] = {RSUB(s.X[b][0], s.gx[g1][0]), RSUB(s.X[b][1], s.gx[g1][1]), RSUB(s.X[b][2], s.gx[g1][2])};
        if (e >> (GW_SHIFT + 8)) {
// @else
      if (pr < NPAIR) {
        int g1 = PG1(pr), g2 = PG2(pr);
        float dif[3] = {RSUB(s.gx[g2][0], s.gx[g1][0]), RSUB(s.gx[g2][1], s.gx[g1][1]), RSUB(s.gx[g2][2], s.gx[g1][2])};
        if (PPLANE(pr)) {
#if FLOOR_G >= 0
          const float* n = fn;
#else
// @endif
          float n[3];
          zaxis_rn(s.gq[g1], n);
// @if FOREST
          keep = dot3(dif, n) <= c_brad[b];
// @else
#endif
          keep = dot3(dif, n) <= RFMA(c_grbound[g2], 1.f + 1e-5f, 1e-6f);
// @endif
        } else {
// @if FOREST
          float rb = RADD(c_grbound[g1], c_brad[b]);
// @else
          float rb = RADD(c_grbound[g1], c_grbound[g2]);
// @endif
          keep = dot3(dif, dif) <= RFMA(RMUL(rb, rb), 1.f + 1e-5f, 1e-12f);
        }
      }
      unsigned bal = __ballot_sync(0xffffffffu, keep);
// @if FOREST
      if (keep) s.gcand[ngc + __popc(bal & lanes_below)] = (unsigned short)gi;
      ngc += __popc(bal);
    }
    __syncwarp();
    for (int j0 = 0; j0 < ngc; j0 += 32) {
      const int j = j0 + lane, gi = j < ngc ? s.gcand[j] : 0;
      const int first = j < ngc ? c_gstart[gi] : 0, cnt = j < ngc ? c_gstart[gi + 1] - first : 0;
      const int inc = warp_scan_inc(cnt, lane);
      const int total = __shfl_sync(0xffffffffu, inc, 31), exc = inc - cnt;
      for (int t0 = 0; t0 < total; t0 += 32) {
        const int t = t0 + lane;
        int lo = 0;  // the last lane whose stream start is <= t (exc ascending; the lanes past ngc start at total)
#pragma unroll
        for (int st = 16; st; st >>= 1) {
          int e = __shfl_sync(0xffffffffu, exc, (lo + st) & 31);
          if (lo + st < 32 && e <= t) lo += st;
        }
        const int pr = __shfl_sync(0xffffffffu, first, lo) + t - __shfl_sync(0xffffffffu, exc, lo);
        const bool keep = t < total && pair_bound(s, pr, FN);
        const unsigned bal = __ballot_sync(0xffffffffu, keep);
        const int at = ncand + __popc(bal & lanes_below);
        if (keep && at < NCAND) s.cand[at] = (unsigned short)pr;
        ncand += __popc(bal);
      }
    }
    if (ncand > NCAND) {  // candidates beyond capacity: their contacts are dropped
      if (lane == 0) s.unsupported |= 4;
      ncand = NCAND;
    }
#else
#pragma unroll 4
    for (int k = 0; k < (NPAIR + 31) / 32; k++) {
      int pr = lane + 32 * k;
      bool keep = pr < NPAIR && pair_bound(s, pr, FN);
      unsigned bal = __ballot_sync(0xffffffffu, keep);
// @endif
      if (keep) s.cand[ncand + __popc(bal & lanes_below)] = (unsigned short)pr;
      ncand += __popc(bal);
    }
// @if FOREST
#endif
// @endif
    __syncwarp();
    SUBPROF(29);
    for (int i = lane; i < ncand; i += 32) collide_pair(s, s.cand[i]);
// @if FOREST
#if HAS_TERRAIN
    collide_terrain(s, lane);
#endif
#undef FN
// @endif
  }
// @if FOREST
  __syncwarp();
  if constexpr (PHASE == 1) return;  // (k_pre_a: the caller hands the contacts and geom poses to k_ccd)
#if FEAT_FOOT_OFFSET
  foff_contacts(s, lane);  // (foot_offset)
#endif
  // the canonical contact order (pair, slot): the split forward's k_ccd appends in no fixed order, and the fused
  // forward's lanes reach add_contact in an order the compiled code decides (any change of it would permute the rows)
  sort_contacts(s, lane);
  }  // PHASE != 2
// @endif
  PROF(2);
  if (lane == 0 && s.ncon > MAXCON) s.unsupported |= 4;
// @if FOREST
  int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
#if HAS_TERRAIN
  terrain_sort_contacts(s, ncon, lane);
#endif
// @else
  int ncon = uniform_int(min(s.ncon, MAXCON), 7);
// @endif
  {  // contact Jacobians: frame rows of J(body2, pos) - J(body1, pos) on the dofs on exactly one chain, packed in
     // ascending order. Lane l keeps the motion subspaces (w, v about O) of dofs l and l + 32, and the two bodies'
// @if FOREST
     // ancestor masks of contacts l, l + 32, .. (CPL of them; shuffled to all lanes per contact)
    static_assert(NV <= 64 && MAXCON <= MAXCON_CAP, "two dofs per lane; contact counts fit header width");
    float dw[2][3], dv[2][3], dO[2][3];
// @else
     // ancestor masks of contacts l and l + 32 (shuffled to all lanes per contact)
    static_assert(NV <= 64 && MAXCON <= 64, "two dofs and two contacts per lane");
    float dw[2][3], dv[2][3];
// @endif
    int dbody[2];
// @if FOREST
    unsigned am1[CPL], am2[CPL];
// @else
    unsigned am1[2], am2[2];
// @endif
#pragma unroll
// @if FOREST
    for (int h = 0; h < CPL; h++) {
      int c = lane + 32 * h, pr = c < ncon ? s.con_pair[c] : 0;
// @else
    for (int h = 0; h < 2; h++) {
      int i = lane + 32 * h, c = lane + 32 * h;
      dbody[h] = i < NV ? c_dofbody[i] : 0;
      if (dbody[h] == 1) dof_motion(1, i, q1, O, O, dw[h], dv[h]);
      else if (dbody[h] >= 2)
        for (int t = 0; t < 3; t++) { dw[h][t] = s.W[dbody[h]][t]; dv[h][t] = s.V[dbody[h]][t]; }
      int pr = c < ncon ? s.con_pair[c] : 0;
// @endif
      am1[h] = c_ancmask[c_gbody[PG1(pr)]];
      am2[h] = c_ancmask[c_gbody[PG2(pr)]];
    }
// @if FOREST
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int i = lane + 32 * h;
      dbody[h] = i < NV ? c_dofbody[i] : 0;
      const int db = dbody[h], dr = db >= 1 ? c_root[db] : 1;  // the dof's body and its tree root (point O)
      for (int t = 0; t < 3; t++) dO[h][t] = s.X[dr][t];
      if (db >= 1 && JT_OF(db) == JFREE) {
        const float qr[4] = {s.Q[db][0], s.Q[db][1], s.Q[db][2], s.Q[db][3]};
        dof_motion(db, i - c_dadr[db], qr, dO[h], dO[h], dw[h], dv[h]);
      } else if (db >= 1)
        for (int t = 0; t < 3; t++) { dw[h][t] = s.W[db][t]; dv[h][t] = s.V[db][t]; }
    }
// @endif
    for (int c = 0; c < ncon; c++) {
// @if FOREST
      unsigned a1 = am1[0], a2 = am2[0];
#pragma unroll
      for (int h = 1; h < CPL; h++)
        if (c >> 5 == h) { a1 = am1[h]; a2 = am2[h]; }
      unsigned m1 = __shfl_sync(0xffffffffu, a1, c & 31);
      unsigned m2 = __shfl_sync(0xffffffffu, a2, c & 31);
// @else
      unsigned m1 = __shfl_sync(0xffffffffu, c < 32 ? am1[0] : am1[1], c & 31);
      unsigned m2 = __shfl_sync(0xffffffffu, c < 32 ? am2[0] : am2[1], c & 31);
// @endif
      float pos[3], fr[9];
      for (int t = 0; t < 3; t++) pos[t] = s.con_pos[c][t];
      for (int t = 0; t < 9; t++) fr[t] = s.con_frame[c][t];
      int base = 0;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        int i = lane + 32 * h, bi = dbody[h];
        int in2 = (m2 >> bi) & 1, in1 = (m1 >> bi) & 1;
        bool on = i < NV && in1 != in2;
        unsigned bal = __ballot_sync(0xffffffffu, on);
        if (on) {
          int k = base + __popc(bal & ((1u << lane) - 1u));
          float r[3], u[3], jp[3];
// @if FOREST
          for (int t = 0; t < 3; t++) r[t] = pos[t] - dO[h][t];
// @else
          for (int t = 0; t < 3; t++) r[t] = pos[t] - O[t];
// @endif
          cross(dw[h], r, u);
          float sg = in2 ? 1.f : -1.f;
          for (int t = 0; t < 3; t++) jp[t] = sg * (dv[h][t] + u[t]);
          for (int dd = 0; dd < 3; dd++) s.con_J[c][dd][k] = dot3(fr + 3 * dd, jp);
// @if FOREST
#if HAS_CONDIM4  // the normal's angular row: sg (w_i . n), 0 for a slide
          s.con_J[c][3][k] = sg * dot3(fr, dw[h]);
#endif
// @endif
          s.con_dof[c][k] = (unsigned char)i;
        }
        base += __popc(bal);
      }
      if (lane == 0) s.con_nd[c] = base;
    }
#pragma unroll
// @if FOREST
    for (int h = 0; h < CPL; h++)
// @else
    for (int h = 0; h < 2; h++)
// @endif
      if (lane + 32 * h < ncon) s.con_mask[lane + 32 * h] = support_mask(am1[h] ^ am2[h]);  // (the ballots' bits)
  }
  PROF(3);

  // constraint rows: dof frictionloss rows (dof order), active hinge limits (dof order), then per contact (contact order)
  // 4 pyramid rows (condim 3) or 1 normal row (condim 1); row indices from ballot prefix counts. First the dof rows'
  // (kind, dof, sign), one lane per dof
  const unsigned below = (1u << lane) - 1u;
  int ndof = 0;
  for (int i0 = 0; i0 < NV; i0 += 32) {
    int i = i0 + lane;
    bool on = i < NV && c_floss[i] > 0.f;
    unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) { int r = ndof + __popc(bal & below); s.efc_kind[r] = 0; s.efc_a[r] = i; s.efc_b[r] = 1; }
    ndof += __popc(bal);
  }
  for (int i0 = 0; i0 < NV; i0 += 32) {
    int i = min(i0 + lane, NV - 1);  // clamped so that the loads need no branch
    float dmin, dmax;
// @if FOREST
    limit_dists(i, s.qpos[DQADR(i)], &dmin, &dmax);
    bool on = i0 + lane < NV && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f;  // (free dofs: c_jlim 0)
// @else
    limit_dists(i, s.qpos[i + 1], &dmin, &dmax);
    bool on = i0 + lane < NV && i >= 6 && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f;
// @endif
    unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      int r = ndof + __popc(bal & below);
      s.efc_kind[r] = 1; s.efc_a[r] = i; s.efc_b[r] = dmin < dmax ? 1 : -1;
    }
    ndof += __popc(bal);
  }
  con_jv(s, s.qvel, lane);  // contact J qvel for the contact rows' velocities (its __syncwarp also publishes the above)
// @if FOREST
#if OBJ_VEL
  for (int c = lane; c < ncon; c += 32)  // (forest_engine.terrain, OBJ_VEL) relative to the object slot's surface
    if (s.con_pair[c] >= NPAIR && s.con_elem[c] >= OBJ_E0) {
      const int e = s.con_elem[c] - OBJ_E0;
      float p[3], fr[9], u[3], A[3];
      for (int t = 0; t < 3; t++) p[t] = s.con_pos[c][t];
      for (int t = 0; t < 9; t++) fr[t] = s.con_frame[c][t];
      obj_point_motion(e, p, fr, u, A);
      for (int d = 0; d < 3; d++) s.con_dot[c][d] -= dot3(fr + 3 * d, u);
#if HAS_CONDIM4
      s.con_dot[c][3] -= dot3(fr, obj_vel(e) + 3);
#endif
    }
  __syncwarp();
#endif
// @endif
  // then one lane per job, a dof row (job j < ndof) or a contact (c = j - ndof): impedance, D and aref of its rows;
  // contact c's first row is ndof + c + 3 * (the number of condim-3 contacts before c)
// @if FOREST
  int ntri = 0, nquad = 0;
// @else
  int ntri = 0;
// @endif
  for (int j0 = 0; j0 < ndof + ncon; j0 += 32) {
    int j = j0 + lane, c = j - ndof;
// @if FOREST
    bool con = c >= 0 && c < ncon, tri = con && s.con_dim[c] >= 3;
// @else
    bool con = c >= 0 && c < ncon, tri = con && s.con_dim[c] == 3;
// @endif
    unsigned b3 = __ballot_sync(0xffffffffu, tri);
    int r0 = ndof + c + 3 * (ntri + __popc(b3 & below));
    ntri += __popc(b3);
// @if FOREST
#if HAS_CONDIM4  // condim 4: two more rows (after its 4 pyramid rows)
    const bool quad = con && s.con_dim[c] == 4;
    const unsigned b4 = __ballot_sync(0xffffffffu, quad);
    r0 += 2 * (nquad + __popc(b4 & below));
    nquad += __popc(b4);
#endif
// @endif
    if (j < ndof + ncon) {
      const float *sref, *simp;
// @if FOREST
#if FEAT_WORLD_PARAMS
#if FEAT_FLOSS_IMP
      float iw, pos = 0.f, mu = 0.f, fsi[5], fli[5];
#else
      float iw, pos = 0.f, mu = 0.f, fsi[5];
#endif
#else
      float iw, pos = 0.f, mu = 0.f;
#endif
// @else
      float iw, pos = 0.f, mu = 0.f;
// @endif
      int i = 0;
      if (!con) {  // dof row j: frictionloss (at 0) or limit
        i = s.efc_a[j];
        bool fl = s.efc_kind[j] == 0;
        float dmin, dmax;
// @if FOREST
        limit_dists(i, s.qpos[DQADR(i)], &dmin, &dmax);
// @else
        limit_dists(i, s.qpos[i + 1], &dmin, &dmax);
// @endif
        iw = c_dinvw[i];
        pos = fl ? 0.f : fminf(dmin, dmax);
        sref = fl ? c_dsolref : c_jsolref; simp = fl ? c_dsolimp : c_jsolimp;
      } else {
        int pr = s.con_pair[c];
        mu = s.con_mu[c];
        iw = contact_invw(pr, mu);
        pos = s.con_dist[c]; sref = PSOLREF(pr); simp = PSOLIMP(pr);
// @if FOREST
#if FEAT_WORLD_PARAMS
        if (PFOOT(pr)) {  // the world's foot-pair impedance (world_params)
          if (PW_SOLREF >= 0) sref = s.pw + (PW_SOLREF >= 0 ? PW_SOLREF : 0);
          if (PW_SOLIMP >= 0) {
            for (int k = 0; k < 4; k++) fsi[k] = s.pw[(PW_SOLIMP >= 0 ? PW_SOLIMP : 0) + k];
            fsi[4] = PSOLIMP(pr)[4];
            simp = fsi;
          }
        }
#endif
// @endif
      }
// @if FOREST
#if FEAT_FLOSS_IMP
      if (!con && s.efc_kind[j] == 0) {  // a frictionloss row: the world's impedance (forest_engine.floss)
        if (PW_FSREF >= 0) sref = s.pw + (PW_FSREF >= 0 ? PW_FSREF : 0);
        if (PW_FSIMP >= 0) {
          for (int q = 0; q < 4; q++) fli[q] = s.pw[(PW_FSIMP >= 0 ? PW_FSIMP : 0) + q];
          fli[4] = simp[4];
          simp = fli;
        }
      }
#endif
// @endif
// @if FOREST
#if OBJ_MAT || TER_MAT
      float omsi[5];  // (forest_engine.terrain, OBJ_MAT / TER_MAT) an overriding material's impedance
      if (con) {
        const float* em;
        if (el_mat(s.con_pair[c], s.con_elem[c], &em) == 2) {
          for (int t = 0; t < 4; t++) omsi[t] = em[3 + t];
          omsi[4] = simp[4];
          sref = em + 1;
          simp = omsi;
        }
      }
#endif
// @endif
      float k, bb, imp;
      kbimp(sref, simp, pos, h, &k, &bb, &imp);
      float D = efc_D(iw, imp);
// @if FOREST
#if OBJ_VEL
      if (con && s.con_pair[c] >= NPAIR && s.con_elem[c] >= OBJ_E0 && bb != 0.f) {  // (OBJ_VEL) the slot's acceleration
        const int e = s.con_elem[c] - OBJ_E0;
        float p[3], fr[9], u[3], A[3];
        for (int t = 0; t < 3; t++) p[t] = s.con_pos[c][t];
        for (int t = 0; t < 9; t++) fr[t] = s.con_frame[c][t];
        obj_point_motion(e, p, fr, u, A);
        for (int d = 0; d < 3; d++) s.con_dot[c][d] -= dot3(fr + 3 * d, A) / bb;
#if HAS_CONDIM4
        s.con_dot[c][3] -= dot3(fr, obj_vel(e) + 12) / bb;
#endif
      }
#endif
// @endif
      if (!con) {
        s.efc_D[j] = D; s.efc_aref[j] = -k * imp * pos - bb * (s.efc_b[j] * s.qvel[i]);
      } else {
// @if FOREST
        int nr = max(0, min(tri ? (HAS_CONDIM4 && s.con_dim[c] == 4 ? 6 : 4) : 1, NEFC - r0));  // rows beyond NEFC: dropped
// @else
        int nr = max(0, min(tri ? 4 : 1, NEFC - r0));  // rows beyond NEFC are dropped
// @endif
        s.con_row[c] = r0; s.con_nrow[c] = nr;
#pragma unroll
// @if FOREST
        for (int t = 0; t < 2 * CD - 2; t++) {
// @else
        for (int t = 0; t < 4; t++) {
// @endif
          if (t >= nr) break;
          float sg = (t & 1) ? -1.f : 1.f;
          float vel = tri ? s.con_dot[c][0] + sg * mu * s.con_dot[c][1 + (t >> 1)] : s.con_dot[c][0];
// @if FOREST
#if HAS_CONDIM4
          if (t >= 4) vel = s.con_dot[c][0] + sg * PMUS(s.con_pair[c]) * s.con_dot[c][3];
#endif
// @endif
          s.efc_kind[r0 + t] = tri ? 2 : 3; s.efc_a[r0 + t] = c; s.efc_b[r0 + t] = t;
          s.efc_D[r0 + t] = D; s.efc_aref[r0 + t] = -k * imp * pos - bb * vel;
        }
      }
    }
  }
  if (lane == 0) {
// @if FOREST
    int need = ndof + ncon + 3 * ntri + 2 * nquad;
// @else
    int need = ndof + ncon + 3 * ntri;
// @endif
    if (need > NEFC) s.unsupported |= 16;  // constraint rows beyond capacity are dropped
// @if FOREST
#if FEAT_CAPACITY_DIAG
    s.cap_con = max(s.cap_con, s.ncon);
    s.cap_rows = max(s.cap_rows, need + s.cap_xrows);
#endif
// @endif
    s.nefc = min(need, NEFC);
    s.nefc_dof = ndof;  // dof rows (frictionloss, limits) come first; contact rows follow
  }
  PROF(4);
// @if FOREST
  if (rec)  // tape: the contact table in contact (= row) order, one entry pair | slot << 16 per word
    for (int i = lane; i < MAXCON; i += 32) {
      unsigned e = i < ncon ? (unsigned)s.con_pair[i] | (unsigned)s.con_slot[i] << 16 : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e));
// @else
  if (rec)  // tape: the contact table in contact (= row) order, two 16-bit entries pair | slot << 9 per word
    for (int i = lane; i < (MAXCON + 1) / 2; i += 32) {
      unsigned e0 = 2 * i < ncon ? (unsigned)s.con_pair[2 * i] | (unsigned)s.con_slot[2 * i] << 9 : TAPE_CON_NONE;
      unsigned e1 = 2 * i + 1 < ncon ? (unsigned)s.con_pair[2 * i + 1] | (unsigned)s.con_slot[2 * i + 1] << 9
                                     : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e0 | e1 << 16));
// @endif
    }
// @if FOREST
#if HAS_TERRAIN
  if (rec)  // tape (terrain): the contacts' terrain elements, 16 bits each
    for (int i = lane; i < (MAXCON + 1) / 2; i += 32) {
      const unsigned x0 = 2 * i < ncon ? (unsigned)s.con_elem[2 * i] : 0u;
      const unsigned x1 = 2 * i + 1 < ncon ? (unsigned)s.con_elem[2 * i + 1] : 0u;
      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));
    }
#if TERRAIN_HF_NATIVE
  if (rec)  // tape (native heightfields): the contacts' candidate ids
    for (int i = lane; i < MAXCON; i += 32) __stcs(rec + OFF_TAUX + i, __uint_as_float(i < ncon ? s.con_aux[i] : 0u));
#endif
#endif
#if FEAT_NOSLIP
  if (rec) {  // tape (forest_engine.noslip): each contact's position, frame and its rows' D
    __syncwarp();
    for (int i = lane; i < MAXCON; i += 32) {
      float* o = rec + OFF_NSCON + NS_CON_WORDS * i;
      const bool v = i < ncon;
      for (int t = 0; t < 3; t++) __stcs(o + t, v ? s.con_pos[i][t] : 0.f);
      for (int t = 0; t < 9; t++) __stcs(o + 3 + t, v ? s.con_frame[i][t] : 0.f);
      __stcs(o + 12, v && s.con_nrow[i] > 0 ? s.efc_D[s.con_row[i]] : 0.f);
    }
  }
#endif
  }  // warp 1 (or the only warp)
// @endif
}
// @if FOREST

// @slot free_gyro_defs
#if FEAT_NOSLIP
template <class S> __device__ void noslip_pass(S& s, int lane, float* rec);  // (forest_engine.noslip)
#endif
// @endif

template <class S>
__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {
  const float h = c_misc[0];
// @if FOREST
  int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
// @else
  int ncon = uniform_int(min(s.ncon, MAXCON), 7);
// @endif
  PROF_START();
  // Newton solver from the warm start (or qacc_smooth when that is cheaper)
  const float scale = 1.f / (c_sopt[1] * NV), tol = c_sopt[2];
  refresh(s, lane);
  float cost = total_cost(s, lane);
  // the warm start's qacc, Ma and jar kept in tmp, p and efc_jv (all free here; SimN's Mp shares tmp's storage) in
  // case it stays the start
  for (int i = lane; i < NV; i += 32) { s.tmp[i] = s.qacc[i]; s.qacc[i] = s.qacc0[i]; s.p[i] = s.Ma[i]; }
  for (int r = lane; r < s.nefc; r += 32) s.efc_jv[r] = s.efc_jar[r];
  __syncwarp();
  refresh(s, lane);
  float cost0 = total_cost(s, lane);
  if (UNIFORM(cost0 > cost)) {
    for (int i = lane; i < NV; i += 32) { s.qacc[i] = s.tmp[i]; s.Ma[i] = s.p[i]; }
    for (int r = lane; r < s.nefc; r += 32) s.efc_jar[r] = s.efc_jv[r];
    __syncwarp();
  } else cost = cost0;
  PROF(5);
  newton_grad(s, lane);
  PROF(6);
  // contacts against the world, for the Hessian assembly: the support of such a contact is the whole chain of the
  // other body, so the dofs two of them share are their common ancestors' dofs, at the same positions in both supports,
  // and an entry of L they share comes from the same support pair (a, b), which is always on the same lane: no
  // __syncwarp() between them. The world contacts on one body have the same support and are summed in registers before
// @if FOREST
  // one update of L (grp[q]: lane masks of the contacts 32 q .. 32 q + 31 on the same body). A contact between two
// @else
  // one update of L (grp0 / grp1: lane masks of the contacts 0-31 / 32-63 on the same body). A contact between two
// @endif
  // bodies (support: the dofs on exactly one chain) is fenced on both sides.
// @if FOREST
  static_assert(KDOF <= 32, "hess_columns fits 32 lanes");
  unsigned world[CPL], grp[CPL];
#pragma unroll
  for (int q = 0; q < CPL; q++) {
    int c = 32 * q + lane, pr = c < ncon ? s.con_pair[c] : 0, b1 = c_gbody[PG1(pr)], b2 = c_gbody[PG2(pr)];
// @else
  static_assert(MAXCON <= 64 && KDOF <= 32, "contact bit masks; hess_columns fits 32 lanes");
  unsigned long long world = 0ull;
  unsigned grp0 = 0u, grp1 = 0u;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    int c = c0 + lane, pr = c < ncon ? s.con_pair[c] : 0, b1 = c_gbody[PG1(pr)], b2 = c_gbody[PG2(pr)];
// @endif
    bool w = c < ncon && (b1 == 0 || b2 == 0);
// @if FOREST
    world[q] = __ballot_sync(0xffffffffu, w);
    grp[q] = __match_any_sync(0xffffffffu, w ? b1 + b2 : -1 - lane);
// @else
    world |= (unsigned long long)__ballot_sync(0xffffffffu, w) << c0;
    unsigned g = __match_any_sync(0xffffffffu, w ? b1 + b2 : -1 - lane);
    if (c0 == 0) grp0 = g; else grp1 = g;
// @endif
  }
  // tape (rec): L_H must be the Hessian factor at the final zones. The last factorization was assembled at the jar
  // before the last step; when that step moved a row to another zone (chg, tested where jar is updated), or no step was
  // made, the loop runs once more without a step (refact): assembly and factorization at the final jar, so the tape
  // needs no second copy of the assembly code. Only the scratch s.L, s.p and s.con_C change, so the forward results are
  // the same with and without the tape
  int it = 0;
  bool conv = false, zchanged = rec && iterations <= 0, refact = zchanged, zsame = false;
  while (it < iterations || refact) {
// @if FOREST
#if FEAT_CHOL_BLK
#ifndef NEWTON_REUSE_BLK  // (DK_FOREST_CHOL_BLK)
#define NEWTON_REUSE_BLK 1
#endif
#if NEWTON_REUSE_BLK && !CHOL_COMPS
    if (zsame && !refact) {  // no row changed its zone in the last step: H and its factor in s.L are the same
      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];
      __syncwarp();
      chol_resolve_blk(s.L, s.p, lane);
    } else
#endif
#else
#if NEWTON_REUSE || NEWTON_REUSE_WIDE
// @else
#if NEWTON_REUSE
// @endif
    if (zsame && !refact) {  // no row changed its zone in the last step: H and its factor in s.L are the same
      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];
      __syncwarp();
      chol_resolve(s.L, s.p, lane, s.cbuf);
    } else
#endif
// @if FOREST
#endif
// @endif
    {
// @if FOREST
      hessian(s, ncon, world, grp, lane);
// @else
      hessian(s, ncon, world, grp0, grp1, lane);
// @endif
      PROF(7);
      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];
      __syncwarp();
// @if FOREST
      CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);
// @else
      CHOL_SOLVE(s.L, s.L, s.p, lane, s.cbuf);
// @endif
    }
    PROF(8);
    if (refact) break;  // the tape's re-factorization: no step
    // exact line search along p on the piecewise-quadratic cost: 1-D Newton, stopping when the step stays on its piece
    rows_jv(s, s.p, s.efc_jv, lane);
    SUBPROF(24);
    matvec(s.M, s.p, s.Mp, lane);
    SUBPROF(25);
#ifdef DK_PROFILE
    __syncwarp(); if (lane == 0) s.prof[12] += clock64() - s.prof_t;
#endif
    float a1 = 0.f, a2 = 0.f;
    for (int i = lane; i < NV; i += 32) { a1 += (s.Ma[i] - s.qsm[i]) * s.p[i]; a2 += s.p[i] * s.Mp[i]; }
    a1 = warp_sum(a1); a2 = warp_sum(a2);
    // the lane's rows r = lane + 32 t stay in registers for all steps (jar, J p, D, frictionloss bound; zeros past
    // nefc: inactive, no contribution), their pieces as 2-bit codes; a Newton step's test whether it kept every row on
    // its piece (then it landed on the exact minimizer) is done by the next pass over the rows
// @section kern_post
    PROF(9);
#if DK_GRAD_COST
    PROF(10);
    const float2 gc = newton_grad(s, lane, false, g);  // gradient at the new point (the stopping test and the next
    const float gn = gc.x, newcost = gc.y;             // step), the new cost
    float improvement = scale * (cost - newcost);
    cost = newcost;
#else
    float newcost = warp_sum(g);
    PROF(10);
    float improvement = scale * (cost - newcost);
    cost = newcost;
    float gn = newton_grad(s, lane, false);  // gradient at the new point: the stopping test and the next step
#endif
    PROF(6);
    it++;
    conv = UNIFORM(improvement < tol || scale * gn < tol);
    if (conv || it == iterations) {
      if (rec) {  // tape: did the last step change a zone?
        zchanged = __any_sync(0xffffffffu, chg);
#ifdef DK_TAPE_VERIFY
        for (int e = lane; e < NTRI; e += 32) s.Lv[e] = s.L[e];  // debug: always re-assemble, compare below
        refact = true;
#else
        refact = zchanged;
#endif
      }
      if (!refact) break;
    }
  }
  if (niter_out && lane == 0) *niter_out = it;
// @if FOREST
  if (s.oforce) {  // the contacts' forces at the solution (the last substep): the rows' forces -s'(J a* - aref) on
    // their pieces, per contact in its frame (con_force: normal, t1, t2); recomputed here, as a re-assembly of H for
    // the tape reuses their memory
#if !FEAT_NOSLIP
    for (int r = lane; r < s.nefc; r += 32) {
      float ds, dd, cst;
      row_eval(s, r, s.efc_jar[r], &ds, &dd, &cst);
      s.efc_jv[r] = -ds;
    }
    __syncwarp();
#endif
    const int nc = min(s.ncon, MAXCON);
    for (int c = lane; c < nc; c += 32) {
      float g[CD];
      con_force(s, s.efc_jv, c, g);
      for (int k = 0; k < 3; k++) s.oforce[c][k] = g[k];
    }
    __syncwarp();
  }
// @endif
// @if FOREST
// @slot anchor_post_force
// @endif
  if (rec) {  // tape: the final zones and their Hessian factor, before the implicitfast solve overwrites L
    unsigned z = zone_word(s, lane);
    if (lane < (NEFC + 31) / 32) __stcs(rec + OFF_ZONE + lane, __uint_as_float(z));
    tape_put(rec + OFF_LH, s.L, NTRI, OFF_LQ - OFF_LH, lane);
  }
#ifdef DK_TAPE_VERIFY
  bool vdiff = false;  // the factor of the last Newton assembly differs from the one at the final zones
  if (rec && it > 0) {
    bool d = false;
    for (int e = lane; e < NTRI; e += 32) d |= __float_as_uint(s.L[e]) != __float_as_uint(s.Lv[e]);
    vdiff = __any_sync(0xffffffffu, d);
  }
#endif

  // implicitfast: (M + h kv) qacc' = M qacc; then qvel, qpos
  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];
  __syncwarp();
// @if FOREST
  for (int i = lane; i < NV; i += 32) {  // kv off at the actuator forcerange (substep_pre's kvoff), damping always
    const bool off = (s.kvoff[i >> 5] >> (i & 31)) & 1u;
    s.L[TRI(i, i)] += h * ((off ? 0.f : c_kv[i]) + c_damp[i]);
    s.tmp[i] = s.Ma[i];
  }
// @else
  for (int i = lane; i < NV; i += 32) { s.L[TRI(i, i)] += h * KVI(i); s.tmp[i] = s.Ma[i]; }
// @endif
  __syncwarp();
// @if FOREST
  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);
#if FEAT_FREE_GYRO
  __syncwarp();  // (forest_engine.free_gyro: a_adv of the standalone free bodies)
  for (int f = lane; f < NFG; f += 32) fg_solve(s, f, h);
  __syncwarp();
#endif
// @else
  CHOL_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);
// @endif
  if (rec) {  // tape: L_Q = chol(M + h kv), a* and a_adv (qvel' = qvel + h a_adv), header
    tape_put(rec + OFF_LQ, s.L, NTRI, REC_WORDS - OFF_LQ, lane);
    tape_put(rec + OFF_QACC, s.qacc, NV, NV, lane);
    tape_put(rec + OFF_QADV, s.tmp, NV, OFF_LH - OFF_QADV, lane);
    if (lane == 0) {
      float nu = __int_as_float(s.min_nu_bits);
      unsigned fl = (unsigned)(s.unsupported & 31) | (zchanged ? TAPE_REFACT : 0u) | (conv ? 0u : TAPE_NONCONV)
                    | (nu < TAPE_SINGULAR_NU ? TAPE_SINGULAR : 0u);
#ifdef DK_TAPE_VERIFY
      if (vdiff) fl |= TAPE_VERIFY_DIFF;
#endif
// @if FOREST
      unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)(s.nefc_dof - NFLOSS) << 18
// @else
      unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)(s.nefc_dof - NFLOSS) << 16
// @endif
                    | (unsigned)min(it, 255) << 24;
      __stcs(rec + OFF_HDR, __uint_as_float(hd));
      __stcs(rec + OFF_FLAGS, __uint_as_float(fl));
      __stcs(rec + OFF_MIN_NU, nu);
      __stcs(rec + OFF_RESERVED, 0.f);
    }
  }
  for (int i = lane; i < NV; i += 32) s.qvel[i] += h * s.tmp[i];
  __syncwarp();
// @if FOREST
  for (int b = 1 + lane; b < NB; b += 32)  // free joints: integrate_root; hinge / slide: q += h qdot
    if (JT_OF(b) == JFREE) integrate_root(s.qpos + c_qadr[b], s.qvel + c_dadr[b], h);
    else s.qpos[c_qadr[b]] += h * s.qvel[c_dadr[b]];
// @else
  if (lane == 0) integrate_root(s.qpos, s.qvel, h);
  for (int i = 6 + lane; i < NV; i += 32) s.qpos[i + 1] += h * s.qvel[i];
// @endif
  __syncwarp();
// @if FOREST
// @slot anchor_post_update
// @endif
  PROF(11);
}

template <class S>
__device__ __forceinline__ void substep(S& s, const float* ctrl, int iterations, int lane, int* niter_out,
                                        float* rec) {
  substep_pre(s, ctrl, lane, rec);
  substep_post(s, iterations, lane, niter_out, rec);
}

// @if FOREST
// The split forward (host.py: k_pre, k_post, dk_forward_split): substep_pre (SimP) and substep_post (SimN) run as
// separate kernels communicating via per-world Hand in global memory. substep_post uses shared-memory SimNT<SPLIT_NCON,
// SPLIT_NEFC> when a world's contacts/rows fit and falls back to global SimN otherwise.
// Override via DK_FP32_DEFINES="CV_EPA_C=1 SPLIT_NCON=32 SPLIT_NEFC=128" if tighter shared memory is needed.
// @else
// The split forward (host.py: k_pre, k_post, dk_forward_split): substep_pre and substep_post as two kernels, each
// with its own state (SimP, SimN: only what that half uses, so more worlds fit an SM, and each kernel's code is about
// half of k_substep's). Their members have struct Sim's names, so the device code above runs unchanged on all three;
// arrays that live in global memory are pointers there (struct Hand, one per world: what substep_pre hands to
// substep_post).
// substep_post runs on SimNT<SPLIT_NCON, SPLIT_NEFC> in shared memory when the world's contacts and rows fit (corpora:
// at most 31 contacts and 122 rows), else on a full-capacity SimN in Hand (global memory, the same code).
// @endif
#ifndef SPLIT_NCON
// @if FOREST
#ifdef CON512
#define SPLIT_NCON 128  // (con512): more contacts or rows: Hand::big
#else
#define SPLIT_NCON (MAXCON >= 64 ? MAXCON : MAXCON < 32 ? MAXCON : 32)  // k_post's shared-memory capacity: contacts
#endif
// @else
#define SPLIT_NCON (MAXCON < 32 ? MAXCON : 32)  // k_post's shared-memory capacity: contacts
// @endif
#endif
#ifndef SPLIT_NEFC
// @if FOREST
#ifdef CON512
#define SPLIT_NEFC 512
#else
#define SPLIT_NEFC (MAXCON > 64 ? NEFC : MAXCON == 64 ? (NEFC < 256 ? NEFC : 256) : NEFC < 128 ? NEFC : 128)  // and rows
// @else
#define SPLIT_NEFC (NEFC < 128 ? NEFC : 128)  // and constraint rows
// @endif
#endif
// @if FOREST
#endif
// @endif
