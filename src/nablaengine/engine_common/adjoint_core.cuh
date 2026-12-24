// @section head

#ifndef DK_ADJ_STAGE
#define DK_ADJ_STAGE 3  // 1: smooth dynamics, integrator, actuator; 2: + limit rows, plane contacts; 3: + self contacts
#endif
#ifndef DK_ADJ_CLAMP_KV
#define DK_ADJ_CLAMP_KV 1  // 1: -kv lambda dropped on clamped dofs (exact); 0: kept (as MuJoCo Warp's adjoint)
#endif                     // 2: the soft clamp (lam_soft)
static_assert(DK_ADJ_CLAMP_KV >= 0 && DK_ADJ_CLAMP_KV <= 2, "DK_ADJ_CLAMP_KV: 0, 1 or 2");
#if DK_ADJ_CLAMP_KV == 2
// the soft clamp's delta is k_adjoint's run-time argument clamp_soft after ctrl (ADJ_SOFT_PARAM; a launch passes
// ADJ_SOFT_ARG(delta)); the other builds' kernel signature, and their code, are unchanged
#define ADJ_SOFT_PARAM , float clamp_soft
#define ADJ_SOFT_ARG(x) , (x)
#else
#define ADJ_SOFT_PARAM
#define ADJ_SOFT_ARG(x)
#endif
// @if FOREST
static_assert(NFLOSS == 0, "the forest adjoint: no frictionloss rows yet");
#ifndef DK_ADJ_CONTACTS
#define DK_ADJ_CONTACTS 1  // the forest engine (hybrid gradients): 1 the contacts against the world's geoms (the table:
#endif  // plane-box, plane-capsule, box-box, ...) differentiated, the others by DK_ADJ_STAGE (step.pair_word's
        // frozen flag: no pair type sets it now); 0 all frozen.
        // A frozen contact's rows stay in the Hessian solve, their geometry and impedance are not differentiated; the
        // record sets ADJ_ROWS_SKIPPED
// @else
static_assert(HAS_BOX == 0 && NFLOSS == 0, "the adjoint is for the mjlab model (no boxes, no frictionloss rows)");
// @endif
static_assert(DK_ADJ_STAGE >= 1 && DK_ADJ_STAGE <= 3, "DK_ADJ_STAGE: 1, 2 or 3");
static_assert(NB <= 31, "the contact reduction: lanes 0 and 31 take two of the root rotation dofs");
// @if FOREST
#if OBJ_VEL
#define CS_OV (HAS_CONDIM4 ? 33 : 24)  // (forest_engine.terrain, OBJ_VEL) the slot's motion cotangents (18 + 6)
#define CS_N (CS_OV + 24)
#else
#define CS_N (HAS_CONDIM4 ? 33 : 24)  // per-contact words (condim 4: the spin rows' angular weights AW_v, AW_a,
                                      // AW_lam at 24-32) (A6, in registers of the contact's lane): W_v, W_a, W_lam (0-8), contact point
#endif
// @else
#define CS_N 24  // per-contact words (A6, in registers of the contact's lane): W_v, W_a, W_lam (0-8), contact point
// @endif
                 // (9-11), the pose cotangents from its geometry of body 1 (f bar 12-14, tau bar 15-17) and of body 2
                 // (18-23)

// -DDK_PROFILE phase marks (adjoint.PROF_PHASES): APROF(k) adds lane 0's cycles since the previous mark to phase k.
// Unlike the forward's PROF they are empty in every other build (no __syncwarp() either), so the production code is
// the same with and without the marks; the marks sit right after a __syncwarp() of the code (the kernel's last one
// after its stores).
// APROF_COUNT(k, n) adds n (evaluated by all lanes: it may hold a full-mask ballot) to the count k
#ifdef DK_PROFILE
#ifdef DK_ADJ_DEBUG
#error "-DDK_PROFILE times the production path: build it without -DDK_ADJ_DEBUG"
#endif
#define APROF_START() do { __syncwarp(); if (lane == 0) s.aprof_t = clock64(); } while (0)
#define APROF(k) do { __syncwarp(); if (lane == 0) { long long t_ = clock64(); s.aprof[k] += t_ - s.aprof_t; s.aprof_t = t_; } __syncwarp(); } while (0)
#define APROF_COUNT(k, n) do { const long long n_ = (n); if (lane == 0) s.aprof[k] += n_; } while (0)
#else
#define APROF_START() do {} while (0)
#define APROF(k) do {} while (0)
#define APROF_COUNT(k, n) do {} while (0)
#endif
static_assert(NAPROF <= 32, "one profile counter per lane");

// Per-world adjoint shared memory: live substep state plus two disjoint-lifetime unions (UA, UB), separated by
// __syncwarp() between phases; per-contact words stay in lane registers via shuffles.
//   UA: V, aadv (A0..A1) | L, y, abar (A1..A2, adj_solves) | cotangents b*, fb, tb (A4..A7)
// @if FOREST
//   UB: A, A2, Vl, Vy (A3..A4) | {gx, gq (A5..A6) | rb (A7)} + Pq, Pv (A5..A8)
// Under -DDK_ADJ_DEBUG, A, Pq, Pv remain outside UB so debug passes can re-run adj_tree_down after adj_contacts.
// @else
//   UB: A, A2, Vl, Vy (A3..A4) | {gx, gq, zr (A5..A6) | rb (A7)} + Pq, Pv (A5..A8)
// Under -DDK_ADJ_DEBUG, A, zr, Pq, Pv remain outside UB so debug passes can re-run adj_tree_down after adj_contacts.
// @endif
// @section pre_body_vjp


// twist (W, V) of body b's origin for the generalized vector s from its parent's (W angular, V the origin's velocity;
// z, r: hinge axis and r_b = X_b - X_parent; sb = s at the body's hinge dof); the root's is (R_1 s_rot, s_trans). The
// same recursion carries channel 2 (s = a~ at v = 0 without gravity: W = AL2, V = A2)
__device__ __forceinline__ void adj_twist(int b, const float* Q, const float* z, const float* r, const float* Wp,
                                          const float* Vp, const float* s, float sb, float* W, float* V) {
// @if FOREST
  const int jt = JT_OF(b);
  if (jt == JFREE) {
    const float* sr = s + c_dadr[b];
    qrot(Q, sr + 3, W);
    for (int k = 0; k < 3; k++) V[k] = sr[k];
// @else
  if (b == 1) {
    qrot(Q, s + 3, W);
    for (int k = 0; k < 3; k++) V[k] = s[k];
// @endif
    return;
  }
  float u[3];
  cross(Wp, r, u);
// @if FOREST
  if (jt == JSLIDE)  // W = W_p, V = V_p + W_p x r + z s
    for (int k = 0; k < 3; k++) { W[k] = Wp[k]; V[k] = Vp[k] + u[k] + z[k] * sb; }
  else
    for (int k = 0; k < 3; k++) { W[k] = Wp[k] + z[k] * sb; V[k] = Vp[k] + u[k]; }
// @else
  for (int k = 0; k < 3; k++) { W[k] = Wp[k] + z[k] * sb; V[k] = Vp[k] + u[k]; }
// @endif
}

// @section mid_a


// A3, first part: poses (Q_b, X_b) and channel 1 (the twist of v, the accelerations at a* with gravity) by the forward's
// fwd_body, one tree level at a time. The contact replay needs the poses bitwise the forward's: fwd_body is written
// with explicit roundings (source.DEVICE), so they are in any kernel and compilation unit (before, with the plain C
// fused by ptxas by context, only this loop inlined into the kernel as in substep_pre gave them, and a non-inlined
// version differed by an ulp in 30% of the bodies' quaternions)
__device__ __forceinline__ void adj_poses(Adj& s, int lane) {
  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;
// @if FOREST
  if (lane == 0) {  // the world body, at rest, with gravity as its acceleration (the forward's substep_pre)
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
#if FEAT_WORLD_FORCES && PW_GRAV >= 0
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -s.pw[(PW_GRAV >= 0 ? PW_GRAV : 0) + k]; }
#else
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -c_grav[k]; }
#endif
  }
  __syncwarp();
// @endif
  for (int L = 1; L <= MAXD; L++) {
// @if FOREST
    if (d == L) {
      const float *Qp = s.Q[p], *Xp = s.X[p];
#if NFIX
      if (c_fixb[b] >= 0) { Qp = s.fixq[c_fixb[b]]; Xp = s.fixx[c_fixb[b]]; }  // (a fixture's moving part)
#endif
      fwd_body(b, Qp, Xp, s.W[p], s.V[p], s.AL[p], s.A[p], s.q, s.v, s.a, s.Q[b], s.X[b], s.W[b], s.V[b],
// @else
    if (d == L)
      fwd_body(b, s.Q[p], s.X[p], s.W[p], s.V[p], s.AL[p], s.A[p], s.q, s.v, s.a, s.Q[b], s.X[b], s.W[b], s.V[b],
// @endif
               s.AL[b], s.A[b]);
// @if FOREST
    }
// @endif
    __syncwarp();
  }
}

// A3 + A4: the root-to-leaf sweep after adj_poses (hinge axes, channel 2, the twists of lam and ny = -y; one tree level
// at a time) and the bodies' local VJP; f bar = 0, tau bar from A4 (the contact stage adds to both), and P_q = P_v = 0
// (after the last read of A .. Vy, whose memory they share). lam and ny are the seeds of the two channels (a zero
// vector switches one off, both off leave f bar = tau bar = 0: the debug build's split by source)
__device__ __noinline__ void adj_tree_down(Adj& s, const float* lam, const float* ny, int lane) {
  LANE_BOUND(lane);
  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;
  // what does not depend on the parent's twists comes before the sweep (off the levels' chain): r_b and the three
  // seeds at the body's dof
// @if FOREST
  const int i = b >= 1 && b < NB ? c_dadr[b] : 0;
  if (lane == 0)  // the world body's channel 2 and twists (the parent of the hinge / slide roots)
    for (int k = 0; k < 3; k++) s.AL2[0][k] = s.A2[0][k] = s.Wl[0][k] = s.Vl[0][k] = s.Wy[0][k] = s.Vy[0][k] = 0.f;
// @else
  const int i = b >= 2 && b < NB ? c_dadr[b] : 0;
// @endif
  float r[3];
  for (int k = 0; k < 3; k++) r[k] = b < NB ? s.X[b][k] - s.X[p][k] : 0.f;
  const float sa = s.at[i], sl = lam[i], sy = ny[i];
  for (int L = 1; L <= MAXD; L++) {
    if (d == L) {
// @if FOREST
      if (JT_OF(b) != JFREE) qrot(s.Q[b], c_axis + 3 * b, s.z[b]);
// @else
      if (b >= 2) qrot(s.Q[b], c_axis + 3 * b, s.z[b]);
// @endif
      adj_twist(b, s.Q[b], s.z[b], r, s.AL2[p], s.A2[p], s.at, sa, s.AL2[b], s.A2[b]);
      adj_twist(b, s.Q[b], s.z[b], r, s.Wl[p], s.Vl[p], lam, sl, s.Wl[b], s.Vl[b]);
      adj_twist(b, s.Q[b], s.z[b], r, s.Wy[p], s.Vy[p], ny, sy, s.Wy[b], s.Vy[b]);
    }
    __syncwarp();
  }
  if (b >= 1 && b < NB) {
    float ip[3];
    body_ipos(b, s.com, ip);
    body_local_vjp(b, s.Q[b], ip, s.W[b], s.AL[b], s.A[b], s.AL2[b], s.A2[b], s.Wl[b], s.Vl[b], s.Wy[b], s.Vy[b],
                   s.bW[b], s.bAL[b], s.bA[b], s.bAL2[b], s.bA2[b], s.bWl[b], s.bVl[b], s.bWy[b], s.bVy[b], s.tb[b]);
    for (int k = 0; k < 3; k++) s.fb[b][k] = 0.f;
  }
// @if FOREST
#if FEAT_WORLD_FORCES
  __syncwarp();
  {  // world_forces: the external wrenches' VJP and the cotangents of the wrenches and of gravity
#if PW_GRAV >= 0
    float g0 = 0.f, g1 = 0.f, g2 = 0.f;
#endif
    for (int b = lane; b < NB; b += 32) if (b >= 1) {
#if PW_GRAV >= 0
      const float wg = 1.f - c_gcomp[b];
      g0 += wg * s.bA[b][0]; g1 += wg * s.bA[b][1]; g2 += wg * s.bA[b][2];
#endif
#if PW_XFRC >= 0
      const int k = XFRC_SLOT(b);
      if (k >= 0) {
        const float* x = s.pw + (PW_XFRC >= 0 ? PW_XFRC : 0) + 9 * k;
        float* gx = s.gpw + (PW_XFRC >= 0 ? PW_XFRC : 0) + 9 * k;
        const float *Wl = s.Wl[b], *Vl = s.Vl[b];
        float e[3], u[3], fw[3];
        qrot(s.Q[b], x + 6, e);
        cross(Wl, e, u);
        for (int i = 0; i < 3; i++) { gx[i] += Vl[i] + u[i]; gx[3 + i] += Wl[i]; }
        cross(x, Wl, fw);  // f x Wl
        qrot_inv(s.Q[b], fw, u);
        for (int i = 0; i < 3; i++) gx[6 + i] += u[i];
        cross(e, x, u);
        for (int i = 0; i < 3; i++) { s.bVl[b][i] -= x[i]; s.bWl[b][i] -= x[3 + i] + u[i]; }
        cross(e, fw, u);  // e rotates with the body: e x (f x Wl)
        for (int i = 0; i < 3; i++) s.tb[b][i] -= u[i];
      }
#endif
    }
#if PW_GRAV >= 0
    g0 = warp_sum(g0); g1 = warp_sum(g1); g2 = warp_sum(g2);
    if (lane == 0) {
      s.gpw[(PW_GRAV >= 0 ? PW_GRAV : 0)] += g0;
      s.gpw[(PW_GRAV >= 0 ? PW_GRAV : 0) + 1] += g1;
      s.gpw[(PW_GRAV >= 0 ? PW_GRAV : 0) + 2] += g2;
    }
#endif
  }
#endif
// @endif
  __syncwarp();
  for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
  __syncwarp();
}

// A7: the leaf-to-root sweep, one tree level at a time. Body b first pulls its children's finished
// cotangents (the reverse of their recursions from b's quantities; F_b, N_b collect the children's subtree sums as
// accumulate() does), then finishes its own: P_v of its dof, z bar and r bar, its pose cotangent (tau bar += z x z bar,
// f bar += r bar, the parent's f bar -= r bar when it pulls), and P_q = z . N_b; the root P_v (angular), P_q (F_1,
// R_1' N_1). Adds to s.Pq, s.Pv. lam, ny: the seeds of adj_tree_down
__device__ __noinline__ void adj_tree_up(Adj& s, const float* lam, const float* ny, int lane) {
  LANE_BOUND(lane);
  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;
  for (int L = MAXD; L >= 1; L--) {
    if (d == L) {
      float bW[3], bAL[3], bA[3], bAL2[3], bA2[3], bWl[3], bVl[3], bWy[3], bVy[3], F[3], N[3], t[3], u[3];
      for (int k = 0; k < 3; k++) {
        bW[k] = s.bW[b][k]; bAL[k] = s.bAL[b][k]; bA[k] = s.bA[b][k]; bAL2[k] = s.bAL2[b][k]; bA2[k] = s.bA2[b][k];
        bWl[k] = s.bWl[b][k]; bVl[k] = s.bVl[b][k]; bWy[k] = s.bWy[b][k]; bVy[k] = s.bVy[b][k];
        F[k] = s.fb[b][k]; N[k] = s.tb[b][k];
      }
      const float* Wb = s.W[b];
      for (int i = 0; i < c_nchild[b]; i++) {
// @if FOREST
        const int c = c_child[NCH * b + i];
// @else
        const int c = c_child[3 * b + i];
// @endif
        float r[3], zv[3], vc = s.v[c_dadr[c]];
        for (int k = 0; k < 3; k++) { r[k] = s.X[c][k] - s.X[b][k]; zv[k] = s.z[c][k] * vc; }
        const float *cW = s.bW[c], *cAL = s.bAL[c], *cA = s.bA[c];
// @if FOREST
        // channel 1: W_c = W_b + z qd, AL_c = AL_b + z qdd + W_b x z qd, A_c = A_b + AL_b x r + W_b x (W_b x r);
        // a slide child: W_c = W_b, AL_c = AL_b, A_c = A_b + AL_b x r + W_b x (W_b x r) + 2 W_b x z qd + z qdd
        if (JT_OF(c) == JSLIDE) {
          cross(zv, cA, t);
          for (int k = 0; k < 3; k++) bW[k] += cW[k] + 2.f * t[k];
        } else {
          cross(zv, cAL, t);
          for (int k = 0; k < 3; k++) bW[k] += cW[k] + t[k];
        }
// @else
        // channel 1: W_c = W_b + z qd, AL_c = AL_b + z qdd + W_b x z qd, A_c = A_b + AL_b x r + W_b x (W_b x r)
        cross(zv, cAL, t);
        for (int k = 0; k < 3; k++) bW[k] += cW[k] + t[k];
// @endif
        cross(Wb, r, u);
        cross(u, cA, t);
        for (int k = 0; k < 3; k++) bW[k] += t[k];
        cross(cA, Wb, u);
        cross(r, u, t);
        for (int k = 0; k < 3; k++) bW[k] += t[k];
        cross(r, cA, t);
        for (int k = 0; k < 3; k++) { bAL[k] += cAL[k] + t[k]; bA[k] += cA[k]; }
        // channel 2 and the twists: W_c = W_b + z s, V_c = V_b + W_b x r
        cross(r, s.bA2[c], t);
        for (int k = 0; k < 3; k++) { bAL2[k] += s.bAL2[c][k] + t[k]; bA2[k] += s.bA2[c][k]; }
        cross(r, s.bVl[c], t);
        for (int k = 0; k < 3; k++) { bWl[k] += s.bWl[c][k] + t[k]; bVl[k] += s.bVl[c][k]; }
        cross(r, s.bVy[c], t);
        for (int k = 0; k < 3; k++) { bWy[k] += s.bWy[c][k] + t[k]; bVy[k] += s.bVy[c][k]; }
        // pose sweep: F_b += F_c - r bar_c (the parent's share of r bar_c), N_b += N_c + r x F_c
        cross(r, s.fb[c], t);
        for (int k = 0; k < 3; k++) { F[k] += s.fb[c][k] - s.rb[c][k]; N[k] += s.tb[c][k] + t[k]; }
      }
// @if FOREST
      const int jt = JT_OF(b);
      if (jt != JFREE) {
// @else
      if (b >= 2) {
// @endif
        const int i = c_dadr[b];
        const float *z = s.z[b], *Wp = s.W[p];
        const float qd = s.v[i];
        float zb[3], rb[3];
        cross(Wp, z, t);
// @if FOREST
        if (jt == JSLIDE) {  // qd in A only (2 W_p x z qd); z in A, A2, Vl, Vy
          s.Pv[i] += 2.f * dot3(bA, t);
          cross(bA, Wp, t);
          for (int k = 0; k < 3; k++)
            zb[k] = 2.f * qd * t[k] + s.a[i] * bA[k] + s.at[i] * bA2[k] + lam[i] * bVl[k] + ny[i] * bVy[k];
        } else {
          s.Pv[i] += dot3(z, bW) + dot3(bAL, t);
          cross(bAL, Wp, t);
          for (int k = 0; k < 3; k++)
            zb[k] = qd * (bW[k] + t[k]) + s.a[i] * bAL[k] + s.at[i] * bAL2[k] + lam[i] * bWl[k] + ny[i] * bWy[k];
        }
// @else
        s.Pv[i] += dot3(z, bW) + dot3(bAL, t);
        cross(bAL, Wp, t);
        for (int k = 0; k < 3; k++)
          zb[k] = qd * (bW[k] + t[k]) + s.a[i] * bAL[k] + s.at[i] * bAL2[k] + lam[i] * bWl[k] + ny[i] * bWy[k];
// @endif
        cross(bA, s.AL[p], rb);
        cross(bA, Wp, u);
        cross(u, Wp, t);
        for (int k = 0; k < 3; k++) rb[k] += t[k];
        cross(bA2, s.AL2[p], t);
        for (int k = 0; k < 3; k++) rb[k] += t[k];
        cross(bVl, s.Wl[p], t);
        for (int k = 0; k < 3; k++) rb[k] += t[k];
        cross(bVy, s.Wy[p], t);
        for (int k = 0; k < 3; k++) rb[k] += t[k];
        cross(z, zb, t);  // z_b = R_b axis rotates with the body
        for (int k = 0; k < 3; k++) { N[k] += t[k]; F[k] += rb[k]; s.rb[b][k] = rb[k]; }
// @if FOREST
        // slide: the subtree's translation along z (z . F), hinge: z . N, with explicit roundings: the contraction the
        // generic build (both products, then the select) compiled to, which the specialized one would not pick alone
        const float* zN = jt == JSLIDE ? F : N;
        s.Pq[i] += __fmaf_rn(z[2], zN[2], __fmaf_rn(z[1], zN[1], __fmul_rn(z[0], zN[0])));
      } else {  // free root: W = R w, AL = R a_w, AL2, Wl, Wy likewise; its A, A2, V's do not depend on the pose
// @else
        s.Pq[i] += dot3(z, N);
      } else {  // root: W_1 = R_1 w, AL_1 = R_1 a_w, AL2_1, Wl_1, Wy_1 likewise; its A, A2, V's do not depend on the pose
// @endif
        float l[3];
// @if FOREST
        const int d0 = c_dadr[b];
        qrot_inv(s.Q[b], bW, l);
        for (int k = 0; k < 3; k++) s.Pv[d0 + 3 + k] += l[k];
        cross(s.W[b], bW, t);
// @else
        qrot_inv(s.Q[1], bW, l);
        for (int k = 0; k < 3; k++) s.Pv[3 + k] += l[k];
        cross(s.W[1], bW, t);
// @endif
        for (int k = 0; k < 3; k++) N[k] += t[k];
// @if FOREST
        cross(s.AL[b], bAL, t);
// @else
        cross(s.AL[1], bAL, t);
// @endif
        for (int k = 0; k < 3; k++) N[k] += t[k];
// @if FOREST
        cross(s.AL2[b], bAL2, t);
// @else
        cross(s.AL2[1], bAL2, t);
// @endif
        for (int k = 0; k < 3; k++) N[k] += t[k];
// @if FOREST
        cross(s.Wl[b], bWl, t);
// @else
        cross(s.Wl[1], bWl, t);
// @endif
        for (int k = 0; k < 3; k++) N[k] += t[k];
// @if FOREST
        cross(s.Wy[b], bWy, t);
// @else
        cross(s.Wy[1], bWy, t);
// @endif
        for (int k = 0; k < 3; k++) N[k] += t[k];
// @if FOREST
        qrot_inv(s.Q[b], N, l);
        for (int k = 0; k < 3; k++) { s.Pq[d0 + k] += F[k]; s.Pq[d0 + 3 + k] += l[k]; }
// @else
        qrot_inv(s.Q[1], N, l);
        for (int k = 0; k < 3; k++) { s.Pq[k] += F[k]; s.Pq[3 + k] += l[k]; }
// @endif
      }
      for (int k = 0; k < 3; k++) {  // publish for the parent
        s.bW[b][k] = bW[k]; s.bAL[b][k] = bAL[k]; s.bA[b][k] = bA[k]; s.bAL2[b][k] = bAL2[k]; s.bA2[b][k] = bA2[k];
        s.bWl[b][k] = bWl[k]; s.bVl[b][k] = bVl[k]; s.bWy[b][k] = bWy[k]; s.bVy[b][k] = bVy[k];
        s.fb[b][k] = F[k]; s.tb[b][k] = N[k];
      }
    }
    __syncwarp();
  }
}

// A1: the integrator's VJP. In: qbar, vbar = the cotangents of q' = q (+) h v', v' = v + h a_adv; out:
// qbar = its direct part (translation, hinges unchanged; the quaternion through quat_integrate_vjp), vbar = v' bar,
// abar = a_adv bar = h v' bar. w' = v'_rot rebuilt as the forward computes it (fmaf), bitwise the same
__device__ void adj_integrator(Adj& s, int lane) {
  const float h = c_misc[0];
// @if FOREST
#ifdef JT_FREE_DOF  // (source.joint_header) the hinge / slide dofs one per lane, then the free bodies
  for (int i = lane; i < NV; i += 32)
    if (!JT_FREE_DOF(i)) s.vbar[i] += h * s.qbar[DQADR(i)];
  for (int b = 1 + lane; b < NB; b += 32) {
    if (!JT_FREE_B(b)) continue;
    const int qa = c_qadr[b], d0 = c_dadr[b];
#else
  for (int b = 1 + lane; b < NB; b += 32) {  // one lane per body: its joint's qpos and dofs
    const int qa = c_qadr[b], d0 = c_dadr[b];
    if (JT_OF(b) != JFREE) {
      s.vbar[d0] += h * s.qbar[qa];
      continue;
    }
#endif
    for (int k = 0; k < 3; k++) s.vbar[d0 + k] += h * s.qbar[qa + k];
// @else
  for (int i = lane; i < NV; i += 32) {
    if (i < 3) s.vbar[i] += h * s.qbar[i];
    else if (i >= 6) s.vbar[i] += h * s.qbar[i + 1];
  }
  if (lane == 0) {
// @endif
    float w[3], qb[4], wb[3];
// @if FOREST
    for (int k = 0; k < 3; k++) w[k] = fmaf(h, s.aadv[d0 + 3 + k], s.v[d0 + 3 + k]);
    quat_integrate_vjp(s.q + qa + 3, w, h, s.qbar + qa + 3, qb, wb);
    for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] = qb[k];
    for (int k = 0; k < 3; k++) s.vbar[d0 + 3 + k] += wb[k];
// @else
    for (int k = 0; k < 3; k++) w[k] = fmaf(h, s.aadv[3 + k], s.v[3 + k]);
    quat_integrate_vjp(s.q + 3, w, h, s.qbar + 3, qb, wb);
    for (int k = 0; k < 4; k++) s.qbar[3 + k] = qb[k];
    for (int k = 0; k < 3; k++) s.vbar[3 + k] += wb[k];
// @endif
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) s.abar[i] = h * s.vbar[i];
  __syncwarp();
}

// @if FOREST
#if FEAT_FREE_GYRO
// @else
// A1 / A2, from abar = a_adv bar: y = Q^-1 a_adv bar (L_Q), abar = a* bar = M y = a_adv bar - h kv y (Q = M + h
// diag(kv) and Q y = a_adv bar; exact to rounding, unlike the product form L_Q (L_Q' y) - h kv y, whose float32 error
// grows with cond(Q) ~ 4e3), ny = -y, lam = H^-1 a* bar (L_H). rec: the substep's record
// (the factors, read once: streaming loads)
__device__ __noinline__ void adj_solves(Adj& s, const float* rec, int lane) {
  LANE_BOUND(lane);
  const float h = c_misc[0];
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LQ + e);
  for (int i = lane; i < NV; i += 32) s.y[i] = s.abar[i];
  tri_solve_packed(s.L, s.y, lane);
  for (int i = lane; i < NV; i += 32) { s.abar[i] -= h * KVI(i) * s.y[i]; s.ny[i] = -s.y[i]; }
  __syncwarp();
  APROF(APROF_SOLVE_Q);
#ifdef DK_ADJ_DEBUG
  {  // |M a*| for the residual check's scale
    tri_mul_llt(s.L, s.a, s.tmp, s.did, lane);
    float acc = 0.f;
    for (int i = lane; i < NV; i += 32) { float x = s.did[i] - h * KVI(i) * s.a[i]; acc += x * x; }
    acc = warp_sum(acc);
    if (lane == 0) s.ma_norm = sqrtf(acc);
    __syncwarp();
  }
#endif
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);
  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];
  tri_solve_packed(s.L, s.lam, lane);
}

// lam on the dofs whose actuator force is not clamped (the record's mask; MuJoCo Warp's actuator_lam), 0 elsewhere
__device__ __forceinline__ float lam_unclamped(const Adj& s, int i) {
  return i >= 6 && !((s.clamp[i >> 5] >> (i & 31)) & 1u) ? s.lam[i] : 0.f;
}

#if DK_ADJ_CLAMP_KV == 2
// the soft clamp's lam~ (DK_ADJ_CLAMP_KV=2): lam on an unclamped dof (lam_unclamped's value),
// w lam on a clamped one (the record's mask), w = exp(-o / delta), o = max((|f| - tau_max) / tau_max, 0) the relative
// overshoot of the unclamped PD force f = kp (u - q) - kv v at the substep's input (the forward's expression; the
// model's clamp is per dof: jnt_actfrcrange of the dof's hinge, symmetric, one gear-1 actuator per hinge,
// source.constants asserts it), delta = s.soft. A dof clamped by the tape whose recomputed f rounds to within its
// bound gets o = 0, w = 1 (the derivative is continuous at the bound, so the FMA contraction of f does not matter as
// it would for the mask). delta <= 0, or w underflowing to 0, gives 0: the build with DK_ADJ_CLAMP_KV=1 bitwise
__device__ __forceinline__ float lam_soft(const Adj& s, int i) {
  if (i < 6) return 0.f;
  if (!((s.clamp[i >> 5] >> (i & 31)) & 1u)) return s.lam[i];
  if (!(s.soft > 0.f)) return 0.f;
  const float f = c_kp[i] * (s.u[i - 6] - s.q[i + 1]) - c_kv[i] * s.v[i], fmax = c_frclim[i];
  const float w = expf(-fmaxf((fabsf(f) - fmax) / fmax, 0.f) / s.soft);
  return w > 0.f ? w * s.lam[i] : 0.f;
}
#define LAM_ACT(s, i) lam_soft(s, i)
#else
#define LAM_ACT(s, i) lam_unclamped(s, i)
#endif

// A8: the actuator's part of P (P_q += kp lam~, P_v += kv lam (DK_ADJ_CLAMP_KV: kv lam~), u bar +=
// kp lam~; DK_ADJ_CLAMP_KV=2: lam~ of lam_soft), then the substep's input cotangents q bar = q bar_dir -
// dof_to_qpos(P_q; xi_k) (MuJoCo Warp's _dof_to_qpos: 2 xi (0, P_rot), xi not normalized) and v bar = v' bar - P_v
__device__ void adj_compose(Adj& s, int lane) {
  for (int i = 6 + lane; i < NV; i += 32) {
    float lt = LAM_ACT(s, i), kl = c_kp[i] * lt;
    s.Pq[i] += kl;
    s.Pv[i] += c_kv[i] * (DK_ADJ_CLAMP_KV ? lt : s.lam[i]);
    s.ubar[i - 6] += kl;
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
    if (i < 3) s.qbar[i] -= s.Pq[i];
    else if (i >= 6) s.qbar[i + 1] -= s.Pq[i];
    s.vbar[i] -= s.Pv[i];
  }
  if (lane == 0) {
    float g[4] = {0.f, s.Pq[3], s.Pq[4], s.Pq[5]}, t[4];
    qmul(s.q + 3, g, t);
    for (int k = 0; k < 4; k++) s.qbar[3 + k] -= 2.f * t[k];
  }
  __syncwarp();
}

#if DK_ADJ_STAGE >= 2
// kbimp_d and efc_D_d of one row in a single non-inlined copy for the limit rows and the contacts (their solimp power
// branch inlines powf): out = (k, b, imp, dimp, D, dD) of the row with impedance parameters solref, solimp at pos and
// invweight invw, the forward's expressions (substep_pre). ADJ_SOLIMP_POWER (header(m): the model's rows share one
// power, 2 for mjlab's G1) replaces solimp[4] by that constant, the same value: kbimp's and kbimp_d's branches on the
// power fold at compile time and powf is not compiled for the powers 1 and 2 (1324 -> 310 SASS instructions)
// @endif
// @section mid_b_forest
#endif
// A1 / A2, from abar = a_adv bar: y = Q^-1 a_adv bar (L_Q), abar = a* bar = M y = a_adv bar - h kv y (Q = M + h
// diag(kv) and Q y = a_adv bar; exact to rounding, unlike the product form L_Q (L_Q' y) - h kv y, whose float32 error
// grows with cond(Q) ~ 4e3), ny = -y, lam = H^-1 a* bar (L_H). rec: the substep's record
// (the factors, read once: streaming loads)
#if FEAT_SURROGATE  // the backward-only contact-gradient surrogates (forest_engine.surrogate)

// ---------------------------------------------------------------- contact-gradient surrogates (surrogate.py)
#define DK_ADJ_SURR 1
// the central-path slope weight of a row at x = J a* - aref: w = (1 - x / sqrt(x^2 + 4 mu)) / 2
__device__ __forceinline__ float sur_weight(float x, float mu) { return 0.5f * (1.f - x / sqrtf(x * x + 4.f * mu)); }

// contact_psi_vjp with the surrogates' row weights: the force-value terms (W_lam, the frame through u_e . V_lam,
// dD x) take the zone bit z_e, the slope terms (W_a, W_v, the frame through x_e, D dx / dd) w_e (smu > 0: sur_weight;
// smu = 0: z_e, the exact partials). Returns |F|, the contact's force vector's norm from the forward's rows
// (sum over the rows on their zone of -D x_e u_e)
__device__ __forceinline__ float contact_psi_vjp_sur(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                     float mu, int dim, unsigned zone, float d, float D, float dD,
                                                     float k, float b, float imp, float dimp, float* Wv, float* Wa,
                                                     float* Wl, float* dbar, float* frbar, float smu
#if HAS_CONDIM4
                                                     , const float* Ov, const float* Oa, const float* Ol, float mus,
                                                     float* AWv, float* AWa, float* AWl
#endif
                                                     ) {
  float vf[3], af[3], lf[3];
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  const float g = k * imp * d, gd = k * (imp + dimp * d);
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f}, db = 0.f, F[3] = {0.f, 0.f, 0.f};
  for (int e = 0; e < 4; e++) {
    if (e > 0 && dim < 3) continue;
    const int t = 1 + (e >> 1);
    const float sm = (e & 1) ? -mu : mu;
    float uv = vf[0], ua = af[0], ul = lf[0];
    if (dim >= 3) { uv += sm * vf[t]; ua += sm * af[t]; ul += sm * lf[t]; }
    const float x = ua + g + b * uv, zf = ((zone >> e) & 1u) ? 1.f : 0.f, wz = smu > 0.f ? sur_weight(x, smu) : zf;
    const float Dx = D * x, Dl = D * ul;
    cl[0] += zf * Dx; ca[0] += wz * Dl; F[0] -= zf * Dx;
    if (dim >= 3) { cl[t] += sm * (zf * Dx); ca[t] += sm * (wz * Dl); F[t] -= sm * (zf * Dx); }
    db += ul * (zf * (dD * x) + wz * (D * gd));
  }
#if HAS_CONDIM4
  float awl = 0.f, awa = 0.f;
  if (dim == 4) {
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), wl = dot3(fr, Ol);
    for (int e = 4; e < 6; e++) {
      const float sm = (e & 1) ? -mus : mus;
      const float uv = vf[0] + sm * wv, ua = af[0] + sm * wa, ul = lf[0] + sm * wl;
      const float x = ua + g + b * uv, zf = ((zone >> e) & 1u) ? 1.f : 0.f, wz = smu > 0.f ? sur_weight(x, smu) : zf;
      const float Dx = D * x, Dl = D * ul;
      cl[0] += zf * Dx; ca[0] += wz * Dl; F[0] -= zf * Dx;
      awl += sm * (zf * Dx); awa += sm * (wz * Dl);
      db += ul * (zf * (dD * x) + wz * (D * gd));
    }
  }
  for (int i = 0; i < 3; i++) { AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i]; }
#endif
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  const float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
  for (int i = 0; i < 3; i++) frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
#endif
  *dbar = db;
  return sqrtf(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);  // (the frame is orthonormal)
}
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
__device__ __noinline__ void adj_sur_hessian(Adj& s, int lane);  // (surrogate.py)
#endif
#endif
__device__ __noinline__ void adj_solves(Adj& s, const float* rec, int lane) {
  LANE_BOUND(lane);
  const float h = c_misc[0];
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LQ + e);
  for (int i = lane; i < NV; i += 32) s.y[i] = s.abar[i];
  tri_solve_packed(s.L, s.y, lane);
  for (int i = lane; i < NV; i += 32) {  // Q = M + h (kv + damping), kv off at the actuator forcerange (the record's)
    const float kv = ((s.kvoff[i >> 5] >> (i & 31)) & 1u) ? 0.f : c_kv[i];
    s.abar[i] -= h * (kv + c_damp[i]) * s.y[i];
    s.ny[i] = -s.y[i];
  }
  __syncwarp();
  APROF(APROF_SOLVE_Q);
#ifdef DK_ADJ_DEBUG
  {  // |M a*| for the residual check's scale
    tri_mul_llt(s.L, s.a, s.tmp, s.did, lane);
    float acc = 0.f;
    for (int i = lane; i < NV; i += 32) { float x = s.did[i] - h * c_kv[i] * s.a[i]; acc += x * x; }
    acc = warp_sum(acc);
    if (lane == 0) s.ma_norm = sqrtf(acc);
    __syncwarp();
  }
#endif
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);
  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];
#if FEAT_SURROGATE
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
  if (s.sur_mu > 0.f) {  // the cone relaxation: lambda = H_mu^-1 a* bar (surrogate.py)
    __syncwarp();
    adj_sur_hessian(s, lane);
    chol_solve_compact(s.L, s.L, s.lam, lane);
    return;
  }
#endif
#endif
  tri_solve_packed(s.L, s.lam, lane);
}

// lam on the dofs whose actuator force is not clamped (the record's mask; MuJoCo Warp's actuator_lam), 0 elsewhere
__device__ __forceinline__ float lam_unclamped(const Adj& s, int i) {
  return ACT_OF(i) >= 0 && !((s.clamp[i >> 5] >> (i & 31)) & 1u) ? s.lam[i] : 0.f;
}

#if DK_ADJ_CLAMP_KV == 2
// the soft clamp's lam~ (DK_ADJ_CLAMP_KV=2): lam on an unclamped dof (lam_unclamped's value),
// w lam on a clamped one (the record's mask), w = exp(-o / delta), o = max((|f| - tau_max) / tau_max, 0) the relative
// overshoot of the unclamped PD force f = kp (u - q) - kv v at the substep's input (the forward's expression; the
// model's clamp is per dof: jnt_actfrcrange of the dof's hinge, symmetric, one gear-1 actuator per hinge,
// source.constants asserts it), delta = s.soft. A dof clamped by the tape whose recomputed f rounds to within its
// bound gets o = 0, w = 1 (the derivative is continuous at the bound, so the FMA contraction of f does not matter as
// it would for the mask). delta <= 0, or w underflowing to 0, gives 0: the build with DK_ADJ_CLAMP_KV=1 bitwise
__device__ __forceinline__ float lam_soft(const Adj& s, int i) {
  const int a = ACT_OF(i);
  if (a < 0) return 0.f;
  if (!((s.clamp[i >> 5] >> (i & 31)) & 1u)) return s.lam[i];
  if (!(s.soft > 0.f)) return 0.f;
  // (the forest engine: the affine force at the clamped ctrl, the tighter of the actuator and joint force limits)
  const float u = fminf(fmaxf(s.u[a], c_ctrlr[2 * i]), c_ctrlr[2 * i + 1]);
  const float f = c_kp[i] * u - c_kq[i] * s.q[DQADR(i)] - c_kv[i] * s.v[i], fmax = fminf(c_afrc[i], c_frclim[i]);
  const float w = expf(-fmaxf((fabsf(f) - fmax) / fmax, 0.f) / s.soft);
  return w > 0.f ? w * s.lam[i] : 0.f;
}
#define LAM_ACT(s, i) lam_soft(s, i)
#else
#define LAM_ACT(s, i) lam_unclamped(s, i)
#endif

// A8: the actuator's part of P (P_q += kp lam~, P_v += kv lam (DK_ADJ_CLAMP_KV: kv lam~), u bar +=
// kp lam~; DK_ADJ_CLAMP_KV=2: lam~ of lam_soft), then the substep's input cotangents q bar = q bar_dir -
// dof_to_qpos(P_q; xi_k) (MuJoCo Warp's _dof_to_qpos: 2 xi (0, P_rot), xi not normalized) and v bar = v' bar - P_v
__device__ void adj_compose(Adj& s, int lane) {
#if FEAT_WORLD_PARAMS
  {  // the parameters' cotangents of this substep (world_params)
    const float h = c_misc[0];
    for (int i = lane; i < NV; i += 32) {
      const float y = -s.ny[i], aadv = s.a[i] - s.at[i];
      (void)y; (void)aadv; (void)h;
      if (PW_DAMP >= 0) s.gpw[(PW_DAMP >= 0 ? PW_DAMP : 0) + i] += -s.v[i] * s.lam[i] - (PW_DAMP_Q ? h * y * aadv : 0.f);
      if (PW_ARM >= 0) s.gpw[(PW_ARM >= 0 ? PW_ARM : 0) + i] += y * s.at[i] - s.a[i] * s.lam[i];
    }
  }
#endif
#if FEAT_FREE_GYRO
  fg_adj_compose(s, lane);
#endif
  for (int i = lane; i < NV; i += 32) {  // force = kp u - kq q - kv v (unclamped dofs), passive -damping v
    const int a = ACT_OF(i);
    s.Pv[i] += c_damp[i] * s.lam[i];
    if (a < 0) continue;
    float lt = LAM_ACT(s, i);
    s.Pq[i] += c_kq[i] * lt;
    s.Pv[i] += c_kv[i] * (DK_ADJ_CLAMP_KV ? lt : s.lam[i]);
    if (!((s.uclamp[i >> 5] >> (i & 31)) & 1u)) s.ubar[a] += c_kp[i] * lt;  // ctrl at its ctrlrange: none
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) s.vbar[i] -= s.Pv[i];
#ifdef JT_FREE_DOF  // (source.joint_header) the hinge / slide dofs one per lane, then the free bodies
  for (int i = lane; i < NV; i += 32)
    if (!JT_FREE_DOF(i)) s.qbar[DQADR(i)] -= s.Pq[i];
  for (int b = 1 + lane; b < NB; b += 32) {
    if (!JT_FREE_B(b)) continue;
    const int qa = c_qadr[b], d0 = c_dadr[b];
#else
  for (int b = 1 + lane; b < NB; b += 32) {  // dof tangent to qpos: one lane per body
    const int qa = c_qadr[b], d0 = c_dadr[b];
    if (JT_OF(b) != JFREE) {
      s.qbar[qa] -= s.Pq[d0];
      continue;
    }
#endif
    for (int k = 0; k < 3; k++) s.qbar[qa + k] -= s.Pq[d0 + k];
    float g[4] = {0.f, s.Pq[d0 + 3], s.Pq[d0 + 4], s.Pq[d0 + 5]}, t[4];
    qmul(s.q + qa + 3, g, t);
    for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] -= 2.f * t[k];
  }
  __syncwarp();
}

#if DK_ADJ_STAGE >= 2
// kbimp_d and efc_D_d of one row in a single non-inlined copy for the limit rows and the contacts (their solimp power
// branch inlines powf): out = (k, b, imp, dimp, D, dD) of the row with impedance parameters solref, solimp at pos and
// invweight invw, the forward's expressions (substep_pre). ADJ_SOLIMP_POWER (header(m): the model's rows share one
// power, 2 for mjlab's G1) replaces solimp[4] by that constant, the same value: kbimp's and kbimp_d's branches on the
// power fold at compile time and powf is not compiled for the powers 1 and 2 (1324 -> 310 SASS instructions)
// @section contacts


// A5 / A6 of contact c of the tape's table, (pair, slot) with the zone bits of its rows (bit e: row e on its quadratic
// zone), on its own lane: the replay (adj_pair_geom: dist, pos, frame bitwise the forward's), the rows' impedance with
// the forward's expressions (substep_pre: mu = the world's foot friction on a foot pair, the pyramid invweight for
// condim 3, kbimp_d / efc_D_d), the contact point's motions V_v, V_a, V_lam = sum over the support dofs of
// s_i col_i (v_i, a*_i, lam_i) and their angular parts Om_* = sum over the rotational ones of s_i z_i (.)_i (support:
// the dofs on exactly one of the two chains, s_i = +1 on body 2's; col_i = z_i x (p - x_i), x_i the origin of the dof's
// body, X_1 for the root rotations; e_k for the root translations), contact_psi_vjp, p bar = contact_pbar_motion, the
// primitive's VJP (adj_pair_geom with the cotangents) and geom_to_body_vjp of both geoms (the floor takes none). Writes
// cs[CS_N] (the lane's registers): W_v, W_a, W_lam, p, the geometry's (f bar, tau bar) of body 1 and of body 2.
// Returns the replayed distance. dbg (-DDK_ADJ_DEBUG, may be null): the contact's debug entries
// @if FOREST
// @slot noslip_psi
// @slot world_params_partials
// @slot surrogate_partials
// @slot body_params_contact
// @slot contact_vjp_dev
#if FEAT_CONTACT_VJP
template <bool CGPRE>
#endif
// @endif
__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,
                                                 float* dbg) {
  const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2], dim = PDIM(pair);
  float d, p[3], fr[9], nu;
  const int br = adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr);
  const float mu = PFOOT(pair) ? s.fric : PMU(pair);
  float ri[6];
  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), ri);
  const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3], D = ri[4], dD = ri[5];
  float Vv[3] = {0.f, 0.f, 0.f}, Va[3] = {0.f, 0.f, 0.f}, Vl[3] = {0.f, 0.f, 0.f};
  float Ov[3] = {0.f, 0.f, 0.f}, Oa[3] = {0.f, 0.f, 0.f}, Ol[3] = {0.f, 0.f, 0.f};
  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2], sup = m1 ^ m2;  // body bits on exactly one chain
// @if FOREST
  // the support's dofs, body by body in ascending order (the forest engine): a free body's translations (columns e_k)
  // and rotations (z = R e_k about its origin), a hinge's (z x (p - x)), a slide's (column z, no angular part)
  unsigned hb = sup & ~1u;  // (bit 0: the world)
// @else
  if ((sup >> 1) & 1u) {  // the root in the support (a floor contact): its translations, columns e_k
    const float sg = (m2 >> 1) & 1u ? 1.f : -1.f;
    for (int t = 0; t < 3; t++) { Vv[t] = sg * s.v[t]; Va[t] = sg * s.a[t]; Vl[t] = sg * s.lam[t]; }
  }
  // the support's rotational dofs in ascending order, the same terms in the same order as a loop over all dofs that
  // skips the others (a lane runs only its own, about half of the 32): the root's rotations 3, 4, 5 if the root is
  // in the support, then one hinge dof i = b + ADJ_HINGE_DOF0 per body bit b >= 2, lowest first (header(m) asserts it)
  unsigned hb = sup & ~3u;  // the support's hinge bodies (bit 0: the world, 1: the root)
  int i = (sup >> 1) & 1u ? 3 : (hb ? __ffs(hb) - 1 + ADJ_HINGE_DOF0 : NV);
// @endif
#pragma unroll 1
// @if FOREST
  while (hb) {
    const int bi = __ffs(hb) - 1;
    hb &= hb - 1u;
    const float sg = (m2 >> bi) & 1u ? 1.f : -1.f;
    const int jt = JT_OF(bi), d0 = c_dadr[bi];
    float r[3];
// @else
  for (; i < NV; i = i < 5 ? i + 1 : (hb ? __ffs(hb) - 1 + ADJ_HINGE_DOF0 : NV)) {
    const int bi = i < 6 ? 1 : i - ADJ_HINGE_DOF0;
    if (i >= 6) hb &= hb - 1u;
    const float sg = (m2 >> bi) & 1u ? 1.f : -1.f, vi = sg * s.v[i], ai = sg * s.a[i], li = sg * s.lam[i];
    const float* z = i < 6 ? s.zr[i - 3] : s.z[bi];
    float r[3], col[3];
// @endif
    for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
// @if FOREST
    // one rotational dof i with axis z (the free body's R e_k, a hinge's z): column z x r, angular part z
    auto rot_dof = [&](int i, const float* z) {
      const float vi = sg * s.v[i], ai = sg * s.a[i], li = sg * s.lam[i];
      float col[3];
      cross(z, r, col);
      for (int t = 0; t < 3; t++) {
        Vv[t] += vi * col[t]; Va[t] += ai * col[t]; Vl[t] += li * col[t];
        Ov[t] += vi * z[t]; Oa[t] += ai * z[t]; Ol[t] += li * z[t];
      }
    };
    if (jt == JFREE) {  // its translations, then rotation dofs 3, 4, 5 (unrolled: R e_k from constant e_k)
      for (int t = 0; t < 3; t++) { Vv[t] += sg * s.v[d0 + t]; Va[t] += sg * s.a[d0 + t]; Vl[t] += sg * s.lam[d0 + t]; }
#pragma unroll
      for (int e = 0; e < 3; e++) {
        const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
        float z[3];
        qrot(s.Q[bi], ek, z);
        rot_dof(d0 + 3 + e, z);
      }
    } else if (jt == JSLIDE) {
      const float vi = sg * s.v[d0], ai = sg * s.a[d0], li = sg * s.lam[d0], *z = s.z[bi];
      for (int t = 0; t < 3; t++) { Vv[t] += vi * z[t]; Va[t] += ai * z[t]; Vl[t] += li * z[t]; }
    } else {
      rot_dof(d0, s.z[bi]);
// @else
    cross(z, r, col);
    for (int t = 0; t < 3; t++) {
      Vv[t] += vi * col[t]; Va[t] += ai * col[t]; Vl[t] += li * col[t];
      Ov[t] += vi * z[t]; Oa[t] += ai * z[t]; Ol[t] += li * z[t];
// @endif
    }
  }
// @if FOREST
#if OBJ_VEL
  const int oe = pair >= NPAIR && (slot >> 8) >= OBJ_E0 ? (slot >> 8) - OBJ_E0 : -1;  // (OBJ_VEL) its slot
  if (oe >= 0) {  // (forest_engine.terrain, OBJ_VEL) relative to the slot's surface
    float u[3], A[3];
    obj_point_motion(oe, p, fr, u, A);
    const float* ov = obj_vel(oe);
    for (int t = 0; t < 3; t++) { Vv[t] -= u[t]; Ov[t] -= ov[3 + t]; Va[t] -= A[t]; Oa[t] -= ov[12 + t]; }
  }
#endif
// @endif
// @if FOREST
#if FEAT_CONTACT_VJP
  float cg_fbe[4] = {0.f, 0.f, 0.f, 0.f}, cg_Ft[3] = {0.f, 0.f, 0.f}, cg_pb[3] = {0.f, 0.f, 0.f};
  float cg_dmu = 0.f;  // (contact_vjp) the explicit friction derivative
  const bool cgo = s.cgt || s.cgw;  // (contact_vjp) the substep has cotangents
  if (cgo) cg_row(s, c, pair, dim, mu, fr, p, cg_fbe, cg_Ft, cg_pb);
  if (CGPRE) {  // (contact_vjp) the pre-pass: w = -D sum_e fbe_e u_e and the contact point
    cg_wa(fr, mu, dim, zone, D, cg_fbe, cs);
    for (int t = 0; t < 3; t++) cs[3 + t] = p[t];
    (void)br; (void)nu; (void)dimp; (void)dD;
    return d;
  }
#endif
// @endif
  float Wv[3], Wa[3], Wl[3], cot[13], fg[12];  // cot = (d bar, p bar, frame bar): adj_contact_geom's cotangent
// @if FOREST
#if HAS_CONDIM4
  float AWv[3], AWa[3], AWl[3];
  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4, Ov, Oa, Ol,
                  dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);
#else
// @endif
  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);
// @if FOREST
#endif
// @endif
// @if FOREST
#if OBJ_VEL
  float og[24];  // (OBJ_VEL) the slot's motion cotangents (18), then the pose partials' contact parts (6)
#pragma unroll
  for (int t = 0; t < 24; t++) og[t] = 0.f;
  if (oe >= 0) {
    const float *ov = obj_vel(oe), *ob = dk_obj + 15 * oe;
    float rs[3], rd[3], r[3], x[3];
    obj_rot(ob, ov + 6, rs);
    obj_rot(ob, ov + 15, rd);
    for (int t = 0; t < 3; t++) r[t] = p[t] - ob[t];
    const float rn = dot3(fr, rs), dn = dot3(fr, rd), wn = dot3(fr, Wv), an = dot3(fr, Wa);
    for (int t = 0; t < 3; t++) cot[4 + t] += rn * Wv[t] + wn * rs[t] + dn * Wa[t] + an * rd[t];  // n bar
    float wt[3], at[3];
    for (int t = 0; t < 3; t++) { og[t] = Wv[t]; og[9 + t] = Wa[t]; wt[t] = Wv[t] - fr[t] * wn; at[t] = Wa[t] - fr[t] * an; }
    cross(r, Wv, og + 3);
    cross(r, Wa, og + 12);
#if HAS_CONDIM4
    for (int t = 0; t < 3; t++) { og[3 + t] += AWv[t]; og[12 + t] += AWa[t]; }
#endif
    for (int j = 0; j < 3; j++) {
      og[6 + j] = ob[3 + j] * wt[0] + ob[6 + j] * wt[1] + ob[9 + j] * wt[2];
      og[15 + j] = ob[3 + j] * at[0] + ob[6 + j] * at[1] + ob[9 + j] * at[2];
    }
    cross(rs, wt, x);  // the rotation partial's surface terms (og[21 ..] completed below)
    for (int t = 0; t < 3; t++) og[21 + t] = -x[t];
    cross(rd, at, x);
    for (int t = 0; t < 3; t++) og[21 + t] -= x[t];
  }
#endif
// @endif
// @if FOREST
#if OBJ_MAT
  if (om_e >= 0 && zone)  // (OBJ_MAT) the slot material's partials (P sign)
    contact_param_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, mg
#if FEAT_CONTACT_VJP
                      , cg_fbe
#endif
                      );
#endif
// @endif
  cot[1] = cot[2] = cot[3] = 0.f;
  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);
// @if FOREST
#if FEAT_CONTACT_VJP
  if (cgo)  // (contact_vjp) the words' geometry, F's frame, the moments' arm
    cg_dmu = cg_geom(s, c, pair, dim, mu, zone, fr, p, Vv, Va, d, D, k, b, imp, cg_Ft, cg_pb, cot, cgx);
#if FEAT_CVJP_PP
#if FEAT_CVJP_EMMU
  if (PFOOT(pair) && zone && !em_mu) pp[6] -= cg_dmu;  // (contact_vjp: the frame forces' mu, world_params)
#else
  if (PFOOT(pair) && zone) pp[6] -= cg_dmu;  // (contact_vjp: the frame forces' mu, world_params)
#endif
#endif
#if FEAT_CVJP_MG
  if (om_e >= 0 && zone) mg[6] -= cg_dmu;  // (contact_vjp: the frame forces' mu, OBJ_MAT)
#endif
  (void)cg_dmu;
#endif
// @endif
  for (int t = 0; t < 12; t++) fg[t] = 0.f;
// @if FOREST
  // @slot contact_pre_prim
  if (zone
#if FEAT_SURROGATE
      || s.sur_mu > 0.f
#elif FEAT_CONTACT_VJP
      || cgo
#endif
      ) {  // the primitive's VJP (it replays again) and the geoms' pose cotangents on their bodies
// @else
  if (zone) {  // the primitive's VJP (it replays again) and the geoms' pose cotangents on their bodies
// @endif
    float d2, p2[3], fr2[9], nu2, gb[12];
// @if FOREST
    // (NablaMimic 0024) ptxas/nvcc 12 codegen barrier before divergent adj_pair_geom VJP call (without it, converged
    // CCD crashed in heightfield scenes with an OOB SMEM read). Uses __activemask() because there is no cross-lane
    // data exchange here and replay_guard / contact_vjp can exit early per lane (a static pre-branch mask would deadlock).
// @else
    // (NablaMimic 0024) ptxas/nvcc 12 codegen barrier before divergent adj_pair_geom VJP call (no cross-lane exchange;
    // replay_guard can return early per lane so a static pre-branch mask would deadlock).
// @endif
    __syncwarp(__activemask());
    adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb);
    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);
    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
// @if FOREST
#if FEAT_FOOT_OFFSET
    if (fo_C != 0.f) {  // (foot_offset) the x term on the foot's pose
      const float r[3] = {p[0] - s.X[b2][0], p[1] - s.X[b2][1], p[2] - s.X[b2][2]};
      float u[3];
      cross(fo_aw, r, u);
      for (int t = 0; t < 3; t++) { fg[6 + t] -= fo_C * fo_aw[t]; fg[9 + t] += fo_C * u[t]; }
    }
#endif
// @endif
  }
  for (int t = 0; t < 3; t++) {
    cs[t] = Wv[t]; cs[3 + t] = Wa[t]; cs[6 + t] = Wl[t]; cs[9 + t] = p[t];
  }
  for (int t = 0; t < 12; t++) cs[12 + t] = fg[t];
// @if FOREST
#if OBJ_VEL
  if (oe >= 0) {  // (OBJ_VEL) the slot pose's partials without the robot geom's terms
    const float *ov = obj_vel(oe), *ob = dk_obj + 15 * oe;
    float x[3], y[3], nb[3], r[3];
    cross(Wv, ov + 3, x);
    cross(Wa, ov + 12, y);
    for (int t = 0; t < 3; t++) { og[18 + t] = cot[1 + t] + x[t] + y[t]; r[t] = p[t] - ob[t]; }
    make_frame_vjp(fr, cot + 4, nb);
    cross(fr, nb, x);
    cross(r, cot + 1, y);
    for (int t = 0; t < 3; t++) og[21 + t] += x[t] + y[t];
  }
#pragma unroll
  for (int t = 0; t < 24; t++) cs[CS_OV + t] = og[t];  // (OBJ_VEL)
#endif
// @endif
// @if FOREST
#if HAS_CONDIM4
  for (int t = 0; t < 3; t++) { cs[24 + t] = AWv[t]; cs[27 + t] = AWa[t]; cs[30 + t] = AWl[t]; }
#endif
// @endif
#ifdef DK_ADJ_DEBUG
  if (dbg) {  // replay, cotangents, rows (x, kink, force) and the state groups' diagnostics (reference.adjoint_groups)
    dbg[DBG_CON_DIST + c] = d;
    dbg[DBG_CON_DIST_BAR + c] = cot[0];
    dbg[DBG_CON_BR + c] = (float)br;
    for (int t = 0; t < 3; t++) { dbg[DBG_CON_POS + 3 * c + t] = p[t]; dbg[DBG_CON_POS_BAR + 3 * c + t] = cot[1 + t]; }
    for (int t = 0; t < 9; t++) dbg[DBG_CON_FRAME_BAR + 9 * c + t] = cot[4 + t];
    float vf[3], af[3], F[3] = {0.f, 0.f, 0.f}, kink = DBG_NO_ROW;
    for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); }
    for (int e = 0; e < (dim == 3 ? 4 : 1); e++) {
      const int t = 1 + (e >> 1);
      const float sm = dim == 3 ? ((e & 1) ? -mu : mu) : 0.f;
      const float uv = vf[0] + sm * vf[t], ua = af[0] + sm * af[t], aref = -k * imp * d - b * uv, x = ua - aref;
      dbg[DBG_CON_X + 4 * c + e] = x;
      kink = fminf(kink, fabsf(x) / fmaxf(fabsf(ua) + fabsf(aref), 1e-30f));
      if ((zone >> e) & 1u)
        for (int q = 0; q < 3; q++) F[q] += -D * x * (fr[q] + sm * fr[3 * t + q]);
    }
    for (int q = 0; q < 3; q++) dbg[DBG_CON_FORCE + 3 * c + q] = F[q];
    dbg[DBG_CON_KINK + c] = kink;
    float basis = DBG_NO_ROW, sfree = DBG_NO_ROW, a1[3], a2[3], w[3];
    const int t1 = c_gtype[g1], t2 = c_gtype[g2];
    zaxis_rn(s.gq[g1], a1);
    zaxis_rn(s.gq[g2], a2);
    if (t1 != 0) basis = fabsf(fabsf(fr[1]) - 0.5f);  // self contact: make_frame's basis test on n_y
    else if (t2 == 2) {  // plane-capsule: the projected axis length beta against 0.5
      const float na = dot3(fr, a2);
      for (int q = 0; q < 3; q++) w[q] = a2[q] - fr[q] * na;
      basis = fabsf(sqrtf(dot3(w, w)) - 0.5f);
    }
    if (t1 == 2 && t2 == 2 && (br & ADJ_BR_FREE1) && (br & ADJ_BR_FREE2)) {
      cross(a1, a2, w);
      sfree = sqrtf(dot3(w, w));
    }
    dbg[DBG_CON_BASIS + c] = basis;
    dbg[DBG_CON_SIN_FREE + c] = sfree;
  }
#endif
  (void)nu;
  return d;
}

// A5 / A6, contacts: the collision geoms' world poses from the body poses (geom_poses of the forward,
// so the replay is bitwise its collision) and the root's rotation axes, then the tape's contacts in batches of 32 with
// one lane per contact (adj_contact_one into the lane's registers; row offsets as substep_pre: the limit rows first,
// then per contact 4 pyramid rows (condim 3) or 1, rows past NEFC dropped), and one lane per body that sums the batch
// in contact order, each contact's words broadcast from its lane by shuffles (no shared scratch, 3200 B per world;
// the body-1 words only for a self contact; the batch loops are uniform for the compiler, see below): for each contact
// whose support holds its dof, G_i = s_i (v_i W_v + a*_i W_a + lam_i W_lam), P_v,i += s_i col_i . W_v,
// f bar += z_i x G_i, tau bar += z_i x ((p - x_i) x G_i) (contact_dof_vjp; lane 1: the root translations and rotation
// dof 3, lanes 0 and 31: rotation dofs 4 and 5, handed to lane 1 after the batch), and the geometry's pose cotangents
// of its body. Adds to s.fb, s.tb (bodies) and s.Pv (dofs): a fixed order, independent of scheduling. DK_ADJ_STAGE 2:
// plane contacts only (records with self contacts set ADJ_ROWS_SKIPPED). DBG: the debug build's pass by source, which
// writes every contact's debug entries (also without a quadratic row) to dbg; production: <false> (see adj_limits)
// @if FOREST
#ifndef FEAT_ROOT_SPREAD
#define FEAT_ROOT_SPREAD 0
#endif
// @endif
template <bool DBG>
__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {
  LANE_BOUND(lane);
  float* const dbg = DBG ? dbg_in : nullptr;
  (void)dbg;  // no debug entries without -DDK_ADJ_DEBUG
  // ncon through votes (uniform_int, step.py), and UNIFORM for the per-contact branches: the batch loops and the
  // shuffles in them are then uniform for the compiler (no divergence checks; see step.py UNIFORM). Without the votes
  // the shuffles cost 5% of k_adjoint (RTX 3090, at 6 worlds per SM)
// @if FOREST
  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 18) & 63;
// @else
  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 16) & 255;
// @endif
  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)
    const int b = c_gbody[g];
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
  }
  if (lane < 3) {
    const float e[3] = {lane == 0 ? 1.f : 0.f, lane == 1 ? 1.f : 0.f, lane == 2 ? 1.f : 0.f};
    qrot(s.Q[1], e, s.zr[lane]);
// @endif
  }
#ifdef DK_ADJ_DEBUG
  if (dbg) {
    for (int g = lane; g < NGEOMC; g += 32)
      for (int k = 0; k < 4; k++) {
        if (k < 3) dbg[DBG_GEOM_X + 3 * g + k] = s.gx[g][k];
        dbg[DBG_GEOM_Q + 4 * g + k] = s.gq[g][k];
      }
    for (int b = lane; b < NB; b += 32)
      for (int k = 0; k < 4; k++) {
        if (k < 3) dbg[DBG_BODY_X + 3 * b + k] = s.X[b][k];
        dbg[DBG_BODY_Q + 4 * b + k] = s.Q[b][k];
      }
  }
#endif
  __syncwarp();
  APROF_COUNT(APROF_COUNT_CONTACTS, ncon);
  APROF(APROF_CONTACT_SETUP);
  const unsigned below = (1u << lane) - 1u;
// @if FOREST
  const bool body = lane >= 1 && lane < NB;
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
  // (root_spread) the spare lanes 0, 31, 30, .. in pairs: rotation dofs 1, 2 of the free bodies ADJ_SPREAD_BODY(k)
  const int sx = lane == 0 ? 0 : (lane >= NB ? 32 - lane : 2 * ADJ_SPREAD_N);
  const bool rot = sx < 2 * ADJ_SPREAD_N;  // a helper lane
  const int rb = body ? lane : (rot ? ADJ_SPREAD_BODY(sx >> 1) : 1), jt = JT_OF(rb), di = c_dadr[rb];
  const bool own = body && ((ADJ_SPREAD >> rb) & 1u);  // a spread free body's lane: rotation dof 0
  const int e0 = rot ? 1 + (sx & 1) : 0, nr = rot || own ? 1 : 3;  // a free joint's first rotation dof, count
  float zl[3][3];  // the lane's rotation axes: a free body's R e_k (k = e0 ..), a hinge / slide's z
  for (int e = 0; e < 3; e++)
    for (int k = 0; k < 3; k++) zl[e][k] = 0.f;
  if ((body || rot) && jt == JFREE)
    for (int e = 0; e < nr; e++) {
      const int x = e0 + e;
      const float ek[3] = {x == 0 ? 1.f : 0.f, x == 1 ? 1.f : 0.f, x == 2 ? 1.f : 0.f};
      qrot(s.Q[rb], ek, zl[e]);
    }
  else if (body)
    for (int k = 0; k < 3; k++) zl[0][k] = s.z[rb][k];
#else
  const int rb = body ? lane : 1, jt = JT_OF(rb), di = c_dadr[rb];  // the lane's body, its joint and first dof
  float zl[3][3];  // the lane's rotation axes: a free body's R e_k, a hinge / slide's z
  for (int e = 0; e < 3; e++)
    for (int k = 0; k < 3; k++) zl[e][k] = 0.f;
  if (body && jt == JFREE)
    for (int e = 0; e < 3; e++) {
      const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
      qrot(s.Q[rb], ek, zl[e]);
    }
  else if (body)
    for (int k = 0; k < 3; k++) zl[0][k] = s.z[rb][k];
#endif
  int ntri = 0, nquad = 0;  // condim-3 / 4 contacts before the batch (condim 4: 6 rows)
// @else
  const bool body = lane >= 1 && lane < NB, rot = lane == 0 || lane == 31;
  const int rb = body ? lane : 1, rk = lane == 0 ? 1 : (lane == 31 ? 2 : 0), di = rb >= 2 ? c_dadr[rb] : 3 + rk;
  int ntri = 0;  // condim-3 contacts before the batch
// @endif
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane, nb = min(32, ncon - c0);
    const bool on = c < ncon;
// @if FOREST
    const unsigned e = on ? s.con[c] : 0u;
#if HAS_TERRAIN
    const unsigned x = on ? (s.telem[c >> 1] >> (16 * (c & 1))) & 0xFFFFu : 0u;  // (terrain: the element)
    const int pair = e & 0xFFFFu, slot = (int)(e >> 16 | x << 8), dim = on ? PDIM(pair) : 0;
#else
    const int pair = e & 0xFFFFu, slot = e >> 16, dim = on ? PDIM(pair) : 0;
#endif
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);
// @else
    const unsigned e = on ? (s.con[c >> 1] >> (16 * (c & 1))) & 0xFFFFu : 0u;
    const int pair = e & 511u, slot = e >> 9, dim = on ? PDIM(pair) : 0;
    const unsigned b3 = __ballot_sync(0xffffffffu, dim == 3);
// @endif
    const int r0 = nlim + c + 3 * (ntri + __popc(b3 & below));  // the contact's first row
    ntri += __popc(b3);
// @if FOREST
#if HAS_CONDIM4  // (condim 4: two more rows, the spin rows, shift the later contacts' rows)
    const unsigned b4 = __ballot_sync(0xffffffffu, dim == 4);
    const int r0x = r0 + 2 * (nquad + __popc(b4 & below));
    nquad += __popc(b4);
#else
    const int r0x = r0;
#endif
    const bool use = on && DK_ADJ_CONTACTS && (DK_ADJ_STAGE >= 3 || c_gbody[PG1(pair)] == 0 || c_gbody[PG2(pair)] == 0)
                     && !PFROZEN(pair);  // (stage 2: a world geom on either side, e.g. a block on a box table)
// @else
    const bool use = on && (DK_ADJ_STAGE >= 3 || c_gbody[PG1(pair)] == 0);
// @endif
    unsigned zone = 0u;
// @if FOREST
    if (use && r0x < NEFC) {
      const int nr = min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0x), w = r0x >> 5;
// @else
    if (use && r0 < NEFC) {
      const int nr = min(dim == 3 ? 4 : 1, NEFC - r0), w = r0 >> 5;
// @endif
      unsigned long long zz = s.zone[w];
      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
// @if FOREST
      zone = (unsigned)(zz >> (r0x & 31)) & ((1u << nr) - 1u);
// @else
      zone = (unsigned)(zz >> (r0 & 31)) & ((1u << nr) - 1u);
// @endif
    }
    bool bad = false;
    int cb = -1;  // body 1 | body 2 << 8 of a contact with a quadratic row, -1: nothing to add
    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles
#pragma unroll
    for (int k = 0; k < CS_N; k++) cw[k] = 0.f;
// @if FOREST
#if FEAT_CONTACT_VJP
    float cgx[CF_NFOOT ? 3 * CF_NFOOT : 1];  // (contact_vjp) the feet's origin cotangents
    for (int k = 0; k < (CF_NFOOT ? 3 * CF_NFOOT : 1); k++) cgx[k] = 0.f;
#endif
#if OBJ_MAT
    float mg[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // (OBJ_MAT) its slot material's partials
#endif
// @endif
    if (use && (zone || dbg)) {  // a contact without a quadratic row adds nothing (MuJoCo Warp's _contact_any_active)
      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg) < 0.f);
      if (zone) cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;
    }
    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);
    if (lane == 0) s.flags |= (skip ? (int)ADJ_ROWS_SKIPPED : 0) | (mis ? (int)ADJ_REPLAY_MISMATCH : 0);
    __syncwarp();
    APROF_COUNT(APROF_COUNT_CONTACTS_ACTIVE, __popc(__ballot_sync(0xffffffffu, cb >= 0)));
    APROF(APROF_CONTACT_ROWS);
// @if FOREST
// @slot terrain_mat_reduce
// @endif
// @if FOREST
#if OBJ_VEL
    {  // (forest_engine.terrain, OBJ_VEL) the batch's object contacts' slot motion cotangents (after cb_coop)
      const int oe = cb >= 0 && pair >= NPAIR && (slot >> 8) >= OBJ_E0 ? (slot >> 8) - OBJ_E0 : -1;
      float g[18];
      const float t = dk_objt, tq = 0.5f * t * (t + c_misc[0]);  // d v_k / d a, d pos_k / d a
#pragma unroll
      for (int q = 0; q < 9; q++) { g[q] = cw[CS_OV + q]; g[9 + q] = cw[CS_OV + 9 + q] + t * cw[CS_OV + q]; }
      if (oe >= 0 && t > 0.f) {  // the slot's motion within the step through the contact geometry
        const float *ov = obj_vel(oe), *ob = dk_obj + 15 * oe, *X = s.X[c_gbody[PG2(pair)]];
        float xs[3], ts[3], r[3], u[3];
        for (int i = 0; i < 3; i++) { xs[i] = cw[CS_OV + 18 + i] - cw[18 + i]; r[i] = X[i] - ob[i]; }
        cross(r, cw + 18, u);
        for (int i = 0; i < 3; i++) ts[i] = cw[CS_OV + 21 + i] - cw[21 + i] - u[i];
        const float w0[3] = {ov[3] - t * ov[12], ov[4] - t * ov[13], ov[5] - t * ov[14]};  // the step's w
        const float ph[3] = {t * w0[0], t * w0[1], t * w0[2]}, th2 = dot3(ph, ph), th = sqrtf(th2);
        const float ca = th < 1e-3f ? 0.5f - th2 / 24.f : (1.f - cosf(th)) / th2;
        const float cb3 = th < 1e-3f ? 1.f / 6.f - th2 / 120.f : (th - sinf(th)) / (th2 * th);
        float a1[3], a2[3];
        cross(ph, ts, a1);
        cross(ph, a1, a2);
        for (int i = 0; i < 3; i++) {
          const float jt = ts[i] - ca * a1[i] + cb3 * a2[i];
          g[i] -= t * xs[i]; g[9 + i] -= tq * xs[i]; g[3 + i] -= t * jt; g[12 + i] -= tq * jt;
        }
      }
      unsigned om = __ballot_sync(0xffffffffu, oe >= 0);
      while (om) {  // slot by slot (uniform: om is the warp's)
        const int k = __shfl_sync(0xffffffffu, oe, __ffs(om) - 1);
        const bool mine = oe == k;
        om &= ~__ballot_sync(0xffffffffu, mine);
#pragma unroll
        for (int q = 0; q < 18; q++) {
          float sv = mine ? g[q] : 0.f;
          for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
          if (lane == 0) s.ovbar[OBJ_VW * k + q] += sv;
        }
      }
    }
#endif
// @endif
// @if FOREST
    float f[3] = {0.f, 0.f, 0.f}, t[3] = {0.f, 0.f, 0.f}, pt[3] = {0.f, 0.f, 0.f}, pv[3] = {0.f, 0.f, 0.f};
// @else
    float f[3] = {0.f, 0.f, 0.f}, t[3] = {0.f, 0.f, 0.f}, pt[3] = {0.f, 0.f, 0.f}, pv = 0.f;
// @endif
#pragma unroll 1
    for (int j = 0; j < nb; j++) {  // the batch in contact order
      const int cj = __shfl_sync(0xffffffffu, cb, j);
      if (UNIFORM(cj < 0)) continue;
      const int c1 = cj & 255, c2 = cj >> 8;
      float w[CS_N];
#pragma unroll
      for (int k = 0; k < 12; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
// @if FOREST
#if HAS_CONDIM4
#pragma unroll
      for (int k = 24; k < 33; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
#endif
// @endif
      const unsigned i2 = (c_ancmask[c2] >> rb) & 1u, i1 = (c_ancmask[c1] >> rb) & 1u;
// @if FOREST
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
      if ((body || rot) && i1 != i2) {  // this lane's dofs in the support (contact_dof_vjp)
        const float sg = i2 ? 1.f : -1.f;
        const int nrot = jt == JFREE ? nr : 1, dr = jt == JFREE ? di + 3 + e0 : di;
#else
      if (body && i1 != i2) {  // this lane's dofs in the support (contact_dof_vjp)
        const float sg = i2 ? 1.f : -1.f;
        const int nrot = jt == JFREE ? 3 : 1, dr = jt == JFREE ? di + 3 : di;
#endif
        float wv[3], r[3];
        for (int k = 0; k < 3; k++) { wv[k] = w[k]; r[k] = w[9 + k] - s.X[rb][k]; }
        for (int e = 0; e < nrot; e++) {
          const float vi = sg * s.v[dr + e], ai = sg * s.a[dr + e], li = sg * s.lam[dr + e];
          const float* z = zl[e];
          float G[3], col[3], u[3], x[3], y[3];
          for (int k = 0; k < 3; k++) G[k] = vi * wv[k] + ai * w[3 + k] + li * w[6 + k];
          if (jt == JSLIDE) {  // column z: P_v, and z rotates with the body
            pv[0] += sg * dot3(z, wv);
            cross(z, G, u);
            for (int k = 0; k < 3; k++) t[k] += u[k];
            continue;
          }
          cross(z, r, col);
          pv[e] += sg * dot3(col, wv);
          cross(z, G, u);
          cross(r, G, x);
          cross(z, x, y);
          for (int k = 0; k < 3; k++) { f[k] += u[k]; t[k] += y[k]; }
#if HAS_CONDIM4  // the spin rows' angular column z: P_v += s z . AW_v, and z turns with its body: tbar += z x G_ang
          {
            float Ga[3];
            for (int k = 0; k < 3; k++) Ga[k] = vi * w[24 + k] + ai * w[27 + k] + li * w[30 + k];
            pv[e] += sg * (z[0] * w[24] + z[1] * w[25] + z[2] * w[26]);
            cross(z, Ga, u);
            for (int k = 0; k < 3; k++) t[k] += u[k];
          }
#endif
// @else
      if ((body || rot) && i1 != i2) {  // this lane's dof in the support (contact_dof_vjp)
        const float sg = i2 ? 1.f : -1.f, vi = sg * s.v[di], ai = sg * s.a[di], li = sg * s.lam[di];
        const float* z = rb >= 2 ? s.z[rb] : s.zr[rk];
        float G[3], r[3], wv[3], col[3], u[3], x[3], y[3];
        for (int k = 0; k < 3; k++) {
          wv[k] = w[k];
          G[k] = vi * wv[k] + ai * w[3 + k] + li * w[6 + k];
          r[k] = w[9 + k] - s.X[rb][k];
// @endif
        }
// @if FOREST
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
        if (jt == JFREE && body)
          for (int k = 0; k < 3; k++) pt[k] += sg * wv[k];  // the free body's translations: columns e_k, no pose term
#else
        if (jt == JFREE)
          for (int k = 0; k < 3; k++) pt[k] += sg * wv[k];  // the free body's translations: columns e_k, no pose term
#endif
// @else
        cross(z, r, col);
        pv += sg * dot3(col, wv);
        cross(z, G, u);
        cross(r, G, x);
        cross(z, x, y);
        for (int k = 0; k < 3; k++) { f[k] += u[k]; t[k] += y[k]; }
        if (lane == 1)
          for (int k = 0; k < 3; k++) pt[k] += sg * wv[k];  // the root translations: columns e_k, no pose term
// @endif
      }
      if (UNIFORM(c1 != 0)) {  // the floor, body 0, takes no pose cotangent
#pragma unroll
        for (int k = 12; k < 18; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
        if (body && rb == c1)
          for (int k = 0; k < 3; k++) { f[k] += w[12 + k]; t[k] += w[15 + k]; }
      }
#pragma unroll
      for (int k = 18; k < 24; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
      if (body && rb == c2)
        for (int k = 0; k < 3; k++) { f[k] += w[18 + k]; t[k] += w[21 + k]; }
    }
// @if FOREST
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
    {  // (root_spread) a spread free body's lane adds its helpers' f bar, tau bar (lanes l1: dof 1, l2: dof 2)
      const int k = __popc(ADJ_SPREAD & ((1u << lane) - 1u));
      const int l1 = own ? (k == 0 ? 0 : 32 - 2 * k) : lane, l2 = own ? 31 - 2 * k : lane;
      float o1[6], o2[6];
      for (int q = 0; q < 3; q++) {
        o1[q] = __shfl_sync(0xffffffffu, f[q], l1); o1[3 + q] = __shfl_sync(0xffffffffu, t[q], l1);
        o2[q] = __shfl_sync(0xffffffffu, f[q], l2); o2[3 + q] = __shfl_sync(0xffffffffu, t[q], l2);
      }
      if (own)
        for (int q = 0; q < 3; q++) { f[q] += o1[q] + o2[q]; t[q] += o1[3 + q] + o2[3 + q]; }
    }
// @else
    float o[7] = {f[0], f[1], f[2], t[0], t[1], t[2], pv}, o0[7], o31[7];  // root rotations 4, 5: to lane 1
    for (int k = 0; k < 7; k++) { o0[k] = __shfl_sync(0xffffffffu, o[k], 0); o31[k] = __shfl_sync(0xffffffffu, o[k], 31); }
// @endif
    if (body) {
// @if FOREST
      for (int k = 0; k < 3; k++) { s.fb[rb][k] += f[k]; s.tb[rb][k] += t[k]; }
      if (jt == JFREE)
// @else
      if (lane == 1) {
// @endif
        for (int k = 0; k < 3; k++) {
// @if FOREST
          s.Pv[di + k] += pt[k];
          if (k < nr) s.Pv[di + 3 + k] += pv[k];
// @else
          f[k] += o0[k] + o31[k]; t[k] += o0[3 + k] + o31[3 + k]; s.Pv[k] += pt[k];
// @endif
        }
// @if FOREST
      else
        s.Pv[di] += pv[0];
    } else if (rot)
      s.Pv[di + 3 + e0] += pv[0];
#else
    if (body) {
// @else
        s.Pv[4] += o0[6];
        s.Pv[5] += o31[6];
      }
// @endif
      for (int k = 0; k < 3; k++) { s.fb[rb][k] += f[k]; s.tb[rb][k] += t[k]; }
// @if FOREST
      if (jt == JFREE)
        for (int k = 0; k < 3; k++) { s.Pv[di + k] += pt[k]; s.Pv[di + 3 + k] += pv[k]; }
      else
        s.Pv[di] += pv[0];
// @else
      s.Pv[di] += pv;
// @endif
    }
// @if FOREST
#endif
// @endif
// @if FOREST
#if FEAT_CONTACT_VJP
    __syncwarp();
#if CF_NFOOT
    if (s.cgw) {  // (contact_vjp) the feet's origin cotangents, summed over the batch (a fixed order)
      for (int q = 0; q < 3 * CF_NFOOT; q++) {
        const float v = warp_sum(cgx[q]);
        if (lane == 0) s.fb[cg_foot(q / 3)][q % 3] += v;
      }
    }
#endif
#endif
// @endif
    __syncwarp();
    APROF(APROF_CONTACT_REDUCE);
  }
}
// @if FOREST
// @slot contact_vjp_pre
#else
#if FEAT_CONTACT_VJP
__device__ void cg_pre(Adj& s, int lane) {  // (contact_vjp; DK_ADJ_STAGE 1: no contacts)
  for (int i = lane; i < NV; i += 32) s.cga[i] = 0.f;
  __syncwarp();
}
#endif
// @endif
#endif

// @if FOREST
// (forest_engine.surrogate: adj_sur_hessian, generated for the build)
// @slot surrogate_hessian
// @endif
#ifdef DK_ADJ_DEBUG
// @section substep

#if DK_ADJ_STAGE >= 2
// J'f of the replayed rows for the residual check, one lane per dof, from the debug entries of adj_limits and
// adj_contacts (written by other lanes before the caller's __syncwarp): the limit row's sigma f, and s_i col_i . F_c
// of every contact c whose support holds the dof (F_c: its force sum_e -D x_e u_e at its point)
__device__ void adj_jtf(Adj& s, const float* dbg, int lane) {
  const int ncon = s.hdr & 255;
  for (int i = lane; i < NV; i += 32) {
    const int bi = c_dofbody[i];
    float acc = 0.f;
    if (i >= 6) {
      const float q = s.q[i + 1];
      acc = (q - c_jrange[2 * i] < c_jrange[2 * i + 1] - q ? 1.f : -1.f) * dbg[DBG_LIM_FORCE + i];
    }
    for (int c = 0; c < ncon; c++) {
// @if FOREST
      const int pair = s.con[c] & 0xFFFFu;
// @else
      const int pair = (s.con[c >> 1] >> (16 * (c & 1))) & 511u;
// @endif
      const unsigned m1 = c_ancmask[c_gbody[PG1(pair)]], m2 = c_ancmask[c_gbody[PG2(pair)]];
      if (!(((m1 ^ m2) >> bi) & 1u)) continue;
      const float sg = (m2 >> bi) & 1u ? 1.f : -1.f, *F = dbg + DBG_CON_FORCE + 3 * c, *p = dbg + DBG_CON_POS + 3 * c;
      if (i < 3) { acc += sg * F[i]; continue; }
// @if FOREST
      float zl[3];
      if (i < 6) {
        const float e[3] = {i == 3 ? 1.f : 0.f, i == 4 ? 1.f : 0.f, i == 5 ? 1.f : 0.f};
        qrot(s.Q[bi], e, zl);
      }
      const float* z = i < 6 ? zl : s.z[bi];
// @else
      const float* z = i < 6 ? s.zr[i - 3] : s.z[bi];
// @endif
      float r[3], col[3];
      for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
      cross(z, r, col);
      acc += sg * dot3(col, F);
    }
    s.jtf[i] = acc;
  }
  __syncwarp();
}
#endif
#endif

// the world body (at rest), and the debug build's zero vector; the caller syncs
__device__ void adj_init(Adj& s, int lane) {
#ifdef DK_ADJ_DEBUG
  for (int i = lane; i < NV; i += 32) { s.zero[i] = 0.f; s.jtf[i] = 0.f; }  // DK_ADJ_STAGE 1 has no rows
#endif
  if (lane == 0) { s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f; s.flags = 0; }
  if (lane < 3) {
    s.X[0][lane] = s.z[0][lane] = s.W[0][lane] = s.V[0][lane] = s.AL[0][lane] = s.A[0][lane] = 0.f;
    s.AL2[0][lane] = s.A2[0][lane] = s.Wl[0][lane] = s.Vl[0][lane] = s.Wy[0][lane] = s.Vy[0][lane] = 0.f;
  }
}

// @if FOREST
// @slot noslip_adj
// @endif
// one substep's VJP (A0-A8): s.qbar, s.vbar hold the cotangents of its output state and become those of its input;
// s.ubar accumulates. rec: its tape record. dbg, ctrl: -DDK_ADJ_DEBUG (this world's debug record of the substep, the
// world's ctrl); null otherwise
__device__ void adj_substep(Adj& s, const float* rec, int lane, float* dbg, const float* ctrl) {
  // A0
// @if FOREST
  {
// @endif
  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);
  for (int i = lane; i < NV; i += 32) {
    float a = __ldcs(rec + OFF_QACC + i), aadv = __ldcs(rec + OFF_QADV + i);
    s.v[i] = __ldcs(rec + OFF_QVEL + i); s.a[i] = a; s.aadv[i] = aadv; s.at[i] = a - aadv;
  }
// @if FOREST
  if (lane < (NV + 31) / 32) {
    s.clamp[lane] = __float_as_uint(__ldcs(rec + OFF_CLAMP + lane));
    s.kvoff[lane] = __float_as_uint(__ldcs(rec + OFF_KVOFF + lane));
    s.uclamp[lane] = __float_as_uint(__ldcs(rec + OFF_UCLAMP + lane));
  }
// @else
  if (lane < (NV + 31) / 32) s.clamp[lane] = __float_as_uint(__ldcs(rec + OFF_CLAMP + lane));
// @endif
  if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));
// @if FOREST
#if FEAT_NOSLIP
  for (int i = lane; i < NV; i += 32) {  // (noslip: a_ns kept, the main pass at the Newton a*; at = a_ns - a_adv)
    s.ns_an[i] = s.a[i]; s.ns_qn[i] = __ldcs(rec + OFF_NSQN + i); s.a[i] = s.ns_qn[i];
  }
#endif
  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
#if DK_ANCHOR
  for (int i = lane; i < ANC_TP * MAXCON; i += 32) (&s.anc[0][0])[i] = __ldcs(rec + OFF_ANC + i);  // (anchor)
#endif
#if HAS_TERRAIN
  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.telem[i] = __float_as_uint(__ldcs(rec + OFF_TELEM + i));
#if TERRAIN_HF_NATIVE
  for (int i = lane; i < MAXCON; i += 32) s.taux[i] = __float_as_uint(__ldcs(rec + OFF_TAUX + i));
#endif
#endif
// @else
  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
// @endif
  if (lane == 0) {
    unsigned hd = __float_as_uint(__ldcs(rec + OFF_HDR));
    s.hdr = (int)hd;
    s.flags |= (int)__float_as_uint(__ldcs(rec + OFF_FLAGS));
// @if FOREST
#if FEAT_NOSLIP
    if (__float_as_uint(__ldcs(rec + OFF_NSHDR)) & (NS_FLAG_NONCONV | NS_FLAG_OVERFLOW | NS_FLAG_SKIPPED))
      s.flags |= 16384;  // (noslip.ADJ_NOSLIP)
#endif
    if (DK_ADJ_STAGE < 2 && (hd & 0x3FFFFu)) s.flags |= ADJ_ROWS_SKIPPED;  // contacts (ncon) or rows (nefc)
    if (!DK_ADJ_CONTACTS && (hd & 0xFFu)) s.flags |= ADJ_ROWS_SKIPPED;  // contacts frozen (adj_contacts: per contact)
  }
// @else
    if (DK_ADJ_STAGE < 2 && (hd & 0xFFFFu)) s.flags |= ADJ_ROWS_SKIPPED;  // contacts (ncon) or rows (nefc)
// @endif
  }
  __syncwarp();
  APROF(APROF_RECORD);
  adj_poses(s, lane);  // A3: poses and channel 1
  APROF(APROF_POSES);
// @if FOREST
#if FEAT_CONTACT_VJP
  cg_pre(s, lane);  // (contact_vjp) the contacts' a* bar term
#endif
// @endif
#ifdef DK_ADJ_DEBUG
  if (dbg) { dbg_put(dbg + DBG_G_QPOS_OUT, s.qbar, NQ, 1.f, lane); dbg_put(dbg + DBG_G_QVEL_OUT, s.vbar, NV, 1.f, lane); }
  __syncwarp();  // lane 0 of adj_integrator overwrites qbar[3..6], vbar[3..5] that other lanes just read
#endif
  adj_integrator(s, lane);  // A1
  APROF(APROF_INTEGRATOR);
#ifdef DK_ADJ_DEBUG
  if (dbg) {
    dbg_put(dbg + DBG_ADJ_QPOS_INT, s.qbar, NQ, 1.f, lane); dbg_put(dbg + DBG_ADJ_QVEL_INT, s.vbar, NV, 1.f, lane);
    dbg_put(dbg + DBG_ADJ_QACC_ADV, s.abar, NV, 1.f, lane);
  }
#endif
  adj_solves(s, rec, lane);  // A1, A2 (marks solve_Q inside)
  APROF(APROF_SOLVE_H);
#ifdef DK_ADJ_DEBUG
  if (dbg) {  // the split of P by source: the RNE's channel 1 (lambda) and 2 (-y) alone, then the actuator
    dbg_put(dbg + DBG_Y, s.y, NV, 1.f, lane); dbg_put(dbg + DBG_ADJ_QACC, s.abar, NV, 1.f, lane);
    dbg_put(dbg + DBG_LAM, s.lam, NV, 1.f, lane); dbg_put(dbg + DBG_W_DIR, s.at, NV, 1.f, lane);
#if DK_ADJ_STAGE >= 2
    // the constraint rows alone: the limit rows (direct P terms), then the contacts (their pose cotangents through the
    // pose sweep, with zero RNE seeds: adj_tree_down then leaves f bar = tau bar = 0), and their forces J'f
    adj_tree_down(s, s.zero, s.zero, lane);
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    __syncwarp();
    adj_limits<true>(s, lane, dbg);
    dbg_qpos(dbg + DBG_RES_QPOS_LIMIT, s.Pq, s.q, 1.f, lane); dbg_put(dbg + DBG_RES_QVEL_LIMIT, s.Pv, NV, 1.f, lane);
    __syncwarp();
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    __syncwarp();
    adj_contacts<true>(s, lane, dbg);
    adj_tree_up(s, s.zero, s.zero, lane);
    dbg_qpos(dbg + DBG_RES_QPOS_CONTACT, s.Pq, s.q, 1.f, lane);
    dbg_put(dbg + DBG_RES_QVEL_CONTACT, s.Pv, NV, 1.f, lane);
    __syncwarp();
    adj_jtf(s, dbg, lane);
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    __syncwarp();
#endif
    adj_tree_down(s, s.lam, s.zero, lane);
    adj_residual(s, ctrl, dbg, lane);
    adj_tree_up(s, s.lam, s.zero, lane);
    dbg_qpos(dbg + DBG_RES_QPOS_RNE, s.Pq, s.q, 1.f, lane); dbg_put(dbg + DBG_RES_QVEL_RNE, s.Pv, NV, 1.f, lane);
    __syncwarp();
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    adj_tree_down(s, s.zero, s.ny, lane);
    adj_tree_up(s, s.zero, s.ny, lane);
    dbg_qpos(dbg + DBG_ADJ_QPOS_M, s.Pq, s.q, -1.f, lane);  // P of the seed -y is -grad_q[y' M a~]
    __syncwarp();
    for (int i = lane; i < NV; i += 32) {
      float lt = LAM_ACT(s, i);
      s.tmp[i] = c_kp[i] * lt;
      dbg[DBG_RES_QVEL_ACT + i] = i >= 6 ? c_kv[i] * (DK_ADJ_CLAMP_KV ? lt : s.lam[i]) : 0.f;
      if (i >= 6) dbg[DBG_GRAD_CTRL_K + i - 6] = c_kp[i] * lt;
      s.Pq[i] = 0.f; s.Pv[i] = 0.f;
    }
    __syncwarp();
    dbg_qpos(dbg + DBG_RES_QPOS_ACT, s.tmp, s.q, 1.f, lane);
    __syncwarp();
  }
#endif
// @if FOREST
#if FEAT_NOSLIP
  adj_noslip(s, rec, lane);
  for (int i = lane; i < NV; i += 32) s.lam[i] = s.ns_lN[i];
  if (lane == 0) s.ns_pass = 0;
  __syncwarp();
#endif
// @endif
  adj_tree_down(s, s.lam, s.ny, lane);  // A3 (channel 2, twists), A4
  APROF(APROF_TREE_DOWN);
#if DK_ADJ_STAGE >= 2
  adj_limits<false>(s, lane, nullptr);  // A5, A6: P_q, P_v of the limit rows' dofs (marks limits)
// @if FOREST
#if DK_ADJ_CONTACTS
// @endif
  adj_contacts<false>(s, lane, nullptr);  // A5, A6: the contacts' pose cotangents s.fb / s.tb, P_v of the support dofs
                                          // (marks contact_setup, then contact_rows and contact_reduce per batch)
// @if FOREST
#endif
// @endif
#endif
  adj_tree_up(s, s.lam, s.ny, lane);  // A7
  APROF(APROF_TREE_UP);
  adj_compose(s, lane);  // A8
  APROF(APROF_COMPOSE);
// @if FOREST
#if FEAT_NOSLIP
  // pass B (forest_engine.noslip): lam1' M(q) (a_ns - a*) as channel 2, contacts' -lam1' J' (f_ns - f*) and lam2' G (a_ns + b v)
  for (int i = lane; i < NV; i += 32) {
    s.at[i] = s.ns_an[i] - s.ns_qn[i]; s.a[i] = s.ns_an[i]; s.lam[i] = s.ns_l1[i]; s.ny[i] = 0.f; s.ns_zero[i] = 0.f;
  }
  if (lane == 0) s.ns_pass = 1;
  __syncwarp();
  adj_poses(s, lane);
  adj_tree_down(s, s.ns_zero, s.ns_l1, lane);
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
  adj_contacts<false>(s, lane, nullptr);
#endif
  adj_tree_up(s, s.ns_zero, s.ns_l1, lane);
#if FEAT_NOSLIP_FLOSS
  for (int i = lane; i < NV; i += 32)  // (a free frictionloss row: lam2 (a_i + b v_i))
    if (c_floss[i] > 0.f && s.ns_kf[i] != 0.f) {
      float ri[6];
      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
      s.Pv[i] += s.ns_kf[i] * ri[1];
    }
  __syncwarp();
#endif
  for (int i = lane; i < NV; i += 32) s.lam[i] = 0.f;
  __syncwarp();
  adj_compose(s, lane);
#endif
// @endif
#ifdef DK_ADJ_DEBUG
  if (dbg) { dbg_put(dbg + DBG_GRAD_QPOS_IN, s.qbar, NQ, 1.f, lane); dbg_put(dbg + DBG_GRAD_QVEL_IN, s.vbar, NV, 1.f, lane); }
  __syncwarp();
#endif
}
// @section kernel

#ifdef DK_PROFILE
// PROF_PHASES summed over the worlds of every launch since it was last zeroed (zero at load): the host zeroes it
// (cudaMemcpyToSymbol) before the launch it profiles and reads it right after (the adjoint check binary, which also
// prints the launches since the zero; nablaengine.checks.run rejects a reading that is not of one launch)
__device__ unsigned long long g_aprof[NAPROF];
#endif
// the adjoint of one control step (nsub substeps) per world: tape = nw * nsub records (record w * nsub + k), gq_out /
// gv_out the cotangents of the step's output qpos / qvel, gq_in / gv_in / gctrl the gradients of its input qpos, qvel
// and ctrl (summed over the substeps), info the union of the records' flags, ADJ_ROWS_SKIPPED and ADJ_REPLAY_MISMATCH.
// fric: the worlds' foot friction (the foot pairs' mu, as the forward). dbg, ctrl: -DDK_ADJ_DEBUG (nw * nsub records of
// DBG_WORDS, ctrl for the residual check), may be null. DK_ADJ_CLAMP_KV=2: ctrl (nw * nu, the control step's) is
// required, and clamp_soft (ADJ_SOFT_PARAM) is the soft clamp's delta
// @if FOREST
// @slot body_params_iw_grad
// @endif
__global__ void k_adjoint(int nw, int nsub, const float* tape, const float* fric, const float* com, const float* gq_out,
                          const float* gv_out, float* gq_in, float* gv_in, float* gctrl, int* info, float* dbg,
                          const float* ctrl ADJ_SOFT_PARAM) {
  extern __shared__ __align__(16) unsigned char dk_smem[];  // dynamic, as the forward
  Adj& s = *reinterpret_cast<Adj*>(dk_smem);
  const int lane = threadIdx.x & 31, w = blockIdx.x;  // (& 31: see host.py k_substep)
  if (w >= nw) return;
// @if FOREST
#if FEAT_IW
  const int iw_nopg = (nsub >> 16) & 1;  // (body_params DK_IW_HOIST: no parameter cotangents wanted)
  nsub &= 0xFFFF;
#endif
// @endif
#ifdef DK_PROFILE
  if (lane < NAPROF) s.aprof[lane] = 0;
#endif
  APROF_START();
// @if FOREST
  if (threadIdx.x < 32) {  // (one warp per block, so always true; kept: ptxas's code depends on it)
// @endif
  adj_init(s, lane);
  for (int i = lane; i < NQ; i += 32) s.qbar[i] = gq_out[(size_t)w * NQ + i];
  for (int i = lane; i < NV; i += 32) s.vbar[i] = gv_out[(size_t)w * NV + i];
// @if FOREST
#if OBJ_VEL
  for (int i = lane; i < OBJ_VW * TERRAIN_NOBJ; i += 32) s.ovbar[i] = 0.f;  // (OBJ_VEL)
#endif
#if OBJ_MAT
  for (int i = lane; i < OBJ_MW * TERRAIN_NOBJ; i += 32) s.omg[i] = 0.f;  // (OBJ_MAT)
#endif
  for (int i = lane; i < NU; i += 32) s.ubar[i] = 0.f;
  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];
  load_fixtures(s, com, w, lane);
// @else
  for (int i = lane; i < NV - 6; i += 32) s.ubar[i] = 0.f;
  if (lane < 3) s.com[lane] = com[w * 3 + lane];
// @endif
  if (lane == 0) s.fric = fric ? fric[w] : 0.f;
// @if FOREST
#if FEAT_SURROGATE
  if (lane == 0) {  // the surrogates' parameters (surrogate.py): both off run the exact adjoint's code
    s.sur_mu = cone_mu;
    s.sur_clip = impulse_clip;
    s.sur_on = cone_mu > 0.f || impulse_clip < INFINITY;
  }
#endif
// @endif
#if DK_ADJ_CLAMP_KV == 2
// @if FOREST
  for (int i = lane; i < NU; i += 32) s.u[i] = ctrl[(size_t)w * NU + i];
// @else
  for (int i = lane; i < NV - 6; i += 32) s.u[i] = ctrl[(size_t)w * (NV - 6) + i];
// @endif
  if (lane == 0) s.soft = clamp_soft;
#endif
// @if FOREST
  }
// @endif
  __syncwarp();
// @if FOREST
#if FEAT_IW
  iw_load(tape + (size_t)w * nsub * REC_WORDS, lane, dk_biw, dk_diw);  /* (DK_IW_HOIST) */  // (body_params)
#endif
// @endif
  APROF(APROF_IO);
  for (int k = nsub - 1; k >= 0; k--) {
    const size_t r = (size_t)w * nsub + k;
// @if FOREST
#if FEAT_CONTACT_VJP
    cg_set(s, gcon, w, k, nsub, lane);  // (contact_vjp)
#endif
// @endif
// @if FOREST
#if OBJ_VEL
    obj_advance(k, c_misc[0], lane);  // (forest_engine.terrain, OBJ_VEL) the slots at the substep
#endif
// @endif
    adj_substep(s, tape + r * REC_WORDS, lane, dbg ? dbg + r * DBG_WORDS : nullptr,
// @if FOREST
                ctrl ? ctrl + (size_t)w * NU : nullptr);
// @else
                ctrl ? ctrl + (size_t)w * (NV - 6) : nullptr);
// @endif
  }
// @if FOREST
  if (threadIdx.x >= 32) return;
// @endif
  for (int i = lane; i < NQ; i += 32) gq_in[(size_t)w * NQ + i] = s.qbar[i];
  for (int i = lane; i < NV; i += 32) gv_in[(size_t)w * NV + i] = s.vbar[i];
// @if FOREST
  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * NU + i] = s.ubar[i];
// @else
  for (int i = lane; i < NV - 6; i += 32) gctrl[(size_t)w * (NV - 6) + i] = s.ubar[i];
// @endif
  if (lane == 0) info[w] = s.flags;
#ifdef DK_PROFILE
  APROF(APROF_IO);
  if (lane < NAPROF) atomicAdd(&g_aprof[lane], (unsigned long long)s.aprof[lane]);
#endif
}

#ifndef DK_ADJ_WORLDS_PER_SM
#define DK_ADJ_WORLDS_PER_SM -1  // -1: adj_worlds_per_sm()'s choice for the GPU; 0: as many as fit; N > 0: at most N
#endif
// host: the worlds-per-SM cap of a k_adjoint launch on the current device: DK_ADJ_WORLDS_PER_SM if >= 0, else the
// choice for the GPU. V100 (sm_70): 4 (at 15740 B per world, when 6 fitted: 6 -> 4 gave 5.1 -> 4.5 ms per control
// step; with 5 or 6 worlds some warps share a scheduler and slow down; at 10108 B 9 fit and 8 / 9 run 6-11% faster
// than 4, not adopted: V100 is not a target GPU); the RTX 3090 (sm_86) gains up to
// the 9 that fit, so no cap elsewhere (0). -1 if the device cannot be queried, with the CUDA error in *err
// (cudaSuccess otherwise; err may be null)
static inline int adj_worlds_per_sm(cudaError_t* err = nullptr) {
  cudaError_t e = cudaSuccess;
  int dev = 0, major = 0, minor = 0;
  if (DK_ADJ_WORLDS_PER_SM < 0) {
    e = cudaGetDevice(&dev);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  }
  if (err) *err = e;
  if (e != cudaSuccess) return -1;
  if (DK_ADJ_WORLDS_PER_SM >= 0) return DK_ADJ_WORLDS_PER_SM;
  return major == 7 && minor == 0 ? 4 : 0;
}
// host: the dynamic shared memory of a k_adjoint launch on the current device; also sets k_adjoint's opt-in to it on
// that device (cudaFuncSetAttribute: once per device is enough, e.g. with the constant upload, and not per launch).
// worlds_per_sm: -1 (default) adj_worlds_per_sm()'s choice, 0 no cap (sizeof(Adj)), N > 0 at most N worlds per SM:
// (shared memory per SM / N - 1 KB) rounded down to 256 B (1 KB: the per-block reservation of sm_80 and later; 256 B:
// the allocation granularity, 128 B on sm_86), more than the kernel needs (the rest of the SM's shared memory is left
// unused: limiting the occupancy by the carveout instead, with a larger L1, measured slower on V100), in signed
// arithmetic and never below sizeof(Adj) (a cap above what fits is no cap) nor above the device's per-block opt-in
// limit. Returns 0 on failure, with the CUDA error in *err (cudaSuccess otherwise; err may be null): no current device,
// a refused attribute query or opt-in (e.g. sizeof(Adj) above the opt-in limit), or worlds_per_sm < -1
// (cudaErrorInvalidValue). Callers must check for 0: a launch with 0 bytes is not rejected, the kernel would use shared
// memory it was not given. Launch: k_adjoint<<<nw, 32, smem, stream>>>(...)
static inline size_t adj_launch_smem(int worlds_per_sm = -1, cudaError_t* err = nullptr) {
  cudaError_t e = cudaSuccess;
  if (worlds_per_sm == -1) worlds_per_sm = adj_worlds_per_sm(&e);
  else if (worlds_per_sm < -1) e = cudaErrorInvalidValue;
  long long smem = (long long)sizeof(Adj);
  int dev = 0, optin = 0, per_sm = 0;
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (e == cudaSuccess && worlds_per_sm > 0) {
    e = cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    long long want = ((long long)per_sm / worlds_per_sm - 1024) / 256 * 256;  // < 0 for large worlds_per_sm
    if (want > optin) want = optin;
    if (e == cudaSuccess && want > smem) smem = want;
  }
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_adjoint, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (err) *err = e;
  return e == cudaSuccess ? (size_t)smem : 0;
}
