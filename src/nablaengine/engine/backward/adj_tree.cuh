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
static_assert(NFLOSS == 0, "the forest adjoint: no frictionloss rows yet");
#ifndef DK_ADJ_CONTACTS
#define DK_ADJ_CONTACTS 1  // the forest engine (hybrid gradients): 1 the contacts against the world's geoms (the table:
#endif  // plane-box, plane-capsule, box-box, ...) differentiated, the others by DK_ADJ_STAGE (step.pair_word's
        // frozen flag: no pair type sets it now); 0 all frozen.
        // A frozen contact's rows stay in the Hessian solve, their geometry and impedance are not differentiated; the
        // record sets ADJ_ROWS_SKIPPED
static_assert(DK_ADJ_STAGE >= 1 && DK_ADJ_STAGE <= 3, "DK_ADJ_STAGE: 1, 2 or 3");
static_assert(NB <= 31, "the contact reduction: lanes 0 and 31 take two of the root rotation dofs");
#if OBJ_VEL
#define CS_OV (HAS_CONDIM4 ? 33 : 24)  // (forest_engine.terrain, OBJ_VEL) the slot's motion cotangents (18 + 6)
#define CS_N (CS_OV + 24)
#else
#define CS_N (HAS_CONDIM4 ? 33 : 24)  // per-contact words (condim 4: the spin rows' angular weights AW_v, AW_a,
                                      // AW_lam at 24-32) (A6, in registers of the contact's lane): W_v, W_a, W_lam (0-8), contact point
#endif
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
//   UB: A, A2, Vl, Vy (A3..A4) | {gx, gq (A5..A6) | rb (A7)} + Pq, Pv (A5..A8)
// Under -DDK_ADJ_DEBUG, A, Pq, Pv remain outside UB so debug passes can re-run adj_tree_down after adj_contacts.
// @section twist


// twist (W, V) of body b's origin for the generalized vector s from its parent's (W angular, V the origin's velocity;
// z, r: hinge axis and r_b = X_b - X_parent; sb = s at the body's hinge dof); the root's is (R_1 s_rot, s_trans). The
// same recursion carries channel 2 (s = a~ at v = 0 without gravity: W = AL2, V = A2)
__device__ __forceinline__ void adj_twist(int b, const float* Q, const float* z, const float* r, const float* Wp,
                                          const float* Vp, const float* s, float sb, float* W, float* V) {
  const int jt = JT_OF(b);
  if (jt == JFREE) {
    const float* sr = s + c_dadr[b];
    qrot(Q, sr + 3, W);
    for (int k = 0; k < 3; k++) V[k] = sr[k];
    return;
  }
  float u[3];
  cross(Wp, r, u);
  if (jt == JSLIDE)  // W = W_p, V = V_p + W_p x r + z s
    for (int k = 0; k < 3; k++) { W[k] = Wp[k]; V[k] = Vp[k] + u[k] + z[k] * sb; }
  else
    for (int k = 0; k < 3; k++) { W[k] = Wp[k] + z[k] * sb; V[k] = Vp[k] + u[k]; }
}

// @section sweeps


// A3, first part: poses (Q_b, X_b) and channel 1 (the twist of v, the accelerations at a* with gravity) by the forward's
// fwd_body, one tree level at a time. The contact replay needs the poses bitwise the forward's: fwd_body is written
// with explicit roundings (source.DEVICE), so they are in any kernel and compilation unit (before, with the plain C
// fused by ptxas by context, only this loop inlined into the kernel as in substep_pre gave them, and a non-inlined
// version differed by an ulp in 30% of the bodies' quaternions)
__device__ __forceinline__ void adj_poses(Adj& s, int lane) {
  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;
  if (lane == 0) {  // the world body, at rest, with gravity as its acceleration (the forward's substep_pre)
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
#if FEAT_WORLD_FORCES && PW_GRAV >= 0
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -s.pw[(PW_GRAV >= 0 ? PW_GRAV : 0) + k]; }
#else
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -c_grav[k]; }
#endif
  }
  __syncwarp();
  for (int L = 1; L <= MAXD; L++) {
    if (d == L) {
      const float *Qp = s.Q[p], *Xp = s.X[p];
#if NFIX
      if (c_fixb[b] >= 0) { Qp = s.fixq[c_fixb[b]]; Xp = s.fixx[c_fixb[b]]; }  // (a fixture's moving part)
#endif
      fwd_body(b, Qp, Xp, s.W[p], s.V[p], s.AL[p], s.A[p], s.q, s.v, s.a, s.Q[b], s.X[b], s.W[b], s.V[b],
               s.AL[b], s.A[b]);
    }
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
  const int i = b >= 1 && b < NB ? c_dadr[b] : 0;
  if (lane == 0)  // the world body's channel 2 and twists (the parent of the hinge / slide roots)
    for (int k = 0; k < 3; k++) s.AL2[0][k] = s.A2[0][k] = s.Wl[0][k] = s.Vl[0][k] = s.Wy[0][k] = s.Vy[0][k] = 0.f;
  float r[3];
  for (int k = 0; k < 3; k++) r[k] = b < NB ? s.X[b][k] - s.X[p][k] : 0.f;
  const float sa = s.at[i], sl = lam[i], sy = ny[i];
  for (int L = 1; L <= MAXD; L++) {
    if (d == L) {
      if (JT_OF(b) != JFREE) qrot(s.Q[b], c_axis + 3 * b, s.z[b]);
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
        const int c = c_child[NCH * b + i];
        float r[3], zv[3], vc = s.v[c_dadr[c]];
        for (int k = 0; k < 3; k++) { r[k] = s.X[c][k] - s.X[b][k]; zv[k] = s.z[c][k] * vc; }
        const float *cW = s.bW[c], *cAL = s.bAL[c], *cA = s.bA[c];
        // channel 1: W_c = W_b + z qd, AL_c = AL_b + z qdd + W_b x z qd, A_c = A_b + AL_b x r + W_b x (W_b x r);
        // a slide child: W_c = W_b, AL_c = AL_b, A_c = A_b + AL_b x r + W_b x (W_b x r) + 2 W_b x z qd + z qdd
        if (JT_OF(c) == JSLIDE) {
          cross(zv, cA, t);
          for (int k = 0; k < 3; k++) bW[k] += cW[k] + 2.f * t[k];
        } else {
          cross(zv, cAL, t);
          for (int k = 0; k < 3; k++) bW[k] += cW[k] + t[k];
        }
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
      const int jt = JT_OF(b);
      if (jt != JFREE) {
        const int i = c_dadr[b];
        const float *z = s.z[b], *Wp = s.W[p];
        const float qd = s.v[i];
        float zb[3], rb[3];
        cross(Wp, z, t);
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
        // slide: the subtree's translation along z (z . F), hinge: z . N, with explicit roundings: the contraction the
        // generic build (both products, then the select) compiled to, which the specialized one would not pick alone
        const float* zN = jt == JSLIDE ? F : N;
        s.Pq[i] += __fmaf_rn(z[2], zN[2], __fmaf_rn(z[1], zN[1], __fmul_rn(z[0], zN[0])));
      } else {  // free root: W = R w, AL = R a_w, AL2, Wl, Wy likewise; its A, A2, V's do not depend on the pose
        float l[3];
        const int d0 = c_dadr[b];
        qrot_inv(s.Q[b], bW, l);
        for (int k = 0; k < 3; k++) s.Pv[d0 + 3 + k] += l[k];
        cross(s.W[b], bW, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        cross(s.AL[b], bAL, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        cross(s.AL2[b], bAL2, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        cross(s.Wl[b], bWl, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        cross(s.Wy[b], bWy, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        qrot_inv(s.Q[b], N, l);
        for (int k = 0; k < 3; k++) { s.Pq[d0 + k] += F[k]; s.Pq[d0 + 3 + k] += l[k]; }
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
    float w[3], qb[4], wb[3];
    for (int k = 0; k < 3; k++) w[k] = fmaf(h, s.aadv[d0 + 3 + k], s.v[d0 + 3 + k]);
    quat_integrate_vjp(s.q + qa + 3, w, h, s.qbar + qa + 3, qb, wb);
    for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] = qb[k];
    for (int k = 0; k < 3; k++) s.vbar[d0 + 3 + k] += wb[k];
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) s.abar[i] = h * s.vbar[i];
  __syncwarp();
}

#if FEAT_FREE_GYRO
