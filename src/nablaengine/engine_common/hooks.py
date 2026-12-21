"""Shared model hooks (damping, box-box CCD, NB>32 kinematics/debug, terrain box geoms, capbox coop)."""

ENGINE_DAMPING = (
    ("    c_inert[NB * 3], c_grav[3], c_armature[NV], c_kp[NV], c_kv[NV], c_frclim[NV], c_misc[2];\n",
     "    c_inert[NB * 3], c_grav[3], c_armature[NV], c_kp[NV], c_kv[NV], c_frclim[NV], c_misc[2];\n"
     "DKC float c_damp[NV];  // joint damping (model_hooks)\n", 1),
    ("      s.qsm[i] = act - s.qsm[i];",
     "      s.qsm[i] = act - c_damp[i] * s.qvel[i] - s.qsm[i];  // the passive damping force (model_hooks)", 1),
    ("{ s.L[TRI(i, i)] += h * KVI(i); s.tmp[i] = s.Ma[i]; }",
     "{ s.L[TRI(i, i)] += h * (KVI(i) + c_damp[i]); s.tmp[i] = s.Ma[i]; }", 1),
    ("{ s.abar[i] -= h * KVI(i) * s.y[i]; s.ny[i] = -s.y[i]; }",
     "{ s.abar[i] -= h * (KVI(i) + c_damp[i]) * s.y[i]; s.ny[i] = -s.y[i]; }", 1),
    ("{ float x = s.did[i] - h * KVI(i) * s.a[i]; acc += x * x; }",
     "{ float x = s.did[i] - h * (KVI(i) + c_damp[i]) * s.a[i]; acc += x * x; }", 1),
    ("    s.ubar[i - 6] += kl;\n  }\n  __syncwarp();\n",
     "    s.ubar[i - 6] += kl;\n  }\n  __syncwarp();\n"
     "  for (int i = lane; i < NV; i += 32) s.Pv[i] += c_damp[i] * s.lam[i];  // joint damping (model_hooks)\n"
     "  __syncwarp();\n", 1),
    ("    float r = s.did[i] + c_armature[i] * s.a[i] - tau - s.jtf[i];",
     "    float r = s.did[i] + c_armature[i] * s.a[i] - tau + c_damp[i] * s.v[i] - s.jtf[i];", 1),
)


def box_box_hook(step_device=None):
    """(the text of step.py's box_box, its replacement): MuJoCo Warp's native CCD for box-box (nablaengine.ccd,
    ccd_box_box: up to 4 contacts by multicontact) through a CSink into the world's contacts."""
    from nablaengine import ccd
    wrapper = """
// two boxes (centres p, rotations R row major, half sizes h) are separated: a separating-axis test on the 15 axes
// with a slack of 1e-6 (+1e-6 on |R|: parallel edges), conservative, so a pair it drops has no contact at zero margin
// (the CCD's result is then empty too: dropping it changes no output)
__device__ bool boxes_separated(const float* p1, const float* R1, const float* h1, const float* p2, const float* R2,
                                const float* h2) {
  const float tw[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
  float t[3], R[3][3], A[3][3];
  for (int i = 0; i < 3; i++) t[i] = R1[i] * tw[0] + R1[3 + i] * tw[1] + R1[6 + i] * tw[2];  // in frame 1
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      R[i][j] = R1[i] * R2[j] + R1[3 + i] * R2[3 + j] + R1[6 + i] * R2[6 + j];
      A[i][j] = fabsf(R[i][j]) + 1e-6f;
    }
  const float slack = 1e-6f;
  for (int i = 0; i < 3; i++)
    if (fabsf(t[i]) > h1[i] + h2[0] * A[i][0] + h2[1] * A[i][1] + h2[2] * A[i][2] + slack) return true;
  for (int j = 0; j < 3; j++)
    if (fabsf(t[0] * R[0][j] + t[1] * R[1][j] + t[2] * R[2][j]) > h1[0] * A[0][j] + h1[1] * A[1][j] + h1[2] * A[2][j] + h2[j] + slack)
      return true;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      const float ra = h1[i1] * A[i2][j] + h1[i2] * A[i1][j], rb = h2[j1] * A[i][j2] + h2[j2] * A[i][j1];
      if (fabsf(t[i2] * R[i1][j] - t[i1] * R[i2][j]) > ra + rb + slack) return true;
    }
  return false;
}
template <class S>
__device__ void box_box(S& s, int pair, const float* p1, const float* R1, const float* s1, const float* p2,
                        const float* R2, const float* s2) {  // (model_hooks: MuJoCo Warp's native CCD, nablaengine.ccd)
  if (boxes_separated(p1, R1, s1, p2, R2, s2)) return;  // (no contact: the CCD is skipped)
  CSink o;
  ccd_box_box(p1, R1, s1, p2, R2, s2, o);
  for (int i = 0; i < o.n; i++) add_contact(s, pair, o.slot[i], o.dist[i], o.pos[i], o.fr[i]);
  if (o.unsupported) atomicOr(&s.unsupported, o.unsupported);
}
"""
    if step_device is None:
        return "", ccd.DEVICE + wrapper
    head = ("template <class S>\n__device__ void box_box(S& s, int pair, const float* p1, const float* R1, "
            "const float* s1, const float* p2,\n                        const float* R2, const float* s2) {\n")
    i = step_device.index(head)
    k = step_device.index("#else\n  for (int i = 0; i < n; i++) {\n    if (!(depth[i] < 0.f)) continue;", i)
    return step_device[i:step_device.index("\n}\n", k) + 3], ccd.DEVICE + wrapper


ADJ_DEBUG_NB64 = (
    ("  if (b >= 1 && b < NB)\n    for (int k = 0; k < 3; k++) { s.dF[b][k] = s.bVl[b][k]; s.dN[b][k] = s.bWl[b][k]; }\n",
     "  for (int b = lane; b < NB; b += 32)  // (model_hooks: NB > 32)\n    if (b >= 1)\n"
     "      for (int k = 0; k < 3; k++) { s.dF[b][k] = s.bVl[b][k]; s.dN[b][k] = s.bWl[b][k]; }\n", 1),
    ("    if (d == L)\n      for (int i = 0; i < c_nchild[b]; i++) {\n",
     "    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L)  // (model_hooks: NB > 32)\n"
     "      for (int i = 0; i < c_nchild[b]; i++) {\n", 1),
    ("  if (b >= 1 && b < NB) torques(b, s.Q[b], s.dF[b], s.dN[b], s.did);\n",
     "  for (int b = lane; b < NB; b += 32) if (b >= 1) torques(b, s.Q[b], s.dF[b], s.dN[b], s.did);  // (model_hooks)\n", 1),
)


def kin_nb64_hooks():
    from nablaengine.engine_common import kinematics
    src = kinematics.KIN_DEVICE

    def span(start, end, keep_end=False):
        a = src.index(start)
        e = src.index(end, a)
        assert src.count(start) == 1
        return src[a:e + (len(end) if keep_end else 0)]
    return ((span("template <class S>\n__device__ __forceinline__ void kin_state(", "\n}\n", True)[:-1], KIN_STATE_NB64, 1),
            (span("  const int b = lane;\n  float o[6]", "  float* oq = qn"), KIN_OUT_NB64, 1),
            (span("  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;\n  const bool body",
                  "  const float* cq = gqn"), KIN_VJP_NB64, 1))


KIN_STATE_NB64 = r'''template <class S>
__device__ __forceinline__ void kin_state(S& s, int lane) {  // (model_hooks.KIN_NB64: bodies lane and lane + 32)
  if (lane == 0) {
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
    for (int k = 0; k < 3; k++) s.X[0][k] = s.W[0][k] = s.V[0][k] = 0.f;
  }
  __syncwarp();
  for (int L = 1; L <= MAXD; L++) {
    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {
      const int p = c_parent[b];
      float Qp[4], Xp[3], Wp[3], Vp[3], Qb[4], Xb[3], Wb[3], Vb[3], ALb[3], Ab[3], q0[4];
      const float z3[3] = {0.f, 0.f, 0.f};
      for (int k = 0; k < 4; k++) Qp[k] = s.Q[p][k];
      for (int k = 0; k < 3; k++) { Xp[k] = s.X[p][k]; Wp[k] = s.W[p][k]; Vp[k] = s.V[p][k]; }
      if (L == 1) {  // body 1, the free root
        fwd_body(1, Qp, Xp, Wp, Vp, z3, z3, s.qpos, s.qvel, s.qvel, Qb, Xb, Wb, Vb, ALb, Ab);
      } else {
        float qb[4], pb[3], ax[3], ha[4];
        for (int k = 0; k < 4; k++) qb[k] = c_quat[4 * b + k];
        for (int k = 0; k < 3; k++) { pb[k] = c_pos[3 * b + k]; ax[k] = c_axis[3 * b + k]; }
        const float qd = s.qvel[c_dadr[b]];
        fwd_hinge_rot(s.qpos[c_qadr[b]], ax, ha);
        fwd_hinge_pos(Qp, Xp, qb, pb, q0, Xb);
        fwd_hinge_rest(q0, ha, ax, qd, 0.f, Xp, Wp, Vp, z3, z3, Qb, Xb, Wb, Vb, ALb, Ab);
      }
      for (int k = 0; k < 4; k++) s.Q[b][k] = Qb[k];
      for (int k = 0; k < 3; k++) { s.X[b][k] = Xb[k]; s.W[b][k] = Wb[k]; s.V[b][k] = Vb[k]; }
    }
    __syncwarp();
  }
  for (int b = lane; b < NB; b += 32) if (b >= 1) {
    float ip[3], c[3];
    body_ipos(b, s.com, ip);
    qrot(s.Q[b], ip, c);
    const float Mb = c_mass[b];
    for (int k = 0; k < 3; k++) s.C[b][k] = (s.X[b][k] + c[k]) * Mb;
    s.Mt[b] = Mb;
  }
  __syncwarp();
  for (int L = MAXD - 1; L >= 1; L--) {
    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {
      int ch[3];
      const int nch = kin_children(b, ch);
      float S3[3] = {s.C[b][0], s.C[b][1], s.C[b][2]}, Mb = s.Mt[b];
#pragma unroll
      for (int i = 0; i < 3; i++)
        if (i < nch) {
          for (int k = 0; k < 3; k++) S3[k] += s.C[ch[i]][k];
          Mb += s.Mt[ch[i]];
        }
      for (int k = 0; k < 3; k++) s.C[b][k] = S3[k];
      s.Mt[b] = Mb;
    }
    __syncwarp();
  }
  for (int b = lane; b < NB; b += 32)
    if (b >= 1)
      for (int k = 0; k < 3; k++) s.C[b][k] = s.C[b][k] / s.Mt[b];
  __syncwarp();
  if (lane == 0) {
    for (int k = 0; k < 3; k++) s.C[0][k] = s.C[1][k];
    s.Mt[0] = s.Mt[1];
  }
  __syncwarp();
}
'''

KIN_OUT_NB64 = r'''  float o[2][6] = {};  // cvel_b = [W_b; V_b + W_b x (C_1 - X_b)], body 0: zeros (model_hooks.KIN_NB64)
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int b = lane + 32 * h;
    if (b >= 1 && b < NB) {
      float r[3], u[3];
      for (int k = 0; k < 3; k++) r[k] = s.C[1][k] - s.X[b][k];
      cross(s.W[b], r, u);
      for (int k = 0; k < 3; k++) { o[h][k] = s.W[b][k]; o[h][3 + k] = s.V[b][k] + u[k]; }
    }
  }
  __syncwarp();  // (cv aliases W, V)
#pragma unroll
  for (int h = 0; h < 2; h++)
    if (lane + 32 * h < NB)
      for (int k = 0; k < 6; k++) s.cv[lane + 32 * h][k] = o[h][k];
'''

KIN_VJP_NB64 = r'''  // (model_hooks.KIN_NB64: bodies lane and lane + 32; F, N hold the bodies' f bar, tau bar and rb the subtree sums'
  // cotangents S bar until the sweeps)
  const float C1[3] = {s.C[1][0], s.C[1][1], s.C[1][2]};
  float gr[3] = {0.f, 0.f, 0.f};
  for (int b = lane; b < NB; b += 32) if (b >= 1) {
    const size_t row = (size_t)w * NB + b;
    float wb[3], vb[3], r[3], t[3], g[3], tb[3] = {0.f, 0.f, 0.f};
    for (int k = 0; k < 3; k++) { wb[k] = gcvel[row * 6 + k]; vb[k] = gcvel[row * 6 + 3 + k]; r[k] = C1[k] - s.X[b][k]; }
    cross(r, vb, t);
    for (int k = 0; k < 3; k++) { s.bW[b][k] = wb[k] + t[k]; s.bV[b][k] = vb[k]; }
    cross(vb, s.W[b], g);
    for (int k = 0; k < 3; k++) { gr[k] += g[k]; s.F[b][k] = gxpos[row * 3 + k] - g[k]; s.rb[b][k] = gsc[row * 3 + k]; }
    if (b >= 2) {
      const float* q = s.Q[b];  // vec(g q*)
      const float g0 = gxquat[row * 4], g1 = gxquat[row * 4 + 1], g2 = gxquat[row * 4 + 2], g3 = gxquat[row * 4 + 3];
      tb[0] = 0.5f * (-g0 * q[1] + g1 * q[0] - g2 * q[3] + g3 * q[2]);
      tb[1] = 0.5f * (-g0 * q[2] + g1 * q[3] + g2 * q[0] - g3 * q[1]);
      tb[2] = 0.5f * (-g0 * q[3] - g1 * q[2] + g2 * q[1] + g3 * q[0]);
    }
    for (int k = 0; k < 3; k++) s.N[b][k] = tb[k];
  }
  float gc1[3];  // C_1 bar from the cvel reference point (every lane: the same sum)
  for (int k = 0; k < 3; k++) gc1[k] = warp_sum(gr[k]);
  __syncwarp();
  for (int b = lane; b < NB; b += 32)
    if (b >= 1)
      for (int k = 0; k < 3; k++)
        s.rb[b][k] = (b == 1 ? s.rb[b][k] + gsc[(size_t)w * NB * 3 + k] + gc1[k] : s.rb[b][k]) / s.Mt[b];
  __syncwarp();  // (every lane has read C_1: G overwrites C)
  for (int L = 1; L <= MAXD; L++) {
    for (int b = lane; b < NB; b += 32)
      if (c_depth[b] == L)
        for (int k = 0; k < 3; k++) s.G[b][k] = s.rb[b][k] + (b >= 2 ? s.G[c_parent[b]][k] : 0.f);
    __syncwarp();
  }
  for (int b = lane; b < NB; b += 32) if (b >= 1) {  // xipos_b = X_b + c_b, c_b = R_b ipos_b: f bar += g, tau bar += c x g
    float ip[3], c[3], g[3], t[3];
    body_ipos(b, s.com, ip);
    qrot(s.Q[b], ip, c);
    const float m = c_mass[b];
    for (int k = 0; k < 3; k++) { g[k] = m * s.G[b][k]; s.F[b][k] += g[k]; }
    cross(c, g, t);
    for (int k = 0; k < 3; k++) s.N[b][k] += t[k];
  }
  __syncwarp();
  // leaf to root: the twists' recursion reversed with the pose sweep (as below for NB <= 32)
  for (int L = MAXD; L >= 1; L--) {
    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {
      const int p = c_parent[b];
      const size_t row = (size_t)w * NB + b;
      int ch[3];
      const int nch = kin_children(b, ch);
      float bW[3], bV[3], F[3], N[3], t[3], u[3];
      for (int k = 0; k < 3; k++) { bW[k] = s.bW[b][k]; bV[k] = s.bV[b][k]; F[k] = s.F[b][k]; N[k] = s.N[b][k]; }
#pragma unroll
      for (int i = 0; i < 3; i++) {
        if (i >= nch) break;
        const int c = ch[i];
        float r[3];
        for (int k = 0; k < 3; k++) r[k] = s.X[c][k] - s.X[b][k];
        cross(r, s.bV[c], t);  // V_c = V_b + W_b x r_c
        cross(r, s.F[c], u);
        for (int k = 0; k < 3; k++) {
          bW[k] += s.bW[c][k] + t[k]; bV[k] += s.bV[c][k];
          F[k] += s.F[c][k] - s.rb[c][k]; N[k] += s.N[c][k] + u[k];
        }
      }
      if (b >= 2) {
        const int i = c_dadr[b];
        const float qd = s.qvel[i];
        float rb[3], z[3];
        qrot(s.Q[b], c_axis + 3 * b, z);
        s.gv[i] = dot3(z, bW);
        for (int k = 0; k < 3; k++) u[k] = qd * bW[k];
        cross(z, u, t);  // z = R_b axis rotates with the body
        cross(bV, s.W[p], rb);  // V_b = V_p + W_p x r_b
        for (int k = 0; k < 3; k++) { N[k] += t[k]; F[k] += rb[k]; s.rb[b][k] = rb[k]; }
        s.gq[c_qadr[b]] = dot3(z, N);
      } else {  // the root: V_1 = qvel[0:3], W_1 = R_1 qvel[3:6]; X_1 = qpos[0:3], Q_1 = normalize(qpos[3:7])
        float l[3];
        qrot_inv(s.Q[1], bW, l);
        for (int k = 0; k < 3; k++) { s.gv[k] = bV[k]; s.gv[3 + k] = l[k]; s.gq[k] = F[k]; }
        cross(s.W[1], bW, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        const float n0[4] = {0.f, N[0], N[1], N[2]}, *u4 = s.Q[1], *q = s.qpos + 3;
        float a[4];
        qmul(n0, u4, a);  // dL/dQ_1 (tangential) = 2 [0; N] Q_1, plus the direct cotangents of Q_1
        for (int k = 0; k < 4; k++) a[k] = 2.f * a[k] + gxquat[row * 4 + k] + gqn[(size_t)w * NQ + 3 + k];
        const float nq = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        const float ua = u4[0] * a[0] + u4[1] * a[1] + u4[2] * a[2] + u4[3] * a[3];
        for (int k = 0; k < 4; k++) s.gq[3 + k] = (a[k] - u4[k] * ua) / nq;  // normalize's VJP
      }
      for (int k = 0; k < 3; k++) { s.bW[b][k] = bW[k]; s.bV[b][k] = bV[k]; s.F[b][k] = F[k]; s.N[b][k] = N[k]; }
    }
    __syncwarp();
  }
'''


TERRAIN_BOX_GEOMS = (
    ("""      if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, k | e << 8, dist, pos, fr); }
    }
  }
""", """      if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, k | e << 8, dist, pos, fr); }
    }
  } else if (c_gtype[g] == 3) {  // a box: native CCD (model_hooks.TERRAIN_BOX_GEOMS)
    float R2[9];
    quat2mat(s.gq[g], R2);
    if (boxes_separated(b, b + 3, b + 12, p, R2, sz)) return;
    CSink o;
    ccd_box_box(b, b + 3, b + 12, p, R2, sz, o);
    for (int i = 0; i < o.n; i++) add_contact(s, pair, o.slot[i] | e << 8, o.dist[i], o.pos[i], o.fr[i]);
    if (o.unsupported) atomicOr(&s.unsupported, o.unsupported);
  }
""", 1),
    ("  const int gt = c_gtype[g], npts = gt == 2 ? TERRAIN_CAP_PTS : 1;",
     "  const int gt = c_gtype[g], npts = gt == 2 ? TERRAIN_CAP_PTS : (gt == 3 ? 8 : 1);  // (a box: its corners)", 1),
    ("""  for (int i = 0; i < 3; i++) q[i] += w * sz[1] * al[i];
  float h, n[3];
  if (!hfield_surface(hh + 12, g_ter.hfd + hi[2], hi[0], hi[1], q[0], q[1], &h, n)) return false;
  *dist = (q[2] - h) * n[2] - sz[0];
  float posl[3];
  for (int i = 0; i < 3; i++) posl[i] = q[i] - (sz[0] + 0.5f * (*dist)) * n[i];""",
     """  for (int i = 0; i < 3; i++) q[i] += w * sz[1] * al[i];
  float rad = sz[0];
  if (gt == 3) {  // a box: corner k (model_hooks.TERRAIN_BOX_GEOMS), radius 0
    float cl[3] = {(k & 1) ? sz[0] : -sz[0], (k & 2) ? sz[1] : -sz[1], (k & 4) ? sz[2] : -sz[2]}, cw[3], ch[3];
    qrot(gq, cl, cw);
    mtv3(R, cw, ch);
    for (int i = 0; i < 3; i++) q[i] += ch[i];
    rad = 0.f;
  }
  float h, n[3];
  if (!hfield_surface(hh + 12, g_ter.hfd + hi[2], hi[0], hi[1], q[0], q[1], &h, n)) return false;
  *dist = (q[2] - h) * n[2] - rad;
  float posl[3];
  for (int i = 0; i < 3; i++) posl[i] = q[i] - (rad + 0.5f * (*dist)) * n[i];""", 1),
    ("""  float n[3], c[3] = {p2[0], p2[1], p2[2]}, axis[3] = {0.f, 0.f, 0.f}, w = 0.f, qp[3];
""", """  if (gt == 3 && box) {  // a box against a terrain box: the CCD contact `k` and its VJP (model_hooks.TERRAIN_BOX_GEOMS)
    const float* b = ter_box(e);
    float R2[9], g12[12];
    quat2mat(q2, R2);
    if (!ccd_box_box_vjp(b, b + 3, b + 12, p2, R2, sz, k, cot, g12, dist, pos, fr)) return -1;
    if (cot)
      for (int t = 0; t < 6; t++) gb[6 + t] = g12[6 + t];
    return (-0.5f < fr[1] && fr[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
  }
  float n[3], c[3] = {p2[0], p2[1], p2[2]}, axis[3] = {0.f, 0.f, 0.f}, w = 0.f, qp[3];
""", 1),
    ("""    if (!terrain_hfield_point(e - nbox, gt, sz, p2, q2, k, dist, pos, n)) return -1;
""", """    if (!terrain_hfield_point(e - nbox, gt, sz, p2, q2, k, dist, pos, n)) return -1;
    if (gt == 3) {  // the box corner k, a material point
      float cl[3] = {(k & 1) ? sz[0] : -sz[0], (k & 2) ? sz[1] : -sz[1], (k & 4) ? sz[2] : -sz[2]}, cw[3];
      qrot(q2, cl, cw);
      for (int t = 0; t < 3; t++) c[t] = p2[t] + cw[t];
    }
""", 1),
    ("""  for (int t = 0; t < 3; t++) gb[6 + t] = cb[t];
  if (gt == 2) {""", """  for (int t = 0; t < 3; t++) gb[6 + t] = cb[t];
  if (gt == 3) {  // the box corner c = x + R c_l: tbar = (c - x) x cbar
    float rc[3] = {c[0] - p2[0], c[1] - p2[1], c[2] - p2[2]};
    cross(rc, cb, gb + 9);
  }
  if (gt == 2) {""", 1),
)


def tree_coop_dispatch(robot, terrain):
    """capbox_coop_hooks' dispatch for the tree engine: the robot's own capsule-box pairs (robot: CBT_DIR_VJP in the
    text) and the terrain's capsule-box contacts (terrain: adjoint.CBTER_DIR_VJP in the text; pair >= NPAIR, a
    terrain box or object slot, directions 6..11 = the capsule's, 0..5 = 0)."""
    conds = []
    body = ""
    if terrain:
        conds.append("((pair) >= NPAIR && c_gtype[PG2(pair)] == 2 && CB_TER_BOX((slot) >> 8))")
        body += """  if (pair >= NPAIR) {  // a terrain capsule-box contact: the capsule's 6 directions (gb[6..11])
    if (j < 6) return 0.f;
    const int g2 = PG2(pair);
    float axis[3];
    zaxis_rn(gq[g2], axis);
    return cbter_dir_vjp(j - 6, slot & 255, ter_box(slot >> 8), gx[g2], axis, c_gsize + 3 * g2, rec, rec + 4);
  }
"""
    if robot:
        conds.append("((pair) < NPAIR && c_gtype[PG1(pair)] == 2 && c_gtype[PG2(pair)] == 3)")
        body += """  {  // the robot's own capsule-box pair
    const int g1 = PG1(pair), g2 = PG2(pair);
    float axis[3], R2[9];
    zaxis_rn(gq[g1], axis);
    quat2mat(gq[g2], R2);
    return cbt_dir_vjp(slot, j, gx[g1], axis, c_gsize + 3 * g1, gx[g2], R2, c_gsize + 3 * g2, rec, rec + 4);
  }
"""
    else:
        body += "  return 0.f;\n"
    head = ("#define CB_TER_BOX(e) ((e) < (g_ter.grid ? int(g_ter.grid[5]) : 0) || (e) >= OBJ_E0)  // (adj_terrain_geom's box)\n"
            if terrain else "")
    return (head + "#define CB_COOP_PAIR(pair, slot) (" + " || ".join(conds) + ")  // (model_hooks.tree_coop_dispatch)\n"
            "#define CB_COOP_WIDE(pair, slot) ((pair) < NPAIR)  // (both geoms' 12 directions; terrain: the capsule's 6)\n"
            "// (model_hooks.tree_coop_dispatch) direction j's gb[j] of contact (pair, slot), rec: cot[0..3], nbar\n"
            "__device__ __forceinline__ float cb_coop_dir(const float (*gx)[3], const float (*gq)[4], int pair, int slot,"
            " int j,\n                                             const float* rec) {\n" + body + "}\n\n")


CAPBOX_COOP_DEV = r"""#if CB_COOP_ON
// (g1_engine.model_hooks.CAPBOX_COOP_DEV) the batch's box contacts whose VJP adj_contact_one deferred (mine: this
// lane's contact (pair, slot), its record in cw[12..18]): their pose cotangents on the bodies into cw[12..23]
__device__ __forceinline__ void cb_coop(Adj& s, int lane, bool mine, int pair, int slot, float* cw) {
  unsigned m = __ballot_sync(0xffffffffu, mine);
  const unsigned wide = __ballot_sync(0xffffffffu, mine && CB_COOP_WIDE(pair, slot));
#pragma unroll 1
  while (m) {
    unsigned gs = 0xFFFFFFFFu, done = 0u;  // group k (lanes 8k..8k+7) -> its contact's lane in bits 8k..8k+7 (0xFF: none)
    int used = 0;
#pragma unroll 1
    while (m) {  // (uniform: the ballots' bits)
      const int c = __ffs(m) - 1, need = (wide >> c) & 1u ? 2 : 1;
      if (used + need > 4) break;
      for (int t = 0; t < need; t++, used++) gs = (gs & ~(0xFFu << (8 * used))) | ((unsigned)c << (8 * used));
      m &= m - 1u;
      done |= 1u << c;
    }
    const int gk = lane >> 3, src = (gs >> (8 * gk)) & 0xFFu;
    const bool has = src != 0xFF;
    const int sc = has ? src : 0;
    const bool w = (wide >> sc) & 1u;
    const int first = gk > 0 && has && (int)((gs >> (8 * (gk - 1))) & 0xFFu) == src ? gk - 1 : gk, sub = lane - 8 * first;
    const int pr = __shfl_sync(0xffffffffu, pair, sc), sl = __shfl_sync(0xffffffffu, slot, sc);
    float rec[7];
#pragma unroll
    for (int k = 0; k < 7; k++) rec[k] = __shfl_sync(0xffffffffu, cw[12 + k], sc);
    float g = 0.f;
    if (has && sub < (w ? 12 : 6)) g = cb_coop_dir(s.gx, s.gq, pr, sl, w ? sub : 6 + sub, rec);
    const bool me = (done >> lane) & 1u, mw = (wide >> lane) & 1u;
    int base = 0;  // this contact lane's first group
    for (int k = 3; k >= 0; k--)
      if ((int)((gs >> (8 * k)) & 0xFFu) == lane) base = 8 * k;
    float gb[12];
#pragma unroll
    for (int k = 0; k < 12; k++) {
      const int sk = mw ? base + k : base + k - 6;
      const float x = __shfl_sync(0xffffffffu, g, sk < 0 ? 0 : (sk > 31 ? 31 : sk));
      gb[k] = mw || k >= 6 ? x : 0.f;
    }
    if (me) {  // adj_contact_one's geom_to_body_vjp
      const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
      float fg[12];
      for (int t = 0; t < 12; t++) fg[t] = 0.f;
      if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);
      geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
      for (int t = 0; t < 12; t++) cw[12 + t] = fg[t];
    }
  }
}
#endif

"""


TREE_COOP_DEV = r"""#if CB_COOP_ON
// (g1_engine.model_hooks.TREE_COOP_DEV) the batch's box contacts whose VJP adj_contact_one deferred (mine: this lane's
// contact (pair, slot), its record in cw[12..18]): their pose cotangents on the bodies into cw[12..23]
__device__ __forceinline__ void cb_coop(Adj& s, int lane, bool mine, int pair, int slot, float* cw) {
  const unsigned m = __ballot_sync(0xffffffffu, mine);
  if (!m) return;  // (uniform)
  const unsigned wide = CB_COOP_ANY_WIDE ? __ballot_sync(0xffffffffu, mine && CB_COOP_WIDE(pair, slot)) : 0u;
  const unsigned below = (1u << lane) - 1u;
  const int nu = __popc(m) + __popc(wide), nt = 6 * nu;  // units, jobs
  const int u0 = __popc(m & below) + __popc(wide & below);  // this lane's contact's first unit
  const bool mw = (wide >> lane) & 1u;
  float gb[12];
#pragma unroll
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
#pragma unroll 1
  for (int i0 = 0; i0 < nt; i0 += 32) {  // (uniform)
    const int t = i0 + lane, u = t < nt ? t / 6 : 0, j6 = t - 6 * u;
    int c = 0;  // the contact lane of unit u: the last lane c with units(lanes < c) <= u
#if __CUDA_ARCH__ >= 700
    if (!wide) {
      c = __fns(m, 0, u + 1);
    } else
#endif
    {
#pragma unroll
      for (int b = 16; b; b >>= 1) {
        const unsigned lt = (1u << (c + b)) - 1u;
        if (__popc(m & lt) + __popc(wide & lt) <= u) c += b;
      }
    }
    const int half = u - __popc(m & ((1u << c) - 1u)) - __popc(wide & ((1u << c) - 1u));
    const bool w = (wide >> c) & 1u;
    const int pr = __shfl_sync(0xffffffffu, pair, c), sl = __shfl_sync(0xffffffffu, slot, c);
    float rec[7];
#pragma unroll
    for (int k = 0; k < 7; k++) rec[k] = __shfl_sync(0xffffffffu, cw[12 + k], c);
    float g = 0.f;
    if (t < nt) g = cb_coop_dir(s.gx, s.gq, pr, sl, (w ? 6 * half : 6) + j6, rec);
#pragma unroll
    for (int k = CB_COOP_ANY_WIDE ? 0 : 6; k < 12; k++) {  // direction k of this lane's contact: job 6 u0 + its index
      const int sk = 6 * u0 + (mw ? k : k - 6) - i0;
      const float x = __shfl_sync(0xffffffffu, g, sk & 31);
      if (mine && (mw || k >= 6) && sk >= 0 && sk < 32) gb[k] = x;
    }
  }
  if (mine) {  // adj_contact_one's geom_to_body_vjp, once
    const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
    float fg[12];
    for (int t = 0; t < 12; t++) fg[t] = 0.f;
    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);  // (a terrain contact: gb[0..5] 0)
    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
    for (int t = 0; t < 12; t++) cw[12 + t] = fg[t];
  }
}
#endif

"""


def tree_coop_dev(wide):
    """TREE_COOP_DEV with CB_COOP_ANY_WIDE (wide: the model has robot capsule-box pairs, contacts with 12 directions)."""
    return f"#define CB_COOP_ANY_WIDE {int(bool(wide))}  // (model_hooks.tree_coop_dev)\n" + TREE_COOP_DEV


def capbox_coop_hooks(dispatch, dev=CAPBOX_COOP_DEV):
    """The (anchor, replacement, count) edits of DK_CAPBOX_COOP (see CAPBOX_COOP_DEV) for an adjoint text with a box
    contact VJP branch over CB_COOP_ON; dispatch: the engine's #define CB_COOP_PAIR(pair, slot) and cb_coop_dir (text
    placed before adj_contact_one); dev: the pass' cb_coop (CAPBOX_COOP_DEV; the tree engine: tree_coop_dev)."""
    head = "__device__ __noinline__ int adj_contact_geom("
    one = "__device__ __forceinline__ float adj_contact_one("
    adj = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
    return (
        (head, "#ifndef DK_CAPBOX_COOP\n#define DK_CAPBOX_COOP 1  // (g1_engine.model_hooks.capbox_coop_hooks)\n#endif\n"
               "#define CB_COOP_ON DK_CAPBOX_COOP\n" + head, 1),
        (one, "#if CB_COOP_ON\n" + dispatch + "#endif\n" + one, 1),
        (adj, dev + adj, 1),
        ("    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
         "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n",
         "#if CB_COOP_ON\n"
         "    if (CB_COOP_PAIR(pair, slot)) {  // the record for cb_coop (model_hooks.capbox_coop_hooks)\n"
         "      for (int t = 0; t < 4; t++) fg[t] = cot[t];\n"
         "      make_frame_vjp(fr, cot + 4, fg + 4);\n"
         "    } else\n"
         "#endif\n"
         "    {\n"
         "    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
         "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n"
         "    }\n", 1),
        ("    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n",
         "#if CB_COOP_ON\n"
         "    cb_coop(s, lane, cb >= 0 && CB_COOP_PAIR(pair, slot), pair, slot, cw);  // (model_hooks.capbox_coop_hooks)\n"
         "#endif\n"
         "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n",
         1),
    )
