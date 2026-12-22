"""Edits of the kernels' text for models outside the G1's structure (nv < 32, more than 3 children per body, more
than 32 bodies, box pairs)."""
from nablaengine.g1_engine import source
from nablaengine import _patch

ENGINE_CHILD = (
    ("DKC int c_parent[NB], c_depth[NB], c_qadr[NB], c_dadr[NB], c_nchild[NB], c_child[NB * 3], c_nanc[NB],",
     "DKC int c_parent[NB], c_depth[NB], c_qadr[NB], c_dadr[NB], c_nchild[NB], c_child[NB * NCH], c_nanc[NB],", 1),
    ("c_child[3 * b + i]", "c_child[NCH * b + i]", 3),
)
KIN_CHILD = (
    ("  for (int i = 0; i < 3; i++) ch[i] = i < n ? c_child[3 * b + i] : 0;",
     "  for (int i = 0; i < NCH; i++) ch[i] = i < n ? c_child[NCH * b + i] : 0;", 1),
    ("  int ch[3];", "  int ch[NCH];", 2),
)
ENGINE_SMALL_NV = (
    ("  const int r0 = lane, r1 = lane + 32;\n  const bool has1 = r1 < NV;",
     "  const int r0 = min(lane, NV - 1), r1 = lane + 32;  // lanes >= NV repeat row NV - 1 (model_hooks)\n"
     "  const bool has1 = r1 < NV;", 2),
    ("  const int r0 = lane, r1 = min(lane + 32, NV - 1);",
     "  const int r0 = min(lane, NV - 1), r1 = min(lane + 32, NV - 1);  // (model_hooks)", 1),
)

ENGINE_ADJ_SCOPE = (
    ('static_assert(!HAS_BOX && NFLOSS == 0, "the contact adjoint is for the mjlab model: no boxes, no frictionloss rows");',
     '// (model_hooks: plane-box contacts and frictionloss rows in the contact adjoint)', 1),
    ('static_assert(HAS_BOX == 0 && NFLOSS == 0, "the adjoint is for the mjlab model (no boxes, no frictionloss rows)");',
     '// (model_hooks: plane-box contacts and frictionloss rows in the adjoint)', 1),
)
ENGINE_PLANE_BOX = (
    ("    if (t2 != 2) return -1;\n",
     """    if (t2 == 3) {  // plane-box corner `slot` (model_hooks): the forward's collide_pair arithmetic, then its VJP
      float cl[3] = {(slot & 1) ? sz2[0] : -sz2[0], (slot & 2) ? sz2[1] : -sz2[1], (slot & 4) ? sz2[2] : -sz2[2]}, cw[3];
      qrot(q2, cl, cw);
      float cd = dot3(p2, n) - dot3(p1, n);
      *dist = cd + dot3(n, cw);
      for (int k = 0; k < 3; k++) pos[k] = cw[k] + p2[k] - 0.5f * n[k] * (*dist);
      make_frame(n, fr);
      if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
      if (cot) {  // c = x + cw: xbar = cbar, tbar = cw x cbar; cbar = pbar - n (n . pbar) / 2 + n dbar
        float pn = dot3(n, cot + 1);
        for (int k = 0; k < 3; k++) gb[6 + k] = cot[1 + k] + n[k] * (cot[0] - 0.5f * pn);
        cross(cw, gb + 6, gb + 9);
      }
      return br;
    }
    if (t2 != 2) return -1;\n""", 1),
)

from nablaengine.engine_common.hooks import ENGINE_DAMPING  # noqa: F401

ENGINE_FLOSS = (
    ("      const int r = nl + __popc(bal & below);",
     "      const int r = NFLOSS + nl + __popc(bal & below);  // after the frictionloss rows (model_hooks)", 1),
    ("    const int r0 = nlim + c + 3 * (ntri + __popc(b3 & below));  // the contact's first row",
     "    const int r0 = NFLOSS + nlim + c + 3 * (ntri + __popc(b3 & below));  // the contact's first row (model_hooks)",
     1),
    ("""  const unsigned below = (1u << lane) - 1u;
  int nl = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {
    const int i = min(i0 + lane, NV - 1);  // clamped so that the loads need no branch (as the forward)""",
     """  const unsigned below = (1u << lane) - 1u;
  // the frictionloss rows (model_hooks): row r = the number of frictionloss dofs before (dof order, the first rows),
  // J = e_i, pos 0, aref = -b v_i (substep_pre), constant D; on its quadratic zone (the tape's bit) the row force
  // -D (a_i + b v_i) gives P_v += D b lam (limit_row_vjp without the position terms); its linear pieces are constant
  int nf = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {
    const int i = i0 + lane;
    const bool on = i < NV && c_floss[i] > 0.f;
    const unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      const int r = nf + __popc(bal & below);
      if ((s.zone[r >> 5] >> (r & 31)) & 1u) {
        float ri[6];
        adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
        s.Pv[i] += ri[4] * ri[1] * s.lam[i];
      }
    }
    nf += __popc(bal);
  }
  int nl = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {
    const int i = min(i0 + lane, NV - 1);  // clamped so that the loads need no branch (as the forward)""", 1),
)


ADJ_DEBUG_FLOSS = (
    ("      acc = (q - c_jrange[2 * i] < c_jrange[2 * i + 1] - q ? 1.f : -1.f) * dbg[DBG_LIM_FORCE + i];\n    }\n",
     """      acc = (q - c_jrange[2 * i] < c_jrange[2 * i + 1] - q ? 1.f : -1.f) * dbg[DBG_LIM_FORCE + i];
    }
    if (c_floss[i] > 0.f) {  // its frictionloss row (model_hooks.ADJ_DEBUG_FLOSS): row r = frictionloss dofs before i
      int r = 0;
      for (int j = 0; j < i; j++) r += c_floss[j] > 0.f;
      float ri[6];
      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
      const float x = s.a[i] + ri[1] * s.v[i];
      acc += ((s.zone[r >> 5] >> (r & 31)) & 1u) ? -ri[4] * x : (x > 0.f ? -c_floss[i] : c_floss[i]);
    }
""", 1),
)


from nablaengine.engine_common.hooks import box_box_hook  # noqa: F401

ADJ_BOX_BOX = """  if (t1 == 3 && t2 == 3) {  // box-box (model_hooks): the forward's CCD contact `slot` and its exact VJP
    // (nablaengine.ccd ccd_box_box_vjp: clipped points as plane intersections, EPA vertex-face and edge-edge contacts)
    float R1[9], R2[9];
    quat2mat(q1, R1);
    quat2mat(q2, R2);
    if (!ccd_box_box_vjp(p1, R1, sz1, p2, R2, sz2, slot, cot, gb, dist, pos, fr)) return -1;
    if (!(-0.5f < fr[1] && fr[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    return br;
  }
"""


ENGINE_NB64 = (
    ("DKC unsigned int c_ancmask[NB];\n", "DKC unsigned long long c_ancmask[NB];  // (model_hooks: NB > 32)\n", 1),
    ("    if (d == L) {\n      float Qp[4], Xp[3], Wp[3], Vp[3], ALp[3], Ap[3], Qb[4], Xb[3], Wb[3], Vb[3], ALb[3], Ab[3];\n",
     "    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {  // (model_hooks: NB > 32)\n"
     "      const int p = c_parent[b];\n"
     "      float Qp[4], Xp[3], Wp[3], Vp[3], ALp[3], Ap[3], Qb[4], Xb[3], Wb[3], Vb[3], ALb[3], Ab[3];\n", 1),
    ("  if (b >= 1 && b < NB) {\n    float ip[3], Qb[4], Xb[3], Wb[3], ALb[3], Ab[3], Fb[3], Nb[3], Jb[10];\n",
     "  for (int b = lane; b < NB; b += 32) if (b >= 1) {  // (model_hooks: NB > 32)\n"
     "    float ip[3], Qb[4], Xb[3], Wb[3], ALb[3], Ab[3], Fb[3], Nb[3], Jb[10];\n", 1),
    ("    if (d == L && c_nchild[b] > 0) {\n      int nch = c_nchild[b];\n",
     "    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L && c_nchild[b] > 0) {  // (model_hooks: NB > 32)\n"
     "      int nch = c_nchild[b];\n", 1),
    ("  if (b >= 1 && b < NB) torques(b, s.Q[b], s.F[b], s.N[b], s.qsm);",
     "  for (int b = lane; b < NB; b += 32) if (b >= 1) torques(b, s.Q[b], s.F[b], s.N[b], s.qsm);  // (model_hooks)", 1),
    ("  if (b >= 2 && b < NB) {\n    int j = c_dadr[b], na = c_nanc[b], ad[12];\n",
     "  for (int b = lane; b < NB; b += 32) if (b >= 2) {  // (model_hooks: NB > 32)\n"
     "    int j = c_dadr[b], na = c_nanc[b], ad[12];\n", 1),
    ("support_mask(unsigned x) {", "support_mask(unsigned long long x) {  // (model_hooks: NB > 32)", 1),
    ("    unsigned am1[2], am2[2];\n", "    unsigned long long am1[2], am2[2];  // (model_hooks: NB > 32)\n", 1),
    ("      unsigned m1 = __shfl_sync(0xffffffffu, c < 32 ? am1[0] : am1[1], c & 31);\n"
     "      unsigned m2 = __shfl_sync(0xffffffffu, c < 32 ? am2[0] : am2[1], c & 31);\n",
     "      unsigned long long m1 = __shfl_sync(0xffffffffu, c < 32 ? am1[0] : am1[1], c & 31);  // (model_hooks)\n"
     "      unsigned long long m2 = __shfl_sync(0xffffffffu, c < 32 ? am2[0] : am2[1], c & 31);\n", 1),
    ("  unsigned hb = sup & ~3u;  // the support's hinge bodies (bit 0: the world, 1: the root)\n"
     "  int i = (sup >> 1) & 1u ? 3 : (hb ? __ffs(hb) - 1 + ADJ_HINGE_DOF0 : NV);\n"
     "#pragma unroll 1\n"
     "  for (; i < NV; i = i < 5 ? i + 1 : (hb ? __ffs(hb) - 1 + ADJ_HINGE_DOF0 : NV)) {\n",
     "  unsigned long long hb = sup & ~3ull;  // the support's hinge bodies (model_hooks: NB > 32)\n"
     "  int i = (sup >> 1) & 1u ? 3 : (hb ? __ffsll(hb) - 1 + ADJ_HINGE_DOF0 : NV);\n"
     "#pragma unroll 1\n"
     "  for (; i < NV; i = i < 5 ? i + 1 : (hb ? __ffsll(hb) - 1 + ADJ_HINGE_DOF0 : NV)) {\n", 1),
    ("  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2], sup = m1 ^ m2;",
     "  const unsigned long long m1 = c_ancmask[b1], m2 = c_ancmask[b2], sup = m1 ^ m2;  // (model_hooks: NB > 32)", 1),
    ("      const unsigned m1 = c_ancmask[c_gbody[PG1(pair)]], m2 = c_ancmask[c_gbody[PG2(pair)]];",
     "      const unsigned long long m1 = c_ancmask[c_gbody[PG1(pair)]], m2 = c_ancmask[c_gbody[PG2(pair)]];  // (model_hooks)",
     1),
)


ADJ_NB64 = (
    ('static_assert(NB <= 31, "the contact reduction: lanes 0 and 31 take two of the root rotation dofs");',
     'static_assert(NB <= 63, "the contact reduction: lane 31\'s second slot takes a root rotation dof (model_hooks: NB > 32)");', 1),
    ('  const bool body = lane >= 1 && lane < NB, rot = lane == 0 || lane == 31;\n  const int rb = body ? lane : 1, rk = lane == 0 ? 1 : (lane == 31 ? 2 : 0), di = rb >= 2 ? c_dadr[rb] : 3 + rk;\n',
     "  // (model_hooks: NB > 32) two body slots per lane, slot h: body lane + 32 h; lane 0's slot 0 takes the root\n  // rotation dof 4, lane 31's slot 1 the dof 5 (body 63 never exists), lane 1's slot 0 (body 1) the dof 3\n  bool body[2], rot[2];\n  int rb[2], rk[2], di[2];\n#pragma unroll\n  for (int h = 0; h < 2; h++) {\n    const int bb = lane + 32 * h;\n    body[h] = bb >= 1 && bb < NB;\n    rot[h] = h == 0 ? lane == 0 : lane == 31;\n    rb[h] = body[h] ? bb : 1;\n    rk[h] = rot[h] ? 1 + h : 0;\n    di[h] = rb[h] >= 2 ? c_dadr[rb[h]] : 3 + rk[h];\n  }\n", 1),
    ("    float f[3] = {0.f, 0.f, 0.f}, t[3] = {0.f, 0.f, 0.f}, pt[3] = {0.f, 0.f, 0.f}, pv = 0.f;\n#pragma unroll 1\n    for (int j = 0; j < nb; j++) {  // the batch in contact order\n      const int cj = __shfl_sync(0xffffffffu, cb, j);\n      if (UNIFORM(cj < 0)) continue;\n      const int c1 = cj & 255, c2 = cj >> 8;\n      float w[CS_N];\n#pragma unroll\n      for (int k = 0; k < 12; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n      const unsigned i2 = (c_ancmask[c2] >> rb) & 1u, i1 = (c_ancmask[c1] >> rb) & 1u;\n      if ((body || rot) && i1 != i2) {  // this lane's dof in the support (contact_dof_vjp)\n        const float sg = i2 ? 1.f : -1.f, vi = sg * s.v[di], ai = sg * s.a[di], li = sg * s.lam[di];\n        const float* z = rb >= 2 ? s.z[rb] : s.zr[rk];\n        float G[3], r[3], wv[3], col[3], u[3], x[3], y[3];\n        for (int k = 0; k < 3; k++) {\n          wv[k] = w[k];\n          G[k] = vi * wv[k] + ai * w[3 + k] + li * w[6 + k];\n          r[k] = w[9 + k] - s.X[rb][k];\n        }\n        cross(z, r, col);\n        pv += sg * dot3(col, wv);\n        cross(z, G, u);\n        cross(r, G, x);\n        cross(z, x, y);\n        for (int k = 0; k < 3; k++) { f[k] += u[k]; t[k] += y[k]; }\n        if (lane == 1)\n          for (int k = 0; k < 3; k++) pt[k] += sg * wv[k];  // the root translations: columns e_k, no pose term\n      }\n      if (UNIFORM(c1 != 0)) {  // the floor, body 0, takes no pose cotangent\n#pragma unroll\n        for (int k = 12; k < 18; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n        if (body && rb == c1)\n          for (int k = 0; k < 3; k++) { f[k] += w[12 + k]; t[k] += w[15 + k]; }\n      }\n#pragma unroll\n      for (int k = 18; k < 24; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n      if (body && rb == c2)\n        for (int k = 0; k < 3; k++) { f[k] += w[18 + k]; t[k] += w[21 + k]; }\n    }\n    float o[7] = {f[0], f[1], f[2], t[0], t[1], t[2], pv}, o0[7], o31[7];  // root rotations 4, 5: to lane 1\n    for (int k = 0; k < 7; k++) { o0[k] = __shfl_sync(0xffffffffu, o[k], 0); o31[k] = __shfl_sync(0xffffffffu, o[k], 31); }\n    if (body) {\n      if (lane == 1) {\n        for (int k = 0; k < 3; k++) {\n          f[k] += o0[k] + o31[k]; t[k] += o0[3 + k] + o31[3 + k]; s.Pv[k] += pt[k];\n        }\n        s.Pv[4] += o0[6];\n        s.Pv[5] += o31[6];\n      }\n      for (int k = 0; k < 3; k++) { s.fb[rb][k] += f[k]; s.tb[rb][k] += t[k]; }\n      s.Pv[di] += pv;\n    }\n",
     "    // (model_hooks: NB > 32) per slot h: the sums of body rb[h] (or the root rotation dof 3 + rk[h])\n    float f[2][3] = {}, t[2][3] = {}, pt[3] = {0.f, 0.f, 0.f}, pv[2] = {0.f, 0.f};\n#pragma unroll 1\n    for (int j = 0; j < nb; j++) {  // the batch in contact order\n      const int cj = __shfl_sync(0xffffffffu, cb, j);\n      if (UNIFORM(cj < 0)) continue;\n      const int c1 = cj & 255, c2 = cj >> 8;\n      float w[CS_N];\n#pragma unroll\n      for (int k = 0; k < 12; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n      const unsigned long long a2 = c_ancmask[c2], a1 = c_ancmask[c1];\n#pragma unroll\n      for (int h = 0; h < 2; h++) {\n        const unsigned i2 = (a2 >> rb[h]) & 1u, i1 = (a1 >> rb[h]) & 1u;\n        if ((body[h] || rot[h]) && i1 != i2) {  // this slot's dof in the support (contact_dof_vjp)\n          const float sg = i2 ? 1.f : -1.f, vi = sg * s.v[di[h]], ai = sg * s.a[di[h]], li = sg * s.lam[di[h]];\n          const float* z = rb[h] >= 2 ? s.z[rb[h]] : s.zr[rk[h]];\n          float G[3], r[3], wv[3], col[3], u[3], x[3], y[3];\n          for (int k = 0; k < 3; k++) {\n            wv[k] = w[k];\n            G[k] = vi * wv[k] + ai * w[3 + k] + li * w[6 + k];\n            r[k] = w[9 + k] - s.X[rb[h]][k];\n          }\n          cross(z, r, col);\n          pv[h] += sg * dot3(col, wv);\n          cross(z, G, u);\n          cross(r, G, x);\n          cross(z, x, y);\n          for (int k = 0; k < 3; k++) { f[h][k] += u[k]; t[h][k] += y[k]; }\n          if (h == 0 && lane == 1)\n            for (int k = 0; k < 3; k++) pt[k] += sg * wv[k];  // the root translations: columns e_k, no pose term\n        }\n      }\n      if (UNIFORM(c1 != 0)) {  // the floor, body 0, takes no pose cotangent\n#pragma unroll\n        for (int k = 12; k < 18; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n#pragma unroll\n        for (int h = 0; h < 2; h++)\n          if (body[h] && rb[h] == c1)\n            for (int k = 0; k < 3; k++) { f[h][k] += w[12 + k]; t[h][k] += w[15 + k]; }\n      }\n#pragma unroll\n      for (int k = 18; k < 24; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n#pragma unroll\n      for (int h = 0; h < 2; h++)\n        if (body[h] && rb[h] == c2)\n          for (int k = 0; k < 3; k++) { f[h][k] += w[18 + k]; t[h][k] += w[21 + k]; }\n    }\n    // root rotations 4 (lane 0, slot 0) and 5 (lane 31, slot 1): to lane 1\n    float o0[7], o31[7];\n    {\n      const float a[7] = {f[0][0], f[0][1], f[0][2], t[0][0], t[0][1], t[0][2], pv[0]};\n      const float c[7] = {f[1][0], f[1][1], f[1][2], t[1][0], t[1][1], t[1][2], pv[1]};\n      for (int k = 0; k < 7; k++) { o0[k] = __shfl_sync(0xffffffffu, a[k], 0); o31[k] = __shfl_sync(0xffffffffu, c[k], 31); }\n    }\n#pragma unroll\n    for (int h = 0; h < 2; h++)\n      if (body[h]) {\n        if (h == 0 && lane == 1) {\n          for (int k = 0; k < 3; k++) {\n            f[0][k] += o0[k] + o31[k]; t[0][k] += o0[3 + k] + o31[3 + k]; s.Pv[k] += pt[k];\n          }\n          s.Pv[4] += o0[6];\n          s.Pv[5] += o31[6];\n        }\n        for (int k = 0; k < 3; k++) { s.fb[rb[h]][k] += f[h][k]; s.tb[rb[h]][k] += t[h][k]; }\n        s.Pv[di[h]] += pv[h];\n      }\n", 1),
    ('    if (d == L)\n      fwd_body(b, s.Q[p], s.X[p], s.W[p], s.V[p], s.AL[p], s.A[p], s.q, s.v, s.a, s.Q[b], s.X[b], s.W[b], s.V[b],\n               s.AL[b], s.A[b]);\n',
     '    for (int b = lane; b < NB; b += 32)  // (model_hooks: NB > 32)\n      if (c_depth[b] == L) {\n        const int p = c_parent[b];\n        fwd_body(b, s.Q[p], s.X[p], s.W[p], s.V[p], s.AL[p], s.A[p], s.q, s.v, s.a, s.Q[b], s.X[b], s.W[b], s.V[b],\n                 s.AL[b], s.A[b]);\n      }\n', 1),
    ('  const int i = b >= 2 && b < NB ? c_dadr[b] : 0;\n  float r[3];\n  for (int k = 0; k < 3; k++) r[k] = b < NB ? s.X[b][k] - s.X[p][k] : 0.f;\n  const float sa = s.at[i], sl = lam[i], sy = ny[i];\n  for (int L = 1; L <= MAXD; L++) {\n    if (d == L) {\n      if (b >= 2) qrot(',
     '  for (int L = 1; L <= MAXD; L++) {\n    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {  // (model_hooks: NB > 32)\n      const int p = c_parent[b], i = b >= 2 ? c_dadr[b] : 0;\n      float r[3];\n      for (int k = 0; k < 3; k++) r[k] = s.X[b][k] - s.X[p][k];\n      const float sa = s.at[i], sl = lam[i], sy = ny[i];\n      if (b >= 2) qrot(', 1),
    ('  if (b >= 1 && b < NB) {\n    float ip[3];\n    body_ipos(b, s.com, ip);\n    body_local_vjp(',
     '  for (int b = lane; b < NB; b += 32) if (b >= 1) {  // (model_hooks: NB > 32)\n    float ip[3];\n    body_ipos(b, s.com, ip);\n    body_local_vjp(', 1),
    ('    if (d == L) {\n      float bW[3], bAL[3], bA[3], bAL2[3], bA2[3], bWl[3], bVl[3], bWy[3], bVy[3], F[3], N[3], t[3], u[3];\n',
     '    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {  // (model_hooks: NB > 32)\n      const int p = c_parent[b];\n      float bW[3], bAL[3], bA[3], bAL2[3], bA2[3], bWl[3], bVl[3], bWy[3], bVy[3], F[3], N[3], t[3], u[3];\n', 1),
)

from nablaengine.engine_common.hooks import (  # noqa: F401
    ADJ_DEBUG_NB64,
    KIN_OUT_NB64,
    KIN_STATE_NB64,
    KIN_VJP_NB64,
    TERRAIN_BOX_GEOMS,
    kin_nb64_hooks,
)

def terrain_box_geom_hooks(m):
    """TERRAIN_BOX_GEOMS, with MuJoCo Warp's box-box CCD for a model without box-box pairs (model_hooks.apply adds it
    with them: box_box_hook, the CCD header, its adjoint)."""
    if box_pairs(m)[2]:
        return TERRAIN_BOX_GEOMS
    from nablaengine import ccd
    from nablaengine.g1_engine import step
    orig, fn = box_box_hook(step.STEP_DEVICE)
    return ((orig, fn, 1),
            ("__device__ __noinline__ int adj_contact_geom(", ccd.ADJ_DEVICE + "__device__ __noinline__ int adj_contact_geom(",
             1),
            ("#define NTRI (NV * (NV + 1) / 2)\n", "#define NTRI (NV * (NV + 1) / 2)\n" + ccd.header(m), 1)) + TERRAIN_BOX_GEOMS


def has_floss(m):
    return bool((m.dof_frictionloss > 0).any())


def box_pairs(m):
    """(there is a pair with a box, every such pair is plane-box, box-box, capsule-box, sphere-box (g1_engine.sphbox) or
    cylinder-box (g1_engine.cylccd): the adjoint has them, there is a box-box pair)."""
    import mujoco
    box, plane = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_PLANE)
    cap = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    pairs = [(int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]])) for p in range(m.npair)]
    with_box = [t for t in pairs if box in t]
    sph, cyl, msh = int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_MESH)
    return (bool(with_box), all(plane in t or t == (box, box) or cap in t or sph in t or cyl in t or msh in t
                                for t in with_box),
            (box, box) in with_box)


def capbox_pairs(m):
    """Whether model m has a capsule-box pair."""
    import mujoco
    box, cap = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    return any(sorted((int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]]))) == sorted((box, cap))
               for p in range(m.npair))


def capbox_hooks(terrain=False):
    """The hooks for capsule-box pairs: the forward's capsule_box as capbox_segs (step.capbox_segs_source),
    capbox_point and a __noinline__ sphere-box (one copy each: the adjoint's replay computes the forward's bits), and
    the contact adjoint's capsule-box branch ADJ_CAPBOX (the step.py functions over duals, adjoint.capbox_dual_source).
    terrain: a terrain build, whose text has capbox_segs, capbox_point (before collide_pair) and the dual templates
    (before adj_terrain_geom) already: only the sphere-box wrapper is added."""
    import re
    from nablaengine.dual import DUAL_DEVICE
    from nablaengine.g1_engine import adjoint, step
    m = re.search(r"__device__ __noinline__ void capbox_point\(", step.TERRAIN_DEVICE)
    point = step.TERRAIN_DEVICE[m.start():step.TERRAIN_DEVICE.index("\n}\n", m.start()) + 3]
    dev = ("// capsule-box pairs (model_hooks.capbox_hooks): capsule_box's candidates, their sphere centres and the "
           "sphere-box\n// contact as one __noinline__ copy each\n" + ("" if terrain else step.capbox_segs_source() + point)
           + "__device__ __noinline__ void capbox_sphere_box(const float* sp, float r, const float* bp, const float* R,\n"
           "                                               const float* bs, float* dist, float* pos, float* n) {\n"
           "  sphere_box(sp, r, bp, R, bs, dist, pos, n);\n}\n\n")
    fwd_old = "    capsule_box(s, pair, p1, a1, sz1[0], sz1[1], p2, R2, sz2);\n    return;\n"
    fwd_new = """    float B[15], segs[2], ce[3], dist, pc[3], n[3], fr[9];  // (model_hooks.capbox_hooks: capsule_box's contacts)
    for (int k = 0; k < 3; k++) { B[k] = p2[k]; B[12 + k] = sz2[k]; }
    for (int k = 0; k < 9; k++) B[3 + k] = R2[k];
    const int ns = capbox_segs(p1, a1, sz1[1], p2, R2, sz2, segs);
    for (int e = 0; e < ns; e++) {
      capbox_point(p1, a1, sz1[1], B, segs[e], ce);
      capbox_sphere_box(ce, sz1[0], p2, R2, sz2, &dist, pc, n);
      if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, e, dist, pc, fr); }
    }
    return;
"""
    anchor = "  if (t1 != 2 || t2 != 2) return -1;\n"
    blk = DUAL_DEVICE + adjoint.capbox_dual_source()
    head = "__device__ __noinline__ int adj_contact_geom("
    ter = adjoint.CBTER_DIR_VJP_TREE + "__device__ __noinline__ int adj_terrain_geom("
    duals = (((blk + ter, ter, 1),) if terrain else ()) + ((head, blk + CBT_DIR_VJP + head, 1),)
    return ((fwd_old, fwd_new, 1),
            ("__device__ __forceinline__ void rotmore_of(int f, float* r) {",
             dev + "__device__ __forceinline__ void rotmore_of(int f, float* r) {", 1)) + duals + (
            (anchor, ADJ_CAPBOX + anchor, 1),)


ADJ_CAPBOX = """  if (t1 == 2 && t2 == 3) {  // capsule-box (model_hooks.capbox_hooks): the forward's candidate `slot`, then the
    // contact replayed over duals (D1) once per pose direction of each geom (cbt_dir_vjp)
#if CB_COOP_ON
    if (cot) return 0;  // (the VJP: adj_contacts' cooperative pass, cb_coop)
#endif
    float axis[3], R2[9], B[15], segs[2], ce[3], n[3];
    zaxis_rn(q1, axis);
    quat2mat(q2, R2);
    for (int k = 0; k < 3; k++) { B[k] = p2[k]; B[12 + k] = sz2[k]; }
    for (int k = 0; k < 9; k++) B[3 + k] = R2[k];
    const int ns = capbox_segs(p1, axis, sz1[1], p2, R2, sz2, segs);
    if (slot >= ns) return -1;
    capbox_point(p1, axis, sz1[1], B, segs[slot], ce);
    capbox_sphere_box(ce, sz1[0], p2, R2, sz2, dist, pos, n);
    make_frame(n, fr);
    if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    if (cot) {
      float nbar[3];
      make_frame_vjp(fr, cot + 4, nbar);
      for (int j = 0; j < 12; j++) gb[j] = cbt_dir_vjp(slot, j, p1, axis, sz1, p2, R2, sz2, cot, nbar);
    }
    return br;
  }
"""

CBT_DIR_VJP = """// (model_hooks.CBT_DIR_VJP) pose direction j of a capsule-box contact's VJP, gb[j]
__device__ __noinline__ float cbt_dir_vjp(int slot, int j, const float* p1, const float* axis, const float* sz1,
                                          const float* p2, const float* R2, const float* sz2, const float* cot,
                                          const float* nbar) {
  const int g = j / 6, jj = j % 6;  // geom g (0: the capsule, 1: the box), direction jj
  float ea[3] = {0.f, 0.f, 0.f}, ta[3];
  ea[jj % 3] = 1.f;
  D1 P[3], A[3], Bd[15], sg[2], C[3], dd, pp[3], nn[3];
  cross(ea, axis, ta);
  for (int t = 0; t < 3; t++) {
    P[t] = D1(p1[t], g == 0 && jj < 3 && t == jj ? 1.f : 0.f);
    A[t] = D1(axis[t], g == 0 && jj >= 3 ? ta[t] : 0.f);
    Bd[t] = D1(p2[t], g == 1 && jj < 3 && t == jj ? 1.f : 0.f);
    Bd[12 + t] = D1(sz2[t]);
  }
  for (int c = 0; c < 3; c++) {  // R2's columns turn with the box: d col = e x col
    float col[3] = {R2[c], R2[3 + c], R2[6 + c]}, dc[3];
    cross(ea, col, dc);
    for (int r = 0; r < 3; r++) Bd[3 + 3 * r + c] = D1(R2[3 * r + c], g == 1 && jj >= 3 ? dc[r] : 0.f);
  }
  capbox_segs_t<D1>(P, A, D1(sz1[1]), Bd, Bd + 3, Bd + 12, sg);
  capbox_point_t<D1>(P, A, D1(sz1[1]), Bd, sg[slot], C);
  sphere_box_t<D1>(C, D1(sz1[0]), Bd, Bd + 3, Bd + 12, &dd, pp, nn);
  float gj = cot[0] * dd.d;
  for (int t = 0; t < 3; t++) gj += cot[1 + t] * pp[t].d + nbar[t] * nn[t].d;
  return gj;
}

"""


from nablaengine.engine_common.hooks import (  # noqa: F401
    CAPBOX_COOP_DEV,
    TREE_COOP_DEV,
    capbox_coop_hooks,
    tree_coop_dev,
    tree_coop_dispatch,
)

def needed(m):
    """True where model m needs edits (False for the G1)."""
    from nablaengine.g1_engine import cylinder, mesh
    return (m.nv < 32 or source.child_width(m) > 3 or box_pairs(m)[0] or source.has_damping(m)
            or has_floss(m) or m.nbody > 32 or cylinder.pairs(m)[0]
            or mesh.pairs(m)[0])


def apply(src, m, part="engine"):
    """src with the hooks model m needs; part: "engine" (adjoint.cuda_source's text) or "kinematics"
    (kinematics.KIN_DEVICE). Unchanged for the G1."""
    if not needed(m):
        return src
    hooks = ()
    if m.nbody > 32 and part == "kinematics":
        hooks += kin_nb64_hooks()
    if source.child_width(m) > 3:
        hooks += ENGINE_CHILD if part == "engine" else KIN_CHILD
    if m.nv < 32 and part == "engine":
        hooks += ENGINE_SMALL_NV
    if m.nbody > 32 and part == "engine":
        hooks += ENGINE_NB64 + ADJ_NB64 + ADJ_DEBUG_NB64
    if source.has_damping(m) and part == "engine":
        hooks += ENGINE_DAMPING
    has_box, box_ok, boxbox = box_pairs(m)
    if (has_box or has_floss(m)) and part == "engine":
        hooks += ENGINE_ADJ_SCOPE
    if has_floss(m) and part == "engine":
        hooks += ENGINE_FLOSS + ADJ_DEBUG_FLOSS
    if has_box and part == "engine":
        if not box_ok:
            raise ValueError("box contacts with planes, spheres, capsules and boxes only")
        hooks += ENGINE_PLANE_BOX
    if boxbox and part == "engine":
        from nablaengine.g1_engine import step
        orig, fn = box_box_hook(step.STEP_DEVICE)
        from nablaengine import ccd
        hooks += ((orig, fn, 1), ("  if (t1 != 2 || t2 != 2) return -1;\n",
                                  ADJ_BOX_BOX + "  if (t1 != 2 || t2 != 2) return -1;\n", 1),
                  ("__device__ __noinline__ int adj_contact_geom(", ccd.ADJ_DEVICE + "__device__ __noinline__ int adj_contact_geom(", 1))
    if capbox_pairs(m) and part == "engine":
        hooks += capbox_hooks(terrain="int capbox_segs(" in src)
    from nablaengine.g1_engine import cylccd, cylinder, sphbox
    if sphbox.pairs(m) and part == "engine":
        hooks += sphbox.hooks()
    has_cyl, cyl_ok = cylinder.pairs(m)
    if has_cyl and part == "engine":
        if not cyl_ok:
            raise ValueError("cylinder contacts with planes, spheres, capsules, cylinders and boxes only")
        hooks += cylinder.hooks()
    cyl_ccd = cylccd.pairs(m)
    if cyl_ccd and part == "engine":
        hooks += cylccd.hooks()
    from nablaengine.g1_engine import mesh
    has_mesh, mesh_ok = mesh.pairs(m)
    if has_mesh and part == "engine":
        if not mesh_ok:
            raise ValueError("mesh contacts with planes, spheres, capsules, cylinders, boxes and meshes only")
        hooks += mesh.hooks(m)
    src = _patch.apply(src, hooks)
    if cyl_ccd and part == "engine":
        src = cylccd.apply_rec(src)
    if part == "engine":
        extra = ""
        if boxbox:
            from nablaengine import ccd
            extra = ccd.header(m)
        if cyl_ccd:
            extra += cylccd.header(m)
        src = src.replace("#define NTRI (NV * (NV + 1) / 2)\n",
                          f"#define NTRI (NV * (NV + 1) / 2)\n#define NCH {source.child_width(m)}  // (model_hooks)\n"
                          + extra, 1)
    return src
