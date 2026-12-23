
// ccd_box_box's contact `slot` again (dist, pos, fr: the forward's bits) and, with cot = (dbar, pbar[3], frbar[9]), its
// exact VJP onto the boxes' poses: gb = (xbar1, tbar1, xbar2, tbar2), forces on the centres and torques about them,
// from the contact's dependence (CcdWit): a point of a box p moves as dp = dx + dw x (p - c), a vector of it as dw x u.
// Kind 4 (EPA features other than vertex-face and edge-edge) takes its witnesses as points of their boxes (not exact).
// Returns the CcdWit kind (0: the slot is not a contact)
__device__ __noinline__ int ccd_box_box_vjp(const float* p1, const float* R1, const float* s1, const float* p2,
                                            const float* R2, const float* s2, int slot, const float* cot, float* gb,
                                            float* dist, float* pos, float* fr) {
  CSink o;
  CcdWit W;
  W.kind = 0;
  ccd_box_box(p1, R1, s1, p2, R2, s2, o, slot, &W);
  int c = -1;
  for (int i = 0; i < o.n; i++) if (o.slot[i] == slot) c = i;
  if (c < 0) return 0;
  *dist = o.dist[c];
  for (int k = 0; k < 3; k++) pos[k] = o.pos[c][k];
  for (int k = 0; k < 9; k++) fr[k] = o.fr[c][k];
  if (!cot) return W.kind;
  f3 F[2] = {mk3(0.f, 0.f, 0.f), mk3(0.f, 0.f, 0.f)}, T[2] = {mk3(0.f, 0.f, 0.f), mk3(0.f, 0.f, 0.f)};
  const f3 C[2] = {W.c1, W.c2};
  auto point = [&](int own, f3 x, f3 b) { F[own] = F[own] + b; T[own] = T[own] + cr3(x - C[own], b); };
  auto vec = [&](int own, f3 u, f3 b) { T[own] = T[own] + cr3(u, b); };
  float nb[3];
  make_frame_vjp(fr, cot + 4, nb);
  const f3 nbv = ld3(nb), pbv = ld3(cot + 1);
  const float dbv = cot[0], d = *dist;
  if (W.kind == 1 || W.kind == 2) {
    // pos = v + d dir / 2, the normal nsgn dir, dist = nd . (v - xd)
    f3 vbar = pbv, dirbar = (0.5f * d) * pbv + W.nsgn * nbv;
    const float dtot = dbv + 0.5f * dt3(W.dir, pbv);
    vbar = vbar + dtot * W.nd;
    vec(W.odir, W.dir, dirbar);
    vec(W.od, W.nd, dtot * (W.v - W.xd));
    point(W.od, W.xd, -dtot * W.nd);
    if (W.kind == 2) {
      point(W.own[0], W.v, vbar);
    } else {  // A v = b with the rows g_r (planes of their boxes): lambda = A^-T vbar, plane r gets lambda_r g_r at v
      const f3 a = W.g[0], b = W.g[1], cc = W.g[2];
      const f3 bc = cr3(b, cc), ca = cr3(cc, a), ab = cr3(a, b);
      const float det = dt3(a, bc);
      if (fabsf(det) > 1e-12f * nm3(a) * nm3(b) * nm3(cc)) {
        // A^-1 = [bc ca ab] / det (columns), so A^-T vbar = (bc . vbar, ca . vbar, ab . vbar) / det
        const float l0 = dt3(bc, vbar) / det, l1 = dt3(ca, vbar) / det, l2 = dt3(ab, vbar) / det;
        point(W.own[0], W.v, l0 * a);
        point(W.own[1], W.v, l1 * b);
        point(W.own[2], W.v, l2 * cc);
      } else {
        point(W.own[0], W.v, vbar);  // (degenerate planes: the point as one of its first plane's box)
      }
    }
  } else {
    f3 x1 = W.a1, x2 = W.a2, e1 = W.e1, e2 = W.e2;
    float s = 0.f, t = 0.f, A = 0.f, B = 0.f, Cc = 0.f;
    if (W.kind == 3) {  // the lines' closest points
      const f3 r = W.a1 - W.a2;
      A = dt3(e1, e1); B = dt3(e1, e2); Cc = dt3(e2, e2);
      const float den = B * B - A * Cc;
      s = (Cc * dt3(e1, r) - B * dt3(e2, r)) / den;
      t = (B * dt3(e1, r) - A * dt3(e2, r)) / den;
      x1 = W.a1 + s * e1; x2 = W.a2 + t * e2;
    }
    const f3 w = x1 - x2;
    const float L = nm3(w);
    const f3 n = L > 0.f ? w / L : mk3(0.f, 0.f, 0.f);
    // dist = -|w|, the normal w / |w|, pos = (x1 + x2) / 2
    const f3 wbar = (-dbv) * n + (L > 0.f ? (nbv - dt3(n, nbv) * n) / L : mk3(0.f, 0.f, 0.f));
    const f3 x1b = wbar + 0.5f * pbv, x2b = 0.5f * pbv - wbar;
    if (W.kind == 3) {
      // e1 . w = e2 . w = 0 at (s, t): mu = -J^-T (x1b . e1, x2b . e2), J = [[A, -B], [B, -C]]
      const float c1 = dt3(x1b, e1), c2 = dt3(x2b, e2), dj = -A * Cc + B * B;
      // J^T = [[A, B], [-B, -C]]: J^T y = c
      const float y1 = (-Cc * c1 - B * c2) / dj, y2 = (B * c1 + A * c2) / dj;
      const float m1 = -y1, m2 = -y2;
      const f3 q = m1 * e1 + m2 * e2;
      point(0, W.a1, x1b + q);
      vec(0, e1, s * x1b + m1 * w + s * q);
      point(1, W.a2, x2b - q);
      vec(1, e2, t * x2b + m2 * w - t * q);
    } else {
      point(0, x1, x1b);
      point(1, x2, x2b);
    }
  }
  gb[0] = F[0].x; gb[1] = F[0].y; gb[2] = F[0].z; gb[3] = T[0].x; gb[4] = T[0].y; gb[5] = T[0].z;
  gb[6] = F[1].x; gb[7] = F[1].y; gb[8] = F[1].z; gb[9] = T[1].x; gb[10] = T[1].y; gb[11] = T[1].z;
  return W.kind;
}
