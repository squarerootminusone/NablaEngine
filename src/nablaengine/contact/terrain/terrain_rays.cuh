// ---- height scan (torch_ffi.raycast): rays against the terrain, MuJoCo Warp's ray_box / ray_hfield (ray.py) ----
#define TR_MINVAL 1e-15f  // mjMINVAL
@@RAY_PRIMS@@

// ray_hfield: terrain heightfield j (the base box, the top box, the triangles under the ray's part in the top box,
// split along the (c, r)-(c+1, r+1) diagonal as MuJoCo Warp's rays, and the top box's sides under the boundary heights)
__device__ float tr_hfield(int j, const float* pnt, const float* vec, float* nrm) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *pos = hh, *R = hh + 3, *size = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float col[3] = {R[2], R[5], R[8]};
  const float bs = size[3] * 0.5f, ts = size[2] * 0.5f;
  float bsz[3] = {size[0], size[1], bs}, tsz[3] = {size[0], size[1], ts}, bpos[3], tpos[3], allb[6], all[6], nb[3],
        nt[3];
  for (int k = 0; k < 3; k++) { bpos[k] = pos[k] - col[k] * bs; tpos[k] = pos[k] + col[k] * ts; }
  float x = tr_box(bpos, R, bsz, pnt, vec, allb, nb);
  const float top = tr_box(tpos, R, tsz, pnt, vec, all, nt);
  if (top < 0.f) { for (int k = 0; k < 3; k++) nrm[k] = nb[k]; return x; }
  float dif[3] = {pnt[0] - pos[0], pnt[1] - pos[1], pnt[2] - pos[2]}, lp[3], lv[3];
  mtv3(R, dif, lp);
  mtv3(R, vec, lv);
  const float sg = lv[2] >= 0.f ? 1.f : -1.f, a = -1.f / (sg + lv[2]), b = lv[0] * lv[1] * a;
  const float b0[3] = {1.f + sg * lv[0] * lv[0] * a, sg * b, -sg * lv[0]}, b1[3] = {b, sg + lv[1] * lv[1] * a, -lv[1]};
  float s0 = 0.f, s1 = top;
  for (int i = 0; i < 6; i++)
    if (all[i] > s1) { s0 = top; s1 = all[i]; }
  const float dx = tr_div(2.f * size[0], float(ncol - 1)), dy = tr_div(2.f * size[1], float(nrow - 1));
  const float SX0 = tr_div(lp[0] + s0 * lv[0] + size[0], dx), SX1 = tr_div(lp[0] + s1 * lv[0] + size[0], dx);
  const float SY0 = tr_div(lp[1] + s0 * lv[1] + size[1], dy), SY1 = tr_div(lp[1] + s1 * lv[1] + size[1], dy);
  const int cmin = max(0, int(floorf(fminf(SX0, SX1)) - 1.f)), cmax = min(ncol - 1, int(ceilf(fmaxf(SX0, SX1)) + 1.f));
  const int rmin = max(0, int(floorf(fminf(SY0, SY1)) - 1.f)), rmax = min(nrow - 1, int(ceilf(fmaxf(SY0, SY1)) + 1.f));
  float nl[3] = {0.f, 0.f, 0.f};
  if (x >= 0.f) mtv3(R, nb, nl);
  for (int r = rmin; r < rmax; r++)
    for (int c = cmin; c < cmax; c++) {
      const float x0 = dx * float(c) - size[0], x1 = dx * float(c + 1) - size[0];
      const float y0 = dy * float(r) - size[1], y1 = dy * float(r + 1) - size[1];
      const float h00 = hd[r * ncol + c] * size[2], h10 = hd[r * ncol + c + 1] * size[2];
      const float h11 = hd[(r + 1) * ncol + c + 1] * size[2], h01 = hd[(r + 1) * ncol + c] * size[2];
      const float va[3] = {x0, y0, h00}, vb[3] = {x1, y0, h10}, vc[3] = {x1, y1, h11}, vd[3] = {x0, y1, h01};
      float nt2[3];
      float sol = tr_tri(va, vb, vc, lp, lv, b0, b1, nt2);
      if (sol >= 0.f && (x < 0.f || sol < x)) { x = sol; for (int k = 0; k < 3; k++) nl[k] = nt2[k]; }
      sol = tr_tri(va, vc, vd, lp, lv, b0, b1, nt2);
      if (sol >= 0.f && (x < 0.f || sol < x)) { x = sol; for (int k = 0; k < 3; k++) nl[k] = nt2[k]; }
    }
  for (int i = 0; i < 4; i++) {
    if (!(all[i] >= 0.f && (all[i] < x || x < 0.f))) continue;
    const float z = tr_div(lp[2] + all[i] * lv[2], size[2]);
    float y, y0, z0, z1;
    if (i < 2) {
      y = tr_div(lp[1] + all[i] * lv[1] + size[1], dy);
      y0 = fmaxf(0.f, fminf(float(nrow - 2), floorf(y)));
      const int k0 = int(rintf(y0)), k1 = int(rintf(y0 + 1.f));
      z0 = i == 1 ? hd[k0 * ncol + ncol - 1] : hd[k0 * ncol];
      z1 = i == 1 ? hd[k1 * ncol + ncol - 1] : hd[k1 * ncol];
    } else {
      y = tr_div(lp[0] + all[i] * lv[0] + size[0], dx);
      y0 = fmaxf(0.f, fminf(float(ncol - 2), floorf(y)));
      const int k0 = int(rintf(y0)), k1 = int(rintf(y0 + 1.f));
      z0 = i == 3 ? hd[k0 + (nrow - 1) * ncol] : hd[k0];
      z1 = i == 3 ? hd[k1 + (nrow - 1) * ncol] : hd[k1];
    }
    if (z < z0 * (y0 + 1.f - y) + z1 * (y - y0)) {
      x = all[i];
      nl[0] = float(i == 1) - float(i == 0); nl[1] = float(i == 3) - float(i == 2); nl[2] = 0.f;
    }
  }
  if (x >= 0.f) mv3(R, nl, nrm);
  else for (int k = 0; k < 3; k++) nrm[k] = 0.f;
  return x;
}

// n rays (origins pnt, unit directions vec, world, 3 floats each) against the terrain: dist (the nearest hit; -1 for
// none or beyond maxd) and nrm (its world normal, 0 for none); the elements in the grid cells along the segment
// pnt .. pnt + maxd vec, row by row from the origin's: in each grid row, the columns the segment crosses in that row's
// band (padded by TR_PAD on every side, so a hit on a cell boundary finds its element), and no further row once the
// nearest hit is nearer than the row's entry (a long slanted ray visits about its length in cells, not its bounding
// box's area); a heightfield is measured once per ray (tr_hfield walks the whole ray over it, whatever the cell)
#define TR_PAD 1e-3f
__global__ void k_terrain_rays(int n, const float* pnt, const float* vec, float maxd, float* dist, float* nrm) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float *p = pnt + 3 * i, *v = vec + 3 * i;
  float best = -1.f, bn[3] = {0.f, 0.f, 0.f};
  if (g_ter.grid != nullptr) {
    const float x0 = g_ter.grid[0], y0 = g_ter.grid[1], ic = g_ter.grid[2], cell = 1.f / ic;
    const int nx = int(g_ter.grid[3]), ny = int(g_ter.grid[4]), nbox = int(g_ter.grid[5]);
    const float ey = p[1] + maxd * v[1];
    const int ra = int(floorf((p[1] - TR_PAD - y0) * ic)), rb = int(floorf((p[1] + TR_PAD - y0) * ic));
    const int ea = int(floorf((ey - TR_PAD - y0) * ic)), eb = int(floorf((ey + TR_PAD - y0) * ic));
    unsigned long long hf_seen[2] = {0ull, 0ull};
    const bool up = v[1] >= 0.f;  // rows in the order the ray passes them
    const int rlo = max(0, min(ra, ea)), rhi = min(ny - 1, max(rb, eb));
    for (int j = 0; j <= rhi - rlo; j++) {
      const int r = up ? rlo + j : rhi - j;
      // the segment's parameters in the padded band of row r, then its x extent there
      const float yb0 = y0 + float(r) * cell - TR_PAD, yb1 = y0 + float(r + 1) * cell + TR_PAD;
      float t0 = 0.f, t1 = maxd;
      if (fabsf(v[1]) > 1e-12f) {
        float ta = (yb0 - p[1]) / v[1], tb = (yb1 - p[1]) / v[1];
        t0 = fmaxf(t0, fminf(ta, tb)); t1 = fminf(t1, fmaxf(ta, tb));
      } else if (p[1] < yb0 || p[1] > yb1) continue;
      if (t0 > t1) continue;
      if (best >= 0.f && best < t0) break;  // every later row is entered beyond the nearest hit
      const float xa = p[0] + t0 * v[0], xb = p[0] + t1 * v[0];
      const int c0 = max(0, int(floorf((fminf(xa, xb) - TR_PAD - x0) * ic)));
      const int c1 = min(nx - 1, int(floorf((fmaxf(xa, xb) + TR_PAD - x0) * ic)));
      for (int c = c0; c <= c1; c++)
        for (int k = g_ter.cstart[r * nx + c]; k < g_ter.cstart[r * nx + c + 1]; k++) {
          const int e = g_ter.citems[k];
          float all[6], nn[3], d;
          if (e < nbox) { const float* b = g_ter.box + 15 * e; d = tr_box(b, b + 3, b + 12, p, v, all, nn); }
          else {  // a heightfield spans many cells: each one is measured once per ray (the first 128 heightfields)
            const int j = e - nbox;
            if (j < 128) {
              const unsigned long long bit = 1ull << (j & 63);
              if (hf_seen[j >> 6] & bit) continue;
              hf_seen[j >> 6] |= bit;
            }
            d = tr_hfield(j, p, v, nn);
          }
          if (d >= 0.f && (best < 0.f || d < best)) { best = d; for (int q = 0; q < 3; q++) bn[q] = nn[q]; }
        }
    }
  }
  if (best > maxd) best = -1.f;
  dist[i] = best;
  for (int q = 0; q < 3; q++) nrm[3 * i + q] = best >= 0.f ? bn[q] : 0.f;
}

