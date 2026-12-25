__device__ __forceinline__ float tr_div(float x, float y) { return x / (y != 0.f ? y : TR_MINVAL); }

// _ray_quad: the first non-negative solution of a x^2 + 2 b x + c = 0, else -1
__device__ __forceinline__ float tr_quad(float a, float b, float c) {
  float det = b * b - a * c;
  if (det < TR_MINVAL) return -1.f;
  det = sqrtf(det);
  const float den = tr_div(1.f, a), x0 = (-b - det) * den, x1 = (-b + det) * den;
  return x0 >= 0.f ? x0 : (x1 >= 0.f ? x1 : -1.f);
}

// ray_box: box at pos with rotation R (row major) and half sizes sz; all[6]: per side solutions (or -1), nrm: world
__device__ float tr_box(const float* pos, const float* R, const float* sz, const float* pnt, const float* vec, float* all,
                        float* nrm) {
  for (int i = 0; i < 6; i++) all[i] = -1.f;
  for (int k = 0; k < 3; k++) nrm[k] = 0.f;
  float dif[3] = {pnt[0] - pos[0], pnt[1] - pos[1], pnt[2] - pos[2]};
  if (tr_quad(dot3(vec, vec), dot3(vec, dif), dot3(dif, dif) - dot3(sz, sz)) < 0.f) return -1.f;  // bounding sphere
  float lp[3], lv[3];
  mtv3(R, dif, lp);
  mtv3(R, vec, lv);
  float x = -1.f;
  int fa = -1, fs = -1;
  for (int i = 0; i < 3; i++) {
    if (!(fabsf(lv[i]) > TR_MINVAL)) continue;
    for (int side = -1; side < 2; side += 2) {
      const float sol = (float(side) * sz[i] - lp[i]) / lv[i];
      if (sol >= 0.f) {
        const int i0 = i == 0 ? 1 : 0, i1 = i == 2 ? 1 : 2;
        const float p0 = lp[i0] + sol * lv[i0], p1 = lp[i1] + sol * lv[i1];
        if (fabsf(p0) <= sz[i0] && fabsf(p1) <= sz[i1]) {
          if (x < 0.f || sol < x) { x = sol; fa = i; fs = side; }
          all[2 * i + (side + 1) / 2] = sol;
        }
      }
    }
  }
  if (x >= 0.f) {
    float nl[3] = {0.f, 0.f, 0.f};
    nl[fa] = float(fs);
    mv3(R, nl, nrm);
  }
  return x;
}

// _ray_triangle (local frame; b0, b1: _orthogonal_basis of the ray direction)
__device__ float tr_tri(const float* v0, const float* v1, const float* v2, const float* pnt, const float* vec,
                        const float* b0, const float* b1, float* nrm) {
  float d0[3], d1[3], d2[3];
  for (int k = 0; k < 3; k++) { d0[k] = v0[k] - pnt[k]; d1[k] = v1[k] - pnt[k]; d2[k] = v2[k] - pnt[k]; }
  const float p00 = dot3(d0, b0), p01 = dot3(d0, b1), p10 = dot3(d1, b0), p11 = dot3(d1, b1), p20 = dot3(d2, b0),
              p21 = dot3(d2, b1);
  if ((p00 > 0.f && p10 > 0.f && p20 > 0.f) || (p00 < 0.f && p10 < 0.f && p20 < 0.f) ||
      (p01 > 0.f && p11 > 0.f && p21 > 0.f) || (p01 < 0.f && p11 < 0.f && p21 < 0.f))
    return -1.f;
  const float A00 = p00 - p20, A10 = p10 - p20, A01 = p01 - p21, A11 = p11 - p21, bb0 = -p20, bb1 = -p21;
  const float det = A00 * A11 - A10 * A01;
  if (fabsf(det) < TR_MINVAL) return -1.f;
  const float t0 = (A11 * bb0 - A10 * bb1) / det, t1 = (-A01 * bb0 + A00 * bb1) / det;
  if (t0 < 0.f || t1 < 0.f || t0 + t1 > 1.f) return -1.f;
  float e0[3], e1[3], e2[3], n[3];
  for (int k = 0; k < 3; k++) { e0[k] = v0[k] - v2[k]; e1[k] = v1[k] - v2[k]; e2[k] = pnt[k] - v2[k]; }
  cross(e0, e1, n);
  const float den = dot3(vec, n);
  if (fabsf(den) < TR_MINVAL) return -1.f;
  const float dist = -dot3(e2, n) / den, il = rsqrtf(dot3(n, n));
  for (int k = 0; k < 3; k++) nrm[k] = n[k] * il;
  return dist >= 0.f ? dist : -1.f;
}
