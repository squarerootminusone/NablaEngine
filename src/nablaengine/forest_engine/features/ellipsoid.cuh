// @section device

// ellipsoid contacts (forest_engine.ellipsoid): MuJoCo Warp's plane_ellipsoid over a scalar type
// plane (point pp, unit normal n) and ellipsoid (centre c, rotation R row-major, radii sz): dist, pos
template <class T>
__device__ void ell_plane_t(const T* pp, const T* n, const T* c, const T* R, const T* sz, T* dist, T* pos) {
  T s[3];
  for (int k = 0; k < 3; k++) s[k] = (R[k] * n[0] + R[3 + k] * n[1] + R[6 + k] * n[2]) * sz[k];  // (R' n) * size
  T l = t_sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
  for (int k = 0; k < 3; k++) s[k] = (l > 0.f ? -(s[k] / l) : T(0.f)) * sz[k];  // -normalize(.) * size
  for (int k = 0; k < 3; k++) pos[k] = c[k] + (R[3 * k] * s[0] + R[3 * k + 1] * s[1] + R[3 * k + 2] * s[2]);
  T d[3] = {pos[0] - pp[0], pos[1] - pp[1], pos[2] - pp[2]};
  *dist = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
  for (int k = 0; k < 3; k++) pos[k] = pos[k] - n[k] * *dist * 0.5f;
}
// the forward's and the replay's single float copies: the geom's rotation matrix (columns: q rotating the axes), the
// contact
__device__ __noinline__ void ell_mat(const float* q, float* R) {
  for (int k = 0; k < 3; k++) {
    float e[3] = {0.f, 0.f, 0.f}, col[3];
    e[k] = 1.f;
    qrot(q, e, col);
    for (int r = 0; r < 3; r++) R[3 * r + k] = col[r];
  }
}
__device__ __noinline__ void ell_plane(const float* pp, const float* n, const float* c, const float* R, const float* sz,
                                       float* dist, float* pos) {
  ell_plane_t<float>(pp, n, c, R, sz, dist, pos);
}

// @section fwd_plane
    else if (t2 == 7) {  // plane-ellipsoid (forest_engine.ellipsoid)
      float R[9], fr[9], dist, pos[3];
      ell_mat(q2, R);
      ell_plane(p1, n, p2, R, sz2, &dist, pos);
      make_frame(n, fr);
      if (dist < 0.f) add_contact(s, pair, 0, dist, pos, fr);
    }
// @section adj_plane
    if (t2 == 7) {  // plane-ellipsoid (forest_engine.ellipsoid): the forward's contact, then its VJP over duals (the
      // ellipsoid's 6 pose directions; the frame is the plane's)
      float R[9];
      ell_mat(q2, R);
      ell_plane(p1, n, p2, R, sz2, dist, pos);
      make_frame(n, fr);
      if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
      if (cot) {
        D1 P[3], N[3], S[3];
        for (int t = 0; t < 3; t++) { P[t] = D1(p1[t]); N[t] = D1(n[t]); S[t] = D1(sz2[t]); }
        for (int j = 0; j < 6; j++) {
          float ea[3] = {0.f, 0.f, 0.f};
          ea[j % 3] = 1.f;
          D1 C[3], RR[9], dd, pp[3];
          for (int t = 0; t < 3; t++) C[t] = D1(p2[t], j < 3 && t == j ? 1.f : 0.f);
          for (int k = 0; k < 3; k++) {  // column k rotates: ea x col_k
            float col[3] = {R[k], R[3 + k], R[6 + k]}, tc[3];
            cross(ea, col, tc);
            for (int r = 0; r < 3; r++) RR[3 * r + k] = D1(R[3 * r + k], j >= 3 ? tc[r] : 0.f);
          }
          ell_plane_t<D1>(P, N, C, RR, S, &dd, pp);
          float gj = cot[0] * dd.d;
          for (int t = 0; t < 3; t++) gj += cot[1 + t] * pp[t].d;
          gb[6 + j] = gj;
        }
      }
      return br;
    }
