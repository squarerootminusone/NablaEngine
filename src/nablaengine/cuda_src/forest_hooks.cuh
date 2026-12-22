// @section adj_capbox
  if ((t1 == 1 || t1 == 2) && t2 == 3) {  // sphere-box / capsule-box contact `slot` (model_hooks.capbox_hooks): the
    // forward's RF arithmetic replayed (the forward's bits), then over duals (D1, the same values) once per pose
    // direction of each geom (cb_dir_vjp): exact distance, position and normal tangents
#if CB_COOP_ON
    if (cot) return 0;  // (the VJP: adj_contacts' cooperative pass, cb_coop)
#endif
    float R2[9], a1[3] = {0.f, 0.f, 1.f}, nrm[3];
    quat2mat(q2, R2);
    if (t1 == 2) zaxis_rn(q1, a1);
    {  // (over RF: the forward's arithmetic, the values of the D1 replays without their tangents)
      RF P1[3], A1[3], P2[3], Q2[9], dd, pp[3], nn[3];
      for (int k = 0; k < 3; k++) { P1[k] = RF(p1[k]); A1[k] = RF(a1[k]); P2[k] = RF(p2[k]); }
      for (int k = 0; k < 9; k++) Q2[k] = RF(R2[k]);
      if (!cb_slot_t<RF>(t1, slot, P1, A1, sz1, P2, Q2, sz2, &dd, pp, nn)) return -1;
      *dist = dd.v;
      for (int k = 0; k < 3; k++) { pos[k] = pp[k].v; nrm[k] = nn[k].v; }
    }
    make_frame(nrm, fr);
    if (!(-0.5f < nrm[1] && nrm[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    if (cot) {
      float nbar[3];
      make_frame_vjp(fr, cot + 4, nbar);
      for (int j = 0; j < 12; j++) gb[j] = cb_dir_vjp(t1, slot, j, p1, a1, sz1, p2, R2, sz2, cot, nbar);
    }
    return br;
  }
// @section cb_dir_vjp
// (model_hooks.CB_DIR_VJP) pose direction j of a sphere-box / capsule-box contact's VJP, gb[j]
__device__ __noinline__ float cb_dir_vjp(int t1, int slot, int j, const float* p1, const float* a1, const float* sz1,
                                         const float* p2, const float* R2, const float* sz2, const float* cot,
                                         const float* nbar) {
  const int b = j / 6, a = j % 3;
  const bool rot = (j % 6) >= 3;
  if (t1 == 1 && b == 0 && rot) return 0.f;  // (a sphere's contact does not turn with it: gb stays 0)
  float e[3] = {0.f, 0.f, 0.f}, ta[3];
  e[a] = 1.f;
  cross(e, a1, ta);
  D1 P1[3], A1[3], P2[3], Q2[9], dd, pp[3], nn[3];
  for (int k = 0; k < 3; k++) {
    P1[k] = D1(p1[k], !rot && b == 0 && k == a ? 1.f : 0.f);
    A1[k] = D1(a1[k], rot && b == 0 ? ta[k] : 0.f);
    P2[k] = D1(p2[k], !rot && b == 1 && k == a ? 1.f : 0.f);
  }
  for (int c = 0; c < 3; c++) {  // ([e_a] R)_rc = (e_a x R_col c)_r
    float col[3] = {R2[c], R2[3 + c], R2[6 + c]}, x[3];
    cross(e, col, x);
    for (int r = 0; r < 3; r++) Q2[3 * r + c] = D1(R2[3 * r + c], rot && b == 1 ? x[r] : 0.f);
  }
  cb_slot_t<D1>(t1, slot, P1, A1, sz1, P2, Q2, sz2, &dd, pp, nn);
  float g = cot[0] * dd.d;
  for (int k = 0; k < 3; k++) g += cot[1 + k] * pp[k].d + nbar[k] * nn[k].d;
  return g;
}

// @section adj_box_box_prim
  if (t1 == 3 && t2 == 3) {  // box-box, the separating-axis primitive (nablaengine.boxbox): the contact's distance,
    // position and normal differentiated in forward mode (D1) along the 12 pose directions (positions; rotations
    // about the world axes, dR = [e] R), with the collision's branches fixed by the values
    float R1[9], R2[9], nrm[3];
    quat2mat(q1, R1);
    quat2mat(q2, R2);
    {
      D1 P1[3], Q1[9], P2[3], Q2[9], dd, pp[3], nn[3];
      for (int k = 0; k < 3; k++) { P1[k] = D1(p1[k]); P2[k] = D1(p2[k]); }
      for (int k = 0; k < 9; k++) { Q1[k] = D1(R1[k]); Q2[k] = D1(R2[k]); }
      if (!bb_slot_t<D1>(P1, Q1, sz1, P2, Q2, sz2, slot, &dd, pp, nn)) return -1;
      *dist = dd.v;
      for (int k = 0; k < 3; k++) { pos[k] = pp[k].v; nrm[k] = nn[k].v; }
    }
    make_frame(nrm, fr);
    if (!(-0.5f < nrm[1] && nrm[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    if (cot) {
      float nbar[3];
      make_frame_vjp(fr, cot + 4, nbar);
      for (int j = 0; j < 12; j++) {
        D1 P1[3], Q1[9], P2[3], Q2[9], dd, pp[3], nn[3];
        const int b = j / 6, a = j % 3;
        const bool rot = (j % 6) >= 3;
        for (int k = 0; k < 3; k++) {
          P1[k] = D1(p1[k], !rot && b == 0 && k == a ? 1.f : 0.f);
          P2[k] = D1(p2[k], !rot && b == 1 && k == a ? 1.f : 0.f);
        }
        for (int r = 0; r < 3; r++)
          for (int c = 0; c < 3; c++) {  // ([e_a] R)_rc = (e_a x R_col c)_r
            const float* R = b ? R2 : R1;
            float e[3] = {0.f, 0.f, 0.f}, col[3] = {R[c], R[3 + c], R[6 + c]}, x[3];
            e[a] = 1.f;
            cross(e, col, x);
            Q1[3 * r + c] = D1(R1[3 * r + c], rot && b == 0 ? x[r] : 0.f);
            Q2[3 * r + c] = D1(R2[3 * r + c], rot && b == 1 ? x[r] : 0.f);
          }
        bb_slot_t<D1>(P1, Q1, sz1, P2, Q2, sz2, slot, &dd, pp, nn);
        gb[j] = cot[0] * dd.d;
        for (int k = 0; k < 3; k++) gb[j] += cot[1 + k] * pp[k].d + nbar[k] * nn[k].d;
      }
    }
    return br;
  }
// @section adj_mesh
#if HAS_MESH
// a mesh pair's contact (model_hooks): plane_mesh or convex_pair replayed over duals (cvd) once per pose direction
// (positions; rotations about the world axes, dR = [e] R) with the branches fixed by the values: the contact slot's
// distance, position and frame (j = -1) and their exact tangents (gb, adj_contact_geom's layout). Plane-mesh: the
// replay pass records the slot's vertex in *mvid (adj_contact_one's lane variable, -1 before its replay call) and the
// pose directions' passes evaluate only the slot's expression from it (plane_mesh_hooks); the VJP's call (cot) after
// the replay skips its own replay pass (dist, pos, fr are not read there: zeros)
__device__ __noinline__ int adj_mesh_geom(int g1i, int t1, int g2i, int t2, int slot, const float* p1, const float* q1,
                                          const float* p2, const float* q2, float* dist, float* pos, float* fr,
                                          float* nu, const float* cot, float* gb, int* mvid) {
  float R1[9], R2[9];
  quat2mat(q1, R1);
  quat2mat(q2, R2);
  *nu = __int_as_float(0x7f800000);
  const bool once = t1 == 0 && cot && *mvid >= 0;  // (the replay call's vertex)
  if (once) {
    *dist = 0.f;
    for (int k = 0; k < 3; k++) pos[k] = 0.f;
    for (int k = 0; k < 9; k++) fr[k] = 0.f;
  }
  for (int j = once ? 0 : -1; j < (cot ? 12 : 0); j++) {
    cvd::real P1[3], Q1[9], P2[3], Q2[9];
    const int b = j < 0 ? -1 : j / 6, a = j < 0 ? 0 : j % 3;
    const bool rot = j >= 0 && (j % 6) >= 3;
    for (int k = 0; k < 3; k++) {
      P1[k] = D1(p1[k], !rot && b == 0 && k == a ? 1.f : 0.f);
      P2[k] = D1(p2[k], !rot && b == 1 && k == a ? 1.f : 0.f);
    }
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) {
        const float* R = b == 1 ? R2 : R1;
        float e[3] = {0.f, 0.f, 0.f}, col[3] = {R[c], R[3 + c], R[6 + c]}, x[3];
        e[a] = 1.f;
        cross(e, col, x);
        Q1[3 * r + c] = D1(R1[3 * r + c], rot && b == 0 ? x[r] : 0.f);
        Q2[3 * r + c] = D1(R2[3 * r + c], rot && b == 1 ? x[r] : 0.f);
      }
    cvd::DSink o;
    if (t1 == 0) {
      float n0[3];
      zaxis_rn(q1, n0);  // the plane's normal: the forward's value (collide_pair), the z axis's tangent
      cvd::real nn[3] = {D1(n0[0], Q1[2].d), D1(n0[1], Q1[5].d), D1(n0[2], Q1[8].d)};
      cvd::plane_mesh(P1, nn, g2i, P2, Q2, o);
    } else {
      cvd::convex_pair(g1i, t1, P1, Q1, g2i, t2, P2, Q2, o);
    }
    int i = 0;
    while (i < o.n && o.slot[i] != slot) i++;
    if (i == o.n) return -1;
    if (j < 0) {
      *dist = o.dist[i].v;
      for (int k = 0; k < 3; k++) pos[k] = o.pos[i][k].v;
      for (int k = 0; k < 9; k++) fr[k] = o.fr[i][k].v;
    } else {
      gb[j] = cot[0] * o.dist[i].d;
      for (int k = 0; k < 3; k++) gb[j] += cot[1 + k] * o.pos[i][k].d;
      for (int k = 0; k < 9; k++) gb[j] += cot[4 + k] * o.fr[i][k].d;
    }
  }
  return (-0.5f < fr[1] && fr[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
}
#endif
