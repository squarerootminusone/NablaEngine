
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
// the Newton Hessian into s.L (see below); world, grp: the contacts against the world and their groups by body, per 32
// contacts (substep_post)
template <class S>
__device__ __forceinline__ void hessian(S& s, int ncon, const unsigned (&world)[CPL], const unsigned (&grp)[CPL],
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
  unsigned act[CPL];  // contacts with a quadratic row
#pragma unroll
  for (int q = 0; q < CPL; q++) {
    const int c0 = 32 * q;
    int c = c0 + lane;
    bool on = false;
    if (c < ncon) {
      int r0 = s.con_row[c], nr = s.con_nrow[c];
      float d[2 * CD - 2];
#pragma unroll
      for (int k = 0; k < 2 * CD - 2; k++) {  // curvatures; the loads read a valid row either way (con_row is set only when
        int r = nr > k ? r0 + k : 0;  // nr > 0), so there are no branches
        float jar = s.efc_jar[r], D = s.efc_D[r];
        d[k] = nr > k && jar < 0.f ? D : 0.f;
      }
      float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3], mu = s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f;
      s.con_C[c][0] = d0 + d1 + d2 + d3;
      s.con_C[c][1] = mu * (d0 - d1); s.con_C[c][2] = mu * mu * (d0 + d1);
      s.con_C[c][3] = mu * (d2 - d3); s.con_C[c][4] = mu * mu * (d2 + d3);
#if HAS_CONDIM4  // the spin rows n +- mus r (r: the normal's angular row)
      {
        const float mus = s.con_dim[c] == 4 ? PMUS(s.con_pair[c]) : 0.f;
        s.con_C[c][0] += d[4] + d[5];
        s.con_C[c][5] = mus * (d[4] - d[5]); s.con_C[c][6] = mus * mus * (d[4] + d[5]);
      }
#endif
#if HAS_CONDIM6 && !defined(ELLIPTIC)  // the rolling rows n +- mur r_t (r_t: the tangents' angular rows)
      {
        const float mur = nr > 6 ? PMUR(s.con_pair[c]) : 0.f;
        s.con_C[c][0] += d[6] + d[7] + d[8] + d[9];
        s.con_C[c][7] = mur * (d[6] - d[7]); s.con_C[c][8] = mur * mur * (d[6] + d[7]);
        s.con_C[c][9] = mur * (d[8] - d[9]); s.con_C[c][10] = mur * mur * (d[8] + d[9]);
      }
#endif
      on = s.con_C[c][0] != 0.f;  // C_nn is the sum of the curvatures
    }
    act[q] = __ballot_sync(0xffffffffu, on);
  }
  SUBPROF(27);
#pragma unroll
  for (int k = 0; k < (NTRI + 31) / 32; k++) if (lane + 32 * k < NTRI) s.L[lane + 32 * k] = mv[k];
  const int ndof = uniform_int(s.nefc_dof, 8);
  if (NFLOSS == 0) {  // limit rows only: one per dof, distinct diagonal entries, each added by its row's lane
    __syncwarp();     // (after the copy)
    for (int r = lane; r < ndof; r += 32) {
      float ds, dd, c;
      row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
      s.L[TRI(s.efc_a[r], s.efc_a[r])] += dd;
    }
  } else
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
#if FEAT_EQUALITY
  eq_hessian(s, lane);  // the equality rows
  __syncwarp();
#endif
  SUBPROF(28);
  // the contacts on the lower triangles of their supports (dofs ascending: dof[a] >= dof[b]): first the world
  // contacts, a group (one body, one support) at a time, then each contact between two bodies. Per lane and set: the
  // pairs (a, b) of one column b, H_ab = J_a' G_b with G_b = C J_b once per contact, summed over the group before the
  // update of L
  for (int pass = 0; pass < 2; pass++)  // the world contacts (all of them), then the others
#pragma unroll
  for (int q = 0; q < CPL; q++)
  for (unsigned m = act[q] & (pass ? ~world[q] : world[q]); m;) {
    const bool w = pass == 0;
    const int c0 = 32 * q;  // contacts c0 + i, i in gm
    int c = __ffs(m) - 1;
    unsigned gw = __ballot_sync(0xffffffffu, (grp[q] >> c) & 1u), gm = w ? m & gw : 1u << c;  // c's group
    m &= ~gm;
    if (!w) __syncwarp();  // between two bodies: fenced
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
#if HAS_CONDIM4
        const float* Jr = s.con_J[cc][3];
        const float j3 = Jr[b], g3 = C[5] * j0 + C[6] * j3;
        g0 += C[5] * j3;
#endif
#if HAS_CONDIM6 && !defined(ELLIPTIC)
        const float *Jp = s.con_J[cc][4], *Jq = s.con_J[cc][5];
        const float j4 = Jp[b], j5 = Jq[b], g4 = C[7] * j0 + C[8] * j4, g5 = C[9] * j0 + C[10] * j5;
        g0 += C[7] * j4 + C[9] * j5;
#endif
#pragma unroll
        for (int t = 0; t < 3; t++) {
          int a = ha[k][t];
          hv[t] = fmaf(Jb[a], g2, fmaf(Ja[a], g1, fmaf(Jn[a], g0, hv[t])));
#if HAS_CONDIM4
          hv[t] = fmaf(Jr[a], g3, hv[t]);
#endif
#if HAS_CONDIM6
          hv[t] = fmaf(Jq[a], g5, fmaf(Jp[a], g4, hv[t]));
#endif
        }
      }
#pragma unroll
      for (int t = 0; t < 3; t++) if (nd > hthr[k][t]) s.L[he[t]] = lv[t] + hv[t];
    }
  }
}

