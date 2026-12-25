// @section geometry

// ---- terrain (nablaengine.terrain): static boxes and heightfields in global memory, shared by every world ----
// set by <unit>_set_terrain (terrain.pack's arrays on the device); grid == nullptr: no terrain uploaded
struct TerrainPtrs {
  const float* box;    // (nbox, 15): pos, rot (row major), half sizes
  const float* hfh;    // (nhf, 16): pos, rot, MuJoCo hfield_size (x, y radius, z scale, z bottom)
  const int* hfi;      // (nhf, 4): nrow, ncol, data address, 0
  const float* hfd;    // heights, MuJoCo's normalised data (times hfield_size z)
  const float* grid;   // x0, y0, 1 / cell, nx, ny, nbox
  const int* cstart;   // (nx ny + 1) cell offsets into citems
  const int* citems;   // element indices: box i, or nbox + heightfield j
  const int* ecell;    // (n, 2) each element's first cell
};
__device__ TerrainPtrs g_ter;
// the block's world's object slots (TERRAIN_NOBJ x 15 floats in com after the COM offset; one world per block), set
// by the kernels as they read com
__shared__ const float* dk_obj;
// a box of the terrain (e < OBJ_E0) or the world's object slot e - OBJ_E0
__device__ __forceinline__ const float* ter_box(int e) { return e >= OBJ_E0 ? dk_obj + 15 * (e - OBJ_E0) : g_ter.box + 15 * e; }

// height and upward unit normal of the heightfield triangle below local (x, y) (NablaMimic: cells split along MuJoCo's
// diagonal, (c, r)-(c+1, r+1), as mjc_ConvexHField's prisms, MuJoCo Warp's and mj_rayHfield; it was the other one,
// which on a curved surface moves heights and normals by the cell's twist); false outside the grid
__device__ __forceinline__ bool hfield_surface(const float* hs, const float* hd, int nrow, int ncol, float x, float y,
                                               float* h, float* n) {
  float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  float fc = (x + hs[0]) / dx, fr = (y + hs[1]) / dy;
  if (fc < 0.f || fr < 0.f || fc > float(ncol - 1) || fr > float(nrow - 1)) return false;
  int c0 = min(int(floorf(fc)), ncol - 2), r0 = min(int(floorf(fr)), nrow - 2);
  float u = fc - float(c0), v = fr - float(r0);
  float h00 = hd[r0 * ncol + c0] * hs[2], h10 = hd[r0 * ncol + c0 + 1] * hs[2];
  float h01 = hd[(r0 + 1) * ncol + c0] * hs[2], h11 = hd[(r0 + 1) * ncol + c0 + 1] * hs[2];
  float t[3];
  if (v <= u) {  // (the triangle h00 h10 h11)
    *h = h00 + u * (h10 - h00) + v * (h11 - h10);
    t[0] = -dy * (h10 - h00); t[1] = -dx * (h11 - h10); t[2] = dx * dy;
  } else {  // (the triangle h00 h11 h01)
    *h = h00 + u * (h11 - h01) + v * (h01 - h00);
    t[0] = -dy * (h11 - h01); t[1] = -dx * (h01 - h00); t[2] = dx * dy;
  }
  float il = rsqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
  for (int k = 0; k < 3; k++) n[k] = t[k] * il;
  return true;
}

// The terrain contacts' geometry, shared by the forward and the adjoint's replay (adjoint_contact.TERRAIN_DEVICE):
// one __noinline__ copy of each, so the replay computes the forward's bits (the native heightfield contacts instead are
// explicitly rounded and inlined into both: TERRAIN_HF_NATIVE below). A contact's tape slot is k | element << 8
// (k: capsule_box's candidate, or the heightfield sample point; element: box i, or nbox + heightfield j)

// sphere (centre sp, radius r) against terrain box b (15 words): sphere_box with the normal from the box towards the
// sphere
__device__ __noinline__ void terrain_sphere_box(const float* sp, float r, const float* b, float* dist, float* pos,
                                                float* n) {
  sphere_box(sp, r, b, b + 3, b + 12, dist, pos, n);
  for (int k = 0; k < 3; k++) n[k] = -n[k];
}

// centre of capsule_box's candidate sphere at segment parameter seg (capbox_segs), as capsule_box computes it
__device__ __noinline__ void capbox_point(const float* cp, const float* axisw, float hl, const float* b, float seg,
                                          float* ce) {
  const float *bp = b, *R = b + 3;
  float d[3] = {cp[0] - bp[0], cp[1] - bp[1], cp[2] - bp[2]}, pos[3], axis[3], lc[3], t[3];
  mtv3(R, d, pos);
  mtv3(R, axisw, axis);
  for (int k = 0; k < 3; k++) lc[k] = pos[k] + axis[k] * hl * seg;
  mv3(R, lc, t);
  for (int k = 0; k < 3; k++) ce[k] = bp[k] + t[k];
}

// capsule_box's candidate spheres for a terrain box b (capbox_segs) with a fast path for the common case, a capsule
// resting on a box's top: both ends above the box's local +z face and inside its footprint by more than 1 mm. There
// capsule_box's search ends with the lower end (the -1 end on a tie) against that face (no edge is nearer: they are
// at least 1 mm away horizontally), and the second candidate is the other end (its exits from the face's footprint
// lie beyond the segment): segs = (lower, other), the same values as capbox_segs without its edge search
__device__ __noinline__ int terrain_capbox_segs(const float* cp, const float* axisw, float hl, const float* b,
                                                float* segs) {
  const float *bp = b, *R = b + 3, *bs = b + 12;
  float d[3] = {cp[0] - bp[0], cp[1] - bp[1], cp[2] - bp[2]}, pos[3], axis[3], dz[2];
  mtv3(R, d, pos);
  mtv3(R, axisw, axis);
  bool fast = true;
  for (int e = 0; e < 2 && fast; e++) {
    float tip[3];
    for (int j = 0; j < 3; j++) tip[j] = pos[j] + float(2 * e - 1) * (axis[j] * hl);
    fast = fabsf(tip[0]) <= bs[0] - 1e-3f && fabsf(tip[1]) <= bs[1] - 1e-3f && tip[2] > bs[2];
    dz[e] = (bs[2] - tip[2]) * (bs[2] - tip[2]);
  }
  if (!fast) return capbox_segs(cp, axisw, hl, bp, R, bs, segs);
  segs[0] = dz[1] < dz[0] ? 1.f : -1.f;
  segs[1] = -segs[0];
  return 2;
}

// robot geom g (sphere or capsule, pose gx / gq) against terrain box e. Broad phase: the geom's bounding sphere
// against the oriented box (the squared distance from the geom's centre to the box, in the box's frame, against the
// bounding radius squared, with a relative margin of 2e-4 and 1e-6 m^2: conservative, a contact needs the geom to
// touch the box); large boxes (stair treads, platforms) no longer send every geom within their bounding sphere through
// the narrow phase
template <class S>
__device__ void terrain_box(S& s, int pair, int g, int e) {
  const float* b = ter_box(e);
  if (!(b[12] > 0.f)) return;  // an absent object slot
  const float* p = s.gx[g];
  float d[3] = {p[0] - b[0], p[1] - b[1], p[2] - b[2]};
  {
    const float rg = c_grbound[g];
    float q2 = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const float l = b[3 + i] * d[0] + b[6 + i] * d[1] + b[9 + i] * d[2];  // (R' d)_i
      const float o = fmaxf(fabsf(l) - b[12 + i], 0.f);
      q2 += o * o;
    }
    if (q2 > rg * rg * 1.0002f + 1e-6f) return;
  }
  const float* sz = c_gsize + 3 * g;
  float dist, pos[3], n[3], fr[9];
  if (c_gtype[g] == 1) {
    terrain_sphere_box(p, sz[0], b, &dist, pos, n);
    if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, e << 8, dist, pos, fr); }
  } else if (c_gtype[g] == 2) {
    float axis[3], segs[2], ce[3];
    zaxis_rn(s.gq[g], axis);
    const int ns = terrain_capbox_segs(p, axis, sz[1], b, segs);
    for (int k = 0; k < ns; k++) {
      capbox_point(p, axis, sz[1], b, segs[k], ce);
      terrain_sphere_box(ce, sz[0], b, &dist, pos, n);
      if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, k | e << 8, dist, pos, fr); }
    }
  }
}

// sample point k of robot geom g (type gt, size sz, pose gp / gq) against terrain heightfield j: (sphere: the centre;
// capsule: TERRAIN_CAP_PTS points w = -1 .. 1 along the axis) against the plane of the heightfield triangle below it
// (the analytic mode): dist = n_z (q_z - h) - r, pos = q - (r + dist / 2) n, normal nw (world,
// from the terrain towards the geom); false outside the grid
__device__ __noinline__ bool terrain_hfield_point(int j, int gt, const float* sz, const float* gp, const float* gq,
                                                  int k, float* dist, float* pos, float* nw) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float* R = hh + 3;
  float d[3] = {gp[0] - hh[0], gp[1] - hh[1], gp[2] - hh[2]}, q[3], al[3] = {0.f, 0.f, 0.f}, w = 0.f;
  mtv3(R, d, q);  // the geom centre in the heightfield's frame
  if (gt == 2) {
    float axis[3];
    zaxis_rn(gq, axis);
    mtv3(R, axis, al);
    w = TERRAIN_CAP_PTS > 1 ? -1.f + float(k) * 2.f / float(TERRAIN_CAP_PTS - 1) : 0.f;
  }
  for (int i = 0; i < 3; i++) q[i] += w * sz[1] * al[i];
  float h, n[3];
  if (!hfield_surface(hh + 12, g_ter.hfd + hi[2], hi[0], hi[1], q[0], q[1], &h, n)) return false;
  *dist = (q[2] - h) * n[2] - sz[0];
  float posl[3];
  for (int i = 0; i < 3; i++) posl[i] = q[i] - (sz[0] + 0.5f * (*dist)) * n[i];
  mv3(R, posl, pos);
  for (int i = 0; i < 3; i++) pos[i] += hh[i];
  mv3(R, n, nw);
  return true;
}

// @section collide
// robot geom g against terrain heightfield j (element nbox + j)
template <class S>
__device__ void terrain_hfield(S& s, int pair, int g, int j, int nbox) {
  const float* hh = g_ter.hfh + 16 * j;
  float d[3] = {s.gx[g][0] - hh[0], s.gx[g][1] - hh[1], s.gx[g][2] - hh[2]}, pl[3];
  mtv3(hh + 3, d, pl);
  if (pl[2] - c_grbound[g] > hh[14]) return;  // above the heightfield's top
#if TERRAIN_HF_NATIVE
  HfCon con[HF_MAXCON];
  int over;
  const int nn = hfield_native(j, c_gtype[g], c_gsize + 3 * g, s.gx[g], s.gq[g], con, &over);
  if (over) atomicOr(&s.unsupported, 4);  // candidates dropped (counted as a contact overflow)
  for (int k = 0; k < nn; k++) {
    float pos[3], nw[3], fr[9];
    hf_world_point(hh, con[k].pos, pos);
    hf_mv3(hh + 3, con[k].n, nw);
    make_frame(nw, fr);
    const int c = add_contact_aux(s, pair, k | (nbox + j) << 8, con[k].dist, pos, fr);
    if (c >= 0) s.con_aux[c] = con[k].pid;  // the tape's taux: the adjoint replays this prism candidate only
  }
  return;
#endif
  const int gt = c_gtype[g], npts = gt == 2 ? TERRAIN_CAP_PTS : 1;
  for (int k = 0; k < npts; k++) {
    float dist, pos[3], nw[3], fr[9];
    if (!terrain_hfield_point(j, gt, c_gsize + 3 * g, s.gx[g], s.gq[g], k, &dist, pos, nw) || dist >= 0.f) continue;
    make_frame(nw, fr);
    add_contact(s, pair, k | (nbox + j) << 8, dist, pos, fr);
  }
}

// permutation of a per-contact array: contact c (lanes c, c - 32) moves to rk[c / 32] (terrain_sort_contacts)
template <class T>
__device__ __forceinline__ void con_permute(T* a, int ncon, int lane, const int* rk) {
  const T v0 = a[min(lane, MAXCON - 1)], v1 = a[min(lane + 32, MAXCON - 1)];
  __syncwarp();
  if (lane < ncon) a[rk[0]] = v0;
  if (lane + 32 < ncon) a[rk[1]] = v1;
  __syncwarp();
}
template <int K, class T>
__device__ __forceinline__ void con_permute_k(T (*a)[K], int ncon, int lane, const int* rk) {
  for (int k = 0; k < K; k++) {
    const T v0 = a[min(lane, MAXCON - 1)][k], v1 = a[min(lane + 32, MAXCON - 1)][k];
    __syncwarp();
    if (lane < ncon) a[rk[0]][k] = v0;
    if (lane + 32 < ncon) a[rk[1]][k] = v1;
    __syncwarp();
  }
}

// A terrain build's contact order: sorted by (pair, element, slot), ties (one lane's contacts of one pair and element)
// in their order of arrival. add_contact takes its slots with atomicAdd from divergent lanes, so the arrival order
// depends on the work of the other lanes (e.g. a broad phase that skips more elements): sorted, the order, and hence
// the constraint rows and the solver's bits, depend only on the contact set. A stable rank per contact (lanes c and
// c + 32), then each per-contact array permuted; nothing moves when the contacts arrived sorted
template <class S>
__device__ void terrain_sort_contacts(S& s, int ncon, int lane) {
#if TERRAIN_SORT
  __syncwarp();
  unsigned long long key[2];
  int rk[2] = {0, 0};
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int c = lane + 32 * h;
    key[h] = c < ncon ? (unsigned long long)s.con_pair[c] << 32 | (unsigned long long)s.con_elem[c] << 8 |
                            (unsigned long long)s.con_slot[c]
                      : ~0ull;
  }
  for (int j = 0; j < ncon; j++) {
    const unsigned long long kj = __shfl_sync(0xffffffffu, j < 32 ? key[0] : key[1], j & 31);
#pragma unroll
    for (int h = 0; h < 2; h++) rk[h] += kj < key[h] || (kj == key[h] && j < lane + 32 * h);
  }
  if (!__any_sync(0xffffffffu, (lane < ncon && rk[0] != lane) || (lane + 32 < ncon && rk[1] != lane + 32))) return;
  if (ncon <= 32) {  // (warp-uniform) one contact per lane: every word read, then written at its rank
    int pr = 0, dm = 0;
    unsigned char sl = 0;
    unsigned short el = 0;
    float di = 0.f, mu = 0.f, ps[3] = {0.f, 0.f, 0.f}, fr[9];
#ifdef PW_TORS
    float mus = 0.f;
#endif
#if TERRAIN_HF_NATIVE
    unsigned aux = 0u;
#endif
    if (lane < ncon) {
      pr = s.con_pair[lane]; sl = s.con_slot[lane]; el = s.con_elem[lane]; dm = s.con_dim[lane];
      di = s.con_dist[lane]; mu = s.con_mu[lane];
      for (int k = 0; k < 3; k++) ps[k] = s.con_pos[lane][k];
      for (int k = 0; k < 9; k++) fr[k] = s.con_frame[lane][k];
#ifdef PW_TORS
      mus = s.con_mus[lane];
#endif
#if TERRAIN_HF_NATIVE
      aux = s.con_aux[lane];
#endif
    }
    __syncwarp();
    if (lane < ncon) {
      const int c = rk[0];
      s.con_pair[c] = pr; s.con_slot[c] = sl; s.con_elem[c] = el; s.con_dim[c] = dm;
      s.con_dist[c] = di; s.con_mu[c] = mu;
      for (int k = 0; k < 3; k++) s.con_pos[c][k] = ps[k];
      for (int k = 0; k < 9; k++) s.con_frame[c][k] = fr[k];
#ifdef PW_TORS
      s.con_mus[c] = mus;
#endif
#if TERRAIN_HF_NATIVE
      s.con_aux[c] = aux;
#endif
    }
    __syncwarp();
    return;
  }
  con_permute(s.con_pair, ncon, lane, rk);
  con_permute(s.con_slot, ncon, lane, rk);
  con_permute(s.con_elem, ncon, lane, rk);
  con_permute(s.con_dim, ncon, lane, rk);
  con_permute(s.con_dist, ncon, lane, rk);
  con_permute(s.con_mu, ncon, lane, rk);
#ifdef PW_TORS
  con_permute(s.con_mus, ncon, lane, rk);  // (world_params: foot_torsional)
#endif
#if TERRAIN_HF_NATIVE
  con_permute(s.con_aux, ncon, lane, rk);
#endif
  con_permute_k(s.con_pos, ncon, lane, rk);
  con_permute_k(s.con_frame, ncon, lane, rk);
#endif
}

// the terrain's contacts of the robot geoms (virtual pairs NPAIR .. NPAIR + NTG - 1), one geom per lane
template <class S>
__device__ void collide_terrain(S& s, int lane) {
#if TERRAIN_NOBJ > 0
  for (int t = lane; t < NTG * TERRAIN_NOBJ; t += 32)  // the world's objects (one geom-object pair per lane)
    terrain_box(s, NPAIR + t / TERRAIN_NOBJ, PG2(NPAIR + t / TERRAIN_NOBJ), OBJ_E0 + t % TERRAIN_NOBJ);
#endif
  if (g_ter.grid == nullptr) return;
  const float x0 = g_ter.grid[0], y0 = g_ter.grid[1], ic = g_ter.grid[2];
  const int nx = int(g_ter.grid[3]), ny = int(g_ter.grid[4]), nbox = int(g_ter.grid[5]);
  for (int t = lane; t < NTG; t += 32) {
    int pair = NPAIR + t, g = PG2(pair);
    const float* p = s.gx[g];
    float rb = c_grbound[g];
    int c0 = int(floorf((p[0] - rb - x0) * ic)), c1 = int(floorf((p[0] + rb - x0) * ic));
    int r0 = int(floorf((p[1] - rb - y0) * ic)), r1 = int(floorf((p[1] + rb - y0) * ic));
    if (c1 < 0 || r1 < 0 || c0 >= nx || r0 >= ny) continue;
    c0 = max(c0, 0); r0 = max(r0, 0); c1 = min(c1, nx - 1); r1 = min(r1, ny - 1);
    for (int r = r0; r <= r1; r++)
      for (int c = c0; c <= c1; c++)
        for (int k = g_ter.cstart[r * nx + c]; k < g_ter.cstart[r * nx + c + 1]; k++) {
          int e = g_ter.citems[k];
          if (c != max(c0, g_ter.ecell[2 * e]) || r != max(r0, g_ter.ecell[2 * e + 1])) continue;  // once per element
          if (e < nbox) terrain_box(s, pair, g, e);
          else terrain_hfield(s, pair, g, e - nbox, nbox);
        }
  }
}
