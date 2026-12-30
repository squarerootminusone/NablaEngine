"""Tree-sparse and closure-sparse Cholesky pattern analysis, storage layouts, and CUDA loop emitters
for forest models with more than 64 dofs (split from nv128.py)."""
import re
from nablaengine.codegen.text import patch as _patch
from nablaengine import config


def needed(m):
    return m.nv > 64


def _tri(i, j):
    return i * (i + 1) // 2 + j


def _tree_data(par, *, kpar=False):
    nv = len(par)
    anc = []
    for i in range(nv):
        a, j = [], int(par[i])
        while j >= 0:
            if kpar:
                assert j > i, "nv128 ktree: a row's parent must come after it"
            else:
                assert j < i, "nv128 tree: a dof's parent must come first"
            a.append(j)
            j = int(par[j])
        anc.append(a)
    depth = [len(a) for a in anc]
    desc = [[] for _ in range(nv)]
    for j in range(nv):
        for i in anc[j]:
            desc[i].append(j)
    out = dict(nv=nv, anc=anc, depth=depth, desc=desc, root_first=sorted(range(nv), key=lambda k: (depth[k], k)))
    if not kpar:
        children = [[] for _ in range(nv)]
        for i in range(nv):
            if par[i] >= 0:
                children[int(par[i])].append(i)
        height = [0] * nv
        for i in reversed(range(nv)):
            height[i] = 1 + max((height[c] for c in children[i]), default=-1)
        out["height"] = height
        out["leaves_first"] = sorted(range(nv), key=lambda k: (height[k], k))
    return out


def tree(par):
    """The dof tree of a parent array (MuJoCo's dof_parentid: a parent has a smaller index): dict of anc (nearest
    first), depth, height, desc (sorted), the leaves-first pivot order (height, then index) and the root-first order
    (depth, then index)."""
    return _tree_data(par, kpar=False)


def tree_ok(m):
    """Whether M (and M + h kv) of model m stays on the tree pattern, so the tree factor's tree factor applies: no noslip
    (its L_M and its adjoint's solves keep the dense form), and every fixed tendon that adds to M or to M + h kv (armature,
    passive damping, tendon actuators' kv) runs along one root-to-leaf chain (forest_engine.tendon's outer products
    c c' then stay on the pattern), and no dof has more than 32 ancestor dofs (tree_chol_loop: one lane each; e.g.
    MyoChallenge's table tennis arm, 38). Otherwise the dense factor of the dense factor (CHOL_SOLVE) stays."""
    from nablaengine.contact.friction import noslip
    from nablaengine.components.tendons import fixed as tendon
    if noslip.enabled(m):
        return False
    if max(tree([int(p) for p in m.dof_parentid])["depth"], default=0) > 32:
        return False
    if m.ntendon and tendon.applies(m):
        ts = set(tendon.armature(m)) | set(tendon.passive(m)) | {t for _, t in tendon.actuators(m)}
        for t in ts:
            d = [x for x, _ in tendon.support_list(m, t)]
            if any(not tendon._ancestor(m, j, i) for a, i in enumerate(d) for j in d[a + 1:]):
                return False
    return True


def sparse(m):
    """the tree factor's tree-sparse factor of M and M + h kv (CHOL_M_SOLVE = chol_solve_tree, L_Q in tree form): more than
    64 dofs and tree_ok."""
    return needed(m) and tree_ok(m)


M_SOLVE = ("#if CHOL_TREES\n#define CHOL_M_SOLVE(A, L, b, lane, cb) chol_solve_trees(A, L, b, lane)\n#else\n"
           "#define CHOL_M_SOLVE(A, L, b, lane, cb) CHOL_SOLVE(A, L, b, lane, cb)\n#endif\n")


def apply_sparse(src, m, st=None):
    """the tree factor's edits (sparse(m)): chol_solve_tree for CHOL_M_SOLVE (k_pre's smooth acceleration, k_post's
    implicitfast M + h kv: the tape's L_Q becomes R, Q = R' R, entries off the tree pattern zero), the record's flag
    FLAG_LQ_TREE, and the adjoint's A1 solve with L_Q by tree_solve_packed (DK_ADJ_DEBUG: tri_mul_rtr).
    the pattern storage (st["lq"], storage): k_pre's factor of M into L on M's tree pattern (chol_solve_tree_m, SimP's L of
    NNZ_LQ words), the record's L_Q gathered onto it (tape_put_idx), the adjoint's copy and solve on it (tree_solve_t);
    with st["lh"] k_post's factor of M + h kv on the closure of P_H (chol_solve_tree_c; apply_hsparse)."""
    from nablaengine.engine.backward.tape import FLAG_LQ_TREE
    st = st or storage(m)
    par = [int(p) for p in m.dof_parentid]
    assert st["lq"], "nv128.apply_sparse: L_Q on M's tree pattern (lq_compact)"
    dev = tree_chol_loop(par) + tree_chol_loop(par, "chol_solve_tree_m", lidx=st["tl"]["idx"], pfx="nvm")
    if st["lh"]:
        dev += tree_chol_loop(par, "chol_solve_tree_c", aidx=st["cl"]["idx"], lidx=st["cl"]["idx"], pfx="nvc")
    src = _patch.apply(src, ((M_SOLVE, dev + "#define CHOL_M_SOLVE(A, L, b, lane, cb) chol_solve_tree(A, L, b, "
                                 "lane)  // (nv128 stage 3: M on its tree pattern)\n", 1),
                       ("                    | (nu < TAPE_SINGULAR_NU ? TAPE_SINGULAR : 0u);\n",
                        "                    | (nu < TAPE_SINGULAR_NU ? TAPE_SINGULAR : 0u)\n"
                        f"                    | {FLAG_LQ_TREE}u;  // (nv128 stage 3: L_Q in tree form, Q = R' R)\n", 1)))
    if "__global__ void k_adjoint(" in src:
        from nablaengine.engine.backward.tape import FLAG_H_DENSE, FLAG_H_LOWRANK, FLAG_LH_SPARSE
        src = _patch.apply(src, (("    s.flags |= (int)__float_as_uint(__ldcs(rec + OFF_FLAGS));\n",
                            f"    s.flags |= (int)(__float_as_uint(__ldcs(rec + OFF_FLAGS)) & ~{FLAG_LQ_TREE | FLAG_LH_SPARSE | FLAG_H_LOWRANK | FLAG_H_DENSE}u);"
                            "  // (nv128: not the factor forms)\n", 1),))
        anchor = "__device__ __noinline__ void adj_solves(Adj& s, const float* rec, int lane) {\n"
        src = _patch.apply(src, ((anchor, tree_solve_t(par) + tri_mul_rtr_t(par) + anchor, 1),
                           ("  tri_solve_packed(s.L, s.y, lane);\n",
                            "  tree_solve_packed(s.L, s.y, lane);  // (nv128 stage 3: L_Q = R, Q = R' R)\n", 1),
                           ("    tri_mul_llt(s.L, s.a, s.tmp, s.did, lane);\n",
                            "    tri_mul_rtr(s.L, s.a, s.tmp, s.did, lane);  // (nv128 stage 3: L_Q = R)\n", 1)))
    return apply_lq(src, m, st)


S5_LQ = (
    ("    struct { float L[NTRI]; alignas(16) float cbuf[CHOL_CB]; };  // CHOL_SOLVE's scratch\n",
     "    struct { float L[NNZ_LQ]; alignas(16) float cbuf[CHOL_CB]; };  // CHOL_SOLVE's scratch (nv128 stage 5: L of "
     "M on its tree pattern)\n", 1),
    ("  CHOL_M_SOLVE(s.M, s.L, s.qacc0, lane, s.cbuf);\n",
     "  chol_solve_tree_m(s.M, LRAW(s.L), s.qacc0, lane);  // (nv128 stage 5: R into L on M's tree pattern)\n", 1),
)
S5_LQ_ADJ = (
    ("      float L[NTRI];  // a factor from the record: L_Q (A1), then L_H (A2)\n",
     "      float L[NNZ_ADJ];  // a factor from the record: L_Q (A1), then L_H (A2) (nv128 stage 5: as stored there)\n", 1),
    ("  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LQ + e);\n",
     "  for (int e = lane; e < NNZ_LQ; e += 32) s.L[e] = __ldcs(rec + OFF_LQ + e);  // (nv128 stage 5: tlayout)\n", 1),
)
S5_LH_LOAD = "  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);\n"


def apply_lq(src, m, st):
    """the pattern storage's edits of every lq_compact build (apply_sparse): the definitions (s5_header), SimP's L, k_pre's factor of
    M into tlayout, the record's L_Q gathered into tlayout, the adjoint's copies of L_Q and L_H as long as they are."""
    if src.count("struct Sim {\n") != 1:
        raise RuntimeError("nv128: struct Sim not found once")
    src = src.replace("struct Sim {\n", s5_header(m, st) + "struct Sim {\n")
    src = _patch.apply(src, S5_LQ)
    src, n_lq = re.subn(
        r"    tape_put\(rec \+ OFF_LQ, s\.L, NTRI, ([^,]+), lane\);\n",
        r"    tape_put_idx(rec + OFF_LQ, LRAW(s.L), nvq_src, NNZ_LQ, \1, lane);  // (nv128 stage 5: L_Q on M's tree pattern)\n",
        src, count=1)
    if n_lq != 1:
        raise RuntimeError(f"nv128: tape_put(rec + OFF_LQ, ...) found {n_lq} times, expected 1")
    if "__global__ void k_adjoint(" in src:
        src = _patch.apply(src, S5_LQ_ADJ)
        if src.count(S5_LH_LOAD) < 1:
            raise RuntimeError("nv128: the adjoint's L_H load not found")
        src = src.replace(S5_LH_LOAD, "  for (int e = lane; e < NNZ_LH; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);"
                                      "  // (nv128 stage 5: as stored)\n")
    return src


S5_LH = (
    ("  float L[NTRI];  // overlap share storage (unions), the read-only ones the loop seldom reads stay in Hand\n",
     "  HL L;  // (nv128 stage 5: on the closure of P_H) overlap share storage (unions), the read-only ones the loop seldom "
     "reads stay in Hand\n", 1),
    ("  float M[NTRI], L[NTRI];  // mass matrix and Cholesky scratch, packed lower triangles TRI(i, j)\n",
     "  float M[NTRI];  // mass matrix, packed lower triangle TRI(i, j)\n"
     "  HL L;  // Cholesky scratch (nv128 stage 5: on the closure of P_H)\n", 1),
    ("  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];  // (nv128: L = M, entry e by lane e mod 32, unstaged)\n",
     "  for (int q = lane; q < NNZ_LH; q += 32) s.L.v[q] = s.M[nvc_tri[q]];  // (nv128 stage 5: L = M on the closure)\n"
     "  __syncwarp();  // (the dof rows below add by the lane of the packed index)\n", 1),
    ("  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];\n  __syncwarp();\n",
     "  for (int q = lane; q < NNZ_LH; q += 32) s.L.v[q] = s.M[nvc_tri[q]];  // (nv128 stage 5: L = M on the closure)\n"
     "  __syncwarp();\n", 1),
    ("  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n",
     "  chol_solve_tree_c(s.L.v, s.L.v, s.tmp, lane);  // (nv128 stage 5: M + h kv on the closure of P_H)\n", 1),
    ("    tape_put(rec + OFF_LH, s.L, NTRI, OFF_LQ - OFF_LH, lane);\n",
     "    tape_put(rec + OFF_LH, s.L.v, NNZ_LH, OFF_LQ - OFF_LH, lane);  // (nv128 stage 5: L_H on the closure of P_H)\n", 1),
)


def _chol_loop_emit(T, name, pfx, mode, *, aidx=None, lidx=None, perm=None, cl=False):
    """Shared CUDA emitter for tree_chol_loop (mode='tree'), _tree_chol_loop_map ('map'), and perm_chol_loop ('perm')."""
    nv, anc, depth, desc = T["nv"], T["anc"], T["depth"], T["desc"]
    ndl = (nv + 31) // 32
    if mode == "perm":
        assert max(depth) <= 64, "nv128 perm_chol_loop: at most 64 ancestors (two registers on 32 lanes)"
    else:
        assert max(depth) <= 32, "nv128 tree_chol_loop: at most 32 ancestors (one lane each)"
    rows = lambda t: [r for r in range(32 * t, min(32 * t + 32, nv))]
    D = [max(depth[r] for r in rows(t)) for t in range(ndl)]
    base = [sum(D[u] for u in range(t)) for t in range(ndl)]
    ntab = max(base[-1] + D[-1], 1)
    dep = [depth[32 * t + l] if 32 * t + l < nv else -1 for t in range(ndl) for l in range(32)]
    ancm = [sum(1 << (i & 31) for i in anc[k] if i >> 5 == u) for k in range(nv) for u in range(ndl)]
    rf = T["root_first"]
    dm = [sum(1 << (j & 31) for j in desc[i] if j >> 5 == t) for i in rf for t in range(ndl)]
    lst = lambda v: ", ".join(map(str, v))
    F = "0xffffffffu"
    lo = None
    if mode == "tree":
        off = [0] * (ntab * 32)
        for t in range(ndl):
            for r in rows(t):
                for e, c in enumerate(reversed(anc[r])):
                    off[(base[t] + e) * 32 + (r & 31)] = _tri(r, c)
        pa = [_tri(k, list(reversed(anc[k]))[l]) if l < depth[k] else 0 for k in range(nv) for l in range(32)]
        o = [f"// (nv128 stage 3) {name}: see forest_engine.nv128.tree_chol_loop",
             f"__device__ const unsigned short nvt_off[{ntab * 32}] = {{{lst(off)}}};",
             f"__device__ const signed char nvt_dep[{ndl * 32}] = {{{lst(dep)}}};",
             f"__device__ const unsigned short nvt_pa[{nv * 32}] = {{{lst(pa)}}};",
             f"__constant__ unsigned char nvt_dk[{nv}] = {{{lst(depth)}}};",
             f"__constant__ unsigned nvt_anc[{nv * ndl}] = {{{lst(ancm)}}};",
             f"__constant__ unsigned char nvt_rf[{nv}] = {{{lst(rf)}}};",
             f"__constant__ unsigned nvt_desc[{nv * ndl}] = {{{lst(dm)}}};"]
    elif mode == "map":
        aoff, loff = [0] * (ntab * 32), [0] * (ntab * 32)
        for t in range(ndl):
            for r in rows(t):
                for e, c in enumerate(reversed(anc[r])):
                    aoff[(base[t] + e) * 32 + (r & 31)] = aidx(r, c)
                    loff[(base[t] + e) * 32 + (r & 31)] = lidx(r, c)
        same = aoff == loff
        lo = f"{pfx}_aoff" if same else f"{pfx}_loff"
        ad = [aidx(32 * t + l, 32 * t + l) if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)]
        ld = [lidx(k, k) for k in range(nv)]
        o = [f"// (nv128 stage 5) {name}: forest_engine.nv128.tree_chol_loop with A and L stored on patterns",
             f"__device__ const unsigned short {pfx}_aoff[{ntab * 32}] = {{{lst(aoff)}}};"]
        if not same:
            o.append(f"__device__ const unsigned short {pfx}_loff[{ntab * 32}] = {{{lst(loff)}}};")
        o += [f"__device__ const signed char {pfx}_dep[{ndl * 32}] = {{{lst(dep)}}};",
              f"__device__ const unsigned short {pfx}_ad[{ndl * 32}] = {{{lst(ad)}}};",
              f"__constant__ unsigned short {pfx}_ld[{nv}] = {{{lst(ld)}}};",
              f"__constant__ unsigned char {pfx}_dk[{nv}] = {{{lst(depth)}}};",
              f"__constant__ unsigned {pfx}_anc[{nv * ndl}] = {{{lst(ancm)}}};",
              f"__constant__ unsigned char {pfx}_rf[{nv}] = {{{lst(rf)}}};",
              f"__constant__ unsigned {pfx}_desc[{nv * ndl}] = {{{lst(dm)}}};"]
    else:
        off = [0] * (ntab * 32)
        for t in range(ndl):
            for r in rows(t):
                for e, c in enumerate(reversed(anc[r])):
                    off[(base[t] + e) * 32 + (r & 31)] = _ptri(perm[r], perm[c])
        pv = [perm[32 * t + l] if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)]
        cb = _cbase(depth)
        o = [f"// (nv128 stage 4) {name}: see forest_engine.nv128.perm_chol_loop"]
        if cl:
            o += [f"__device__ const unsigned short {pfx}_cb[{ndl * 32}] = "
                  f"{{{lst([cb[32 * t + l] if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)])}}};",
                  f"__constant__ unsigned short {pfx}_cbk[{nv}] = {{{lst(cb[:nv])}}};",
                  f"__constant__ unsigned char {pfx}_kd[{nv}] = {{{lst(depth)}}};"]
        else:
            o.append(f"__device__ const unsigned short {pfx}_off[{ntab * 32}] = {{{lst(off)}}};")
        o += [f"__device__ const signed char {pfx}_dep[{ndl * 32}] = {{{lst(dep)}}};",
              f"__device__ const unsigned char {pfx}_pv[{ndl * 32}] = {{{lst(pv)}}};",
              f"__constant__ unsigned {pfx}_anc[{nv * ndl}] = {{{lst(ancm)}}};",
              f"__constant__ unsigned char {pfx}_rf[{nv}] = {{{lst(rf)}}};",
              f"__constant__ unsigned char {pfx}_pk[{nv}] = {{{lst(perm)}}};",
              f"__constant__ unsigned {pfx}_desc[{nv * ndl}] = {{{lst(dm)}}};"]

    sig_tail = ", bool back = true" if mode == "perm" else ""
    o += [f"__device__ __noinline__ void {name}(const float* A, float* L, float* b, int lane{sig_tail}) {{",
          "  const unsigned bit = 1u << lane;"]
    if not (mode == "perm" and cl):
        off_sym = f"{pfx}_aoff" if mode == "map" else f"{pfx}_off"
        o.append(f"  const unsigned short* off = {off_sym} + lane;")
    o.append("  __syncwarp();")

    for t in range(ndl):
        r = f"lane + {32 * t}"
        if mode == "perm" and cl:
            o.append(f"  const int d{t} = {pfx}_dep[{r}], p{t} = {pfx}_pv[{r}], c{t} = {pfx}_cb[{r}];"
                     "  // depth, dof, the row's start on the closure")
            regs = [f"a{t}_{e} = d{t} > {e} ? A[c{t} + {e}] : 0.f" for e in range(D[t])]
            diag_expr = f"A[c{t} + d{t}]"
        else:
            if mode == "tree":
                o.append(f"  const int d{t} = nvt_dep[{r}], o{t} = ({r}) * ({r} + 1) / 2;  // the row's depth, TRI(row, 0)")
                diag_expr = f"A[o{t} + {r}]"
            elif mode == "map":
                o.append(f"  const int d{t} = {pfx}_dep[{r}];  // the row's depth")
                diag_expr = f"A[{pfx}_ad[{r}]]"
            else:
                o.append(f"  const int d{t} = {pfx}_dep[{r}], p{t} = {pfx}_pv[{r}], o{t} = p{t} * (p{t} + 1) / 2;"
                         "  // depth, dof, TRI(dof, 0)")
                diag_expr = f"A[o{t} + p{t}]"
            regs = [f"a{t}_{e} = d{t} > {e} ? A[off[{(base[t] + e) * 32}]] : 0.f" for e in range(D[t])]
        o.append("  float " + ", ".join(regs + [f"g{t} = d{t} >= 0 ? {diag_expr} : 0.f"]) + ";")
        o.append(f"  float y{t} = d{t} >= 0 ? b[{'p' + str(t) if mode == 'perm' else r}] : 0.f;")
    o.append("  __syncwarp();  // (A and b read: L may alias A)")

    slot_iter = range(ndl) if mode == "perm" else reversed(range(ndl))
    for t in slot_iter:
        wide = mode == "perm" and D[t] > 32
        k_hdr = (f"for (int k = {32 * t}; k <= {min(32 * t + 31, nv - 1)}; k++)" if mode == "perm"
                 else f"for (int k = {min(32 * t + 31, nv - 1)}; k >= {32 * t}; k--)")
        o += [f"  {k_hdr} {{  // the pivots of slot {t}",
              "    const int sl = k & 31;",
              f"    const float dkk = fmaxf(__shfl_sync({F}, g{t}, sl), 1e-30f);",
              "    float inv;",
              '    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(dkk));',
              "    inv = TMUL(inv, TFMS(TMUL(TMUL(0.5f, dkk), inv), inv, 1.5f));",
              f"    const float z = TMUL(__shfl_sync({F}, y{t}, sl), inv);"]
        if mode != "perm":
            o.append("    float w = 0.f;  // r_lane")
        elif D[t]:
            o.append("    float w = 0.f" + (", w1 = 0.f;" if wide else ";") + "  // r_lane (, r_lane+32)")
        for e in range(D[t]):
            o.append(f"    const float r{e} = TMUL(__shfl_sync({F}, a{t}_{e}, sl), inv);  // (0 from depth k on)")
            o.append(f"    if (lane == {e}) w = r{e};" if e < 32 else f"    if (lane == {e - 32}) w1 = r{e};")
        if mode == "tree":
            o.append("    if (lane < nvt_dk[k]) L[nvt_pa[k * 32 + lane]] = w;")
            o.append(f"    if (lane == sl) {{ L[k * (k + 1) / 2 + k] = g{t} = TMUL(dkk, inv); y{t} = z; }}")
        elif mode == "map":
            o.append(f"    if (lane < {pfx}_dk[k]) L[{lo}[({base[t]} + lane) * 32 + sl]] = w;")
            o.append(f"    if (lane == sl) {{ L[{pfx}_ld[k]] = g{t} = TMUL(dkk, inv); y{t} = z; }}")
        else:
            keep = " ".join(f"a{t}_{e} = r{e};" for e in range(D[t]))
            o.append(f"    if (lane == sl) {{ {keep} g{t} = TMUL(dkk, inv); y{t} = z; }}  // (the finished row of R)")
        anc_slots = range(t, ndl) if mode == "perm" else range(t + 1)
        for u in anc_slots:
            if mode == "perm" and not D[t]:
                break
            o.append(f"    {{ const unsigned am = {pfx}_anc[k * {ndl} + {u}];")
            if wide and D[u] > 32:
                o.append(f"      if (am) {{ const float c0 = __shfl_sync({F}, w, d{u} & 31), "
                         f"c1 = __shfl_sync({F}, w1, d{u} & 31), c = d{u} >= 32 ? c1 : c0;")
            else:
                o.append(f"      if (am) {{ const float c = __shfl_sync({F}, w, d{u} & 31);")
            o.append("        if (am & bit) {")
            for e in range(min(D[u], D[t])):
                o.append(f"          a{u}_{e} = TFMS(c, r{e}, a{u}_{e});")
            o.append(f"          g{u} = TFMS(c, c, g{u}); y{u} = TFMS(c, z, y{u});")
            o.append("        } } }")
        o.append("  }")

    if mode == "perm":
        for t in range(ndl):
            o.append(f"  if (d{t} >= 0) L[c{t} + d{t}] = g{t};" if cl else f"  if (d{t} >= 0) L[o{t} + p{t}] = g{t};")
            for e in range(D[t]):
                o.append(f"  if (d{t} > {e}) L[c{t} + {e}] = a{t}_{e};" if cl else
                         f"  if (d{t} > {e}) L[off[{(base[t] + e) * 32}]] = a{t}_{e};")
    o.append("  __syncwarp();")
    o.append("  const float " + ", ".join(f"rq{t} = __frcp_rn(d{t} >= 0 ? g{t} : 1.f)" for t in range(ndl))
             + ";  // (stage 6: the reciprocals of the diagonal before the chain)")
    if mode == "perm":
        o.append("  if (back)  // (false: z = R'^-1 b to b, for hp_lowrank)")
    o.append("  for (int q = 0; q < NV; q++) {  // R x = z, root first")
    ysel = " : ".join([f"si == {t} ? y{t}" for t in range(ndl - 1)] + [f"y{ndl - 1}"])
    csel = " : ".join([f"si == {t} ? rq{t}" for t in range(ndl - 1)] + [f"rq{ndl - 1}"])
    if mode == "tree":
        o.append("    const int i = nvt_rf[q], li = i & 31, si = i >> 5;")
        diag_b = "L[i * (i + 1) / 2 + i]"
    elif mode == "map":
        o.append(f"    const int i = {pfx}_rf[q], li = i & 31, si = i >> 5, di = {pfx}_dk[i];")
        diag_b = f"L[{pfx}_ld[i]]"
    elif cl:
        o.append(f"    const int i = {pfx}_rf[q], li = i & 31, si = i >> 5, ki = {pfx}_kd[i];")
        diag_b = f"L[{pfx}_cbk[i] + ki]"
    else:
        o.append(f"    const int i = {pfx}_rf[q], li = i & 31, si = i >> 5, pi = {pfx}_pk[i], ti = pi * (pi + 1) / 2;")
        diag_b = "L[ti + pi]"
    o.append(f"    const float a_ = __shfl_sync({F}, {ysel}, li), r_ = __shfl_sync({F}, {csel}, li);")
    o.append(f"    const float x = {_mk_div('a_', 'r_', diag_b)};")
    for t in range(ndl):
        o.append(f"    if (lane == li && si == {t}) y{t} = x;")
        if mode == "tree":
            ent = f"L[o{t} + i]"
        elif mode == "map":
            ent = f"L[{lo}[({base[t]} + di) * 32 + lane]]"
        elif cl:
            ent = f"L[c{t} + ki]"
        else:
            ent = f"L[p{t} > pi ? o{t} + pi : ti + p{t}]"
        o.append(f"    if ({pfx}_desc[q * {ndl} + {t}] & bit) y{t} = TFMS({ent}, x, y{t});")
    o.append("  }")
    o.append("  __syncwarp();")
    for t in range(ndl):
        o.append(f"  if (d{t} >= 0) b[{'p' + str(t) if mode == 'perm' else f'lane + {32 * t}'}] = y{t};")
    o.append("  __syncwarp();")
    o.append("}")
    return ("#define TFMS(a, b, c) __fmaf_rn(-(a), (b), (c))\n#define TMUL(a, b) __fmul_rn((a), (b))\n"
            + "\n".join(o) + "\n#undef TFMS\n#undef TMUL\n")


def tree_chol_loop(par, name="chol_solve_tree", aidx=None, lidx=None, pfx="nvt"):
    """chol_solve_tree as loops over the pivots (compact code: the straight-line form's ~5 instructions per factor
    entry come to ~100 KB of SASS per copy at nv 65, which evicts the Newton loop's code from the instruction caches).
    Same contract and factor as tree_chol, other order: pivots by decreasing index (a valid leaves-first order, MuJoCo's
    mj_factorM order), one loop per register slot t (rows 32 t .. 32 t + 31; their ancestors are in slots <= t), so
    the pivot row's slot is a compile-time constant. Rows in registers by depth (a<t>_<e>, e < the row's depth; the
    diagonal in g<t>). Explicit roundings; the pivot formula is chol_solve_dense's.
    aidx, lidx (the pattern storage): the storage of A and of L as functions (i, j) -> index for a dof i and j = i or an ancestor
    of i (None: the packed triangle TRI(i, j)); with either given, the same factor through index tables (prefix pfx)."""
    if aidx is not None or lidx is not None:
        return _chol_loop_emit(tree(par), name, pfx, "map", aidx=aidx or _tri, lidx=lidx or _tri)
    return _chol_loop_emit(tree(par), name, pfx, "tree")


def _mk_div(a, r, d):
    return f"__fmaf_rn({r}, __fmaf_rn(-({d}), __fmul_rn({a}, {r}), {a}), __fmul_rn({a}, {r}))"


def _ptri(i, j):
    return _tri(max(i, j), min(i, j))


def ktree(kpar):
    """The tree of kernel rows kpar (the sparse Newton factor: a parent has a LARGER index than its children, rows leaves first): dict of
    anc (nearest first), depth, desc and root_first (depth, then index)."""
    return _tree_data(kpar, kpar=True)


def hpattern(m, extra=()):
    """The static Hessian pattern of model m for the sparse Newton factor (forest_engine.sparse_pattern.Pattern with the model's
    explicit contact pairs, the engine's pair table: tree(M), the constraint cliques, the world / chain / object pairs
    and the cheap self-pair groups; the other self pairs are dynamic), its symbolic factor's elimination tree and the
    kernel layout of chol_solve_hp. Returns a dict:"""
    if not extra:
        key = _fingerprint(m)
        if key not in _HP_CACHE:
            _HP_CACHE[key] = _hpattern(m, ())
        return _HP_CACHE[key]
    return _hpattern(m, extra)


_HP_CACHE = {}


def _fingerprint(m):
    import hashlib
    import numpy as np
    h = hashlib.sha256()
    for f in ("dof_parentid", "dof_bodyid", "body_parentid", "body_dofnum", "body_dofadr", "jnt_dofadr", "jnt_type",
              "geom_bodyid", "site_bodyid", "pair_geom1", "pair_geom2", "eq_type", "eq_objtype", "eq_obj1id",
              "eq_obj2id", "tendon_adr", "tendon_num", "wrap_type", "wrap_objid"):
        a = np.ascontiguousarray(getattr(m, f, np.zeros(0)))
        h.update(f.encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def _hpattern(m, extra):
    from nablaengine.engine.capacity import sparse_pattern as sp
    P = sp.Pattern(m, pairs=[(int(a), int(b)) for a, b in zip(m.pair_geom1, m.pair_geom2)])
    F = P.factor
    if extra:
        adj = list(P.adj)
        for k in extra:
            P._add(adj, P.pairs[k].support)
        F = sp.symbolic(F.n, adj, P.order)
        for p in P.pairs:
            p.in_pattern = F.is_clique(p.support)
    n = F.n
    dep = [0] * n
    for k in reversed(range(n)):
        dep[k] = dep[F.etree[k]] + 1 if F.etree[k] >= 0 else 0
    ndl = (n + 31) // 32

    def slots(order):
        return [max(dep[order[i]] for i in range(32 * t, min(32 * t + 32, n))) for t in range(ndl)]

    cands = [list(range(n)), sorted(range(n), key=lambda k: (-dep[k], k))]
    order = min(cands, key=lambda o: (sum(slots(o)), cands.index(o)))
    kidx = {p: i for i, p in enumerate(order)}
    kpar = [kidx[F.etree[p]] if F.etree[p] >= 0 else -1 for p in order]
    assert all(kpar[i] < 0 or kpar[i] > i for i in range(n)), "nv128 hpattern: kernel order not children first"
    return dict(perm=[int(F.perm[p]) for p in order], kpar=kpar, pdyn=[not p.in_pattern for p in P.pairs],
                nnz_ph=F.nnz, nnz_closure=sum(d + 1 for d in dep), depth=max(dep), slots=slots(order),
                dense=n * (n + 1) // 2, npair_dyn=sum(not p.in_pattern for p in P.pairs))


HREG_BUDGET = 96
HFILL_MAX = 0.75   # the largest share of the dense triangle the sparse Newton factor may fill (hsparse)


def hchol():
    """$DK_NV128_HCHOL at source generation (more than 64 dofs only): auto (default: the Newton Hessian factored on its
    static pattern P_H by chol_solve_hp when every contact pair of the model is on P_H and that pattern is not nearly
    full, else dense) or dense (chol_solve_dense for every world)."""
    raw = config.env.get("DK_NV128_HCHOL", "") or "auto"
    if raw not in ("auto", "dense"):
        raise ValueError(f"DK_NV128_HCHOL={raw!r}: auto or dense")
    return raw


def hsparse(m, src=None, info=None):
    """the sparse Newton factor applies: the tree factor on (sparse(m)), $DK_NV128_HCHOL auto, no contact pair off P_H,
    the pyramidal cone only, no contact surrogate in the text (its H_mu rebuilds H = L L' from a dense L_H), the elimination tree at most 64 deep and its rows within
    HREG_BUDGET registers (S1 / S2: P_H is 70-77 % of dense, the tree 72-81 deep: the dense factor stays), and the factor
    at most HFILL_MAX full: a nearly full one is slower than the blocked dense factor (two arms with Sharpa hands, 71 dofs,
    90 % full: 1.5x the forward time on a GH200)."""
    import mujoco
    if not sparse(m) or hchol() == "dense" or int(m.opt.cone) != int(mujoco.mjtCone.mjCONE_PYRAMIDAL):
        return False
    if src is not None and _patch.is_on(src, "SURROGATE"):
        return False
    info = info or hpattern(m)
    if info["npair_dyn"]:
        return False
    return (info["depth"] <= 64 and sum(info["slots"]) <= HREG_BUDGET
            and info["nnz_closure"] <= HFILL_MAX * info["dense"])


def perm_chol_loop(kpar, perm, name="chol_solve_hp", pfx="nvh", cl=False):
    """chol_solve_hp(A, L, b, lane): A = R' R on the dof tree kpar of kernel rows (leaves first: kpar[r] > r) whose dofs
    are perm[r], b := A^-1 b in place. cl (the pattern storage): A and L stored on the closure itself (clayout)."""
    return _chol_loop_emit(ktree(kpar), name, pfx, "perm", perm=perm, cl=cl)


def perm_solve_loop(kpar, perm, name, div="div_fast(y_, d, rcp_step(d))", pfx=None, cl=False):
    """name(L, b, lane): b := (R' R)^-1 b for a factor R of perm_chol_loop(kpar, perm) in the packed triangle L
    (shared memory; the tape's L_H), as loops (a straight-line form made the adjoint ~2 ms slower on S3): the vector in
    registers, lane l holding the kernel rows l, l + 32, .. (dofs perm[row]); R' z = b over the pivots by increasing
    index, one loop per slot (z_k from lane k & 31, the lanes of k's ancestors subtract R[k][their row] z_k), then
    R x = z root first (the descendants' lanes). Addresses computed (TRI of the two dofs), masks and dofs from constant
    tables. Also <pfx>_vsolve(L, y, lane): the same on a vector already in that register layout (y[NDL]: lane l's
    rows). div: the division (y_ / d; the adjoint's div_fast, the forward's __fdiv_rn). cl (the pattern storage): L stored on the
    closure (clayout) instead of the packed triangle (as perm_chol_loop's cl)."""
    T = ktree(kpar)
    nv, anc, desc = T["nv"], T["anc"], T["desc"]
    cb = _cbase(T["depth"])
    ndl = (nv + 31) // 32
    pfx = pfx or name
    pv = [perm[32 * t + l] if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)]
    ancm = [sum(1 << (i & 31) for i in anc[k] if i >> 5 == u) for k in range(nv) for u in range(ndl)]
    rf = T["root_first"]
    dm = [sum(1 << (j & 31) for j in desc[i] if j >> 5 == t) for i in rf for t in range(ndl)]
    lst = lambda v: ", ".join(map(str, v))
    F = "0xffffffffu"
    o = [f"// (nv128 stage 4) {name}: see forest_engine.nv128.perm_solve_loop",
         f"__device__ const unsigned char {pfx}_pv[{ndl * 32}] = {{{lst(pv)}}};",
         f"__constant__ unsigned {pfx}_anc[{nv * ndl}] = {{{lst(ancm)}}};",
         f"__constant__ unsigned char {pfx}_rf[{nv}] = {{{lst(rf)}}};",
         f"__constant__ unsigned char {pfx}_pk[{nv}] = {{{lst(perm)}}};",
         f"__constant__ unsigned {pfx}_desc[{nv * ndl}] = {{{lst(dm)}}};"]
    if cl:
        o += [f"__device__ const unsigned short {pfx}_cb[{ndl * 32}] = "
              f"{{{lst([cb[32 * t + l] if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)])}}};",
              f"__device__ const unsigned char {pfx}_kdl[{ndl * 32}] = "
              f"{{{lst([T['depth'][32 * t + l] if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)])}}};",
              f"__constant__ unsigned short {pfx}_cbk[{nv}] = {{{lst(cb[:nv])}}};",
              f"__constant__ unsigned char {pfx}_kd[{nv}] = {{{lst(T['depth'])}}};"]
    o += [f"__device__ __forceinline__ void {pfx}_vsolve(const float* L, float (&y)[{ndl}], int lane) {{",
          "  const unsigned bit = 1u << lane;"]
    for t in range(ndl):
        if cl:
            o.append(f"  const int c{t} = {pfx}_cb[lane + {32 * t}], q{t} = {pfx}_kdl[lane + {32 * t}];"
                     "  // the row's start on the closure, its depth")
        else:
            o.append(f"  const int p{t} = {pfx}_pv[lane + {32 * t}], o{t} = p{t} * (p{t} + 1) / 2;  // the row's dof, TRI(dof, 0)")
    for t in range(ndl):
        o.append(f"  for (int k = {32 * t}; k <= {min(32 * t + 31, nv - 1)}; k++) {{  // R' z = b: the pivots of slot {t}")
        if cl:
            o.append(f"    const int ck = {pfx}_cbk[k];")
            o.append(f"    const float d = L[ck + {pfx}_kd[k]], y_ = __shfl_sync({F}, y[{t}], k & 31);")
        else:
            o.append(f"    const int pk = {pfx}_pk[k], tk = pk * (pk + 1) / 2;")
            o.append(f"    const float d = L[tk + pk], y_ = __shfl_sync({F}, y[{t}], k & 31);")
        o.append(f"    const float z = {div};")
        o.append(f"    if (lane == (k & 31)) y[{t}] = z;")
        for u in range(t, ndl):
            ent = f"L[ck + q{u}]" if cl else f"L[pk > p{u} ? tk + p{u} : o{u} + pk]"
            o.append(f"    if ({pfx}_anc[k * {ndl} + {u}] & bit) y[{u}] -= {ent} * z;")
        o.append("  }")
    o.append("  for (int q = 0; q < NV; q++) {  // R x = z, root first")
    ysel = " : ".join([f"si == {t} ? y[{t}]" for t in range(ndl - 1)] + [f"y[{ndl - 1}]"])
    if cl:
        o.append(f"    const int i = {pfx}_rf[q], li = i & 31, si = i >> 5, ki = {pfx}_kd[i];")
        o.append(f"    const float d = L[{pfx}_cbk[i] + ki], y_ = __shfl_sync({F}, {ysel}, li);")
    else:
        o.append(f"    const int i = {pfx}_rf[q], li = i & 31, si = i >> 5, pi = {pfx}_pk[i], ti = pi * (pi + 1) / 2;")
        o.append(f"    const float d = L[ti + pi], y_ = __shfl_sync({F}, {ysel}, li);")
    o.append(f"    const float x = {div};")
    for t in range(ndl):
        o.append(f"    if (lane == li && si == {t}) y[{t}] = x;")
        ent = f"L[c{t} + ki]" if cl else f"L[p{t} > pi ? o{t} + pi : ti + p{t}]"
        o.append(f"    if ({pfx}_desc[q * {ndl} + {t}] & bit) y[{t}] -= {ent} * x;")
    o.append("  }")
    o.append("}")
    o.append(f"__device__ __noinline__ void {name}(const float* L, float* b, int lane) {{")
    o.append(f"  float y[{ndl}];")
    o.append("  __syncwarp();")
    for t in range(ndl):
        o.append(f"  y[{t}] = lane + {32 * t} < NV ? b[{pfx}_pv[lane + {32 * t}]] : 0.f;")
    o.append(f"  {pfx}_vsolve(L, y, lane);")
    o.append("  __syncwarp();")
    for t in range(ndl):
        o.append(f"  if (lane + {32 * t} < NV) b[{pfx}_pv[lane + {32 * t}]] = y[{t}];")
    o.append("  __syncwarp();")
    o.append("}")
    return "\n".join(o) + "\n"


H_REUSE = ("#if NEWTON_REUSE || NEWTON_REUSE_WIDE\n"
           "    if (UNIFORM(zsame && !refact)) {  // no row changed its zone in the last step: H and its factor in s.L are the "
           "same\n"
           "      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];\n      __syncwarp();\n"
           "      chol_resolve(s.L, s.p, lane, s.cbuf);\n    } else\n#endif\n")


def apply_hsparse(src, m, info, st=None):
    """the sparse Newton factor's edits (hsparse(m): every contact pair on P_H): the Newton Hessian factored by
    chol_solve_hp (perm_chol_loop on P_H's elimination tree), the record's L_H in that form (tape.FLAG_LH_SPARSE), the
    adjoint's lam solve by hp_solve_packed; no factor re-use (the H_REUSE block goes). the pattern storage (st["lh"]): the factor stored on the closure (clayout) in
    SimN / Sim (struct HL), k_post's factor of M + h kv there too (chol_solve_tree_c), the record's L_H and the adjoint's
    copy as stored (S5_LH)."""
    from nablaengine.engine.backward.tape import FLAG_LH_SPARSE, FLAG_LQ_TREE
    st = st or storage(m)
    cl = st["lh"]
    v = ".v" if cl else ""
    perm, kpar = info["perm"], info["kpar"]
    anchor = "#define CHOL_M_SOLVE(A, L, b, lane, cb) chol_solve_tree(A, L, b, lane)"
    if src.count(anchor) != 1:
        raise RuntimeError("nv128: CHOL_M_SOLVE's tree-factor definition not found once")
    assert not info["npair_dyn"], "nv128.apply_hsparse: every contact pair on P_H (hsparse)"
    flag = f"                    | {FLAG_LQ_TREE}u;  // (nv128 stage 3: L_Q in tree form, Q = R' R)\n"
    dev = perm_chol_loop(kpar, perm, cl=cl)
    src = _patch.apply(src, ((anchor, dev + anchor, 1), (H_REUSE, "", 1),
                       ("      CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);\n",
                        f"      chol_solve_hp(s.L{v}, s.L{v}, s.p, lane);  // (nv128 stage 4: H = R' R on P_H's elimination tree)\n",
                        1),
                       (flag, f"                    | {FLAG_LQ_TREE}u | {FLAG_LH_SPARSE}u;  // (nv128 stages 3, 4: L_Q, L_H "
                        "in tree form)\n", 1)))
    if "__global__ void k_adjoint(" in src:
        anchor = "__device__ __noinline__ void adj_solves(Adj& s, const float* rec, int lane) {\n"
        src = _patch.apply(src, ((anchor, perm_solve_loop(kpar, perm, "hp_solve_packed", cl=cl) + anchor, 1),
                           ("  tri_solve_packed(s.L, s.lam, lane);\n}\n",
                            "  hp_solve_packed(s.L, s.lam, lane);  // (nv128 stage 4: L_H = R, H = R' R)\n}\n", 1)))
    if cl:
        src = _patch.apply(src, S5_LH)
        ten = "__device__ __forceinline__ void ten_outer(float* A, "
        if ten in src:
            src = _patch.apply(src, ((ten, "template <class LA>  // (nv128 stage 5: float* or HL&)\n"
                                     "__device__ __forceinline__ void ten_outer(LA&& A, ", 1),))
    return src


def _cbase(depth):
    out, k = [], 0
    for d in depth:
        out.append(k)
        k += d + 1
    return out + [k]


def tlayout(par):
    """M's tree pattern stored row by row (the pattern storage; the tape's L_Q, k_pre's factor of M): dof i's row holds its
    ancestors root first, then the diagonal, from tbase[i]. Returns dict(nnz, tbase, depth, idx(i, j) for j = i or an
    ancestor of i, tri: the packed-triangle index TRI(i, j) of every stored entry in storage order)."""
    T = tree(par)
    depth, anc = T["depth"], T["anc"]
    tb = _cbase(depth)
    tri = [_tri(i, a) for i in range(T["nv"]) for a in list(reversed(anc[i])) + [i]]
    return dict(nnz=tb[-1], tbase=tb[:-1], depth=depth, idx=lambda i, j: tb[i] + depth[j], tri=tri)


def clayout(info):
    """The closure of P_H's elimination tree stored row by row (the pattern storage; the Newton factor in k_post's / k_substep's
    shared memory, the adjoint's, the tape's L_H for models whose every pair is on P_H): kernel row r (dof perm[r],
    hpattern) holds its elimination-tree ancestors root first, then the diagonal, from cbase[r]. Returns dict(nnz,
    cbase, depth, idx(i, j) for two dofs one of which is the other's elimination-tree ancestor, tri: TRI of every
    stored entry in storage order, slot: per packed-triangle index the storage index, nnz (a spare slot that is
    never read) for the entries outside the closure)."""
    perm, kpar = info["perm"], info["kpar"]
    T = ktree(kpar)
    depth, anc = T["depth"], T["anc"]
    cb = _cbase(depth)
    kidx = {d: r for r, d in enumerate(perm)}
    ancs = [set(a) for a in anc]

    def idx(i, j):
        ri, rj = kidx[i], kidx[j]
        if ri > rj:
            ri, rj = rj, ri
        assert ri == rj or rj in ancs[ri], f"nv128 clayout: dofs {i}, {j} not on the closure"
        return cb[ri] + depth[rj]

    tri = [_ptri(perm[r], perm[a]) for r in range(T["nv"]) for a in list(reversed(anc[r])) + [r]]
    nv = len(perm)
    slot = [cb[-1]] * (nv * (nv + 1) // 2)
    for q, e in enumerate(tri):
        slot[e] = q
    return dict(nnz=cb[-1], cbase=cb[:-1], depth=depth, idx=idx, tri=tri, slot=slot)


def lq_compact(m):
    """the pattern storage: L_Q (the record's, k_pre's factor of M, the adjoint's copy) stored on M's tree pattern (tlayout):
    the tree factor's loop factor (sparse(m))."""
    return sparse(m)


def lh_compact(m):
    """the pattern storage: the Newton factor stored on the closure of P_H (clayout) in SimN / Sim / Adj and the record's L_H sized
    to it, for the sparse Newton factor's builds (hsparse: every contact pair on P_H). Builds with the dense factor keep
    the packed triangle. (The contact surrogate's builds refuse such models: apply.)"""
    return lq_compact(m) and hsparse(m)


def storage(m):
    """The pattern storage of model m (more than 64 dofs): dict(lq, lh: the forms above, nnz_lq, nnz_lh: the record's
    L_Q / L_H words, ntri, tl / cl: tlayout / clayout or None)."""
    ntri = m.nv * (m.nv + 1) // 2
    lq, lh = lq_compact(m), lh_compact(m)
    tl = tlayout([int(p) for p in m.dof_parentid]) if lq else None
    cl = clayout(hpattern(m)) if lh else None
    return dict(lq=lq, lh=lh, ntri=ntri, nnz_lq=tl["nnz"] if lq else ntri, nnz_lh=cl["nnz"] if lh else ntri,
                tl=tl, cl=cl)


def tree_solve_t(par, name="tree_solve_packed"):
    """tree_solve_packed(L, b, lane): b := (R' R)^-1 b for the tree factor R of M stored on M's tree pattern (the pattern
    storage: the record's L_Q in tlayout), as per-slot loops (compact SASS: avoids the straight-line form's ~260 B
    register spills and I-cache misses inside k_adjoint). Lane c holds b_c, b_{c + 32}, .. in scalar registers; R' z = b
    runs leaves first (k = NV - 1 .. 0, valid since parent[k] < k), then R x = z runs root first (i = 0 .. NV - 1);
    entry (k, ancestor c) is at tbase[k] + depth[c] and entry (descendant r, i) is at tbase[r] + depth[i]."""
    T = tree(par)
    nv, anc, desc, depth = T["nv"], T["anc"], T["desc"], T["depth"]
    L = tlayout(par)
    tb = L["tbase"]
    ndl = (nv + 31) // 32

    def mask(rs, t):
        return sum(1 << (r & 31) for r in rs if r >> 5 == t)

    ancm = [mask(anc[k], t) for k in range(nv) for t in range(ndl)]
    descm = [mask(desc[i], t) for i in range(nv) for t in range(ndl)]
    lst = lambda v: ", ".join(map(str, v))
    F = "0xffffffffu"
    o = [f"// (nv128 stages 3, 5) {name}: see forest_engine.nv128.tree_solve_t (looped)",
         f"__device__ const unsigned short nvqa_tb[{ndl * 32}] = "
         f"{{{lst([tb[32 * t + l] if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)])}}};",
         f"__device__ const unsigned char nvqa_dl[{ndl * 32}] = "
         f"{{{lst([depth[32 * t + l] if 32 * t + l < nv else 0 for t in range(ndl) for l in range(32)])}}};",
         f"__constant__ unsigned short nvqa_tbk[{nv}] = {{{lst(tb[:nv])}}};",
         f"__constant__ unsigned char nvqa_dk[{nv}] = {{{lst(depth)}}};",
         f"__constant__ unsigned nvqa_anc[{nv * ndl}] = {{{lst(ancm)}}};",
         f"__constant__ unsigned nvqa_desc[{nv * ndl}] = {{{lst(descm)}}};",
         f"__device__ __noinline__ void {name}(const float* L, float* b, int lane) {{",
         "  const unsigned bit = 1u << lane;",
         "  __syncwarp();"]
    for t in range(ndl):
        o.append(f"  float y{t} = lane + {32 * t} < NV ? b[lane + {32 * t}] : 0.f;")
        o.append(f"  const int tb{t} = nvqa_tb[lane + {32 * t}], dl{t} = nvqa_dl[lane + {32 * t}];")
    for s in reversed(range(ndl)):
        lo, hi = 32 * s, min(32 * s + 31, nv - 1)
        o.append("#pragma unroll 1")
        o.append(f"  for (int k = {hi}; k >= {lo}; k--) {{  // R' z = b: pivots {hi} .. {lo} (slot {s})")
        o.append("    const int tbk = nvqa_tbk[k];")
        o.append("    const float d = L[tbk + nvqa_dk[k]];")
        o.append(f"    const float z = div_fast(__shfl_sync({F}, y{s}, k & 31), d, rcp_step(d));")
        o.append(f"    if (lane == (k & 31)) y{s} = z;")
        for t in range(s + 1):
            o.append(f"    if (nvqa_anc[k * {ndl} + {t}] & bit) y{t} -= L[tbk + dl{t}] * z;")
        o.append("  }")
    for s in range(ndl):
        lo, hi = 32 * s, min(32 * s + 31, nv - 1)
        o.append("#pragma unroll 1")
        o.append(f"  for (int i = {lo}; i <= {hi}; i++) {{  // R x = z: pivots {lo} .. {hi} (slot {s})")
        o.append("    const int di = nvqa_dk[i];")
        o.append("    const float d = L[nvqa_tbk[i] + di];")
        o.append(f"    const float x = div_fast(__shfl_sync({F}, y{s}, i & 31), d, rcp_step(d));")
        o.append(f"    if (lane == (i & 31)) y{s} = x;")
        for t in range(s, ndl):
            o.append(f"    if (nvqa_desc[i * {ndl} + {t}] & bit) y{t} -= L[tb{t} + di] * x;")
        o.append("  }")
    o.append("  __syncwarp();")
    for t in range(ndl):
        o.append(f"  if (lane + {32 * t} < NV) b[lane + {32 * t}] = y{t};")
    o.append("  __syncwarp();")
    o.append("}")
    return "\n".join(o) + "\n"


def tri_mul_rtr_t(par):
    """tri_mul_rtr (-DDK_ADJ_DEBUG's |M a*|) for L_Q = R stored on M's tree pattern (tlayout): lane 0 alone."""
    L = tlayout(par)
    T = tree(par)
    rows = [i for i in range(T["nv"]) for _ in range(T["depth"][i] + 1)]
    cols = [a for i in range(T["nv"]) for a in list(reversed(T["anc"][i])) + [i]]
    lst = lambda v: ", ".join(map(str, v))
    return (f"// (nv128 stage 5) out = R' (R x) for L_Q = R on M's tree pattern (-DDK_ADJ_DEBUG's |M a*|); tmp: NV scratch\n"
            f"__device__ const unsigned char nvqd_r[{L['nnz']}] = {{{lst(rows)}}};\n"
            f"__device__ const unsigned char nvqd_c[{L['nnz']}] = {{{lst(cols)}}};\n"
            "__device__ void tri_mul_rtr(const float* L, const float* x, float* tmp, float* out, int lane) {\n"
            "  __syncwarp();\n"
            "  if (lane == 0) {\n"
            "    for (int i = 0; i < NV; i++) tmp[i] = out[i] = 0.f;\n"
            f"    for (int q = 0; q < {L['nnz']}; q++) tmp[nvqd_r[q]] += L[q] * x[nvqd_c[q]];\n"
            f"    for (int q = 0; q < {L['nnz']}; q++) out[nvqd_c[q]] += L[q] * tmp[nvqd_r[q]];\n"
            "  }\n"
            "  __syncwarp();\n"
            "}\n")


def s5_header(m, st):
    """The pattern-storage definitions ahead of struct Sim: the words of the stored factors (NNZ_LQ, NNZ_LH, NNZ_ADJ), the
    table of L_Q's entries in k_post's storage of L (nvq_src: the tape's L_Q is gathered from it), tape_put_idx, LRAW,
    and with the Newton factor on the closure struct HL (its storage, entries addressed by the packed triangle's
    index through nvs_slot, so the Hessian assembly's code stays the same)."""
    tl, cl = st["tl"], st["cl"]
    lidx = cl["idx"] if st["lh"] else _tri
    par = [int(p) for p in m.dof_parentid]
    T = tree(par)
    src = [lidx(i, a) for i in range(m.nv) for a in list(reversed(T["anc"][i])) + [i]]
    lst = lambda v: ", ".join(map(str, v))
    o = ["// (nv128 stage 5) the factors on their patterns (forest_engine.nv128.storage): words of L_Q (M's tree pattern),",
         "// of the Newton factor (the closure of P_H, or the packed triangle) and of the adjoint's copy of either",
         f"#define NNZ_LQ {st['nnz_lq']}",
         f"#define NNZ_LH {st['nnz_lh']}",
         f"#define NNZ_ADJ {max(st['nnz_lq'], st['nnz_lh'])}",
         "// the stored entries of L_Q in substep_post's storage of L, in the record's order (tlayout)",
         f"__device__ const unsigned short nvq_src[{tl['nnz']}] = {{{lst(src)}}};",
         "__device__ __noinline__ void tape_put_idx(float* dst, const float* src, const unsigned short* idx, int n, int end,",
         "                                          int lane) {",
         "  for (int i = lane; i < end; i += 32) __stcs(dst + i, i < n ? src[idx[i]] : 0.f);",
         "}",
         "__device__ __forceinline__ float* LRAW(float* p) { return p; }"]
    if st["lh"]:
        o += ["// (nv128 stage 5) the Newton factor's storage on the closure of P_H (clayout): v[nvs_slot[e]] is the entry of",
              "// packed-triangle index e (the assembly's addressing; entries outside the closure go to the spare slot",
              "// NNZ_LH, never read); the factor's own code (chol_solve_hp, chol_solve_tree_c) addresses v directly",
              f"__device__ const unsigned short nvs_slot[NTRI] = {{{lst(cl['slot'])}}};",
              "// the packed-triangle index of every stored entry (the copies L = M)",
              f"__device__ const unsigned short nvc_tri[NNZ_LH] = {{{lst(cl['tri'])}}};",
              "struct HL {",
              "  float v[NNZ_LH + 1];",
              "  __device__ __forceinline__ float& operator[](int e) { return v[nvs_slot[e]]; }",
              "  __device__ __forceinline__ const float& operator[](int e) const { return v[nvs_slot[e]]; }",
              "};",
              "__device__ __forceinline__ float* LRAW(HL& h) { return h.v; }"]
    return "\n".join(o) + "\n"
