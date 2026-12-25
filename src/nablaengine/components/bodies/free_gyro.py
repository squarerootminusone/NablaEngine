"""The gyroscopic velocity derivative of standalone free bodies in implicitfast (MuJoCo 3.17)."""
import mujoco
import numpy as np
from nablaengine.codegen.text import patch as _patch
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

ADJ_Y_ANCHOR = "  for (int i = lane; i < NV; i += 32) s.y[i] = s.abar[i];\n"
HAND_HEAD = "struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n"
SIMN_OUT = "  float *qpos, *qvel;  // the kernel's outputs (implicitfast only)\n"


def bodies(m):
    """The standalone free bodies (free joint, tree of 6 dofs) of an implicitfast model, ascending; [] otherwise."""
    if int(m.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
        return []
    out = []
    for b in range(1, m.nbody):
        if int(m.body_jntnum[b]) != 1:
            continue
        j = int(m.body_jntadr[b])
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        if int(m.tree_dofnum[int(m.dof_treeid[int(m.jnt_dofadr[j])])]) == 6:
            out.append(b)
    return out


def applies(m):
    return bool(bodies(m))


def check(m):
    """ValueError for a tendon with damping, or with an actuator whose kv is not 0, whose support includes a standalone
    free body's dofs (their implicit terms are added outside M; the block would miss them)."""
    if not applies(m):
        return
    for b in bodies(m):
        kids = [k for k in range(1, m.nbody) if int(m.body_parentid[k]) == b]
        if kids:
            raise ValueError(f"body {b}: a standalone free body with jointless child bodies {kids} (forest_engine."
                             "free_gyro takes the body's own inertials; fuse them, nablaengine.envs.convert)")
    from nablaengine.components.tendons import fixed as tendon
    dofs = set()
    for b in bodies(m):
        d0 = int(m.body_dofadr[b])
        dofs |= set(range(d0, d0 + 6))
    from nablaengine.components.actuators import muscle
    acts = set()
    for a, t in tendon.actuators(m):
        if muscle.is_general(m, a):
            kv = muscle.plain_constants(m, a)[2]
        else:
            kv = -m.actuator_biasprm[a, 2] if int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE) else 0.0
        if kv != 0:
            acts.add(t)
    for t in range(m.ntendon):
        if not (tendon.damping(m, t) > 0 or t in acts):
            continue
        sup = {d for d, _ in tendon.support_list(m, t)}
        if sup & dofs:
            raise ValueError(f"tendon {t}: damping or an actuator on a standalone free body's dofs under implicitfast "
                             "(forest_engine.free_gyro: the body's implicit block does not include it)")


def _f(x):
    return f"{float(np.float32(x))!r}f"


def constants(m):
    """Per body: mass, COM offset (3, body frame), inertia about the COM in the body frame (xx yy zz xy xz yz)."""
    out = []
    for b in bodies(m):
        q = m.body_iquat[b]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        R = R.reshape(3, 3)
        I = R @ np.diag(m.body_inertia[b]) @ R.T
        out.append([m.body_mass[b], *m.body_ipos[b], I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
    return np.asarray(out, np.float64)


def _defs(m, damp, pw=False):
    bs = bodies(m)
    c = constants(m)
    dof = ", ".join(str(int(m.body_dofadr[b])) for b in bs)
    qad = ", ".join(str(int(m.jnt_qposadr[m.body_jntadr[b]])) for b in bs)
    vals = ",\n  ".join(", ".join(_f(x) for x in row) for row in c)
    bid = ", ".join(str(int(b)) for b in bs)
    return rf"""// forest_engine.free_gyro: the standalone free bodies (MuJoCo 3.17's implicit free-body block): dof and qpos
// addresses, mass, COM offset, inertia about the COM (body frame: xx yy zz xy xz yz)
#define NFG {len(bs)}
__device__ const int c_fg_dof[NFG] = {{{dof}}}, c_fg_qadr[NFG] = {{{qad}}}, c_fg_body[NFG] = {{{bid}}};
__device__ const float c_fg[NFG * 10] = {{
  {vals}}};
#define FG_DAMP(s, d) ({damp})
#define FG_PW {int(pw)}  // the rows from the world's inertials (body_ipos: per-world mass, moments, COM offset)
#if FG_PW
#define FG_COM(s) ((s).com)
#else
#define FG_COM(s) ((const float*)0)
#endif

// body f's row p (mass, COM offset, inertia about the COM in the body frame: xx yy zz xy xz yz): c_fg's, or with
// per-world inertials the world's (com: the state's com array), as body_ipos gives them to the rest of the step
__device__ __forceinline__ void fg_row(int f, const float* com, float* p) {{
#if FG_PW
  const int b = c_fg_body[f];
  float ip[7], col[3][3];
  body_ipos(b, com, ip);
  p[0] = ip[3]; p[1] = ip[0]; p[2] = ip[1]; p[3] = ip[2];
  for (int k = 0; k < 3; k++) {{
    float e[3] = {{0.f, 0.f, 0.f}};
    e[k] = 1.f;
    qrot(c_iquat + 4 * b, e, col[k]);  // column k of the inertia frame (body frame)
  }}
  const int ii[6] = {{0, 1, 2, 0, 0, 1}}, jj[6] = {{0, 1, 2, 1, 2, 2}};
  for (int t = 0; t < 6; t++)
    p[4 + t] = ip[4] * col[0][ii[t]] * col[0][jj[t]] + ip[5] * col[1][ii[t]] * col[1][jj[t]] +
               ip[6] * col[2][ii[t]] * col[2][jj[t]];
#else
  (void)com;
  for (int k = 0; k < 10; k++) p[k] = c_fg[10 * f + k];
#endif
}}

// R (row-major) of the normalized quaternion q
__device__ __forceinline__ void fg_rot(const float* q, float* R) {{
  const float n = rsqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  const float Q[4] = {{q[0] * n, q[1] * n, q[2] * n, q[3] * n}};
  for (int k = 0; k < 3; k++) {{
    float e[3] = {{0.f, 0.f, 0.f}}, c[3];
    e[k] = 1.f;
    qrot(Q, e, c);
    R[k] = c[0]; R[3 + k] = c[1]; R[6 + k] = c[2];
  }}
}}

// body f's K(w) = s w' - (w . s) I + [w x s]x and C(w) = -m [s]x K + [w]x I_c - [I_c w]x (body frame, row-major)
__device__ __forceinline__ void fg_kc(const float* p, const float* w, float* K, float* C) {{
  const float m = p[0], s[3] = {{p[1], p[2], p[3]}};
  const float I[9] = {{p[4], p[7], p[8], p[7], p[5], p[9], p[8], p[9], p[6]}};
  const float ws = w[0] * s[0] + w[1] * s[1] + w[2] * s[2];
  const float x[3] = {{w[1] * s[2] - w[2] * s[1], w[2] * s[0] - w[0] * s[2], w[0] * s[1] - w[1] * s[0]}};  // w x s
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) K[3 * i + j] = s[i] * w[j] - (i == j ? ws : 0.f);
  K[1] -= x[2]; K[2] += x[1]; K[3] += x[2]; K[5] -= x[0]; K[6] -= x[1]; K[7] += x[0];
  float Iw[3];
  for (int i = 0; i < 3; i++) Iw[i] = I[3 * i] * w[0] + I[3 * i + 1] * w[1] + I[3 * i + 2] * w[2];
  for (int j = 0; j < 3; j++) {{
    const float k0 = K[j], k1 = K[3 + j], k2 = K[6 + j];
    const float i0 = I[j], i1 = I[3 + j], i2 = I[6 + j];
    C[j] = -m * (s[1] * k2 - s[2] * k1) + (w[1] * i2 - w[2] * i1);
    C[3 + j] = -m * (s[2] * k0 - s[0] * k2) + (w[2] * i0 - w[0] * i2);
    C[6 + j] = -m * (s[0] * k1 - s[1] * k0) + (w[0] * i1 - w[1] * i0);
  }}
  C[1] += Iw[2]; C[2] -= Iw[1]; C[3] -= Iw[2]; C[5] += Iw[0]; C[6] += Iw[1]; C[7] -= Iw[0];  // - [I_c w]x
}}

// body f's h G columns 3..5 (6 x 3, row-major) at the local angular velocity w and rotation R
__device__ __forceinline__ void fg_hg(const float* p, const float* w, const float* R, float h, float* G) {{
  float K[9], C[9];
  fg_kc(p, w, K, C);
  const float hm = -h * p[0];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {{
      G[3 * i + j] = hm * (R[3 * i] * K[j] + R[3 * i + 1] * K[3 + j] + R[3 * i + 2] * K[6 + j]);
      G[9 + 3 * i + j] = h * C[3 * i + j];
    }}
}}

// forward: body f's 6 entries of a_adv = A^-1 (M a*), A = M6 + h damping + h G (LU with partial pivoting)
template <class S>
__device__ __forceinline__ void fg_solve(S& s, int f, float h) {{
  const int d0 = c_fg_dof[f];
  float A[6][7], R[9], G[18];
  for (int i = 0; i < 6; i++) {{
    for (int j = 0; j < 6; j++) A[i][j] = s.M[i >= j ? TRI(d0 + i, d0 + j) : TRI(d0 + j, d0 + i)];
    A[i][i] += h * FG_DAMP(s, d0 + i);
    A[i][6] = s.Ma[d0 + i];
  }}
  fg_rot(s.qpos + c_fg_qadr[f] + 3, R);
  const float w[3] = {{s.qvel[d0 + 3], s.qvel[d0 + 4], s.qvel[d0 + 5]}};
  float p[10];
  fg_row(f, FG_COM(s), p);
  fg_hg(p, w, R, h, G);
  for (int i = 0; i < 6; i++)
    for (int j = 0; j < 3; j++) A[i][3 + j] += G[3 * i + j];
  for (int k = 0; k < 6; k++) {{
    int p = k;
    for (int i = k + 1; i < 6; i++)
      if (fabsf(A[i][k]) > fabsf(A[p][k])) p = i;
    if (p != k)
      for (int j = k; j < 7; j++) {{ const float t = A[k][j]; A[k][j] = A[p][j]; A[p][j] = t; }}
    const float inv = 1.f / A[k][k];
    for (int i = k + 1; i < 6; i++) {{
      const float l = A[i][k] * inv;
      for (int j = k + 1; j < 7; j++) A[i][j] -= l * A[k][j];
    }}
  }}
  for (int i = 5; i >= 0; i--) {{
    float x = A[i][6];
    for (int j = i + 1; j < 6; j++) x -= A[i][j] * A[j][6];
    A[i][6] = x / A[i][i];
  }}
  for (int i = 0; i < 6; i++) s.tmp[d0 + i] = A[i][6];
}}
"""


ADJ_DEVICE = _cu.load("free_gyro.cuh")


def apply(src, m):
    """The edits for a model with standalone free bodies under implicitfast (bodies()); the text unchanged otherwise.
    On the final text (after world_params: a per-world damping build reads s.dampw)."""
    if not applies(m):
        return src
    check(m)
    damp = "s.dampw[d]" if "s.dampw[i]" in src else "c_damp[d]"
    # per-world inertials (world_params' body_ipos with mass and moments, out[7]): the rows from the world's values;
    # their cotangents through this block are not added (d/d inertials of the implicit gyroscopic term)
    # (world_params' torso / inertial edits give body_ipos out[7]; its host edits set SimN.com under the same rule)
    pw = False
    if "void body_ipos(" in src:
        i = src.index("void body_ipos(")
        pw = "out[4 + k]" in src[i:src.index("\n}\n", i)]
    if pw and src.index("void body_ipos(") > src.index("// @slot free_gyro_defs\n"):
        raise RuntimeError("free_gyro: body_ipos is defined after the free-body block's slot")
    src = _patch.slot(src, "free_gyro_defs", _defs(m, damp.replace("[d]", "[(d)]"), pw))
    if pw:  # the split forward's SimNT reads the world's com words through a pointer into its Hand (as qsm)
        src = _patch.sub(src, SIMN_OUT, SIMN_OUT + "  const float* com;  // (free_gyro: Hand::com, the world's inertials)\n")
        # and the world's Hand keeps a copy of the words (k_pre copies them, k_post points SimN at them: the host
        # kernel's edits, world_params.apply_params part "host")
        w = "CIPW" if "#define CIPW" in src else "7"
        src = _patch.sub(src, HAND_HEAD, HAND_HEAD + f"  float fgcom[{w}];  // (free_gyro: the world's com words, for SimN)\n")
    i = src.index(ADJ_Y_ANCHOR) + len(ADJ_Y_ANCHOR)
    line = src[i:src.index("\n", i) + 1]
    if "s.L" not in line or "s.y" not in line:
        raise RuntimeError(f"free_gyro: adj_solves' solve line: {line!r}")
    if line == "  tri_solve_packed(s.L, s.y, lane);\n":  # the dense factor: the bodies' own 6 x 6 blocks
        solves = "  fg_tri_cols(s.L, s.y, s.lam, s.ny, lane);\n"
    else:
        solves = "".join(line.replace("s.y", z) for z in ("s.y", "s.lam", "s.ny"))
    src = _patch.sub(src, ADJ_Y_ANCHOR, "  fg_adj_cols(s, s.y, s.lam, s.ny, lane);  // (forest_engine.free_gyro: a_adv bar -> u = Q0 y)\n" + solves
                + "  __syncwarp();\n  fg_adj_u(s, s.y, s.lam, s.ny, lane);\n" + ADJ_Y_ANCHOR)
    return _patch.feature(src, "FREE_GYRO")
