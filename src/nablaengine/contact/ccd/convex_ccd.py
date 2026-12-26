"""Unified general convex CCD for meshes, box-box, cylinders, and ellipsoids (MuJoCo Warp 3.17 native CCD: GJK, EPA,
multicontact over RF/D1/DN/double), backed by convex_ccd.cuh and the shared templated GJK/EPA core (box_box_ccd.TPL)."""
import re

import mujoco
from nablaengine.codegen.text import cuh as _cuh
from nablaengine import config
_cu = _cuh.here(__file__)

TYPES = ((2, 5), (5, 5), (5, 3), (1, 6), (2, 6), (5, 6), (3, 6), (6, 6))
COND = "((t1 == 2 && t2 == 5) || (t1 == 5 && (t2 == 5 || t2 == 3)) || (t2 == 6 && t1 != 0))"


def header(m):
    """#defines of the convex CCD (the model's ccd_iterations, ccd_tolerance, and mesh multicontact buffer sizes)."""
    from nablaengine.contact.shapes import mesh
    mt = mesh.tables(m)
    sizes = (f"#define CY_NPOLY {max(16, mt['poly_max'])}\n#define CY_NDEG {max(3, mt['deg_max'])}\n#define CY_HAS_MESH 1\n"
             if mt is not None else "")
    return (f"#define CY_GJK_ITERATIONS {int(m.opt.ccd_iterations)}\n"
            f"#define CY_EPA_ITERATIONS {int(m.opt.ccd_iterations)}\n"
            f"#define CY_CCD_TOLERANCE {float(m.opt.ccd_tolerance):.9g}f\n" + sizes)


def pairs(m):
    """Whether model m has a capsule-cylinder, cylinder-cylinder, cylinder-box pair or a mesh with a sphere, capsule,
    cylinder, box or mesh."""
    G = mujoco.mjtGeom
    mesh = int(G.mjGEOM_MESH)
    want = {tuple(sorted(x)) for x in ((int(G.mjGEOM_CAPSULE), int(G.mjGEOM_CYLINDER)),
                                       (int(G.mjGEOM_CYLINDER), int(G.mjGEOM_CYLINDER)),
                                       (int(G.mjGEOM_CYLINDER), int(G.mjGEOM_BOX)))}
    want |= {tuple(sorted((int(t), mesh))) for t in (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER, G.mjGEOM_BOX,
                                                     G.mjGEOM_MESH)}
    return any(tuple(sorted((int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]])))) in want
               for p in range(m.npair))


def ccd_nt():
    """$DK_CCD_NT (default 4): the CCD replay's tangents per pass (CY_NT, NT_HEAD)."""
    v = (config.env.get("DK_CCD_NT") or "4").strip()
    if v not in ("1", "2", "3", "4", "6", "12"):
        raise ValueError(f"DK_CCD_NT={v!r}: one of 1, 2, 3, 4, 6, 12")
    return int(v)


NT_HEAD = """#ifndef CY_NT
#define CY_NT @NT@
#endif
#if 12 % CY_NT != 0
#error "CY_NT: one of 1, 2, 3, 4, 6, 12"
#endif
"""

ADJ_FN = _cu.section("convex_ccd_adj.cuh", "adj")
GRAD64 = "nablaengine_convex_grad64"  # the custom numeric of grad64
FLAT = "nablaengine_flat_cylinder"  # the custom numerics of flat_head: a tilt in rad
HELD_MESH = "nablaengine_held_mesh"  # and 1


def flat_head(m):
    """The defines of the backward rules that hold contact points on one geom (convex_ccd_adj.cuh's cyf_held): cylinders
    standing flat on a box face where the model has the custom numeric FLAT > 0, and a mesh against a box or a mesh, on
    a face of either, with HELD_MESH = 1; "" without them: the exact derivative."""
    def num(name):
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, name)
        return float(m.numeric_data[int(m.numeric_adr[i])]) if i >= 0 else 0.0
    eps = num(FLAT)
    if not 0 <= eps <= 0.5:
        raise ValueError(f"custom numeric {FLAT} = {eps}: a tilt from 0 (off) to 0.5 rad")
    return (f"#define CY_FLAT_ADJ {eps:.6f}f\n" if eps else "") + ("#define CY_HELD_MESH 1\n" if num(HELD_MESH) else "")


def grad64(m):
    """The backward pass's convex collision search in double precision (custom numeric GRAD64 = 1): the forward's own
    search, so its contact points. In single precision a cylinder flat on a box ends on other points of its rim, and the
    gradient can grow without bound. Nothing to do in a DK_FP64 build."""
    from nablaengine.engine.assembly import fp64
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, GRAD64)
    on = i >= 0 and m.numeric_data[int(m.numeric_adr[i])] != 0 and not fp64.enabled()
    if on and ccd_nt() < 2:
        raise ValueError(f"custom numeric {GRAD64} needs DK_CCD_NT >= 2")
    return on


def device(double_dual=False):
    """RF, D1/DN, and optional double instances of convex CCD (with duals, RF, and shared ccd_tpl core); double_dual: DN
    over double (grad64)."""
    from nablaengine.contact.ccd import box_box_ccd
    from nablaengine.contact.ccd.dual import DUAL_DEVICE, RF_DEVICE, dn_device
    return (DUAL_DEVICE + "#ifndef DK_RF_DEVICE\n#define DK_RF_DEVICE\n" + RF_DEVICE + "#endif\n"
            + NT_HEAD.replace("@NT@", str(ccd_nt())) + "#if CY_NT > 1\n#define DN_K CY_NT\n" + dn_device(double=double_dual)
            + "#endif\n" + ("#define CY_DUAL64 1  // (convex_ccd.grad64)\n" if double_dual else "")
            + box_box_ccd.TPL + _cu.load("convex_ccd_defs.cuh") + _cu.load("convex_ccd.cuh")
            + _cu.section("convex_ccd_adj.cuh", "pairs"))


def apply_rec(src):
    """src (an adjoint text with cyc_adj) with the contact's record handed from adj_contact_one's replay call of
    adj_pair_geom to its VJP call (cyc_adj does not replay again)."""
    heads = ("__device__ __noinline__ int adj_contact_geom(", "__device__ __forceinline__ int adj_pair_geom(",
             "__device__ __forceinline__ int adj_pair_geom_aux(")
    for h in heads:
        n = src.count(h)
        if n == 0 and h != heads[2]:
            raise RuntimeError(f"cylccd.apply_rec: no {h!r}")
        if n > 1:
            raise RuntimeError(f"cylccd.apply_rec: {h!r} {n} times")
        if n:
            j = src.index(") {", src.index(h))
            src = src[:j] + ", CyRec* crec" + src[j:]
    out, i, nrec = [], 0, 0
    for mt in re.finditer(r"\b(adj_contact_geom|adj_pair_geom|adj_pair_geom_aux)\(", src):
        if src[max(0, mt.start() - 4):mt.start()] == "int ":
            continue
        k, depth = mt.end(), 1
        while depth:
            depth += {"(": 1, ")": -1}.get(src[k], 0)
            k += 1
        args = src[mt.end():k - 1]
        if "&nu, nullptr, nullptr" in args or "&nu2, cot, gb" in args:
            arg, nrec = "&crec", nrec + 1
        elif re.search(r"\bcot, gb(, mvid)?$", args):
            arg = "crec"
        else:
            arg = "nullptr"
        out.append(src[i:k - 1] + ", " + arg)
        i = k - 1
    src = "".join(out) + src[i:]
    if nrec != 2:
        raise RuntimeError(f"cylccd.apply_rec: {nrec} adj_contact_one calls (expected 2)")
    first = re.search(r"\n( *)(const int br = adj_pair_geom(_aux)?\(pair, slot, [^\n]*&crec\);\n)", src)
    if first is None:
        raise RuntimeError("cylccd.apply_rec: no replay call in adj_contact_one")
    decl = f"\n{first.group(1)}CyRec crec;  // (g1_engine.cylccd: the replay's record for the VJP's call)\n" \
           f"{first.group(1)}crec.kind = -1;\n{first.group(1)}"
    return src[:first.start()] + decl + first.group(2) + src[first.end():]
