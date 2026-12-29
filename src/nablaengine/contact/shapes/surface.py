"""Smooth surfaces: one shape for a whole link, such as a fingertip or a palm, as a signed-distance grid (surface.cuh).

MuJoCo C has no such shape; parity step 54 gives it this one (parity/hoi/surfaces.py). In the MJCF it is a box geom that encloses the skin (so
every bound and the bounding-box test hold; margin 0) and a custom text nablaengine_surface_<geom name> with "FILE.npz LINK 1", or
"FILE.npz LINK -1" for the mirror image in y. The file holds per link, in mm in the link's frame: LINK/grid (int16 coefficients of a
quadratic B-spline), LINK/seeds (points spread over the skin) and LINK/meta = the grid's origin (3), cell and unit, the seeds' widest
gap, the geom's centre (3) and half sizes (3). The geom sits at that centre (mirrored: y turned round), its axes along the link's.
A surface collides with capsules, boxes and other surfaces (up to 4 contacts each). Of two surfaces the first geom gives the distance
and the second one the points (surface.cuh): a thin blade or a sharp edge belongs in the second. A box fixed to the world gives the
distance as well, with its edges rounded by 3 mm. An object geom of object_size can have one of several surfaces per world: its text
lists them, parted by "; ", and its on flag is 1 for the first, 2 for the second.
Many surfaces (more than FILE_WORDS words of grids, or $DK_SURF_FILE=1) are not in the engine's text: tables writes them to a file next
to the compiled library, which reads it once per device (surface_file.cuh); the numbers are the same. LINK/reach in the input file
(reach(grid, meta)) saves computing it at every start.
A model without surfaces gets the engine's text unchanged."""
import hashlib
import os
import re
import tempfile

import numpy as np

from nablaengine import config

from nablaengine.codegen.text import cuh as _cuh
from nablaengine.codegen.text import patch as _patch
_cu = _cuh.here(__file__)

PREFIX = "nablaengine_surface_"
DEVICE, PAIRS = _cu.section("surface.cuh", "device"), _cu.section("surface.cuh", "pairs")
FEATURES = 20  # surface.cuh: SURF_FEAT
DIRS = 32  # surface.cuh: SURF_DIRS
FILE_WORDS = 1 << 23  # 64-bit words of grids that the engine's text holds, at most (64 MB)
FILE = "#define SURF_FILE"  # an engine whose surfaces are in a file has this


def surfaces(m):
    """{geom id: [(file, link, 1 or -1), one per surface]} from the custom texts."""
    import mujoco
    out = {}
    for i in range(m.ntext):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXT, i) or ""
        if name.startswith(PREFIX):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name[len(PREFIX):])
            a = int(m.text_adr[i])
            ws = [w.rsplit(" ", 2) for w in bytes(m.text_data[a:a + int(m.text_size[i])]).decode().rstrip("\0").split("; ")]
            if g < 0 or any(len(w) != 3 or w[2] not in ("1", "-1") for w in ws):
                raise ValueError(f"custom text {name}: no such geom, or not FILE LINK 1 (or -1)")
            out[g] = [(w[0], w[1], int(w[2])) for w in ws]
    return out


def flats(m):
    """The boxes fixed to the world that a surface can meet: they give the distance themselves (surface.cuh)."""
    import mujoco
    su, out = surfaces(m), set()
    for a, b in zip(m.pair_geom1.tolist(), m.pair_geom2.tolist()):
        for g, o in ((a, b), (b, a)):
            if o in su and g not in su and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX) \
                    and m.body_weldid[m.geom_bodyid[g]] == 0 and m.body_mocapid[m.geom_bodyid[g]] < 0:
                out.add(g)
    return out


def two(m):
    """Whether two surfaces, or a surface and a fixed box, can meet."""
    su = surfaces(m)
    return bool(flats(m)) or any(int(a) in su and int(b) in su for a, b in zip(m.pair_geom1, m.pair_geom2))


def on(m):
    """Whether a collision geom of the model is a surface."""
    su = surfaces(m)
    if not su:
        return False
    from nablaengine.model import topology
    return any(g in su for g in topology.collision_geoms(m))


def check(m, terrain=None):
    """ValueError where a surface is not an enclosing box, or meets a shape it does not collide with."""
    import mujoco
    su = surfaces(m)
    if not su:
        return
    B, C = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if terrain is not None:
        raise ValueError("smooth surfaces: not with terrain")
    if not m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD:
        raise ValueError("smooth surfaces: need nativeccd disabled (box-box through the primitive)")
    file = {f: np.load(f) for f in {f for ws in su.values() for f, _, _ in ws}}  # (once per file: opening one with many links is slow)
    for g, f, l in ((g, f, l) for g, ws in su.items() for f, l, _ in ws):
        half, seeds = file[f][f"{l}/meta"][9:12] * 1e-3, len(file[f][f"{l}/seeds"])
        if int(m.geom_type[g]) != B or (m.geom_size[g] < half - 1e-6).any():
            raise ValueError(f"smooth surface {name(g)}: not a box geom of at least the half sizes {half}")
        if FEATURES + seeds > 255 or seeds % 8:
            raise ValueError(f"smooth surface {name(g)}: {seeds} seeds, not a multiple of 8 up to {255 - FEATURES}")
    for p in range(m.npair):
        a, b = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        if a not in su and b not in su:
            continue
        o = b if a in su else a
        if int(m.geom_type[o]) not in (B, C) or float(m.pair_margin[p]) != 0:
            raise ValueError(f"smooth surface: pair ({name(a)}, {name(b)}): only capsules, boxes and surfaces, without a margin")


def _groups(s):
    """The seeds in an order in which every 8 in a row lie next to each other (halved along the longest side)."""
    if len(s) <= 8:
        return s
    s = s[np.argsort(s[:, np.argmax(np.ptp(s, axis=0))], kind="stable")]
    k = 8 * ((len(s) // 8 + 1) // 2)
    return np.concatenate([_groups(s[:k]), _groups(s[k:])])


def _ball(g):
    """Centre and radius of a ball around each group."""
    c = 0.5 * (g.min(1) + g.max(1))
    return np.concatenate([c, np.linalg.norm(g - c[:, None], axis=2).max(1, keepdims=True) + 1e-6], 1)


def _skin(a, lo, h):
    """Points of the spline's zero surface: where the edges of a lattice at half the grid's spacing cross it."""
    for k in range(3):  # (the coefficients to values, at the grid's points and half way between them)
        a = np.moveaxis(a, k, 0)
        v = np.empty((2 * len(a) - 1, *a.shape[1:]))
        v[2:-1:2] = 0.125 * (a[:-2] + a[2:]) + 0.75 * a[1:-1]
        v[0], v[-1], v[1::2] = a[0], a[-1], 0.5 * (a[:-1] + a[1:])
        a = np.moveaxis(v, 0, k)
    out = []
    for k in range(3):
        v = np.moveaxis(a, k, 0)
        i = np.argwhere((v[:-1] < 0) != (v[1:] < 0))
        v0, v1 = v[tuple(i.T)], v[1:][tuple(i.T)]
        x = i.astype(float)
        x[:, 0] += v0 / (v0 - v1)
        out.append(x[:, {0: (0, 1, 2), 1: (1, 0, 2), 2: (1, 2, 0)}[k]])
    return np.concatenate(out) * 0.5 * h + lo


def _reach(p):
    """How far the points p (m) reach from the geom's centre, by direction, in 0.01 mm: per cell of an octahedral map the largest reach
    along v, |v|_1 = 1. The reach is convex in v and v linear over a cell (or its half), so the largest is at a corner. 0.05 mm more for
    the skin's curvature between the points."""
    a, b = np.meshgrid(*2 * [np.linspace(-1, 1, DIRS + 1)], indexing="ij")
    z = 1 - abs(a) - abs(b)
    v = np.stack([np.where(z < 0, np.copysign(1 - abs(b), a), a), np.where(z < 0, np.copysign(1 - abs(a), b), b), z], -1)
    r = np.max([(v @ q.T).max(-1) for q in np.array_split(p, len(p) // 4096 + 1)], 0)
    r = np.maximum(np.maximum(r[:-1, :-1], r[1:, :-1]), np.maximum(r[:-1, 1:], r[1:, 1:]))
    return np.ceil(1e5 * (r + 5e-5)).astype(int).ravel()


def reach(grid, meta):
    """LINK/reach of a grid and its meta (see the module's text): the skin's reach by direction."""
    e = np.asarray(meta, float)
    return _reach(_skin(np.asarray(grid, float), 1e-3 * (e[:3] - e[6:9]), 1e-3 * e[3])).astype(np.int16)


def _blocks(a):
    """The grid as blocks of 2 x 2 x 2 cells (surf_cells), as 64-bit words; an odd edge is doubled."""
    a = np.pad(a.astype("<i2"), [(0, k % 2) for k in a.shape], mode="edge")
    x, y, z = (k // 2 for k in a.shape)
    return a.reshape(x, 2, y, 2, z, 2).transpose(0, 2, 4, 1, 3, 5).copy().reshape(-1).view("<u8")


def tables(m, geoms, fixed=()):
    """The engine text of the constants, and {geom id: its (first) row}; a link and its mirror image share a grid. fixed: the geoms
    of flats, whose rows have only half sizes."""
    su, lit = surfaces(m), lambda x: f"{float(np.float32(x)):.9e}f"
    grids, seeds, balls, reach, rows, at, ids = [], [], [], [], [], {}, {}
    file = {f: np.load(f) for f in {f for g in geoms if g in su for f, _, _ in su[g]}}
    words = 0
    for g, (f, l, flip) in ((g, w) for g in geoms if g in su for w in su[g]):
        if (f, l) not in at:
            z = file[f]
            e, s, a = z[f"{l}/meta"], z[f"{l}/seeds"], z[f"{l}/grid"]
            s = _groups(s)
            o = (*(1e-3 * (e[:3] - e[6:9])), 1e-3 * e[3], 1e3 / e[3], 1e-3 * e[4])
            at[f, l] = (f"{words // 2}, {a.shape[0]}, {a.shape[1]}, {a.shape[2]}, {', '.join(map(lit, o))}, "
                        f"{sum(map(len, seeds))}, {len(s)}, {lit(1e-3 * e[5])}, @G{sum(map(len, balls))}@, {DIRS ** 2 * len(reach)}")
            grids.append(_blocks(a))
            words += len(grids[-1])
            seeds.append(1e-3 * (s - e[6:9]))
            balls.append(_ball(seeds[-1].reshape(-1, 8, 3)))
            reach.append(z[f"{l}/reach"] if f"{l}/reach" in z.files else _reach(_skin(a.astype(float), np.array(o[:3]), o[3])))
        ids.setdefault(g, len(rows))
        rows.append("{%s, %s}" % (at[f, l], lit(flip)))
    for g in (g for g in geoms if g in fixed):
        ids[g] = len(rows)
        rows.append("{0, 0, 0, 0, %s, 0.f, 0.f, 0.f, 0, 0, 0.f, 0, 0, 1.f}" % ", ".join(lit(x) for x in m.geom_size[g]))
    n = sum(map(len, seeds))
    n += -n % 4  # (3 n words of seeds, then 4 per group: its row counts from there)
    S = np.concatenate([np.concatenate(seeds).ravel(), np.zeros(3 * n - 3 * sum(map(len, seeds))), np.concatenate(balls).ravel()])
    rows = [re.sub(r"@G(\d+)@", lambda k: str(3 * n // 4 + int(k[1])), r) for r in rows]
    G = np.concatenate(grids)  # (four values to a word: far less text to compile)
    if len(G) > FILE_WORDS or config.env.get("DK_SURF_FILE", "0") == "1":
        num = lambda x: float(lit(x)[:-1])  # (as the compiler reads the text)
        return _file(G, np.array([num(x) for x in S], np.float32), np.concatenate(reach), rows), ids
    return (f"DKC __align__(16) unsigned long long c_surfw[{len(G)}] = {{{','.join(map(hex, G.tolist()))}}};\n"
            f"DKC float c_surfs[{len(S)}] = {{{', '.join(lit(x) for x in S)}}};\n"
            f"DKC short c_surfr[{DIRS ** 2 * len(reach)}] = {{{','.join(map(str, np.concatenate(reach).tolist()))}}};\n"
            f"DKC SurfLink c_surf[{len(rows)}] = {{{', '.join(rows)}}};"), ids


def _file(G, S, R, rows):
    """The tables written to a file beside the libraries, and the engine text that points at it. rows: the text of SurfLink's values."""
    from nablaengine.codegen.compiler import cache_dir
    real = np.dtype(np.float32)  # (float64 in a DK_FP64 build: fp64.wide_numpy)
    row = np.dtype([("i", "<i4", 4), ("f", real, 6), ("j", "<i4", 2), ("gap", real), ("k", "<i4", 2), ("flip", real)], align=True)
    val = [[float(v.rstrip("f")) for v in r.strip("{}").split(", ")] for r in rows]
    L = np.array([(v[:4], v[4:10], v[10:12], v[12], v[13:15], v[15]) for v in val], row)
    parts = [np.ascontiguousarray(x) for x in (G, S, R.astype("<i2"), L)]
    head = np.array([x.nbytes for x in parts] + [real.itemsize, row.itemsize, 0, 0], "<i8").tobytes()
    h = hashlib.sha256(head)
    for x in parts:
        h.update(x.view(np.uint8))
    name = f"surfaces_{h.hexdigest()[:20]}.bin"
    if not (cache_dir() / name).exists():
        fd, tmp = tempfile.mkstemp(dir=cache_dir())
        with os.fdopen(fd, "wb") as o:
            o.write(head)
            for x in parts:
                o.write(x.view(np.uint8))
        os.replace(tmp, cache_dir() / name)
    return (f'{FILE} "{name}"\n'
            "struct SurfTables { const unsigned long long* w; const float* s; const short* r; const SurfLink* l; };\n"
            "__constant__ SurfTables g_surf;  // (set by the unit's upload: surface_file.cuh)\n"
            "#define c_surfw g_surf.w\n#define c_surfs g_surf.s\n#define c_surfr g_surf.r\n#define c_surf g_surf.l")


def file_unit(unit):
    """A unit of the step library whose surfaces are in a file: its upload sets the pointers to them."""
    a = "  g_adj_smem[dev] = smem;\n"
    assert unit.count(a) == 1
    return _cu.section("surface_file.cuh", "declare") + unit.replace(a, a + _cu.section("surface_file.cuh", "upload"))


def file_ffi():
    """What the FFI unit of such a library has in addition: the reader of the file."""
    return _cu.section("surface_file.cuh", "reader")


def engine(src, m):
    """The engine text with the model's surfaces (FEAT_SURFACES: their uses are in the kernel text), before object_size and
    adj_geom_pool; unchanged without them."""
    if not on(m):
        return src
    from nablaengine.model import topology
    geoms = topology.collision_geoms(m)
    fixed = flats(m)
    text, ids = tables(m, geoms, fixed)
    row = lambda on: ", ".join(str(ids[g] if g in ids and (g in fixed) == on else -1) for g in geoms)
    text += (f"\n#define SURF_TWO {int(two(m))}  // two surfaces, or a surface and a fixed box, can meet"
             f"\n#define SURF_FLATS {int(bool(fixed))}  // fixed boxes that give the distance"
             f"\nDKC int c_gsurf[{len(geoms)}] = {{{row(False)}}};  // a collision geom's surface (-1: none)")
    text += f"\nDKC int c_gflat[{len(geoms)}] = {{{row(True)}}};\n#define SURF_FLAT_OF(g) c_gflat[g]" if fixed else "\n#define SURF_FLAT_OF(g) -1"
    src = _patch.slot(_patch.feature(src, "SURFACES"), "surf_device", DEVICE.replace("@TABLES@", text))
    return _patch.slot(src, "surf_pairs", PAIRS)
