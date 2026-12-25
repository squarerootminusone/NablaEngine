"""The contact adjoint's guard against a contact its replay does not reproduce."""
import re

import mujoco

NO_REPLAY = ("#define ADJ_NO_REPLAY __int_as_float(0x7f800000)  // adj_contact_one: the replay found no contact `slot` "
             "(forest_engine.replay_guard)\n")
ONE_HEAD = "__device__ __forceinline__ float adj_contact_one("
REPLAY_RE = re.compile(r"\n( *)const int br = adj_pair_geom(_aux)?\(pair, slot, (s\.taux\[c\], )?s\.gx, s\.gq, &d, p, fr, "
                       r"&nu, nullptr, nullptr[^\n]*\);\n")
GUARD = "{ind}if (br < 0) return ADJ_NO_REPLAY;  // (replay_guard: no contact `slot` in the replay; cs stays 0)\n"
CALL_RE = re.compile(r"      bad = !\(adj_contact_one\((s, c, pair, slot, zone, cw, dbg[^)]*)\) < 0\.f\);\n"
                     r"      if \(zone\) cb = c_gbody\[PG1\(pair\)\] \| c_gbody\[PG2\(pair\)\] << 8;\n")
CALL_NEW = ("      const float dr = adj_contact_one({args});\n"
            "      bad = !(dr < 0.f);\n"
            "      if (zone && dr != ADJ_NO_REPLAY) cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;  // (replay_guard)\n")


def primitive_only(m):
    """Every contact pair is between planes, spheres and capsules."""
    G = mujoco.mjtGeom
    simple = {int(G.mjGEOM_PLANE), int(G.mjGEOM_SPHERE), int(G.mjGEOM_CAPSULE)}
    return all(int(m.geom_type[m.pair_geom1[p]]) in simple and int(m.geom_type[m.pair_geom2[p]]) in simple
               for p in range(m.npair))


def guard_one(src, no_replay=NO_REPLAY):
    """src with ADJ_NO_REPLAY and the early return after adj_contact_one's replay call."""
    if src.count(ONE_HEAD) != 1:
        raise RuntimeError("replay_guard: adj_contact_one not found once")
    src = src.replace(ONE_HEAD, no_replay + ONE_HEAD, 1)
    i = src.index(ONE_HEAD)
    mt = REPLAY_RE.search(src, i)
    if mt is None or mt.start() > src.index("\n}\n", i):
        raise RuntimeError("replay_guard: adj_contact_one's replay call not found")
    return src[:mt.end()] + GUARD.format(ind=mt.group(1)) + src[mt.end():]

CALL_SUR = ("      bad = (zone || dbg) && !(d_ < 0.f);  // (the replay check: contacts with a quadratic row, as without it)\n"
            "      if (zone || s.sur_mu > 0.f) cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;\n",
            "      bad = ((zone || dbg) && !(d_ < 0.f)) || d_ == ADJ_NO_REPLAY;  // (the replay check: contacts with a "
            "quadratic row,\n      // as without it, and any contact the replay does not find: replay_guard)\n"
            "      if ((zone || s.sur_mu > 0.f) && d_ != ADJ_NO_REPLAY) cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;\n")
SUR_RE = re.compile(r"\n( *)(adj_pair_geom(?:_aux)?\(pair, slot, (?:s\.taux\[c\], )?s\.sgx, s\.sgq, &d, p, fr, &nu, nullptr, nullptr[^\n]*\));\n")


def needed(m):
    """A contact pair with a geom other than plane, sphere and capsule."""
    return not primitive_only(m)


def apply(src, m, terrain=False):
    """src (adjoint.cuda_source's text) with the guard where needed(m) or in a terrain build (terrain: the terrain's
    boxes and heightfields, forest_engine.terrain); else unchanged. A text without the adjoint (no adj_contact_one) is
    returned unchanged."""
    if not (needed(m) or terrain) or ONE_HEAD not in src:
        return src
    src = guard_one(src)
    n_plain, n_sur = len(CALL_RE.findall(src)), src.count(CALL_SUR[0])
    if (n_plain, n_sur) not in ((1, 0), (0, 1)):
        raise RuntimeError(f"replay_guard: adj_contacts' call found {n_plain} (plain) / {n_sur} (surrogate) times")
    if n_plain:
        src = CALL_RE.sub(lambda mt: CALL_NEW.format(args=mt.group(1)), src)
    else:
        src = src.replace(*CALL_SUR)
    if n_sur:
        hits = SUR_RE.findall(src)
        if len(hits) != 1:
            raise RuntimeError(f"replay_guard: sur_contact_coef's replay call found {len(hits)} times")
        src = SUR_RE.sub(lambda mt: (f"\n{mt.group(1)}if ({mt.group(2)} < 0) {{  // (replay_guard: no contact `slot`)\n"
                                     f"{mt.group(1)}  for (int t = 0; t < 18; t++) cw[t] = 0.f;\n"
                                     f"{mt.group(1)}  return;\n{mt.group(1)}}}\n"), src)
    return src
