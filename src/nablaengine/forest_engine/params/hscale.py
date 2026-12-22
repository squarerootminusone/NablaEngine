"""Per-world step length (DK_HSCALE=1): the step's friction input becomes each world's step scale.

With DK_HSCALE=1 a world's substep lasts c_misc[0] * fric[w] (the model's timestep times the world's entry of the
friction input), in the forward and in the adjoint, and the friction input no longer sets the foot pairs' friction
(they take the pair's own, PMU). In a model without foot pairs the friction input was unused, so fric = 1 gives the
unpatched engine's results bit for bit, and fric = 1/4 four times gives the model with a four times smaller timestep
(scaling by a power of two is exact). For adaptive time stepping: worlds of one batch take substeps of different
lengths.

The forward structs (Sim: the fused kernel; SimP: the split forward's pre half; SimNT: its post half) get a member hs,
loaded with the world's fric where the kernels load fric, and handed from the pre half to the post half through
struct Hand. The adjoint's struct Adj already holds the world's fric.
"""
import re

H_LINE = re.compile(r"const (float|double) h = c_misc\[0\];")


def _header(t, i):
    """The head of the device function around position i."""
    j = max(t.rfind("__device__", 0, i), t.rfind("__global__", 0, i))
    return t[j:t.find("{", j)] if j >= 0 else ""


def _one(t, hits):
    # the step length of every substep function
    parts, last = [], 0
    for m in H_LINE.finditer(t):
        adj = "Adj&" in _header(t, m.start())
        parts += [t[last:m.start()], f"const {m.group(1)} h = c_misc[0] * {'s.fric' if adj else 's.hs'};  // (hscale)"]
        last = m.end()
        hits["h_adjoint" if adj else "h_forward"] += 1
    t = "".join(parts) + t[last:]
    # the members
    n = t.count("  float com[3], fric;\n")
    t = t.replace("  float com[3], fric;\n", "  float com[3], fric, hs;  // (hscale: hs = the step scale)\n")
    hits["member_sim"] += n
    i = t.find("struct SimNT {")
    if i >= 0:
        a = "  float qacc[NV], Ma[NV];\n"
        j = t.find(a, i)
        assert j > 0, "hscale: SimNT's qacc line"
        t = t[:j + len(a)] + "  float hs;  // (hscale)\n" + t[j + len(a):]
        hits["member_simn"] += 1
    n = t.count("struct Hand {\n")
    t = t.replace("struct Hand {\n", "struct Hand {\n  float hs;  // (hscale: the pre half's step scale for the post half)\n")
    hits["member_hand"] += n
    # the loads: the pre half also stores it in Hand, the post half reads it from there
    a = "    s.fric = fric[w];\n    s.unsupported = k ? g.unsupported : 0;"
    n = t.count(a)
    t = t.replace(a, "    s.fric = fric[w]; g.hs = fric[w];\n    s.unsupported = k ? g.unsupported : 0;")
    hits["load_hand"] += n
    n = t.count("s.fric = fric[w];")
    t = t.replace("s.fric = fric[w];", "s.fric = fric[w]; s.hs = fric[w];")
    hits["load"] += n
    a = "s.oforce = k == nsub - 1 ? fo : nullptr;"
    n = t.count(a)
    t = t.replace(a, "s.hs = g.hs; " + a)
    hits["load_post"] += n
    # the friction input no longer sets the foot pairs' friction (including k_ccd's fric[w])
    n = t.count("PFOOT(pair) ? s.fric : PMU(pair)")
    t = t.replace("PFOOT(pair) ? s.fric : PMU(pair)", "PMU(pair)")
    n2 = t.count("PFOOT(pair) ? fric[w] : PMU(pair)")
    t = t.replace("PFOOT(pair) ? fric[w] : PMU(pair)", "PMU(pair)")
    hits["foot"] += n + n2
    # adj_row_impedance / kbimp_d: pass scaled h = c_misc[0] * s.fric instead of unscaled c_misc[0]
    ari_old = ("__device__ __noinline__ void adj_row_impedance(const float* solref, const float* solimp, float pos, float invw,\n"
               "                                               float* out) {\n")
    if ari_old in t:
        ari_new = ("__device__ __noinline__ void adj_row_impedance(const float* solref, const float* solimp, float pos, float invw,\n"
                   "                                               float* out, float h_val = c_misc[0]) {  // (hscale)\n")
        i = t.index(ari_old)
        j = t.index("\n}\n", i)
        body = t[i:j].replace(ari_old, ari_new, 1).replace("pos, c_misc[0], out", "pos, h_val, out")
        t = t[:i] + body + t[j:]
        t = re.sub(r"(adj_row_impedance\([^;\n]+,\s*ri)\);", r"\1, c_misc[0] * s.fric);", t)
    return t


def apply(units):
    """The build's source units with the per-world step scale; raises where an anchor is missing."""
    hits = dict(h_forward=0, h_adjoint=0, member_sim=0, member_simn=0, member_hand=0, load_hand=0, load=0,
                load_post=0, foot=0)
    out = {n: _one(t, hits) for n, t in units.items()}
    need = dict(h_forward=2, h_adjoint=3, member_sim=2, load=2)
    bad = {k: hits[k] for k, v in need.items() if hits[k] < v}
    if hits["member_simn"] and not (hits["member_hand"] and hits["load_hand"] and hits["load_post"]):
        bad.update(split=(hits["member_hand"], hits["load_hand"], hits["load_post"]))
    if bad:
        raise RuntimeError(f"hscale: anchors not found: {bad} (all: {hits})")
    if any("s.fric : PMU" in t or "fric[w] : PMU" in t for t in out.values()):
        raise RuntimeError("hscale: a foot friction read is left")
    return out
