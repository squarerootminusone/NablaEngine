"""Friction anchors (DK_ANCHOR=k, k > 0): a position term on the friction rows of every elliptic contact.

MuJoCo's soft contact gives a friction row no position term: its reference acceleration is -b v_t, so a steady
tangential load f_t inside the friction cone makes the contact slide at v_t = R_t f_t / b (a held object creeps). With
an anchor the row's reference acceleration becomes

    aref_t = -b v_t - k K I s_t

with K, I the contact's normal stiffness and impedance (kbimp at its distance), k = $DK_ANCHOR (1: the normal row's own
stiffness) and s_t the contact's offset along the row: a steady load then gives a steady offset R_t f_t / (k K I) in
place of a speed.

The offset of a contact is a world vector s in its tangent plane, kept per world in a table of MAXCON entries
(key, s_x, s_y, s_z, theta) carried from substep to substep and from call to call in the warm buffer, which grows from NV
to NWARM = NV + 5 MAXCON words (jax_ffi.warm_words(); a zero table: no anchors; key = 256 pair + slot + 1, the contact's
pair and its slot in the pair as the forward's contact table and the tape name it). Per substep:
  substep_pre (rows): the contact's entry is looked up by its key (0 if none), projected into its current tangent
    plane, and k K I (s . t_j) taken off the friction rows' aref (a condim-4 contact's torsional row: k K I theta, theta
    its spin offset about the normal); the projections go to the tape (OFF_ANC: 3 words per contact, the adjoint
    rebuilds the same rows).
  substep_post (after implicitfast): s += h (J_t1 v' t1 + J_t2 v' t2) with J at the substep's start and v' the new
    velocity (the contact point's slip: a rolling contact accumulates nothing), then capped at
    |s| <= mu f_n R_t / (k K I) (f_n the solved normal force; a sliding contact drags its anchor along), and the table
    rewritten with the substep's contacts. A condim-4 contact also takes theta += h (J_r v') (its spin rate) and caps
    the springs' friction vector on the elliptic cone, |(k K I s_t / (R_t mu), k K I theta / (R_r mu_spin))| <= f_n.
The split forward (k_pre / k_post) keeps the table in Hand: the call's input table is copied in before substep 0, the
post half of the last substep writes it to owarm. The fused k_substep keeps it in Sim.

The adjoint takes s_t as a constant of the substep (the memory carries no gradient, as the warm start): it adds
k K I s_t to the friction rows' x = J a* - aref and k dI/dd s_t to the distance's cotangent; the path through the
contact frame's rotation of s and through earlier substeps' slip is not differentiated.

Applies to the forest engine in float32 with the elliptic cone, condim-3 and condim-4 contacts. Prototype and design
choices: play2perfect bptt/tools/anchorpyr.py (MuJoCo C, step split with mj_step1 / mj_step2); slip and twist onset:
bptt/tools/anchorslip.py, anchortwist.py."""
import re
from nablaengine import config
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)


def stiffness():
    """$DK_ANCHOR as a float (> 0: anchors on), else 0."""
    v = (config.env.get("DK_ANCHOR") or "").strip()
    if not v:
        return 0.0
    k = float(v)
    if not k > 0:
        raise ValueError(f"$DK_ANCHOR={v!r}: a positive stiffness factor (1: the normal row's own), or unset")
    return k


def enabled():
    return stiffness() > 0


def spin():
    """$DK_ANCHOR_SPIN = "kappa[,f0]": a soft fingertip's load-dependent twist (with DK_ANCHOR). kappa > 0 (m/rad): a
    condim-4 contact's spin spring is kappa x its normal force at the last substep, in place of k K I (a Hertz contact
    of an incompressible gel twists with stiffness 16/3 G a^3 = R f_n, R the relative radius: kappa = R). f0 > 0 (N):
    its torsional friction is the pair's x cbrt(f_n / f0), f_n again the last substep's (the patch radius grows as
    f_n^(1/3), and the spin slip torque, 3 pi/16 mu a f_n, with it), clamped to [1/4, 4] x; 0 for a contact new this
    substep is the pair's. Both are constants of the substep (the solve stays convex; the adjoint takes them as given).
    (0, 0): off."""
    v = (config.env.get("DK_ANCHOR_SPIN") or "").strip()
    if not v:
        return 0.0, 0.0
    parts = [float(x) for x in v.split(",")]
    kappa, f0 = parts[0], (parts[1] if len(parts) > 1 else 0.0)
    if kappa < 0 or f0 < 0 or len(parts) > 2:
        raise ValueError(f"$DK_ANCHOR_SPIN={v!r}: kappa[,f0], both >= 0")
    return kappa, f0


def spin_on():
    k, f = spin()
    return k > 0 or f > 0


TW = 5  # table words per entry: key, s (3), theta (+ the last normal force with DK_ANCHOR_SPIN)


def tw():
    return TW + (1 if spin_on() else 0)


def tape_words():
    """Tape words per contact: the offsets along t1, t2 and the spin (+ the torsional friction's scale with
    DK_ANCHOR_SPIN)."""
    return 3 + (1 if spin_on() else 0)


def words(maxcon):
    """The anchor table's words per world."""
    return tw() * int(maxcon)


ROWS_LOOKUP = _cu.section("anchor.cuh", "rows_lookup")
POST_FORCE = _cu.section("anchor.cuh", "post_force")
POST_UPDATE = _cu.section("anchor.cuh", "post_update")

# Only the 4 warm/owarm stride lines stay patched here (muscle.py / bam_hooks.py anchor on owarm[(size_t)w * NV + i]);
# all struct members, elliptic row/VJP hooks, split-loop memcpy, adjoint loads, and FFI checks live under #if DK_ANCHOR.
WARM_EDITS = (
    ("ks_load", "  for (int i = lane; i < NV; i += 32) { s.qvel[i] = qvel[(size_t)w * NV + i]; s.qacc[i] = warm[(size_t)w * NV + i]; }\n",
     "  for (int i = lane; i < NV; i += 32) { s.qvel[i] = qvel[(size_t)w * NV + i]; s.qacc[i] = warm[(size_t)w * NWARM + i]; }\n"
     "  for (int i = lane; i < ANC_TW * MAXCON; i += 32) (&s.anc_tab[0][0])[i] = warm[(size_t)w * NWARM + NV + i];  // (anchor)\n"),
    ("ks_store", "  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NV + i] = s.qacc[i]; }\n",
     "  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NWARM + i] = s.qacc[i]; }\n"
     "  for (int i = lane; i < ANC_TW * MAXCON; i += 32) owarm[(size_t)w * NWARM + NV + i] = (&s.anc_tab[0][0])[i];  // (anchor)\n"),
    ("pw_load", "  for (int i = lane; i < NV; i += 32) s.qacc[i] = warm[(size_t)w * NV + i];\n",
     "  for (int i = lane; i < NV; i += 32) s.qacc[i] = warm[(size_t)w * NWARM + i];\n"),
    ("pw_store", "  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NV + i] = s.qacc[i];\n",
     "  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NWARM + i] = s.qacc[i];\n"
     "  if (k == nsub - 1)  // (anchor) the table after the call\n"
     "    for (int i = lane; i < ANC_TW * MAXCON; i += 32) owarm[(size_t)w * NWARM + NV + i] = (&s.anc_tab[0][0])[i];\n"),
)
SLOTS = (("anchor_rows", ROWS_LOOKUP), ("anchor_post_force", POST_FORCE), ("anchor_post_update", POST_UPDATE))


def apply(units):
    """The build's source units with friction anchors (stiffness()); raises where an edit does not land as expected or
    the build is not one the anchors support."""
    from nablaengine.codegen.text import patch as _patch
    k = stiffness()
    assert k > 0
    out, maxcon, seen = {}, None, dict(host=0, device=0, adjoint=0)
    for n, t in units.items():
        if n == "dk_ffi.cu":
            continue
        if "#define ELLIPTIC 1" not in t:
            raise RuntimeError(f"anchor: {n} is not an elliptic-cone build (the anchors need cone=elliptic)")
        c4 = "void contact_psi_vjp_ell4(" in t
        if spin_on() and not c4:
            raise RuntimeError(f"anchor: DK_ANCHOR_SPIN needs condim-4 contacts ({n} has none)")
        m = re.search(r"#define MAXCON (\d+)", t)
        if m:
            mc = int(m.group(1))
            if maxcon is not None and mc != maxcon:
                raise RuntimeError(f"anchor: units disagree on MAXCON ({maxcon}, {mc})")
            maxcon = mc
        if "// @slot anchor_rows" in t:
            for slot_name, code in SLOTS:
                t = _patch.slot(t, slot_name, code)
            seen["device"] += 1
        elif "// @slot anchor_post_force" in t or "// @slot anchor_post_update" in t:
            raise RuntimeError(f"anchor: {n} has the post slots without the elliptic rows slot")
        hit = []
        for name, old, new in WARM_EDITS:
            cnt = t.count(old)
            if cnt > 1:
                raise RuntimeError(f"anchor: edit {name} matches {cnt} times in {n}")
            if cnt:
                t = t.replace(old, new)
                hit.append(name)
        if hit and len(hit) != len(WARM_EDITS):
            raise RuntimeError(f"anchor: in {n} the host edits landed only partly: missing "
                               f"{[x for x, _, _ in WARM_EDITS if x not in hit]}")
        seen["host"] += bool(hit)
        if "contact_psi_vjp_ell" in t:
            seen["adjoint"] += 1
        kap, f0 = spin()
        sp = (f"#define ANC_SPIN 1\n#define ANC_KAPPA {kap!r}f\n#define ANC_F0 {f0!r}f\n#define ANC_GT(c) (s.anc[c][3])\n"
              if spin_on() else "#define ANC_SPIN 0\n#define ANC_GT(c) 1.f\n")
        out[n] = (f"#define DK_ANCHOR 1\n#define ANC_K {k!r}f\n#define ANC_TW {tw()}\n#define ANC_TP {tape_words()}\n" + sp
                  + "#define NWARM (NV + ANC_TW * MAXCON)\n" + t)
    if maxcon is None:
        raise RuntimeError("anchor: no unit defines MAXCON")
    if not seen["host"] or not seen["device"] or not seen["adjoint"]:
        raise RuntimeError(f"anchor: units with each group of edits: {seen} (each needs at least one)")
    if "dk_ffi.cu" in units:
        out["dk_ffi.cu"] = f"#define ANC_W {words(maxcon)}\n" + units["dk_ffi.cu"]
    return out
